"""Torch-like forward call adaptation for SimuMax modules."""

import inspect
from contextlib import contextmanager
from contextvars import ContextVar

from simumax.core.config import get_capture_graph_only
from simumax.core.graph import SimuONNXGraphBuilder
from simumax.core.model_struct import InputOutputInfo, PathDebugContext
from simumax.core.tensor import TensorSize
from simumax.core import module_tree
from simumax.core.runtime import module_forward_context, record_module_call
from simumax.core.utils import get_point_name


PACKED_FORWARD_INPUT_NAMES = {"input_info", "input_output_info"}
_BOUND_PATH_DEBUG_CONTEXT = ContextVar(
    "simumax_bound_path_debug_context",
    default=None,
)


def active_path_debug_context():
    return _BOUND_PATH_DEBUG_CONTEXT.get()


def empty_input_output_info():
    return InputOutputInfo([])


@contextmanager
def bind_path_debug_context(path_debug_context):
    token = _BOUND_PATH_DEBUG_CONTEXT.set(path_debug_context)
    try:
        yield path_debug_context
    finally:
        _BOUND_PATH_DEBUG_CONTEXT.reset(token)


@contextmanager
def bind_module_path_debug_context(module, path_debug_context):
    previous_context = module.path_debug_context
    module.path_debug_context = path_debug_context
    try:
        yield path_debug_context
    finally:
        module.path_debug_context = previous_context


def is_path_debug_parameter(parameter):
    return "path_debug" in parameter.name


def is_path_debug_value(value):
    return isinstance(value, PathDebugContext)


def is_call_control_value(value):
    return is_path_debug_value(value)


def is_forward_data_parameter(parameter):
    return (
        parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.VAR_POSITIONAL,
        )
        and not is_path_debug_parameter(parameter)
    )


def forward_signature(module):
    try:
        return inspect.signature(module.forward)
    except (TypeError, ValueError):
        return None


def forward_accepts_path_debug_context(module):
    try:
        signature = inspect.signature(module.forward)
    except (TypeError, ValueError):
        return True

    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if is_path_debug_parameter(parameter):
            return True
    return False


def forward_uses_packed_input_info(
    module,
    signature,
    packed_forward_input_names=PACKED_FORWARD_INPUT_NAMES,
):
    if signature is None:
        return True

    for parameter in signature.parameters.values():
        if not is_forward_data_parameter(parameter):
            continue
        return parameter.name in packed_forward_input_names
    return False


def signature_accepts_var_keyword(signature):
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def signature_accepts_var_positional(signature):
    return any(
        parameter.kind == inspect.Parameter.VAR_POSITIONAL
        for parameter in signature.parameters.values()
    )


def add_path_debug_to_forward_call(module, signature, args, kwargs):
    if signature is None:
        return args + [module.path_debug_context], kwargs

    for parameter in signature.parameters.values():
        if not is_path_debug_parameter(parameter):
            continue
        if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
            return args + [module.path_debug_context], kwargs
        kwargs.setdefault(parameter.name, module.path_debug_context)
        return args, kwargs

    if signature_accepts_var_positional(signature):
        return args + [module.path_debug_context], kwargs

    return args, kwargs


def filtered_forward_kwargs(signature, forward_kwargs):
    if signature is None:
        return dict(forward_kwargs)

    if signature_accepts_var_keyword(signature):
        return dict(forward_kwargs)

    accepted = {
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    return {
        key: value
        for key, value in forward_kwargs.items()
        if key in accepted and not key.startswith("path_debug")
    }


def packed_forward_args_kwargs(module, signature, input_info, forward_kwargs):
    kwargs = filtered_forward_kwargs(signature, forward_kwargs)

    if signature is None:
        return [input_info], kwargs

    for parameter in signature.parameters.values():
        if not is_forward_data_parameter(parameter):
            continue
        if parameter.kind == inspect.Parameter.KEYWORD_ONLY:
            kwargs[parameter.name] = input_info
            return [], kwargs
        kwargs.pop(parameter.name, None)
        return [input_info], kwargs

    return [], kwargs


def binds_forward_signature(signature, args, kwargs):
    if signature is None:
        return True
    try:
        signature.bind(*args, **kwargs)
        return True
    except TypeError:
        return False


def packable_kwarg_value(value):
    if value is None:
        return True
    if isinstance(value, (InputOutputInfo, TensorSize)):
        return True
    if isinstance(value, (list, tuple)):
        return all(packable_kwarg_value(item) for item in value)
    if isinstance(value, dict):
        return all(packable_kwarg_value(item) for item in value.values())
    return False


def kwargs_are_packable(forward_kwargs):
    return all(packable_kwarg_value(value) for value in forward_kwargs.values())


def forward_takes_no_data_parameters(module):
    signature = forward_signature(module)
    if signature is None:
        return False
    return not any(
        is_forward_data_parameter(parameter)
        for parameter in signature.parameters.values()
    )


def call_forward(module, input_info, forward_args=None, forward_kwargs=None):
    forward_args = (input_info,) if forward_args is None else tuple(forward_args)
    forward_kwargs = {} if forward_kwargs is None else dict(forward_kwargs)
    signature = forward_signature(module)

    if forward_takes_no_data_parameters(module):
        args, kwargs = add_path_debug_to_forward_call(module, signature, [], {})
        return module.forward(*args, **kwargs)

    if forward_uses_packed_input_info(module, signature):
        args, kwargs = packed_forward_args_kwargs(
            module,
            signature,
            input_info,
            forward_kwargs,
        )
        args, kwargs = add_path_debug_to_forward_call(module, signature, args, kwargs)
        return module.forward(*args, **kwargs)

    args = list(forward_args)
    kwargs = dict(forward_kwargs)
    args, kwargs = add_path_debug_to_forward_call(module, signature, args, kwargs)
    if binds_forward_signature(signature, args, kwargs):
        return module.forward(*args, **kwargs)

    if forward_kwargs and kwargs_are_packable(forward_kwargs):
        args, kwargs = packed_forward_args_kwargs(
            module,
            signature,
            input_info,
            {},
        )
        args, kwargs = add_path_debug_to_forward_call(module, signature, args, kwargs)
        if binds_forward_signature(signature, args, kwargs):
            return module.forward(*args, **kwargs)

    return module.forward(*args, **kwargs)


def collect_tensor_inputs(value):
    if isinstance(value, InputOutputInfo):
        return list(value.tensors)
    if isinstance(value, TensorSize):
        return [value]
    if isinstance(value, (list, tuple)):
        tensors = []
        for item in value:
            tensors.extend(collect_tensor_inputs(item))
        return tensors
    if isinstance(value, dict):
        tensors = []
        for item in value.values():
            tensors.extend(collect_tensor_inputs(item))
        return tensors
    return []


def normalize_forward_output_info(output_info):
    if isinstance(output_info, InputOutputInfo):
        return output_info
    if isinstance(output_info, TensorSize):
        return output_info
    tensors = collect_tensor_inputs(output_info)
    return InputOutputInfo(tensors)


def can_replay_forward_from_state(module):
    if not module.forward_driven_leaf or module.input_info is None:
        return False
    if module._runtime_forward_args is not None:
        return True
    signature = forward_signature(module)
    return (
        forward_takes_no_data_parameters(module)
        or forward_uses_packed_input_info(module, signature)
    )


def replay_forward_for_output_info(module):
    if not can_replay_forward_from_state(module):
        return None
    with module_forward_context(module):
        output_info = call_forward(
            module,
            module.input_info,
            forward_args=module._runtime_forward_args,
            forward_kwargs=module._runtime_forward_kwargs,
        )
    return normalize_forward_output_info(output_info)


def normalize_call_inputs(module, input_args, input_kwargs=None):
    input_kwargs = {} if input_kwargs is None else input_kwargs

    tensors = []
    for input_arg in input_args:
        tensors.extend(collect_tensor_inputs(input_arg))
    for value in input_kwargs.values():
        tensors.extend(collect_tensor_inputs(value))

    if tensors:
        return InputOutputInfo(tensors)

    if len(input_args) == 0:
        if input_kwargs:
            return empty_input_output_info()
        if forward_takes_no_data_parameters(module):
            return empty_input_output_info()
        raise TypeError(f"{module.__class__.__name__} expected at least one input")

    if len(input_args) == 1:
        return input_args[0]

    raise TypeError(
        f"{module.__class__.__name__} expected TensorSize or InputOutputInfo "
        "inputs when multiple positional inputs are used"
    )


def split_call_inputs_and_debug_context(
    module,
    input_args,
    input_kwargs,
    path_debug_context,
):
    if (
        len(input_args) == 2
        and path_debug_context is None
        and not input_kwargs
        and (
            input_args[1] is None
            or isinstance(input_args[1], PathDebugContext)
        )
    ):
        forward_args = (input_args[0],)
        return (
            normalize_call_inputs(module, forward_args, input_kwargs),
            forward_args,
            dict(input_kwargs),
            input_args[1],
        )
    return (
        normalize_call_inputs(module, input_args, input_kwargs),
        tuple(input_args),
        dict(input_kwargs),
        path_debug_context,
    )


def attach_path_debug_context(module, path_debug_context):
    if not module.path_debug_context:
        return

    idx = module_tree.child_forward_index(
        module.parent_module,
        module,
        default=0,
    )
    current_repr = f"({idx}){module.__class__.__name__}"

    module.path_debug_context.path_list.append(current_repr)
    module.parent = get_point_name(
        parent=path_debug_context.parent,
        current=path_debug_context.current,
        sep=" -> ",
    )
    module.current = current_repr
    module.current_full_module_path = get_point_name(
        parent=module.parent,
        current=module.current,
        sep=" -> ",
    )


def graph_tensors(value):
    if isinstance(value, InputOutputInfo):
        return value.tensors
    return [value]


def add_capture_graph_node(module, input_info, output_info):
    graph_builder = SimuONNXGraphBuilder()
    graph_builder.add_node(
        op=module,
        op_type=module.__class__.__name__,
        inputs=graph_tensors(input_info),
        outputs=graph_tensors(output_info),
    )


def unwrap_single_tensor_output(output_info):
    if isinstance(output_info, InputOutputInfo) and len(output_info.tensors) == 1:
        return output_info.tensors[0]
    return output_info


def invoke_module(
    module,
    *input_args,
    path_debug_context: PathDebugContext = None,
    **input_kwargs,
) -> InputOutputInfo:
    is_capture_only = get_capture_graph_only()
    (
        input_info,
        forward_args,
        forward_kwargs,
        path_debug_context,
    ) = split_call_inputs_and_debug_context(
        module,
        input_args,
        input_kwargs,
        path_debug_context,
    )
    if path_debug_context is None:
        if module.parent_module is not None:
            path_debug_context = module.parent_module.path_debug_context
        else:
            path_debug_context = active_path_debug_context()

    module.call_forward_pre_hook(input_info)

    if module.parent_module:
        module.parent_module._snapshot_runtime_records_for_module(module)

    module._reset_infos()
    module._runtime_forward_args = tuple(forward_args)
    module._runtime_forward_kwargs = dict(forward_kwargs)

    module.set_input_state_info(input_info)
    module.set_path_debug_context(path_debug_context)

    if module.parent_module:
        if module not in module.parent_module.children_ordered_module:
            module.parent_module.register_module(module)
    attach_path_debug_context(module, path_debug_context)

    module._pre_op()
    output_info = None

    if not module.is_leaf_module or module.forward_driven_leaf:
        with module_forward_context(module):
            output_info = call_forward(
                module,
                input_info,
                forward_args=forward_args,
                forward_kwargs=forward_kwargs,
            )
        module.output_info_ = normalize_forward_output_info(output_info)
        if module.is_leaf_module and is_capture_only:
            add_capture_graph_node(
                module,
                input_info,
                module.output_info_,
            )
    else:
        output_info = output_info if output_info else module.output_info
        if is_capture_only:
            add_capture_graph_node(
                module,
                input_info,
                output_info,
            )

    if not is_capture_only:
        module._comp_model_info()
        module._comp_act_info()
        module._comp_compute_info()
        module._post_op()
        module._comp_cost_info()

    if module.parent_module and not is_capture_only:
        record_module_call(module.parent_module, module)

    module._info_ready = True

    output_info = unwrap_single_tensor_output(output_info)

    module.call_forward_post_hook(input_info, output_info)
    return output_info
