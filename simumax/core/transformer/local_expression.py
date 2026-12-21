from simumax.core.module_base import MetaModule
from simumax.core import module_forward_call
from simumax.core.model_struct import InputOutputInfo
from simumax.core.runtime import active_module
from simumax.core.tensor import (
    BPE,
    FunctionTraceContext,
    TensorSize,
    as_simu_tensor,
    as_tensor_size_list,
    use_function_trace_context,
)
from simumax.core.tensor_cost import (
    mark_tensor_modeling_activation,
    mark_tensor_modeling_compute,
    tensor_cost_modeling_enabled,
)


class LocalExpressionResult:
    def __init__(self, outputs, context):
        self.outputs = outputs
        self.context = context

    def _totals(self, phase):
        accessed_mem = 0
        peak_mem_no_cache = 0
        for record in self.context.records:
            if record.phase != phase:
                continue
            accessed_mem += record.accessed_mem
            record_peak = record.peak_mem_no_cache
            if phase == "bwd" and record.accessed_mem:
                record_peak = _record_output_mem(record)
            peak_mem_no_cache = max(peak_mem_no_cache, record_peak)
        return accessed_mem, peak_mem_no_cache

    @property
    def fwd_accessed_mem(self):
        return self._totals("fwd")[0]

    @property
    def bwd_grad_act_accessed_mem(self):
        return self._totals("bwd")[0]

    @property
    def fwd_peak_mem_no_cache(self):
        return self._totals("fwd")[1]

    @property
    def bwd_peak_mem_no_cache(self):
        return self._totals("bwd")[1]


def _record_output_mem(record):
    total = 0
    for shape, dtype in zip(record.output_shapes, record.output_dtypes):
        numel = 1
        for dim in shape:
            numel *= int(dim)
        total += numel * BPE[dtype]
    return total


class LocalExpressionMixin:
    expression_contract_name = "LocalExpression"
    expression_returns_info = False
    preserve_input_dtype_indices = ()

    def _reset_infos(self):
        self._local_expression_result = None
        self.output_info_ = None
        super()._reset_infos()

    def _local_expression_builder(self, input_tensors):
        raise NotImplementedError

    def _run_local_expression(self):
        return self._run_local_expression_for_input_info(self.input_info)

    def _local_expression_input_dtype(self, input_idx, *, use_strategy_dtype=True):
        if not use_strategy_dtype:
            return None
        if input_idx in self.preserve_input_dtype_indices:
            return None
        return getattr(self.strategy, "dtype", None)

    def _run_local_expression_for_input_info(self, input_info, *, use_strategy_dtype=True):
        input_tensors = [
            as_simu_tensor(
                item,
                dtype=self._local_expression_input_dtype(
                    idx,
                    use_strategy_dtype=use_strategy_dtype,
                ),
            )
            for idx, item in enumerate(input_info.tensors)
        ]
        context = FunctionTraceContext()
        with use_function_trace_context(context):
            outputs = self._local_expression_builder(input_tensors)
            context.replay_backward()
        return LocalExpressionResult(outputs, context)

    def _forward_input_info(self, *values):
        tensors = []
        for value in values:
            tensors.extend(self._collect_tensor_inputs(value))
        return InputOutputInfo(tensors=tensors)

    def _get_local_expression_result(self):
        result = getattr(self, "_local_expression_result", None)
        if result is None:
            result = self._run_local_expression()
            self._local_expression_result = result
        return result

    def _local_expression_output_info(self, result=None):
        if result is None:
            result = self._get_local_expression_result()
        outputs = as_tensor_size_list(result.outputs)
        if self.expression_returns_info:
            return InputOutputInfo(tensors=outputs)
        if len(outputs) == 1:
            return outputs[0]
        return InputOutputInfo(tensors=outputs)

    def _forward_local_expression_output(self, *values):
        self._record_default_runtime_leaf_atom()
        input_info = self._forward_input_info(*values)
        result = self._run_local_expression_for_input_info(input_info)
        self._local_expression_result = result
        output_result = self._run_local_expression_for_input_info(
            input_info,
            use_strategy_dtype=False,
        )
        return self._local_expression_output_info(output_result)

    def _apply_local_expression_activation(self):
        result = self._get_local_expression_result()
        self._act_info.activation_mem_cache = 0
        self._act_info.fwd_peak_mem_no_cache = result.fwd_peak_mem_no_cache
        self._act_info.bwd_peak_mem_no_cache = result.bwd_peak_mem_no_cache
        mark_tensor_modeling_activation(self, self.expression_contract_name)

    def _apply_local_expression_compute(self):
        result = self._get_local_expression_result()
        self._compute_info.fwd_accessed_mem = result.fwd_accessed_mem
        self._compute_info.recompute_accessed_mem = 0
        self._compute_info.bwd_grad_act_accessed_mem = (
            result.bwd_grad_act_accessed_mem
        )
        self._compute_info.bwd_grad_w_accessed_mem = 0
        mark_tensor_modeling_compute(self, self.expression_contract_name)

    def _local_expression_prefill_name(self):
        return getattr(self, "name", None) or self.__class__.__name__

    def _runtime_leaf_atom_name(self):
        return self._local_expression_prefill_name()

    def _runtime_leaf_atom_enabled(self):
        return tensor_cost_modeling_enabled(self.strategy)

    def _runtime_leaf_atom_skip_if_zero(self):
        return True

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            self._apply_local_expression_activation()
            return
        super()._comp_leaf_act_info_impl()

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            self._apply_local_expression_compute()
            return
        super()._comp_leaf_mem_accessed_info()


def _resolve_parent_model(parent_model=None):
    if parent_model is None:
        parent_model = active_module()
    if parent_model is None:
        raise RuntimeError(
            "local tensor helpers must run inside MetaModule.forward() "
            "or receive parent_model explicitly"
        )
    if not isinstance(parent_model, MetaModule):
        raise TypeError(
            f"parent_model must be a MetaModule, got {type(parent_model).__name__}"
        )
    return parent_model


def _apply_local_expression_leaf(parent_model, module, *forward_args, path_debug_context=None):
    parent_model = _resolve_parent_model(parent_model)
    module.parent_module = parent_model
    if path_debug_context is None:
        path_debug_context = module_forward_call.active_path_debug_context()
    if path_debug_context is None:
        return module(*forward_args)
    with module_forward_call.bind_module_path_debug_context(
        parent_model,
        path_debug_context,
    ):
        return module(*forward_args)


def _unwrap_single_tensor(value):
    if isinstance(value, InputOutputInfo):
        return value.tensors[0]
    return value


def _apply_binary_local_expression_leaf(
    parent_model,
    tensor_size1,
    tensor_size2,
    *,
    helper_name,
    allow_scalar,
    module_factory,
    path_debug_context=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if tensor_size2 is None:
            tensor_size2 = tensor_size1
        tensor_size1, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size1 is None or tensor_size2 is None:
        raise TypeError(
            f"{helper_name} expects a tensor and another tensor"
            f"{' or scalar' if allow_scalar else ''}"
        )
    scalar = None if isinstance(tensor_size2, (TensorSize, InputOutputInfo)) else tensor_size2
    if scalar is not None and not allow_scalar:
        raise TypeError(f"{helper_name} expects two tensor inputs")
    module = module_factory(parent_model, scalar)
    forward_args = [_unwrap_single_tensor(tensor_size1)]
    if scalar is None:
        forward_args.append(_unwrap_single_tensor(tensor_size2))
    else:
        forward_args.append(scalar)
    if path_debug_context is not None:
        with module_forward_call.bind_path_debug_context(path_debug_context):
            return _apply_local_expression_leaf(parent_model, module, *forward_args)
    return _apply_local_expression_leaf(parent_model, module, *forward_args)


def _apply_diagonal_unary_local_expression_leaf(
    parent_model,
    tensor_size,
    diagonal,
    *,
    helper_name,
    module_factory,
    path_debug_context=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if tensor_size is not None and isinstance(tensor_size, int):
            diagonal = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None:
        raise TypeError(f"{helper_name} expects a tensor")
    module = module_factory(parent_model, diagonal)
    if path_debug_context is not None:
        with module_forward_call.bind_path_debug_context(path_debug_context):
            return _apply_local_expression_leaf(
                parent_model,
                module,
                _unwrap_single_tensor(tensor_size),
            )
    return _apply_local_expression_leaf(
        parent_model,
        module,
        _unwrap_single_tensor(tensor_size),
    )
