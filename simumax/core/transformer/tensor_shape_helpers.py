from simumax.core import module_forward_call
from simumax.core.model_struct import InputOutputInfo
from simumax.core.tensor import TensorSize


def as_tensor(value):
    if isinstance(value, InputOutputInfo):
        return value[0]
    return value


def collect_tensor_args(
    *values,
    skip_types=(),
    skip_value=None,
    error_prefix=None,
):
    tensors = []
    for value in values:
        if value is None:
            continue
        if skip_types and isinstance(value, skip_types):
            continue
        if skip_value is not None and skip_value(value):
            continue
        if isinstance(value, InputOutputInfo):
            tensors.extend(value.tensors)
        elif isinstance(value, TensorSize):
            tensors.append(value)
        elif isinstance(value, (list, tuple)):
            tensors.extend(
                collect_tensor_args(
                    *value,
                    skip_types=skip_types,
                    skip_value=skip_value,
                    error_prefix=error_prefix,
                )
            )
        elif error_prefix is not None:
            raise TypeError(f"{error_prefix}, got {type(value).__name__}")
    return tensors


def as_input_output_info(
    *values,
    skip_types=(),
    skip_value=None,
    error_prefix=None,
):
    return InputOutputInfo(
        collect_tensor_args(
            *values,
            skip_types=skip_types,
            skip_value=skip_value,
            error_prefix=error_prefix,
        )
    )


def legacy_input_output_info(*values, error_prefix=None):
    return as_input_output_info(
        *values,
        skip_value=module_forward_call.is_call_control_value,
        error_prefix=error_prefix,
    )


def map_tensor_info(
    *values,
    map_fn,
    skip_types=(),
    skip_value=None,
    error_prefix=None,
):
    return InputOutputInfo(
        [
            map_fn(tensor)
            for tensor in collect_tensor_args(
                *values,
                skip_types=skip_types,
                skip_value=skip_value,
                error_prefix=error_prefix,
            )
        ]
    )


def clone_tensor_info(
    *values,
    skip_types=(),
    skip_value=None,
    error_prefix=None,
):
    return map_tensor_info(
        *values,
        map_fn=lambda tensor: tensor.new(),
        skip_types=skip_types,
        skip_value=skip_value,
        error_prefix=error_prefix,
    )


def cat_tensor_sizes(tensor_sizes, dim=0):
    tensor_sizes = list(tensor_sizes)
    if not tensor_sizes:
        return tensor_sizes
    dim = dim if dim >= 0 else len(tensor_sizes[0].shape) + dim
    concat_size = sum(tensor_size.size(dim) for tensor_size in tensor_sizes)
    return tensor_sizes[0].new_with_dim(dim, concat_size)


def shape_only_unsqueeze(tensor_size, dim):
    output = tensor_size.new()
    output.unsqeeze(dim)
    return output


def shape_only_squeeze(tensor_size, dim):
    output = tensor_size.new()
    output._shape_only_squeeze(dim)
    return output
