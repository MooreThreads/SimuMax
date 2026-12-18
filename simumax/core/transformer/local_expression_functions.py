from __future__ import annotations

import inspect
from functools import wraps
from typing import TYPE_CHECKING, List
from simumax.core import module_forward_call
from simumax.core.model_struct import InputOutputInfo
from simumax.core.tensor import TensorSize
from simumax.core.module_base import MetaModule
from simumax.core.transformer.local_expression import (
    _apply_binary_local_expression_leaf,
    _apply_diagonal_unary_local_expression_leaf,
    _apply_local_expression_leaf,
    _resolve_parent_model,
    _unwrap_single_tensor,
)
from simumax.core.transformer.local_expression_modules import (
    AddModule,
    ClampModule,
    CloneModule,
    CompareModule,
    ConcatModule,
    ContiguousModule,
    DiagonalUnaryPrimitiveModule,
    ExpandModule,
    FlattenModule,
    IndexModule,
    IsnanModule,
    LogicalBinaryModule,
    LogicalNotModule,
    LtModule,
    MaskedFillModule,
    MovedimModule,
    MulModule,
    NarrowModule,
    PermuteModule,
    PrimitiveDispatchModule,
    RepeatInterleaveModule,
    ReshapeModule,
    SplitModule,
    SqueezeModule,
    StackModule,
    SumModule,
    TransposeModule,
    TrilModule,
    TriuModule,
    UnaryPrimitiveModule,
    UnsqueezeModule,
    ViewModule,
    WhereModule,
)
# from simumax.core.transformer.dense_module import Qunatizer

if TYPE_CHECKING:
    from simumax.core.model_struct import PathDebugContext


def _bind_legacy_path_debug_context(func):
    signature = inspect.signature(func)

    @wraps(func)
    def wrapped(*args, **kwargs):
        bound = signature.bind_partial(*args, **kwargs)
        path_debug_context = bound.arguments.get("path_debug_context")
        if path_debug_context is None:
            return func(*args, **kwargs)

        bound.arguments["path_debug_context"] = None
        with module_forward_call.bind_path_debug_context(path_debug_context):
            return func(*bound.args, **bound.kwargs)

    return wrapped


def local_tensor_add(
    parent_model: MetaModule = None,
    tensor_size1: TensorSize = None,
    tensor_size2: TensorSize = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if tensor_size2 is None:
            tensor_size2 = tensor_size1
        tensor_size1, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size1 is None or tensor_size2 is None:
        raise TypeError("local_tensor_add expects two tensor inputs")
    add_module = AddModule(
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        add_module,
        _unwrap_single_tensor(tensor_size1),
        _unwrap_single_tensor(tensor_size2),
    )


def local_tensor_mul(
    parent_model: MetaModule = None,
    tensor_size1: TensorSize = None,
    tensor_size2=None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    def module_factory(parent, scalar):
        return MulModule(
            scalar,
            enable_recompute,
            parent.strategy,
            parent.system,
            name,
        )

    return _apply_binary_local_expression_leaf(
        parent_model,
        tensor_size1,
        tensor_size2,
        helper_name="local_tensor_mul",
        allow_scalar=True,
        module_factory=module_factory,
    )


def local_tensor_compare(
    parent_model: MetaModule = None,
    primitive_name: str = None,
    tensor_size1: TensorSize = None,
    tensor_size2=None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if primitive_name is None:
        primitive_name = "lt"

    def module_factory(parent, scalar):
        return CompareModule(
            primitive_name,
            scalar,
            enable_recompute,
            parent.strategy,
            parent.system,
            name,
        )

    return _apply_binary_local_expression_leaf(
        parent_model,
        tensor_size1,
        tensor_size2,
        helper_name="local_tensor_compare",
        allow_scalar=True,
        module_factory=module_factory,
    )


def local_tensor_lt(
    parent_model: MetaModule = None,
    tensor_size1: TensorSize = None,
    tensor_size2=None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    return local_tensor_compare(
        parent_model=parent_model,
        primitive_name="lt",
        tensor_size1=tensor_size1,
        tensor_size2=tensor_size2,
        enable_recompute=enable_recompute,
        name=name,
    )


def local_tensor_cat(
    parent_model: MetaModule = None,
    tensor_sizes: List[TensorSize] = None,
    dim: int = -1,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if tensor_sizes is not None and isinstance(tensor_sizes, int):
            dim = tensor_sizes
        tensor_sizes, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_sizes is None:
        raise TypeError("local_tensor_cat expects tensor_sizes")
    if isinstance(tensor_sizes, InputOutputInfo):
        tensor_sizes = list(tensor_sizes)
    else:
        tensor_sizes = [
            _unwrap_single_tensor(tensor_size) for tensor_size in tensor_sizes
        ]
    concat_module = ConcatModule(
        dim,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        concat_module,
        tensor_sizes,
    )


def local_tensor_stack(
    parent_model: MetaModule = None,
    tensor_sizes: List[TensorSize] = None,
    dim: int = 0,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if tensor_sizes is not None and isinstance(tensor_sizes, int):
            dim = tensor_sizes
        tensor_sizes, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_sizes is None:
        raise TypeError("local_tensor_stack expects tensor_sizes")
    if isinstance(tensor_sizes, InputOutputInfo):
        tensor_sizes = list(tensor_sizes)
    else:
        tensor_sizes = [
            _unwrap_single_tensor(tensor_size) for tensor_size in tensor_sizes
        ]
    stack_module = StackModule(
        dim,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        stack_module,
        tensor_sizes,
    )


def local_tensor_split(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    split_size_or_sections: int = None,
    split_dim: int = -1,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if split_size_or_sections is None:
            split_size_or_sections = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or split_size_or_sections is None:
        raise TypeError("local_tensor_split expects a tensor and split sections")
    split_module = SplitModule(
        split_size_or_sections,
        split_dim,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        split_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_repeat_interleave(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    repeats=None,
    dim=None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if repeats is None:
            repeats = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or repeats is None:
        raise TypeError("local_tensor_repeat_interleave expects a tensor and repeats")
    repeat_module = RepeatInterleaveModule(
        repeats,
        dim,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        repeat_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_unsqueeze(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    unsqueeze_dim: int = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if unsqueeze_dim is None:
            unsqueeze_dim = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or unsqueeze_dim is None:
        raise TypeError("local_tensor_unsqueeze expects a tensor and dim")
    unsqueeze_module = UnsqueezeModule(
        unsqueeze_dim,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        unsqueeze_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_squeeze(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    squeeze_dim: int = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if squeeze_dim is None:
            squeeze_dim = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or squeeze_dim is None:
        raise TypeError("local_tensor_squeeze expects a tensor and dim")
    squeeze_module = SqueezeModule(
        squeeze_dim,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        squeeze_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_view(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    *shape,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        shape = (() if tensor_size is None else (tensor_size,)) + tuple(shape)
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or not shape:
        raise TypeError("local_tensor_view expects a tensor and target shape")
    view_module = ViewModule(
        shape,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        view_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_reshape(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    *shape,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        shape = (() if tensor_size is None else (tensor_size,)) + tuple(shape)
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or not shape:
        raise TypeError("local_tensor_reshape expects a tensor and target shape")
    reshape_module = ReshapeModule(
        shape,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        reshape_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_permute(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    *dims,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        dims = (() if tensor_size is None else (tensor_size,)) + tuple(dims)
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or not dims:
        raise TypeError("local_tensor_permute expects a tensor and dims")
    permute_module = PermuteModule(
        dims,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        permute_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_transpose(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    dim0: int = None,
    dim1: int = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if dim1 is None:
            dim1 = dim0
            dim0 = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or dim0 is None or dim1 is None:
        raise TypeError("local_tensor_transpose expects a tensor and two dims")
    transpose_module = TransposeModule(
        dim0,
        dim1,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        transpose_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_expand(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    *expand_sizes,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        expand_sizes = (() if tensor_size is None else (tensor_size,)) + tuple(expand_sizes)
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or not expand_sizes:
        raise TypeError("local_tensor_expand expects a tensor and expand sizes")
    expand_module = ExpandModule(
        expand_sizes,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        expand_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_narrow(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    dim: int = None,
    start: int = None,
    length: int = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if length is None:
            length = start
            start = dim
            dim = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or dim is None or start is None or length is None:
        raise TypeError("local_tensor_narrow expects a tensor, dim, start, and length")
    narrow_module = NarrowModule(
        dim,
        start,
        length,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        narrow_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_flatten(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    start_dim: int = 0,
    end_dim: int = -1,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if tensor_size is not None:
            if start_dim != 0:
                end_dim = start_dim
            start_dim = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None:
        raise TypeError("local_tensor_flatten expects a tensor")
    flatten_module = FlattenModule(
        start_dim,
        end_dim,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        flatten_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_movedim(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    source: int = None,
    destination: int = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if destination is None:
            destination = source
            source = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or source is None or destination is None:
        raise TypeError("local_tensor_movedim expects a tensor, source, and destination")
    movedim_module = MovedimModule(
        source,
        destination,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        movedim_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_sum(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    dim=None,
    keepdim: bool = False,
    dtype=None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None:
        raise TypeError("local_tensor_sum expects a tensor")
    sum_module = SumModule(
        dim,
        keepdim,
        dtype,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        sum_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_index(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    index=None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if index is None:
            index = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or index is None:
        raise TypeError("local_tensor_index expects a tensor and index")
    index_module = IndexModule(
        index,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        index_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_isnan(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None:
        raise TypeError("local_tensor_isnan expects a tensor")
    isnan_module = IsnanModule(
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        isnan_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_triu(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    diagonal=0,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    def module_factory(parent, diagonal_value):
        return TriuModule(
            diagonal_value,
            enable_recompute,
            parent.strategy,
            parent.system,
            name,
        )

    return _apply_diagonal_unary_local_expression_leaf(
        parent_model,
        tensor_size,
        diagonal,
        helper_name="local_tensor_triu",
        module_factory=module_factory,
    )


def local_tensor_tril(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    diagonal=0,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    def module_factory(parent, diagonal_value):
        return TrilModule(
            diagonal_value,
            enable_recompute,
            parent.strategy,
            parent.system,
            name,
        )

    return _apply_diagonal_unary_local_expression_leaf(
        parent_model,
        tensor_size,
        diagonal,
        helper_name="local_tensor_tril",
        module_factory=module_factory,
    )


def local_tensor_clamp(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    min_value=None,
    max_value=None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if max_value is None:
            max_value = min_value
        min_value = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None:
        raise TypeError("local_tensor_clamp expects a tensor")
    clamp_module = ClampModule(
        min_value,
        max_value,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        clamp_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_logical_not(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None:
        raise TypeError("local_tensor_logical_not expects a tensor")
    logical_not_module = LogicalNotModule(
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        logical_not_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_logical_binary(
    parent_model: MetaModule = None,
    primitive_name: str = None,
    tensor_size1: TensorSize = None,
    tensor_size2: TensorSize = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if primitive_name is None:
        primitive_name = "logical_and"

    def module_factory(parent, scalar):
        return LogicalBinaryModule(
            primitive_name,
            enable_recompute,
            parent.strategy,
            parent.system,
            name,
        )

    return _apply_binary_local_expression_leaf(
        parent_model,
        tensor_size1,
        tensor_size2,
        helper_name="local_tensor_logical_binary",
        allow_scalar=False,
        module_factory=module_factory,
    )


def local_tensor_logical_and(
    parent_model: MetaModule = None,
    tensor_size1: TensorSize = None,
    tensor_size2: TensorSize = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    return local_tensor_logical_binary(
        parent_model=parent_model,
        primitive_name="logical_and",
        tensor_size1=tensor_size1,
        tensor_size2=tensor_size2,
        enable_recompute=enable_recompute,
        name=name,
    )


def local_tensor_logical_or(
    parent_model: MetaModule = None,
    tensor_size1: TensorSize = None,
    tensor_size2: TensorSize = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    return local_tensor_logical_binary(
        parent_model=parent_model,
        primitive_name="logical_or",
        tensor_size1=tensor_size1,
        tensor_size2=tensor_size2,
        enable_recompute=enable_recompute,
        name=name,
    )


def local_tensor_masked_fill(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    mask_tensor: TensorSize = None,
    value=None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        if value is None:
            value = mask_tensor
        mask_tensor = tensor_size
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None or mask_tensor is None:
        raise TypeError("local_tensor_masked_fill expects a tensor and mask")
    masked_fill_module = MaskedFillModule(
        value,
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        masked_fill_module,
        _unwrap_single_tensor(tensor_size),
        _unwrap_single_tensor(mask_tensor),
    )


def local_tensor_where(
    parent_model: MetaModule = None,
    condition_tensor: TensorSize = None,
    input_tensor: TensorSize = None,
    other_tensor: TensorSize = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        other_tensor = input_tensor
        input_tensor = condition_tensor
        condition_tensor, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if condition_tensor is None or input_tensor is None or other_tensor is None:
        raise TypeError("local_tensor_where expects condition, input, and other tensors")
    where_module = WhereModule(
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        where_module,
        _unwrap_single_tensor(condition_tensor),
        _unwrap_single_tensor(input_tensor),
        _unwrap_single_tensor(other_tensor),
    )


def local_tensor_contiguous(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None:
        raise TypeError("local_tensor_contiguous expects a tensor")
    contiguous_module = ContiguousModule(
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        contiguous_module,
        _unwrap_single_tensor(tensor_size),
    )


def local_tensor_clone(
    parent_model: MetaModule = None,
    tensor_size: TensorSize = None,
    enable_recompute: bool = False,
    path_debug_context: PathDebugContext = None,
    name=None,
):
    if parent_model is not None and not isinstance(parent_model, MetaModule):
        tensor_size, parent_model = parent_model, None
    parent_model = _resolve_parent_model(parent_model)
    if tensor_size is None:
        raise TypeError("local_tensor_clone expects a tensor")
    clone_module = CloneModule(
        enable_recompute,
        parent_model.strategy,
        parent_model.system,
        name,
    )
    return _apply_local_expression_leaf(
        parent_model,
        clone_module,
        _unwrap_single_tensor(tensor_size),
    )


for _local_expression_name, _local_expression_func in list(globals().items()):
    if _local_expression_name.startswith("local_tensor_") and callable(
        _local_expression_func
    ):
        globals()[_local_expression_name] = _bind_legacy_path_debug_context(
            _local_expression_func
        )

del _local_expression_name, _local_expression_func
