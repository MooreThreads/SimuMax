from typing import List

from simumax.core.module_base import MetaModule
from simumax.core.tensor import (
    cat as tensor_cat,
    clamp as tensor_clamp,
    clone as tensor_clone,
    contiguous as tensor_contiguous,
    ge as tensor_ge,
    gt as tensor_gt,
    isnan as tensor_isnan,
    le as tensor_le,
    logical_and as tensor_logical_and,
    logical_not as tensor_logical_not,
    logical_or as tensor_logical_or,
    lt as tensor_lt,
    masked_fill as tensor_masked_fill,
    mul as tensor_mul,
    narrow as tensor_narrow,
    repeat_interleave as tensor_repeat_interleave,
    stack as tensor_stack,
    split as tensor_split,
    split_sections as tensor_split_sections,
    tensor_index,
    tensor_sum,
    tril as tensor_tril,
    triu as tensor_triu,
    where as tensor_where,
)
from simumax.core.transformer.local_expression import LocalExpressionMixin


class ConcatModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "ConcatFunction"

    def __init__(self, dim:int = -1, enable_recompute:bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system, specific_name=name or "ConcatModule")
        self.dim = dim
        self.enable_recompute = enable_recompute
        self.is_leaf_module = True
        self.enable_forward_runtime()
        self.name = name if name else 'ConcatModule'

    def _local_expression_builder(self, input_tensors):
        return tensor_cat(input_tensors, dim=self.dim)

    def forward(self, tensor_sizes):
        return self._forward_local_expression_output(tensor_sizes)

    def extra_repr(self) -> str:
        repr_info = f"concat_dim={self.dim}, enable_recompute={self.enable_recompute}"
        return repr_info


class StackModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "StackFunction"

    def __init__(self, dim: int = 0, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system, specific_name=name or "StackModule")
        self.dim = dim
        self.enable_recompute = enable_recompute
        self.is_leaf_module = True
        self.enable_forward_runtime()
        self.name = name if name else "StackModule"

    def _local_expression_builder(self, input_tensors):
        return tensor_stack(input_tensors, dim=self.dim)

    def forward(self, tensor_sizes):
        return self._forward_local_expression_output(tensor_sizes)

    def extra_repr(self) -> str:
        return f"stack_dim={self.dim}, enable_recompute={self.enable_recompute}"


class SplitModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "SplitFunction"
    expression_returns_info = True

    def __init__(self, split_size_or_sections:List[int], split_dim, enable_recompute:bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system, specific_name=name or "SplitModule")
        self.split_size_or_sections = split_size_or_sections
        self.split_dim = split_dim
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.name = name if name else 'SplitModule'

    def _local_expression_builder(self, input_tensors):
        if isinstance(self.split_size_or_sections, int):
            return tensor_split(
                input_tensors[0],
                self.split_size_or_sections,
                dim=self.split_dim,
            )
        return tensor_split_sections(
            input_tensors[0],
            self.split_size_or_sections,
            dim=self.split_dim,
        )

    def forward(self, tensor_size):
        return self._forward_local_expression_output(tensor_size)

    def extra_repr(self) -> str:
        repr_info = f"split_dim={self.split_dim}, enable_recompute={self.enable_recompute}"
        return repr_info


class RepeatInterleaveModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "RepeatInterleaveFunction"

    def __init__(self, repeats, dim=None, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system, specific_name=name or "RepeatInterleaveModule")
        self.repeats = repeats
        self.dim = dim
        self.enable_recompute = enable_recompute
        self.is_leaf_module = True
        self.enable_forward_runtime()
        self.name = name if name else "RepeatInterleaveModule"

    def _local_expression_builder(self, input_tensors):
        return tensor_repeat_interleave(
            input_tensors[0],
            self.repeats,
            dim=self.dim,
        )

    def forward(self, tensor_size):
        return self._forward_local_expression_output(tensor_size)

    def extra_repr(self) -> str:
        return (
            f"repeats={self.repeats}, dim={self.dim}, "
            f"enable_recompute={self.enable_recompute}"
        )


class AddModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "AddFunction"
    expression_returns_info = True

    def __init__(self, enable_recompute:bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.name = name

    def _local_expression_builder(self, input_tensors):
        return input_tensors[0] + input_tensors[1]

    def forward(self, tensor_size1, tensor_size2=None):
        return self._forward_local_expression_output(tensor_size1, tensor_size2)

    def extra_repr(self) -> str:
        repr_info = f"enable_recompute={self.enable_recompute}"
        return repr_info


class MulModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "MulFunction"
    expression_returns_info = True

    def __init__(self, scalar=None, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.scalar = scalar
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.name = name if name else "MulModule"

    def _local_expression_builder(self, input_tensors):
        if len(input_tensors) > 1:
            return tensor_mul(input_tensors[0], input_tensors[1])
        return tensor_mul(input_tensors[0], self.scalar)

    def forward(self, tensor_size1, tensor_size2=None):
        return self._forward_local_expression_output(tensor_size1, tensor_size2)

    def extra_repr(self) -> str:
        return f"enable_recompute={self.enable_recompute}"


class PrimitiveDispatchModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "PrimitiveDispatchFunction"
    primitive_functions = {}
    primitive_kind = "primitive"

    def __init__(self, primitive_name, scalar=None, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        if primitive_name not in self.primitive_functions:
            raise ValueError(
                f"Unsupported {self.primitive_kind} primitive {primitive_name}"
            )
        self.primitive_name = primitive_name
        self.scalar = scalar
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        display_name = self._primitive_display_name(primitive_name)
        self.name = name if name else f"{display_name}Module"
        self.expression_contract_name = f"{display_name}Function"

    @classmethod
    def _primitive_display_name(cls, primitive_name):
        return primitive_name.title().replace("_", "")

    def _local_expression_builder(self, input_tensors):
        primitive_fn = self.primitive_functions[self.primitive_name]
        if len(input_tensors) > 1:
            return primitive_fn(input_tensors[0], input_tensors[1])
        return primitive_fn(input_tensors[0], self.scalar)

    def forward(self, tensor_size1, tensor_size2=None):
        return self._forward_local_expression_output(tensor_size1, tensor_size2)

    def extra_repr(self) -> str:
        return f"enable_recompute={self.enable_recompute}"


class CompareModule(PrimitiveDispatchModule):
    expression_contract_name = "CompareFunction"
    primitive_kind = "compare"
    primitive_functions = {
        "lt": tensor_lt,
        "le": tensor_le,
        "gt": tensor_gt,
        "ge": tensor_ge,
    }

    @classmethod
    def _primitive_display_name(cls, primitive_name):
        return primitive_name.upper()


class LtModule(CompareModule):
    def __init__(self, scalar=None, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(
            "lt",
            scalar=scalar,
            enable_recompute=enable_recompute,
            strategy=strategy,
            system=system,
            name=name,
        )


class TensorMethodModule(LocalExpressionMixin, MetaModule):
    tensor_method_name = None
    tensor_method_arg_attrs = ()
    tensor_method_splat_attrs = ()

    def _tensor_method_args(self):
        args = []
        for attr in self.tensor_method_arg_attrs:
            value = getattr(self, attr)
            if attr in self.tensor_method_splat_attrs:
                args.extend(value)
            else:
                args.append(value)
        return args

    def _local_expression_builder(self, input_tensors):
        if self.tensor_method_name is None:
            raise NotImplementedError("Tensor method module needs tensor_method_name")
        return getattr(input_tensors[0], self.tensor_method_name)(
            *self._tensor_method_args()
        )

    def forward(self, tensor_size):
        return self._forward_local_expression_output(tensor_size)


class UnsqueezeModule(TensorMethodModule):
    expression_contract_name = "UnsqueezeFunction"
    tensor_method_name = "unsqueeze"
    tensor_method_arg_attrs = ("unsqueeze_dim",)

    def __init__(self, unsqueeze_dim:int, enable_recompute:bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.unsqueeze_dim = unsqueeze_dim
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.name =  name if name else 'UnsqueezeModule'


class SqueezeModule(TensorMethodModule):
    expression_contract_name = "SqueezeFunction"
    tensor_method_name = "squeeze"
    tensor_method_arg_attrs = ("squeeze_dim",)

    def __init__(self, squeeze_dim:int, enable_recompute:bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.squeeze_dim = squeeze_dim
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.name =  name if name else 'SqueezeModule'


class ViewModule(TensorMethodModule):
    expression_contract_name = "ViewFunction"
    tensor_method_name = "view"
    tensor_method_arg_attrs = ("shape",)
    tensor_method_splat_attrs = ("shape",)

    def __init__(self, shape, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        self.shape = tuple(shape)
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.recompute_transparent = True
        self.name = name if name else "ViewModule"


class ReshapeModule(ViewModule):
    expression_contract_name = "ReshapeFunction"
    tensor_method_name = "reshape"

    def __init__(self, shape, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(
            shape,
            enable_recompute=enable_recompute,
            strategy=strategy,
            system=system,
            name=name or "ReshapeModule",
        )


class PermuteModule(TensorMethodModule):
    expression_contract_name = "PermuteFunction"
    tensor_method_name = "permute"
    tensor_method_arg_attrs = ("dims",)
    tensor_method_splat_attrs = ("dims",)

    def __init__(self, dims, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
            dims = tuple(dims[0])
        self.dims = tuple(dims)
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.recompute_transparent = True
        self.name = name if name else "PermuteModule"


class TransposeModule(TensorMethodModule):
    expression_contract_name = "TransposeFunction"
    tensor_method_name = "transpose"
    tensor_method_arg_attrs = ("dim0", "dim1")

    def __init__(self, dim0, dim1, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.dim0 = dim0
        self.dim1 = dim1
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.recompute_transparent = True
        self.name = name if name else "TransposeModule"


class ExpandModule(TensorMethodModule):
    expression_contract_name = "ExpandFunction"
    tensor_method_name = "expand"
    tensor_method_arg_attrs = ("expand_sizes",)
    tensor_method_splat_attrs = ("expand_sizes",)

    def __init__(self, expand_sizes, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        if len(expand_sizes) == 1 and isinstance(expand_sizes[0], (list, tuple)):
            expand_sizes = tuple(expand_sizes[0])
        self.expand_sizes = tuple(expand_sizes)
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.recompute_transparent = True
        self.name = name if name else "ExpandModule"


class NarrowModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "NarrowFunction"

    def __init__(self, dim, start, length, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.dim = dim
        self.start = start
        self.length = length
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.recompute_transparent = True
        self.name = name if name else "NarrowModule"

    def _local_expression_builder(self, input_tensors):
        return tensor_narrow(input_tensors[0], self.dim, self.start, self.length)

    def forward(self, tensor_size):
        return self._forward_local_expression_output(tensor_size)


class FlattenModule(TensorMethodModule):
    expression_contract_name = "FlattenFunction"
    tensor_method_name = "flatten"
    tensor_method_arg_attrs = ("start_dim", "end_dim")

    def __init__(self, start_dim=0, end_dim=-1, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.start_dim = start_dim
        self.end_dim = end_dim
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.recompute_transparent = True
        self.name = name if name else "FlattenModule"


class MovedimModule(TensorMethodModule):
    expression_contract_name = "MovedimFunction"
    tensor_method_name = "movedim"
    tensor_method_arg_attrs = ("source", "destination")

    def __init__(self, source, destination, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.source = source
        self.destination = destination
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.recompute_transparent = True
        self.name = name if name else "MovedimModule"


class SumModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "SumFunction"

    def __init__(self, dim=None, keepdim: bool = False, dtype=None, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.dim = dim
        self.keepdim = keepdim
        self.dtype = dtype
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.name = name if name else "SumModule"

    def _local_expression_builder(self, input_tensors):
        return tensor_sum(
            input_tensors[0],
            dim=self.dim,
            keepdim=self.keepdim,
            dtype=self.dtype,
        )

    def forward(self, tensor_size):
        return self._forward_local_expression_output(tensor_size)


class IndexModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "IndexFunction"

    def __init__(self, index, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.index = index
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.recompute_transparent = True
        self.name = name if name else "IndexModule"

    def _local_expression_builder(self, input_tensors):
        return tensor_index(input_tensors[0], self.index)

    def forward(self, tensor_size):
        return self._forward_local_expression_output(tensor_size)


class UnaryPrimitiveModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "UnaryPrimitiveFunction"
    primitive_function = None
    default_name = None

    def __init__(self, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.name = name if name else self.default_name or self.__class__.__name__

    def _local_expression_builder(self, input_tensors):
        if self.primitive_function is None:
            raise NotImplementedError("Unary primitive module needs primitive_function")
        return self.primitive_function(input_tensors[0])

    def forward(self, tensor_size):
        return self._forward_local_expression_output(tensor_size)


class IsnanModule(UnaryPrimitiveModule):
    expression_contract_name = "IsnanFunction"
    primitive_function = staticmethod(tensor_isnan)
    default_name = "IsnanModule"


class DiagonalUnaryPrimitiveModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "DiagonalUnaryPrimitiveFunction"
    primitive_function = None
    default_name = None

    def __init__(self, diagonal=0, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.diagonal = int(diagonal)
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.name = name if name else self.default_name or self.__class__.__name__

    def _local_expression_builder(self, input_tensors):
        if self.primitive_function is None:
            raise NotImplementedError("Diagonal unary primitive needs primitive_function")
        return self.primitive_function(input_tensors[0], diagonal=self.diagonal)

    def forward(self, tensor_size):
        return self._forward_local_expression_output(tensor_size)


class TriuModule(DiagonalUnaryPrimitiveModule):
    expression_contract_name = "TriuFunction"
    primitive_function = staticmethod(tensor_triu)
    default_name = "TriuModule"


class TrilModule(DiagonalUnaryPrimitiveModule):
    expression_contract_name = "TrilFunction"
    primitive_function = staticmethod(tensor_tril)
    default_name = "TrilModule"


class ClampModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "ClampFunction"

    def __init__(self, min_value=None, max_value=None, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.min_value = min_value
        self.max_value = max_value
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.name = name if name else "ClampModule"

    def _local_expression_builder(self, input_tensors):
        return tensor_clamp(input_tensors[0], min=self.min_value, max=self.max_value)

    def forward(self, tensor_size):
        return self._forward_local_expression_output(tensor_size)


class LogicalNotModule(UnaryPrimitiveModule):
    expression_contract_name = "LogicalNotFunction"
    preserve_input_dtype_indices = (0,)
    primitive_function = staticmethod(tensor_logical_not)
    default_name = "LogicalNotModule"


class LogicalBinaryModule(PrimitiveDispatchModule):
    expression_contract_name = "LogicalBinaryFunction"
    preserve_input_dtype_indices = (0, 1)
    primitive_kind = "logical"

    primitive_functions = {
        "logical_and": tensor_logical_and,
        "logical_or": tensor_logical_or,
    }

    def __init__(self, primitive_name="logical_and", enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(
            primitive_name,
            scalar=None,
            enable_recompute=enable_recompute,
            strategy=strategy,
            system=system,
            name=name,
        )

    def forward(self, tensor_size1, tensor_size2):
        return self._forward_local_expression_output(tensor_size1, tensor_size2)


class MaskedFillModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "MaskedFillFunction"
    preserve_input_dtype_indices = (1,)

    def __init__(self, value, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.value = value
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.name = name if name else "MaskedFillModule"

    def _local_expression_builder(self, input_tensors):
        return tensor_masked_fill(input_tensors[0], input_tensors[1], self.value)

    def forward(self, tensor_size, mask_tensor):
        return self._forward_local_expression_output(tensor_size, mask_tensor)


class WhereModule(LocalExpressionMixin, MetaModule):
    expression_contract_name = "WhereFunction"
    preserve_input_dtype_indices = (0,)

    def __init__(self, enable_recompute: bool = False, strategy=None, system=None, name=None):
        super().__init__(strategy, system)
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.name = name if name else "WhereModule"

    def _local_expression_builder(self, input_tensors):
        return tensor_where(input_tensors[0], input_tensors[1], input_tensors[2])

    def forward(self, condition_tensor, input_tensor, other_tensor):
        return self._forward_local_expression_output(
            condition_tensor,
            input_tensor,
            other_tensor,
        )


class ContiguousModule(UnaryPrimitiveModule):
    expression_contract_name = "ContiguousFunction"
    primitive_function = staticmethod(tensor_contiguous)
    default_name = "ContiguousModule"


class CloneModule(UnaryPrimitiveModule):
    expression_contract_name = "CloneFunction"
    primitive_function = staticmethod(tensor_clone)
    default_name = "CloneModule"
