"""Tensor layout leaf modules used by transformer composites."""

from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.module_base import MetaModule
from simumax.core.module_info_aggregation import (
    compute_leaf_cost_info as _compute_leaf_cost_info,
)
from simumax.core.tensor import TensorSize
from simumax.core.transformer.tensor_shape_helpers import (
    collect_tensor_args as _tensor_args,
)


class Cat(MetaModule):
    """A simple module just to split, cat, reshape tensor"""

    def __init__(
        self,
        strategy: StrategyConfig,
        system: SystemConfig,
        output_dim=None,
    ) -> None:
        super().__init__(strategy, system)
        self.output_dim = output_dim
        self.enable_recompute = False
        self.enable_forward_runtime()

    def _output_tensor(self, *tensor_sizes):
        input_tensors = _tensor_args(*tensor_sizes)
        if not input_tensors:
            raise TypeError("Cat expects at least one tensor input")
        first = input_tensors[0]
        output_dim = self.output_dim
        if output_dim is None:
            output_dim = sum(tensor.size(-1) for tensor in input_tensors)
        return TensorSize(
            shape=(first.size(0), first.size(1), output_dim),
            dtype=first.dtype,
            device=first.device,
        )

    def forward(self, tensor_size, *tensor_sizes):
        self._record_default_runtime_leaf_atom()
        return self._output_tensor(tensor_size, *tensor_sizes)

    def _comp_leaf_model_info_impl(self):
        self._model_info.dense_weight_bytes = 0
        self._model_info.dense_grad_bytes = 0
        self._model_info.dense_state_bytes = 0

    def _comp_leaf_act_info_impl(self):
        """
        Mainly layout operators, ignore for now
        """
        self._act_info.activation_mem_cache = 0
        self._act_info.fwd_peak_mem_no_cache = 0
        self._act_info.bwd_peak_mem_no_cache = 0

    def _comp_leaf_flops_info(self):
        """
        Mainly layout operators, ignore for now
        """
        self._compute_info.fwd_flops = 0
        self._compute_info.recompute_flops = 0
        self._compute_info.bwd_grad_act_flops = 0
        self._compute_info.bwd_grad_w_flops = 0

    def _comp_leaf_mem_accessed_info(self):
        self._compute_info.fwd_accessed_mem = 0
        self._compute_info.bwd_grad_act_accessed_mem = 0
        self._compute_info.bwd_grad_w_accessed_mem = 0
        self._compute_info.recompute_accessed_mem = 0

    def _comp_leaf_intra_net_info(self):
        pass

    def _comp_cost_info(self):
        _compute_leaf_cost_info(self)
