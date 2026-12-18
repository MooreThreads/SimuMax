"""Runtime leaf modules used by multi-token prediction."""

import simumax.core.tensor_parallel as tensor_parallel
from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.megatron_runtime import MegatronActivationCheckpoint
from simumax.core.module_base import MetaModule
from simumax.core.transformer.dense_module import Embedding, LinearCol


def configure_mtp_projection_runtime(module, enable_recompute):
    module.recompute_granularity = "submodule"
    module.activation_checkpoint = MegatronActivationCheckpoint(module)
    module._projection_checkpoint_enabled = bool(enable_recompute)
    module.enable_block_recompute_schedule = module._projection_checkpoint_enabled
    return module


class TiedEmbedding(Embedding):
    """Embedding compute that reuses a weight owned by another local module."""

    def _comp_leaf_model_info_impl(self):
        self._model_info.dense_weight_bytes = 0
        self._model_info.dense_grad_bytes = 0
        self._model_info.dense_state_bytes = 0
        self._model_info.weight_numel = 0


class TiedLinearCol(LinearCol):
    """Column-parallel projection compute without an extra parameter copy."""

    def _comp_leaf_model_info_impl(self):
        self._model_info.dense_weight_bytes = 0
        self._model_info.dense_grad_bytes = 0
        self._model_info.dense_state_bytes = 0
        self._model_info.weight_numel = 0
        # Tying parameters removes weight/state copies, not the TE pooled
        # dummy-gradient workspace (deduplicated by shape at stage level).
        self._record_te_dummy_wgrad_shape()


class TensorParallelGatherLastDim(MetaModule):
    """Megatron gather_from_tensor_model_parallel_region: fwd AG, bwd split."""

    def __init__(
        self,
        strategy: StrategyConfig,
        system: SystemConfig,
        specific_name="TensorParallelGatherLastDim",
    ):
        super().__init__(strategy, system, specific_name)
        self.is_leaf_module = True
        self.enable_forward_runtime()

    def forward(self, hidden_states):
        return tensor_parallel.gather_from_tensor_model_parallel_region(
            hidden_states,
            tp_size=self.strategy.tp_size,
            dim=-1,
            fwd_cost_attr="fwd_net_time",
            bwd_cost=0,
            stream="comm",
        )

    def _comp_leaf_intra_net_info(self):
        comm_size = (
            self.input_info.tensors[0].numel()
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        self._cost_info.fwd_net_time += tensor_parallel.tp_net_op_time(
            self.system,
            self.strategy,
            "all_gather",
            comm_size,
            comm_stage="MTPProjection_GatherLastDim",
        )

    def _comp_leaf_act_info_impl(self):
        input_bytes = (
            self.input_info.tensors[0].numel()
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        output_bytes = (
            self.output_info_.tensors[0].numel()
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        self._act_info.activation_mem_cache = 0
        self._act_info.fwd_peak_mem_no_cache = input_bytes + output_bytes
        self._act_info.bwd_peak_mem_no_cache = output_bytes

    def _comp_leaf_mem_accessed_info(self):
        input_bytes = (
            self.input_info.tensors[0].numel()
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        output_bytes = (
            self.output_info_.tensors[0].numel()
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        self._compute_info.fwd_accessed_mem = input_bytes + output_bytes
        self._compute_info.bwd_grad_act_accessed_mem = output_bytes


class SequenceParallelScatter(MetaModule):
    """Megatron scatter_to_sequence_parallel_region: fwd split, bwd AG."""

    def __init__(
        self,
        strategy: StrategyConfig,
        system: SystemConfig,
        specific_name="SequenceParallelScatter",
    ):
        super().__init__(strategy, system, specific_name)
        self.is_leaf_module = True
        self.enable_forward_runtime()

    def forward(self, hidden_states):
        return tensor_parallel.scatter_to_sequence_parallel_region(
            hidden_states,
            tp_size=self.strategy.tp_size,
            seq_dim=1,
            fwd_cost=0,
            bwd_cost_attr="bwd_grad_act_net_time",
            stream="comm",
        )

    def _comp_leaf_intra_net_info(self):
        comm_size = (
            self.output_info_.tensors[0].numel()
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        self._cost_info.bwd_grad_act_net_time += tensor_parallel.tp_net_op_time(
            self.system,
            self.strategy,
            "all_gather",
            comm_size,
            comm_stage="MTPProjection_SPScatter_BWD",
        )

    def _comp_leaf_act_info_impl(self):
        input_bytes = (
            self.input_info.tensors[0].numel()
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        output_bytes = (
            self.output_info_.tensors[0].numel()
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        self._act_info.activation_mem_cache = 0
        self._act_info.fwd_peak_mem_no_cache = input_bytes + output_bytes
        self._act_info.bwd_peak_mem_no_cache = input_bytes + output_bytes

    def _comp_leaf_mem_accessed_info(self):
        input_bytes = (
            self.input_info.tensors[0].numel()
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        output_bytes = (
            self.output_info_.tensors[0].numel()
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        self._compute_info.fwd_accessed_mem = input_bytes + output_bytes
        self._compute_info.bwd_grad_act_accessed_mem = input_bytes + output_bytes


__all__ = [
    "SequenceParallelScatter",
    "TiedEmbedding",
    "TiedLinearCol",
    "TensorParallelGatherLastDim",
    "configure_mtp_projection_runtime",
]
