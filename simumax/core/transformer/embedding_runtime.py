"""Embedding leaf modules used by transformer composites."""

from simumax.core import optimizer_state
import simumax.core.distributed as distributed
import simumax.core.tensor_parallel as tensor_parallel
from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.module_base import MetaModule
from simumax.core.native_linear_memory import init_weight_identity
from simumax.core.module_info_aggregation import (
    compute_leaf_cost_info as _compute_leaf_cost_info,
)
from simumax.core.tensor import TensorSize
from simumax.core.tensor_cost import (
    apply_function_contract_activation as _apply_function_contract_activation,
    apply_function_contract_compute as _apply_function_contract_compute,
    embedding_function_contract,
    tensor_cost_modeling_enabled,
)
from simumax.core.transformer.tensor_shape_helpers import as_tensor as _as_tensor


class Embedding(MetaModule):
    """
    Parallel Embedding Layer
    """

    def __init__(
        self,
        hidden_size,
        vocab_size,
        strategy: StrategyConfig,
        system: SystemConfig,
        specific_name="",
    ) -> None:
        super().__init__(strategy, system, specific_name)
        assert vocab_size % self.strategy.tp_size == 0
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size // self.strategy.tp_size
        init_weight_identity(self)
        self.enable_forward_runtime()

    def _output_tensor(self, input_ids):
        input_ids = _as_tensor(input_ids)
        batch_size = input_ids.size(0)
        seq_len = input_ids.size(1)
        if self.strategy.enable_sequence_parallel:
            seq_len /= self.strategy.tp_size
        return TensorSize(shape=(batch_size, seq_len, self.hidden_size))

    def returned_weight_grad_bytes(self):
        # Native embedding backward returns a real dense gradient to the same
        # accumulator when its weight is tied to another lookup/projection.
        return int(self.vocab_size * self.hidden_size * self.element_size)

    def _embedding_tp_comm_cost(self, op_name, output_tensor):
        comm_size = (
            output_tensor.numel() * self.dtype_to_element_size[self.strategy.dtype]
        )
        return tensor_parallel.tp_net_op_time(
            self.system,
            self.strategy,
            op_name,
            comm_size,
            comm_stage="Embedding",
        )

    def forward(self, input_ids):
        output_tensor = self._output_tensor(input_ids)
        self._record_default_runtime_leaf_atom()
        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            cost = self._embedding_tp_comm_cost("reduce_scatter", output_tensor)
            distributed.reduce_scatter_tensor(
                output_tensor,
                output_tensor,
                group="tp",
                fwd_cost=cost,
                bwd_cost=cost,
                model_info_name=self.__class__.__name__,
            )
        elif self.strategy.tp_size > 1:
            cost = self._embedding_tp_comm_cost("all_reduce", output_tensor)
            distributed.all_reduce(
                output_tensor,
                group="tp",
                fwd_cost=cost,
                bwd_cost=0,
                model_info_name=self.__class__.__name__,
            )
        return output_tensor

    @property
    def micro_output_grad_size(self):
        # [B, S, H]
        batch_size = self.output_info_.tensors[0].size(0)
        seq_len = self.output_info_.tensors[0].size(1)
        # FIXME(sherry): seq_len is not correct for sequence parallel
        # if self.strategy.enable_sequence_parallel:
        #     seq_len /= self.strategy.tp_size
        hidden_size = self.output_info_.tensors[0].size(2)
        return batch_size * seq_len * hidden_size

    def _pre_op(self):
        assert len(self.input_info.tensors[0].shape) == 2, "input size should equal 2"

    def _comp_leaf_intra_net_info(self):
        # 1.FWD
        if self.strategy.tp_size > 1:
            comm_size = (
                self.micro_output_grad_size
                * self.dtype_to_element_size[self.strategy.dtype]
            )
            self._cost_info.fwd_net_time += tensor_parallel.tp_net_op_time(
                self.system,
                self.strategy,
                "all_reduce",
                comm_size,
                comm_stage="Embedding",
            )

        # 2.Bwd weight
        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            comm_size = (
                self.micro_output_grad_size
                * self.dtype_to_element_size[self.strategy.dtype]
            )
            self._cost_info.bwd_grad_w_net_time += tensor_parallel.tp_net_op_time(
                self.system,
                self.strategy,
                "all_gather",
                comm_size,
                comm_stage="Embedding",
            )

    def _embedding_contract(self):
        compact = self.strategy.compact_embedding_wgrad
        tokens = self.input_info.tensors[0].numel()
        bandwidth = getattr(getattr(self.system, 'accelerator', None), 'bandwidth', {})
        if compact and 'embedding_bwd_compact' not in bandwidth:
            raise ValueError(
                'Compact embedding needs embedding_bwd_compact bandwidth calibration; '
                'disable compact_embedding_wgrad.'
            )
        if compact and not 3072 < tokens < self.vocab_size:
            raise ValueError(
                'Compact embedding is not applicable: PR !96 requires '
                '3072 < tokens < vocab_size; disable compact_embedding_wgrad.'
            )
        contract = embedding_function_contract(
            self.input_info.tensors[0], output_shape=self.output_info_.tensors[0].shape,
            vocab_size=self.vocab_size, hidden_size=self.hidden_size,
            dtype=self.strategy.dtype, use_accm_weight=self.strategy.use_accm_weight,
            compact_embedding_wgrad=compact,
        )
        return contract

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_activation(
                self,
                self._embedding_contract(),
            )
            return
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        input_size = batch_size * seq_len * 4
        weight_size = self.vocab_size * self.hidden_size * self.element_size
        output_size = batch_size * seq_len * self.hidden_size * self.element_size
        # FIXME: Aggregation will cause some model weight to be added repeatedly,
        # resulting in an overestimation of the peak
        self._act_info.fwd_peak_mem_no_cache = input_size + output_size + (
            0 if self.strategy.use_accm_weight else weight_size
        )
        self._act_info.bwd_peak_mem_no_cache = self._embedding_contract().bwd_peak_mem_no_cache

    def _comp_leaf_model_info_impl(self):
        weight_numel = self.vocab_size * self.hidden_size
        self._model_info.weight_numel = (
            weight_numel * self.strategy.tp_size
        )  # Statistics the parameters of all tp ranks
        self._model_info.dense_weight_bytes = weight_numel * self.element_size
        self._model_info.dense_grad_bytes = weight_numel * self.main_grad_element_size
        self._model_info.dense_state_bytes = optimizer_state.leaf_state_bytes(
            self,
            [weight_numel],
            is_expert=False,
            matrix_shape=(self.vocab_size, self.hidden_size),
            is_embedding_or_output=True,
        )
        optimizer_group_size = self.strategy.dp_size * self.strategy.cp_size
        if self.strategy.zero_state >= 2:
            self._model_info.dense_grad_bytes /= optimizer_group_size
        if self.strategy.zero_state >= 3:
            self._model_info.dense_weight_bytes /= optimizer_group_size

    def _comp_leaf_flops_info(self):
        self._compute_info.fwd_flops = 0
        self._compute_info.recompute_flops = (
            self._compute_info.fwd_flops if self.enable_recompute else 0
        )
        self._compute_info.bwd_grad_act_flops = 0
        self._compute_info.bwd_grad_w_flops = 0

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_compute(
                self,
                self._embedding_contract(),
            )
            return
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        input_size = batch_size * seq_len * 4
        weight_size = self.vocab_size * self.hidden_size * self.element_size
        output_size = batch_size * seq_len * self.hidden_size * self.element_size
        main_grad_size = self.vocab_size * self.hidden_size * 4

        self._compute_info.fwd_accessed_mem = self._embedding_contract().fwd_accessed_mem
        self._compute_info.bwd_grad_act_accessed_mem = 0
        self._compute_info.bwd_grad_w_accessed_mem = self._embedding_contract().bwd_grad_w_accessed_mem  # 2 for read and write

        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )

    def _comp_cost_info(self):
        _compute_leaf_cost_info(
            self, fwd_op='embedding_fwd',
            bwd_grad_w_op=('embedding_bwd_compact' if self.strategy.compact_embedding_wgrad
                           else 'embedding_bwd'),
        )

    def extra_repr(self) -> str:
        repr_info = f"hidden_size={self.hidden_size}," f"vocab_size={self.vocab_size}"
        return repr_info
