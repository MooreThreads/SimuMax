"""Rotary positional embedding leaf modules."""

from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.module_base import MetaModule
from simumax.core.module_info_aggregation import (
    compute_leaf_cost_info as _compute_leaf_cost_info,
)
from simumax.core.tensor import TensorSize
from simumax.core.tensor_cost import (
    apply_function_contract_activation as _apply_function_contract_activation,
    apply_function_contract_compute as _apply_function_contract_compute,
    fused_mla_kv_rotary_function_contract,
    rotary_embedding_function_contract,
    tensor_cost_modeling_enabled,
)
from simumax.core.transformer.tensor_shape_helpers import (
    as_input_output_info as _as_input_output_info,
    as_tensor as _as_tensor,
    clone_tensor_info as _clone_tensor_info,
)


class RotaryEmbedding(MetaModule):
    """TODO(sherry): Rotary Positional Embedding"""

    def __init__(
        self,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
        rotary_dim: int = None,
        specific_name: str = "RotaryEmbedding",
    ):
        super().__init__(strategy, system, specific_name)
        self.seq_len = strategy.seq_len
        self.enable_recompute = enable_recompute
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        self.rotary_dim = rotary_dim
        self.enable_forward_runtime()
        self.configure_runtime_leaf_atom(
            name=self.specific_name or "RotaryEmbedding",
            skip_if_zero=True,
            enabled=tensor_cost_modeling_enabled(self.strategy),
        )

    @property
    def micro_hidden_state_size(self):
        assert self.input_info is not None, "Please set input info"
        # [B, S, H]
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        return batch_size * seq_len * hidden_size

    def _output_info(self, *hidden_states):
        return _clone_tensor_info(*hidden_states)

    def forward(self, hidden_state, *hidden_states):
        self._record_default_runtime_leaf_atom()
        return self._output_info(hidden_state, *hidden_states)

    def _comp_leaf_model_info_impl(self):
        self._model_info.dense_weight_bytes = 0
        self._model_info.dense_grad_bytes = 0
        self._model_info.dense_state_bytes = 0

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_activation(
                self,
                rotary_embedding_function_contract(
                    self.input_info.tensors[0],
                    dtype=self.strategy.dtype,
                    rotary_dim=self.rotary_dim,
                    use_fused_rope=self.strategy.apply_rope_fusion,
                ),
            )
            return
        self._act_info.activation_mem_cache = 0
        self._act_info.fwd_peak_mem_no_cache = 0
        self._act_info.bwd_peak_mem_no_cache = 0

    def _comp_leaf_flops_info(self):
        self._compute_info.fwd_flops = 0
        self._compute_info.recompute_flops = 0
        self._compute_info.bwd_grad_act_flops = 0
        self._compute_info.bwd_grad_w_flops = 0

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_compute(
                self,
                rotary_embedding_function_contract(
                    self.input_info.tensors[0],
                    dtype=self.strategy.dtype,
                    rotary_dim=self.rotary_dim,
                    use_fused_rope=self.strategy.apply_rope_fusion,
                ),
            )
            return
        self._compute_info.fwd_accessed_mem = 0
        self._compute_info.bwd_grad_act_accessed_mem = 0
        self._compute_info.bwd_grad_w_accessed_mem = 0
        self._compute_info.recompute_accessed_mem = 0

    def _comp_leaf_intra_net_info(self):
        pass

    def _comp_cost_info(self):
        _compute_leaf_cost_info(self)

    def extra_repr(self) -> str:
        repr_info = f"enable_recompute={self.enable_recompute}"
        return repr_info


class FusedMLAKVRotaryEmbedding(MetaModule):
    def __init__(
        self,
        qk_head_dim,
        qk_pos_emb_head_dim,
        v_head_dim,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
        specific_name: str = "FusedMLAKVRotaryEmbedding",
    ):
        super().__init__(strategy, system, specific_name)
        self.qk_head_dim = qk_head_dim
        self.qk_pos_emb_head_dim = qk_pos_emb_head_dim
        self.v_head_dim = v_head_dim
        self.enable_recompute = enable_recompute
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        self.enable_forward_runtime()
        self.configure_runtime_leaf_atom(
            name=self.specific_name or "FusedMLAKVRotaryEmbedding",
            skip_if_zero=True,
            enabled=tensor_cost_modeling_enabled(self.strategy),
        )

    def _output_info(self, kv_tensor, k_pos_emb=None):
        kv_tensor = _as_tensor(kv_tensor)
        seq_len, batch_size, head_num, _ = kv_tensor.shape
        key = TensorSize(
            shape=(
                seq_len,
                batch_size,
                head_num,
                self.qk_head_dim + self.qk_pos_emb_head_dim,
            ),
            dtype=kv_tensor.dtype,
        )
        value = TensorSize(
            shape=(seq_len, batch_size, head_num, self.v_head_dim),
            dtype=kv_tensor.dtype,
        )
        return _as_input_output_info(key, value)

    def forward(self, kv_tensor, k_pos_emb=None):
        self._record_default_runtime_leaf_atom()
        return self._output_info(kv_tensor, k_pos_emb)

    def _comp_leaf_model_info_impl(self):
        self._model_info.dense_weight_bytes = 0
        self._model_info.dense_grad_bytes = 0
        self._model_info.dense_state_bytes = 0

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_activation(
                self,
                fused_mla_kv_rotary_function_contract(
                    self.input_info.tensors[0],
                    self.input_info.tensors[1],
                    qk_head_dim=self.qk_head_dim,
                    qk_pos_emb_head_dim=self.qk_pos_emb_head_dim,
                    v_head_dim=self.v_head_dim,
                    dtype=self.strategy.dtype,
                ),
            )
            return
        self._act_info.activation_mem_cache = 0
        self._act_info.fwd_peak_mem_no_cache = 0
        self._act_info.bwd_peak_mem_no_cache = 0

    def _comp_leaf_flops_info(self):
        self._compute_info.fwd_flops = 0
        self._compute_info.recompute_flops = 0
        self._compute_info.bwd_grad_act_flops = 0
        self._compute_info.bwd_grad_w_flops = 0

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_compute(
                self,
                fused_mla_kv_rotary_function_contract(
                    self.input_info.tensors[0],
                    self.input_info.tensors[1],
                    qk_head_dim=self.qk_head_dim,
                    qk_pos_emb_head_dim=self.qk_pos_emb_head_dim,
                    v_head_dim=self.v_head_dim,
                    dtype=self.strategy.dtype,
                ),
            )
            return
        self._compute_info.fwd_accessed_mem = 0
        self._compute_info.bwd_grad_act_accessed_mem = 0
        self._compute_info.bwd_grad_w_accessed_mem = 0
        self._compute_info.recompute_accessed_mem = 0

    def _comp_leaf_intra_net_info(self):
        pass

    def _comp_cost_info(self):
        _compute_leaf_cost_info(self)

    def extra_repr(self) -> str:
        repr_info = f"enable_recompute={self.enable_recompute}"
        return repr_info
