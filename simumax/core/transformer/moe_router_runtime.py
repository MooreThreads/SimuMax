from simumax.core import optimizer_state
from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.linear_base import LinearBase
from simumax.core.module_info_aggregation import (
    compute_leaf_cost_info as _compute_leaf_cost_info,
)
from simumax.core.tensor import TensorSize
from simumax.core.tensor_cost import (
    apply_function_contract_activation as _apply_function_contract_activation,
    apply_function_contract_compute as _apply_function_contract_compute,
    router_function_contract,
    tensor_cost_modeling_enabled,
)
from simumax.core.transformer.tensor_shape_helpers import as_tensor as _as_tensor


class Router(LinearBase):
    """
    Megatron alltoall impl (fwd)
    1.apply jitter
    2.linear gating
    3.rounting:
      - z_loss for local logits
      - aux loss: input logits, output scores and indexs
        - topk_softmax_with_capacity
        - softmax
        - apply_load_balancing_loss
    """

    def __init__(
        self,
        layer_idx,
        hidden_size: int,
        expert_num: int,
        topk: int,
        moe_dispatcher_policy: str,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
    ) -> None:
        super().__init__(hidden_size, expert_num, strategy, system)
        self.layer_idx = layer_idx
        self.expert_num = expert_num
        self.local_expert_num = expert_num // self.strategy.ep_size
        self.topk = topk
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        self.enable_recompute = enable_recompute
        self.hidden_size = hidden_size
        self.moe_dispatcher_policy = moe_dispatcher_policy
        self.enable_forward_runtime()
        # TODO: consider z-loss、aux-loss etc.

    @property
    def probs_dtype(self):
        if self.moe_dispatcher_policy == "deepep":
            return "fp32"
        return getattr(self.strategy, "moe_router_dtype", "fp32")

    @property
    def probs_element_size(self):
        return TensorSize(shape=(1,), dtype=self.probs_dtype).element_size()

    @property
    def micro_input_tensor(self):
        assert self.input_info is not None, "Please set input info"
        # [B, S, H]
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        if self.strategy.enable_sequence_parallel:
            # collect the full sequence data by all-gather, the seq_size is seq_len * tp_size
            seq_len *= self.strategy.tp_size
        hidden_size = self.input_info.tensors[0].size(2)
        return TensorSize(
            shape=[batch_size, seq_len, hidden_size],
            dtype=self.input_info.tensors[0].dtype,
        )

    @property
    def local_logits_size(self):
        assert self.input_info is not None, "Please set input info"
        b = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        ep_num = self.expert_num
        return b * seq_len * ep_num

    @property
    def router_aux_activation_cache_bytes(self):
        # Megatron keeps several full [tokens, experts] router tensors live for
        # capacity/drop and aux-loss backward. Snapshot diffs show the stable
        # per-microbatch cache is dominated by the routing scores/probs used by
        # top-k routing, token dropping, and aux-loss, while small masks/indices
        # are mostly balanced by frees during the next forward.
        aux_logits_size = self.local_logits_size
        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            aux_logits_size *= self.strategy.tp_size
        return 3 * aux_logits_size * self.probs_element_size

    def _output_tensor(self, hidden_states):
        hidden_states = _as_tensor(hidden_states)
        # FIXME(sherry): check this, return [hidden_states, scores, routting_map]
        return TensorSize(
            shape=(
                hidden_states.size(0),
                hidden_states.size(1),
                self.expert_num,
            ),
            dtype=self.probs_dtype,
        )

    def forward(self, hidden_states):
        self._record_default_runtime_leaf_atom()
        return self._output_tensor(hidden_states)

    @property
    def weight(self):
        return TensorSize(shape=(self.hidden_size, self.expert_num))

    def _pre_op(self):
        assert self.hidden_size == self.input_info.tensors[0].size(2)

    def _comp_leaf_intra_net_info(self):
        """Router does not model extra TP full-logit gather in the all2all path."""

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_activation(
                self,
                router_function_contract(
                    self.input_info.tensors[0],
                    hidden_size=self.hidden_size,
                    expert_num=self.expert_num,
                    dtype=self.strategy.dtype,
                    output_dtype=self.probs_dtype,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    enable_sequence_parallel=self.strategy.enable_sequence_parallel,
                    tp_size=self.strategy.tp_size,
                    aux_activation_mem_cache=self.router_aux_activation_cache_bytes,
                ),
            )
            return
        """
        activation_mem_cache = input(linear), scores([S,K], softmax)
        """
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        input_size = batch_size * seq_len * hidden_size
        self._act_info.activation_mem_cache = (
            input_size * self.element_size + self.router_aux_activation_cache_bytes
        )

        if self.activation_input_already_saved():
            self._act_info.activation_mem_cache = self.router_aux_activation_cache_bytes
        # Gating, The tensor processed by the softmax is relatively small,
        # so the gating here is used as the operator that appears peak in this module
        gating_weight_size = self.hidden_size * self.expert_num * self.element_size
        input_size = input_size * self.element_size
        output_size = self.local_logits_size * self.probs_element_size
        self._act_info.fwd_peak_mem_no_cache = (
            input_size + output_size + gating_weight_size
        )
        self._act_info.bwd_peak_mem_no_cache = (
            input_size + output_size + gating_weight_size
        )

    def _comp_leaf_model_info_impl(self):
        """
        weight = input(linear), scores([S,K], softmax)
        """
        weight_numel = self.hidden_size * self.expert_num
        self._model_info.weight_numel = weight_numel
        self._model_info.dense_weight_bytes = weight_numel * self.element_size
        self._model_info.dense_grad_bytes = weight_numel * self.main_grad_element_size
        self._model_info.dense_state_bytes = optimizer_state.leaf_state_bytes(
            self,
            [weight_numel],
            is_expert=False,
            matrix_shape=(self.expert_num, self.hidden_size),
        )
        optimizer_group_size = self.strategy.dp_size * self.strategy.cp_size
        if self.strategy.zero_state >= 2:
            self._model_info.dense_grad_bytes /= optimizer_group_size
        if self.strategy.zero_state >= 3:
            self._model_info.dense_weight_bytes /= optimizer_group_size

    def _comp_leaf_flops_info(self):
        # Count Gating
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        input_size = batch_size * seq_len * hidden_size

        base_flops = 2 * input_size * self.expert_num
        self._compute_info.fwd_flops = base_flops
        self._compute_info.recompute_flops = (
            self._compute_info.fwd_flops if self.enable_recompute else 0
        )
        self._compute_info.bwd_grad_act_flops = base_flops
        self._compute_info.bwd_grad_w_flops = base_flops

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_compute(
                self,
                router_function_contract(
                    self.input_info.tensors[0],
                    hidden_size=self.hidden_size,
                    expert_num=self.expert_num,
                    dtype=self.strategy.dtype,
                    output_dtype=self.probs_dtype,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    enable_sequence_parallel=self.strategy.enable_sequence_parallel,
                    tp_size=self.strategy.tp_size,
                    aux_activation_mem_cache=self.router_aux_activation_cache_bytes,
                ),
            )
            return
        """
        linear + softmax
        """
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        input_size = batch_size * seq_len * hidden_size
        # linear
        gating_weight_size = self.hidden_size * self.expert_num * self.element_size
        linear_input_size = input_size * self.element_size
        linear_output_size = self.local_logits_size * self.probs_element_size
        linear_mem_accessed = (
            gating_weight_size + linear_input_size + linear_output_size
        )
        # softmax
        softmax_input_size = linear_output_size
        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            softmax_input_size *= self.strategy.tp_size
        # output_size = self.local_logits_size * self.element_size
        softmax_fwd_mem_accessed = 2 * softmax_input_size
        softmax_bwd_mem_accessed = 3 * softmax_input_size

        self._compute_info.fwd_accessed_mem = (
            linear_mem_accessed + softmax_fwd_mem_accessed
        )
        self._compute_info.bwd_grad_act_accessed_mem = (
            linear_mem_accessed + softmax_bwd_mem_accessed
        )
        self._compute_info.bwd_grad_w_accessed_mem = linear_mem_accessed

        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )

    def _comp_cost_info(self):
        _compute_leaf_cost_info(self, fwd_op="matmul")
