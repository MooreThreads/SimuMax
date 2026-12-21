import math
from copy import deepcopy
from functools import partial

import simumax.core.expert_parallel as expert_parallel
from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.module_base import MetaModule
from simumax.core.tensor import TensorSize
from simumax.core.tensor_cost import (
    apply_function_contract_activation as _apply_function_contract_activation,
    apply_function_contract_compute as _apply_function_contract_compute,
    permutation_function_contract,
    tensor_cost_modeling_enabled,
    unpermutation_function_contract,
)
from simumax.core.transformer.tensor_shape_helpers import (
    as_input_output_info as _shape_input_output_info,
    legacy_input_output_info as _legacy_input_output_info,
    as_tensor as _as_tensor,
)
from simumax.core.transformer.moe_dispatch_runtime import (
    MoERuntimeTraceMixin,
    memory_bound_stage_time,
    record_permutation_forward_runtime,
    record_unpermutation_forward_runtime,
    sort_chunks_stage_time,
    split_memory_bound_stage_time,
)


_as_input_output_info = partial(
    _legacy_input_output_info,
    error_prefix="MoE modules expect TensorSize or InputOutputInfo inputs",
)
_MoERuntimeTraceMixin = MoERuntimeTraceMixin
_memory_bound_stage_time = memory_bound_stage_time
_record_permutation_forward_runtime = record_permutation_forward_runtime
_record_unpermutation_forward_runtime = record_unpermutation_forward_runtime
_shape_input_output_info = _shape_input_output_info
_sort_chunks_stage_time = sort_chunks_stage_time
_split_memory_bound_stage_time = split_memory_bound_stage_time


class Permutation(_MoERuntimeTraceMixin, MetaModule):
    """
    Permutation Impl
    1.permute1([S, M] -> [E, C, M] or unbalance [(E1T1, E1T2, ..., E2T1, ...)])
    2.all2all on ep group
    3.permutate2: when local_expert_num > 1,
      arranged according to the batch that the expert needs to process
    4.all_gather feat-dim on tp group or token-dim etp group (fwd: all gather, bwd: reduce_scatter)
    """

    def __init__(
        self,
        layer_idx,
        expert_num: int,
        local_expert_num: int,
        topk: int,
        moe_pad_expert_input_to_capacity:bool,
        capacity:int,
        moe_dispatcher_policy: str,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
    ) -> None:
        super().__init__(strategy, system)
        self.layer_idx = layer_idx
        self.expert_num = expert_num
        self.local_expert_num = local_expert_num
        self.topk = topk
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        self.enable_recompute = enable_recompute
        self.moe_dispatcher_policy = moe_dispatcher_policy
        self.moe_pad_expert_input_to_capacity = moe_pad_expert_input_to_capacity
        self.capacity = capacity
        self.enable_forward_runtime()

    @property
    def _permute_fwd_op_name(self):
        return (
            "moe_fused_permute_fwd"
            if self.strategy.moe_permute_fusion
            else "permute_fwd"
        )

    @property
    def _permute_bwd_op_name(self):
        return (
            "moe_fused_permute_bwd"
            if self.strategy.moe_permute_fusion
            else "permute_bwd"
        )

    @property
    def _permutation_contract_name(self):
        if self.is_deepep_dispatcher:
            return "DeepEPTokenPermutationFunction"
        if self.strategy.moe_permute_fusion:
            return "FusedTokenPermutationFunction"
        return "TokenPermutationFunction"

    @property
    def _permutation_accessed_mem(self):
        if self.is_deepep_dispatcher:
            return self.local_permute_mem_accessed
        return (
            self.input_act_size + 3 * self.permuted_act_size
        ) * self.dtype_to_element_size[self.strategy.dtype]

    def _permutation_function_contract(self):
        return permutation_function_contract(
            self.input_info.tensors[0],
            self.input_info.tensors[1],
            output_shape=self.output_info_.tensors[0].shape,
            dtype=self.strategy.dtype,
            accessed_mem=self._permutation_accessed_mem,
            activation_mem_cache=self.permutation_activation_cache_bytes,
            contract_name=self._permutation_contract_name,
        )

    def _balanced_token_num(self, batch_size, seq_len):
        # SimuMax models a balanced expert token budget. The legacy
        # moe_pad_expert_input_to_capacity flag is accepted by ModelConfig but
        # no longer changes this shape assumption.
        token_num = self.topk * batch_size * seq_len
        return math.ceil(token_num / self.expert_num) * self.expert_num * self.capacity

    @property
    def local_permute_mem_accessed(self):
        # Same byte basis as the second A2A-path permute: one read and one
        # write of topk-expanded routed activations. DeepEP-specific savings
        # are represented by measured op efficiency, not by shrinking bytes.
        return 2 * self.permuted_act_size * self.dtype_to_element_size[self.strategy.dtype]

    @property
    def deepep_comm_size(self):
        # Same normalized byte basis as A2A comm size. Real DeepEP may send
        # fewer physical bytes when topk experts share a destination device;
        # absorb that into the measured deepep_dispatch/combine bandwidth.
        return self.permuted_act_size * self.dtype_to_element_size[self.strategy.dtype]

    @property
    def probs_dtype(self):
        if self.is_deepep_dispatcher:
            return "fp32"
        return getattr(self.strategy, "moe_router_dtype", "fp32")

    @property
    def probs_element_size(self):
        return TensorSize(shape=(1,), dtype=self.probs_dtype).element_size()

    @property
    def input_token_num(self):
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        return batch_size * seq_len

    @property
    def permuted_token_num(self):
        if self.output_info_ is None:
            return self._output_info(self.input_info).tensors[0].size(0)
        return self.output_info_.tensors[0].size(0)

    @property
    def permuted_probs_cache_bytes(self):
        # The probs consumed by weighted-SiLU/unpermute are compact
        # per-routed-token probabilities, not full [tokens, experts] scores.
        return self.permuted_token_num * self.probs_element_size

    @property
    def row_id_map_element_size(self):
        # TE fused permutation returns row_id_map from Triton helpers.  In the
        # current Megatron/MUSA stack this is a long index map; keep the dtype
        # separate from compact DeepEP multihot metadata below.
        return TensorSize(shape=(1,), dtype="int64").element_size()

    @property
    def deepep_received_token_num(self):
        # DeepEP local post-dispatch permutation runs on tokens received from
        # the EP/ETP communication group before expanding them by local expert.
        return self.input_token_num * self.deepep_comm_num

    @property
    def deepep_received_hidden_bytes(self):
        # DeepEP sends a token once per destination rank, before local expert
        # expansion. Use uniform top-k without replacement, not topk copies.
        miss = math.prod(
            max(0, self.expert_num - self.local_expert_num - i)
            / (self.expert_num - i)
            for i in range(min(self.topk, self.expert_num))
        )
        received = math.ceil(self.deepep_received_token_num * (1 - miss))
        hidden = self.input_info.tensors[0].size(-1)
        return received * hidden * self.input_info.tensors[0].element_size()

    @property
    def deepep_multihot_metadata_cache_bytes(self):
        if not self.is_deepep_dispatcher:
            return 0
        metadata_numel = self.deepep_received_token_num * self.local_expert_num
        bool_bytes = TensorSize(shape=(1,), dtype="int8").element_size()
        prob_bytes = TensorSize(shape=(1,), dtype="fp32").element_size()
        pos_bytes = TensorSize(shape=(1,), dtype="int32").element_size()
        # fused_indices_to_multihot materializes:
        # - dispatched_routing_map: bool [recv_tokens, local_experts]
        # - dispatched_probs: fp32 [recv_tokens, local_experts]
        # - position_map saved for backward: int32 [recv_tokens, local_experts]
        return metadata_numel * (bool_bytes + prob_bytes + pos_bytes)

    @property
    def all2all_local_sort_row_id_map_cache_bytes(self):
        if self.is_deepep_dispatcher:
            return 0
        if self.local_expert_num <= 1 or self.moe_pad_expert_input_to_capacity:
            return 0
        return self.permuted_token_num * self.row_id_map_element_size

    @property
    def row_id_map_cache_bytes(self):
        # TE permute saves row_id_map in ctx.  A2A's first permute is built
        # from the full expert routing map, while DeepEP's post-dispatch local
        # permute is built from the local-expert multihot map over received
        # tokens.  A2A also has a second local-expert chunk sort when more than
        # one local expert is present.
        if self.is_deepep_dispatcher:
            return (
                self.deepep_received_token_num
                * self.local_expert_num
                * self.row_id_map_element_size
            )
        return (
            self.input_token_num
            * self.expert_num
            * self.row_id_map_element_size
            + self.all2all_local_sort_row_id_map_cache_bytes
        )

    @property
    def permutation_activation_cache_bytes(self):
        return (
            self.row_id_map_cache_bytes
            + self.deepep_multihot_metadata_cache_bytes
            + self.permuted_probs_cache_bytes
        )

    @property
    def permuted_act_size(self):
        # only consider balanced case for now
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        token_num = self._balanced_token_num(batch_size, seq_len)
        return token_num * hidden_size

    @property
    def input_act_size(self):
        # only consider balanced case for now
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        return batch_size * seq_len * hidden_size

    def _pre_op(self):
        super()._pre_op()
        # if self.strategy.dispatch_probs:
        #     assert len(self.input_info.tensors) == 2, "dispatch_probs=True requires two inputs in Permutation, [x, probs]"
        # else:
        #     assert len(self.input_info.tensors) == 1, "dispatch_probs=False requires one inputs in Permutation, [x]"

    def forward(self, hidden_states, probs=None):
        input_info = _as_input_output_info(hidden_states, probs)
        output_info = self._output_info(input_info)
        return _record_permutation_forward_runtime(
            self,
            input_info,
            output_info,
        )

    def _output_info(self, hidden_states):
        hidden_states = _as_tensor(hidden_states)
        batch_size = hidden_states.size(0)
        part_seq_len = hidden_states.size(1)
        hidden_size = hidden_states.size(2)
        if self.strategy.enable_sequence_parallel and self.strategy.etp_size > 1:
            seq_len = part_seq_len * self.strategy.etp_size
            # part_hidden_size = hidden_size // self.strategy.tp_size
        else:
            seq_len = part_seq_len
            # part_hidden_size = hidden_size
        balance_token_num = self._balanced_token_num(batch_size, seq_len)
        return _shape_input_output_info(
            TensorSize(shape=(balance_token_num, hidden_size))
        )

    def _comp_leaf_intra_net_info(self):
        if self.is_deepep_dispatcher:
            self._cost_info.fwd_net_time += self._deepep_net_time(
                "deepep_dispatch", "Dispatch_FWD_DEEPEP"
            )
            self._cost_info.bwd_grad_act_net_time += self._deepep_net_time(
                "deepep_combine", "Dispatch_BWD_DEEPEP"
            )
            if self.enable_recompute:
                self._cost_info.recompute_net_time = 0
            return

        if self.strategy.ep_size > 1:
            comm_size = (
                self.permuted_act_size * self.dtype_to_element_size[self.strategy.dtype]
            )
            # fwd
            self._cost_info.fwd_net_time += expert_parallel.expert_net_op_time(
                self.system,
                "all2all",
                comm_size,
                comm_num=self.strategy.ep_size,
                net=self.strategy.ep_net,
                comm_stage="Dispatch_FWD_EP"
            )

            # bwd
            self._cost_info.bwd_grad_act_net_time += expert_parallel.expert_net_op_time(
                self.system,
                "all2all",
                comm_size,
                comm_num=self.strategy.ep_size,
                net=self.strategy.ep_net,
                comm_stage="Dispatch_BWD_EP"
            )

            # HACK(sherry): all2all the router probs to expert, and fused combined probs to SiluOp in ExpertMLP, to avoid the activation_mem_cache in Unpermutaion
            if self.strategy.dispatch_probs:
                prob_comm_size = self.permuted_probs_cache_bytes
                self._cost_info.fwd_net_time += expert_parallel.expert_net_op_time(
                    self.system,
                    "all2all",
                    prob_comm_size,
                    comm_num=self.strategy.ep_size,
                    net=self.strategy.ep_net,
                    comm_stage="Dispatch_PROB_FWD_EP"
                )
                self._cost_info.bwd_grad_act_net_time += expert_parallel.expert_net_op_time(
                    self.system,
                    "all2all",
                    prob_comm_size,
                    comm_num=self.strategy.ep_size,
                    net=self.strategy.ep_net,
                    comm_stage="Dispatch_PROB_BWD_EP"
                )
            # HACK(sherry)

        if self.strategy.etp_size > 1:
            comm_size = (
                self.permuted_act_size
                * self.dtype_to_element_size[self.strategy.dtype]
                * self.strategy.etp_size
            )
            # fwd
            self._cost_info.fwd_net_time += expert_parallel.expert_net_op_time(
                self.system,
                "all_gather",
                comm_size,
                comm_num=self.strategy.etp_size,
                net=self.strategy.etp_net,
                comm_stage="Permutation_FWD_ETP"
            )
            # bwd
            self._cost_info.bwd_grad_act_net_time += expert_parallel.expert_net_op_time(
                self.system,
                "reduce_scatter",
                comm_size,
                comm_num=self.strategy.etp_size,
                net=self.strategy.etp_net,
                comm_stage="Permutation_BWD_ETP"
            )
        if self.enable_recompute:
            self._cost_info.recompute_net_time = self._cost_info.fwd_net_time

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_activation(
                self,
                self._permutation_function_contract(),
            )
            return
        self._act_info.activation_mem_cache = self.permutation_activation_cache_bytes
        self._act_info.fwd_peak_mem_no_cache = 0
        self._act_info.bwd_peak_mem_no_cache = 0

    def _comp_leaf_model_info_impl(self):
        self._model_info.dense_weight_bytes = 0
        self._model_info.dense_grad_bytes = 0
        self._model_info.dense_state_bytes = 0

    def _comp_leaf_flops_info(self):
        """
        ignore memory bound operation's flops for now
        """
        self._compute_info.fwd_flops = 0
        self._compute_info.recompute_flops = 0
        self._compute_info.bwd_grad_act_flops = 0
        self._compute_info.bwd_grad_w_flops = 0

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_compute(
                self,
                self._permutation_function_contract(),
            )
            return
        if self.is_deepep_dispatcher:
            self._compute_info.fwd_accessed_mem = self.local_permute_mem_accessed
            self._compute_info.bwd_grad_act_accessed_mem = self.local_permute_mem_accessed
            self._compute_info.bwd_grad_w_accessed_mem = 0
            self._compute_info.recompute_accessed_mem = (
                self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
            )
            return
        """
        permutate1 for ep all2all, scatter
        permutate2 for mlp compute, drop_and_pad=True: transpose + contiuous memory, drop_and_pad=False: sort_chunks_by_idx
        """
        permutate1_mem_accessed, permutate2_mem_accessed = 0, 0
        permutate1_mem_accessed = (
            self.input_act_size + self.permuted_act_size
        ) * self.dtype_to_element_size[self.strategy.dtype] # fused: scatter
        permutate2_mem_accessed = (
            self.permuted_act_size + self.permuted_act_size # drop_and_pad=True:transpose + contiuous memory(drop_and_pad), drop_and_pad=False:sort_chunks_by_idx
        ) * self.dtype_to_element_size[self.strategy.dtype]

        self._compute_info.fwd_accessed_mem = (
            permutate1_mem_accessed + permutate2_mem_accessed
        )
        self._compute_info.bwd_grad_act_accessed_mem = (
            permutate1_mem_accessed + permutate2_mem_accessed
        )
        self._compute_info.bwd_grad_w_accessed_mem = 0

        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )

    def _comp_model_info(self):
        # `Permutation` is a forward-driven leaf for simulator scheduling, but
        # its perf/memory contract is still the existing fused permutation
        # formula.
        self._comp_leaf_model_info_impl()

    def _comp_act_info(self):
        self._comp_leaf_act_info_impl()
        from simumax.core.tensor_cost import assert_tensor_modeling_coverage
        assert_tensor_modeling_coverage(self, "activation")
        self._act_info_with_recomp = deepcopy(self._act_info)

    def _comp_compute_info(self):
        self._comp_leaf_flops_info()
        self._comp_leaf_mem_accessed_info()
        from simumax.core.tensor_cost import assert_tensor_modeling_coverage
        assert_tensor_modeling_coverage(self, "compute")
        self._comp_leaf_intra_net_info()
        from simumax.core.recompute import apply_recompute_replay_compute_info
        apply_recompute_replay_compute_info(self)

    def _comp_cost_info(self):
        if self.is_deepep_dispatcher:
            self._cost_info.fwd_compute_time = _memory_bound_stage_time(self,
                self._permute_fwd_op_name, self.local_permute_mem_accessed
            )
            self._cost_info.bwd_grad_act_time = _memory_bound_stage_time(self,
                self._permute_bwd_op_name, self.local_permute_mem_accessed
            )
            self._cost_info.bwd_grad_w_time = 0
            from simumax.core.recompute import apply_recompute_replay_cost_info
            apply_recompute_replay_cost_info(self)
            return

        # Keep perf-side parent cost aligned with the simulator trace.
        # `Permutation` executes two memory-bound layout kernels (`permute1`,
        # `permute2`) as separate leaf ops. Since the memory model includes a
        # fixed launch latency, collapsing them into one aggregated mem-access
        # estimate systematically underestimates the stage time.
        permutate1_mem_accessed = (
            self.input_act_size + self.permuted_act_size
        ) * self.dtype_to_element_size[self.strategy.dtype]
        permutate2_mem_accessed = (
            self.permuted_act_size + self.permuted_act_size
        ) * self.dtype_to_element_size[self.strategy.dtype]

        self._cost_info.fwd_compute_time = _memory_bound_stage_time(
            self, self._permute_fwd_op_name, permutate1_mem_accessed
        ) + _sort_chunks_stage_time(
            self, "fwd", permutate2_mem_accessed
        )
        self._cost_info.bwd_grad_act_time = _memory_bound_stage_time(
            self, self._permute_bwd_op_name, permutate1_mem_accessed
        ) + _sort_chunks_stage_time(
            self, "bwd", permutate2_mem_accessed
        )
        self._cost_info.bwd_grad_w_time = 0
        from simumax.core.recompute import apply_recompute_replay_cost_info
        apply_recompute_replay_cost_info(self)


class UnPermutation(_MoERuntimeTraceMixin, MetaModule):
    """
    Reverse permutation
    1.reduce_scatter feat-dim on tp group or token-dim etp group
    2.Unpermuation1: when local_expert_num > 1, rearraange for all2all
    3.all2all on ep group
    4.Unpermuation2:
        - no (padding and drop):
          - 通过argsort的sorted_indices反向unpermutate,然后根据probs进行combine，但是drop的没有残差连接
        - padding and drop：
          - 通过final_indices(token indices, [E, C])和scatter_add实现恢复和combine weight
    """

    def __init__(
        self,
        layer_idx,
        expert_num: int,
        local_expert_num: int,
        topk: int,
        # moe_pad_expert_input_to_capacity:bool,
        moe_dispatcher_policy: str,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
    ) -> None:
        super().__init__(strategy, system)
        self.layer_idx = layer_idx
        self.expert_num = expert_num
        self.local_expert_num = local_expert_num
        self.topk = topk
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        self.enable_recompute = enable_recompute
        self.moe_dispatcher_policy = moe_dispatcher_policy
        self.enable_forward_runtime()

    @property
    def _permute_fwd_op_name(self):
        return (
            "moe_fused_permute_fwd"
            if self.strategy.moe_permute_fusion
            else "permute_fwd"
        )

    @property
    def _permute_bwd_op_name(self):
        return (
            "moe_fused_permute_bwd"
            if self.strategy.moe_permute_fusion
            else "permute_bwd"
        )

    @property
    def _unpermutation_contract_name(self):
        if self.is_deepep_dispatcher:
            return "DeepEPTokenUnpermutationFunction"
        if self.strategy.moe_permute_fusion:
            return "FusedTokenUnpermutationFunction"
        return "TokenUnpermutationFunction"

    @property
    def _unpermutation_accessed_mem(self):
        if self.is_deepep_dispatcher:
            return self.local_restore_mem_accessed
        return (
            3 * self.act_size_before_combined + self.act_size_after_combined
        ) * self.dtype_to_element_size[self.strategy.dtype]

    def _unpermutation_function_contract(self):
        return unpermutation_function_contract(
            self.input_info.tensors[0],
            output_shape=self.output_info_.tensors[0].shape,
            dtype=self.strategy.dtype,
            dispatch_probs=self.strategy.dispatch_probs,
            accessed_mem=self._unpermutation_accessed_mem,
            contract_name=self._unpermutation_contract_name,
        )

    @property
    def act_size_before_combined(self):
        # only consider balanced case
        act_size = self.input_info.tensors[0].numel()
        return act_size

    @property
    def act_size_after_combined(self):
        # only consider balanced case
        assert self.output_info_ is not None, (
            "UnPermutation output shape is derived from forward(..., ori_shape=...)."
        )
        return self.output_info_.tensors[0].numel()

    @property
    def local_restore_mem_accessed(self):
        # Same byte basis as the local A2A-path unpermute/restore stage: one
        # read and one write of topk-expanded routed activations.
        return 2 * self.act_size_before_combined * self.dtype_to_element_size[self.strategy.dtype]

    @property
    def deepep_comm_size(self):
        # Same normalized byte basis as A2A comm size; implementation-specific
        # DeepEP combine savings belong in measured effective bandwidth.
        return self.act_size_before_combined * self.dtype_to_element_size[self.strategy.dtype]

    def _pre_op(self):
        super()._pre_op()
        if not self.strategy.dispatch_probs:
            assert len(self.input_info.tensors) == 2, "dispatch_probs=False requires two inputs in Permutation, [x, probs]"
        else:
            assert len(self.input_info.tensors) == 1, "dispatch_probs=True requires one inputs in Permutation, [x]"

    def forward(self, hidden_states, probs=None, ori_shape=None):
        assert ori_shape is not None, (
            "UnPermutation.forward requires ori_shape so shape flow stays explicit."
        )
        input_info = _as_input_output_info(hidden_states, probs)
        output_info = self._output_info(ori_shape)
        return _record_unpermutation_forward_runtime(
            self,
            input_info,
            output_info,
        )

    def _output_info(self, ori_shape):
        # recover the original input
        return _shape_input_output_info(TensorSize(shape=list(ori_shape)))

    def _comp_leaf_intra_net_info(self):
        if self.is_deepep_dispatcher:
            self._cost_info.fwd_net_time += self._deepep_net_time(
                "deepep_combine", "Combine_FWD_DEEPEP"
            )
            self._cost_info.bwd_grad_act_net_time += self._deepep_net_time(
                "deepep_dispatch", "Combine_BWD_DEEPEP"
            )
            if self.enable_recompute:
                self._cost_info.recompute_net_time = 0
            return

        if self.strategy.etp_size > 1:
            comm_size = (
                self.act_size_before_combined
                * self.dtype_to_element_size[self.strategy.dtype]
                * self.strategy.etp_size
            )
            # fwd
            self._cost_info.fwd_net_time += expert_parallel.expert_net_op_time(
                self.system,
                "reduce_scatter",
                comm_size,
                comm_num=self.strategy.etp_size,
                net=self.strategy.etp_net,
                comm_stage="Combine_FWD_ETP"
            )
            self._cost_info.bwd_grad_act_net_time += expert_parallel.expert_net_op_time(
                self.system,
                "all_gather",
                comm_size,
                comm_num=self.strategy.etp_size,
                net=self.strategy.etp_net,
                comm_stage="Combine_BWD_ETP"
            )

        # all2all on ep group
        if self.strategy.ep_size > 1:
            comm_size = (
                self.act_size_before_combined
                * self.dtype_to_element_size[self.strategy.dtype]
            )
            # fwd
            self._cost_info.fwd_net_time += expert_parallel.expert_net_op_time(
                self.system,
                "all2all",
                comm_size,
                comm_num=self.strategy.ep_size,
                net=self.strategy.ep_net,
                comm_stage="Combine_FWD_EP"
            )
            # bwd
            self._cost_info.bwd_grad_act_net_time += expert_parallel.expert_net_op_time(
                self.system,
                "all2all",
                comm_size,
                comm_num=self.strategy.ep_size,
                net=self.strategy.ep_net,
                comm_stage="Combine_BWD_EP"
            )
        if self.enable_recompute:
            self._cost_info.recompute_net_time = self._cost_info.fwd_net_time

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_activation(
                self,
                self._unpermutation_function_contract(),
            )
            return
        """
        Mainly layout operators, ignore for now
        """
        # HACK(sherry): the weighted_probs is fused in SiluOP.
        # if dispatch_probs=True, no cache.
        # if dispatch_probs=False, cache the unpermute_before_hidden_states and probs (for mul op).
        if self.strategy.dispatch_probs:
            self._act_info.activation_mem_cache = 0
            self._act_info.fwd_peak_mem_no_cache = max(self.act_size_before_combined, self.act_size_after_combined) * self.element_size
            self._act_info.bwd_peak_mem_no_cache = 0
        else:
            # mul
            self._act_info.activation_mem_cache =  self.act_size_before_combined * self.element_size # Cache hidden states, probs are cache in Permutation
            self._act_info.fwd_peak_mem_no_cache = self.act_size_before_combined * self.element_size + self.act_size_after_combined * self.element_size
            self._act_info.bwd_peak_mem_no_cache = self.act_size_before_combined * self.element_size + self.act_size_after_combined * self.element_size
        # HACK(sherry)

    def _comp_leaf_model_info_impl(self):
        self._model_info.dense_weight_bytes = 0
        self._model_info.dense_grad_bytes = 0
        self._model_info.dense_state_bytes = 0

    def _comp_leaf_flops_info(self):
        """
        Mainly layout operators, ignore for now
        """
        self._compute_info.fwd_flops = 0
        self._compute_info.recompute_flops = 0
        self._compute_info.bwd_grad_act_flops = 0
        self._compute_info.bwd_grad_w_flops = 0

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_compute(
                self,
                self._unpermutation_function_contract(),
            )
            return
        if self.is_deepep_dispatcher:
            self._compute_info.fwd_accessed_mem = self.local_restore_mem_accessed
            self._compute_info.bwd_grad_act_accessed_mem = self.local_restore_mem_accessed
            self._compute_info.bwd_grad_w_accessed_mem = 0
            self._compute_info.recompute_accessed_mem = (
                self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
            )
            return
        """
        4.Unpermuation2:
        - no (padding and drop):
          - 通过argsort的sorted_indices反向unpermutate,然后根据probs进行combine，但是drop的没有残差连接
        - padding and drop：
          - 通过final_indices(token indices, [E, C])和scatter_add实现恢复和combine weight

        1.permutate1 for ep all2all
        2.permutate2 for mlp compute
        3.combine scores
        """
        # pylint: disable=invalid-name
        permutate1_mem_accessed = ( # none-fused: contiguous memory(drop_and_pad) or sort_chunks_by_idxs
            2 * self.act_size_before_combined
        ) * self.dtype_to_element_size[self.strategy.dtype]

        permutate2_and_combine_mem_accessed = ( # fused-op: combine permuted_features by probs and scatter_add
            self.act_size_before_combined + self.act_size_after_combined
        ) * self.dtype_to_element_size[self.strategy.dtype]

        self._compute_info.fwd_accessed_mem = (
            permutate1_mem_accessed + permutate2_and_combine_mem_accessed
        )
        self._compute_info.bwd_grad_act_accessed_mem = (
            permutate1_mem_accessed + permutate2_and_combine_mem_accessed
        )
        self._compute_info.bwd_grad_w_accessed_mem = 0

        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )
        # pylint: enable=invalid-name

    def _comp_model_info(self):
        # Forward is decomposed for simulator scheduling; the leaf-level parent
        # formulas keep established UnPermutation perf/memory accounting
        # unchanged.
        self._comp_leaf_model_info_impl()

    def _comp_act_info(self):
        self._comp_leaf_act_info_impl()
        from simumax.core.tensor_cost import assert_tensor_modeling_coverage
        assert_tensor_modeling_coverage(self, "activation")
        self._act_info_with_recomp = deepcopy(self._act_info)

    def _comp_compute_info(self):
        self._comp_leaf_flops_info()
        self._comp_leaf_mem_accessed_info()
        from simumax.core.tensor_cost import assert_tensor_modeling_coverage
        assert_tensor_modeling_coverage(self, "compute")
        self._comp_leaf_intra_net_info()
        from simumax.core.recompute import apply_recompute_replay_compute_info
        apply_recompute_replay_compute_info(self)

    def _comp_cost_info(self):
        if self.is_deepep_dispatcher:
            self._cost_info.fwd_compute_time = _memory_bound_stage_time(self,
                self._permute_fwd_op_name, self.local_restore_mem_accessed
            )
            self._cost_info.bwd_grad_act_time = _memory_bound_stage_time(self,
                self._permute_bwd_op_name, self.local_restore_mem_accessed
            )
            self._cost_info.bwd_grad_w_time = 0
            from simumax.core.recompute import apply_recompute_replay_cost_info
            apply_recompute_replay_cost_info(self)
            return

        # Keep perf-side parent cost aligned with the simulator trace.
        # `UnPermutation` executes two layout kernels (`unpermute1`,
        # `unpermutate2_and_combine`) as separate leaf ops. Summing the two
        # kernel times matches simulator timing better than aggregating the
        # total bytes into one memory-bound estimate, because the bandwidth
        # model includes a fixed launch latency per kernel.
        unpermutate1_mem_accessed = (
            2 * self.act_size_before_combined
        ) * self.dtype_to_element_size[self.strategy.dtype]
        unpermutate2_and_combine_mem_accessed = (
            self.act_size_before_combined + self.act_size_after_combined
        ) * self.dtype_to_element_size[self.strategy.dtype]

        self._cost_info.fwd_compute_time = _sort_chunks_stage_time(
            self, "fwd", unpermutate1_mem_accessed
        ) + _memory_bound_stage_time(
            self, self._permute_fwd_op_name, unpermutate2_and_combine_mem_accessed
        )
        self._cost_info.bwd_grad_act_time = _sort_chunks_stage_time(
            self, "bwd", unpermutate1_mem_accessed
        ) + _memory_bound_stage_time(
            self, self._permute_bwd_op_name, unpermutate2_and_combine_mem_accessed
        )
        self._cost_info.bwd_grad_w_time = 0
        from simumax.core.recompute import apply_recompute_replay_cost_info
        apply_recompute_replay_cost_info(self)
