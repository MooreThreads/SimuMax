"""Attention leaf modules used by transformer composites."""

import simumax.core.context_parallel as context_parallel
from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.module_base import MetaModule
from simumax.core.module_info_aggregation import (
    compute_leaf_cost_info as _compute_leaf_cost_info,
)
from simumax.core.tensor import TensorSize
from simumax.core.tensor_cost import (
    apply_function_contract_activation as _apply_function_contract_activation,
    apply_function_contract_compute as _apply_function_contract_compute,
    flash_attention_function_contract,
    tensor_cost_modeling_enabled,
)
from simumax.core.transformer.tensor_shape_helpers import as_tensor as _as_tensor

class CoreAttention(MetaModule):
    """Scaled Dot-Product Attention"""

    def __init__(
        self,
        head_size: int,
        head_num: int,
        kv_head_num: int,
        use_math_sdp: bool,
        use_flash_sdp: bool,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
        specific_name='DotProductAttention',
    ) -> None:
        super().__init__(strategy, system, specific_name)
        self.use_math_sdp = use_math_sdp
        self.use_flash_sdp = use_flash_sdp
        self.attention_sparse_ratio = self.strategy.attention_sparse_ratio
        if self.strategy.tp_size > 1:
            assert head_num % self.strategy.tp_size == 0
            assert kv_head_num % self.strategy.tp_size == 0
            head_num = head_num / self.strategy.tp_size
            kv_head_num = kv_head_num / self.strategy.tp_size
        self.head_num = head_num
        self.kv_head_num = kv_head_num
        self.head_size = head_size
        self.v_head_dim = head_size
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        self.enable_recompute = enable_recompute
        self.enable_forward_runtime()
        self.configure_runtime_leaf_atom(name="AttentionScore")

    def forward(self, query, key=None, value=None):
        context_parallel.record_attention_a2a_runtime(
            self.input_info,
            strategy=self.strategy,
            system=self.system,
            head_num=self.head_num,
            kv_head_num=self.kv_head_num,
            head_size=self.head_size,
            v_head_dim=self.v_head_dim,
            element_size=self.element_size,
            model_info_name=self.__class__.__name__,
        )
        self._record_default_runtime_leaf_atom()
        return self._output_tensor(query)

    @property
    def micro_hidden_state_size(self):
        # query: [s, b, n, 192]
        # key: [s, b, n, 192]
        # key: [s, b, n, 128]
        assert self.input_info is not None, "Please set input info"
        # [B, S, H]
        batch_size = self.input_info.tensors[0].size(0) # s
        seq_len = self.input_info.tensors[0].size(1) # b
        hidden_size = self.input_info.tensors[0].size(2) # n * head_size
        return batch_size * seq_len * hidden_size

    @property
    def saved_inputs_are_independent(self):
        # A2A/reordering creates new Q/K/V storages. Discarding the caller's
        # projection outputs cannot release the buffers retained by FA.
        return context_parallel.attention_a2a_enabled(self.strategy)

    @property
    def micro_output_grad_size(self):
        # [B, S, H]
        batch_size = self.output_info_.tensors[0].size(0)
        seq_len = self.output_info_.tensors[0].size(1)
        hidden_size = self.output_info_.tensors[0].size(2)
        return batch_size * seq_len * hidden_size

    def _output_tensor(self, query):
        query = _as_tensor(query)
        batch_size = query.size(0)
        seq_len = query.size(1)
        hidden_size = self.head_num * self.head_size
        return TensorSize(shape=(batch_size, seq_len, hidden_size))

    def _pre_op(self):
        if len(self.input_info.tensors) == 3:
            self._act_info.checkpoint_mem = (
                sum(tensor.numel() for tensor in self.input_info.tensors)
                * self.element_size
            )
            return
        hidden_size = self.input_info.tensors[0].size(2)
        assert self.head_size * (2 * self.kv_head_num + self.head_num) == hidden_size
        self._act_info.checkpoint_mem = self.micro_hidden_state_size * self.element_size

    def get_input_shapes_desc(self, stage):
        hidden_states = self.input_info.tensors[0]
        batch, seq_len = hidden_states.shape[:2]
        if context_parallel.attention_cp_enabled(self.strategy):
            seq_len = seq_len * self.strategy.cp_size
            head_num = self.head_num // self.strategy.cp_size
            kv_head_num = self.kv_head_num//self.strategy.cp_size
        else:
            head_num = self.head_num
            kv_head_num = self.kv_head_num
        qkv_contiguous = False if 's5000' in self.system.sys_name else True # TODO(sherry): get qkv_contiguous by input stride
        shape_str = f'batch={int(batch)}, seq_len={int(seq_len)}, head_num={int(head_num)}, kv_head_num={int(kv_head_num)}, qk_head_dim={int(self.head_size)}, v_head_dim={int(self.v_head_dim)}, qkv_contiguous={qkv_contiguous}'
        return shape_str

    @property
    def cp_a2a_mode(self):
        return getattr(self.strategy, "cp_a2a_mode", "async_cp")

    @property
    def cp_a2a_saved_output_is_independent(self):
        return context_parallel.attention_a2a_saved_output_is_independent(
            self.strategy
        )

    def _saved_output_cache_mem(self, out_mem):
        return context_parallel.attention_saved_output_cache_mem(
            out_mem,
            cache_outputs=self.cache_outputs,
            a2a_saved_output_is_independent=(
                self.cp_a2a_saved_output_is_independent
            ),
        )

    def _cp_a2a_three_tensor_peak(self, first_mem, second_mem, third_mem):
        return context_parallel.a2a_three_tensor_peak(
            first_mem,
            second_mem,
            third_mem,
            mode=self.cp_a2a_mode,
        )

    def _cp_a2a_two_tensor_peak(self, first_mem, second_mem):
        return context_parallel.a2a_two_tensor_peak(
            first_mem,
            second_mem,
            mode=self.cp_a2a_mode,
        )

    def _cp_a2a_one_tensor_peak(self, tensor_mem):
        return context_parallel.a2a_one_tensor_peak(tensor_mem)

    def _comp_cp_a2a_flash_peak_info(self, q_mem, k_mem, v_mem, out_mem):
        return context_parallel.attention_a2a_flash_peak_info(
            q_mem,
            k_mem,
            v_mem,
            out_mem,
            mode=self.cp_a2a_mode,
            saved_output_cache_mem=self._saved_output_cache_mem(out_mem),
            bwd_workspace_mem=self._flash_attention_bwd_workspace_mem(),
            saves_pre_posta2a_output=self.cp_a2a_saved_output_is_independent,
            separate_attention_autograd=context_parallel.attention_a2a_separate_attention_autograd(self.strategy),
            lse_mem=(
                self._act_info.activation_mem_cache
                - q_mem - k_mem - v_mem - self._saved_output_cache_mem(out_mem)
            ),
        )

    def _flash_attention_bwd_workspace_mem(self):
        input_tensors = list(getattr(self.input_info, "tensors", []) or [])
        if not input_tensors:
            return 0

        batch_size = int(input_tensors[0].size(0))
        q_seq_len = int(input_tensors[0].size(1))
        kv_seq_len = int(input_tensors[1].size(1)) if len(input_tensors) == 3 else q_seq_len
        q_head_num = int(self.head_num)
        kv_head_num = int(self.kv_head_num)
        qk_head_dim = int(self.head_size)
        v_head_dim = int(getattr(self, "v_head_dim", self.head_size) or self.head_size)

        workspace_elements = batch_size * q_head_num * q_seq_len * qk_head_dim
        if q_head_num != kv_head_num:
            workspace_elements += batch_size * q_head_num * kv_seq_len * qk_head_dim
            workspace_elements += batch_size * q_head_num * kv_seq_len * v_head_dim
        return int(workspace_elements * 4)


    def _comp_leaf_intra_net_info(self):
        if context_parallel.attention_a2a_enabled(self.strategy):
            stage_specs = context_parallel.attention_a2a_stage_specs(
                self.input_info,
                strategy=self.strategy,
                head_num=self.head_num,
                kv_head_num=self.kv_head_num,
                head_size=self.head_size,
                v_head_dim=self.v_head_dim,
                element_size=self.element_size,
            )
            stage_costs = context_parallel.attention_a2a_stage_costs(
                stage_specs,
                strategy=self.strategy,
                system=self.system,
            )
            self._cost_info.fwd_net_time += stage_costs["fwd_net_time"]
            self._cost_info.bwd_grad_act_net_time += stage_costs[
                "bwd_grad_act_net_time"
            ]
        elif context_parallel.attention_all_gather_enabled(self.strategy):
            stage_costs = context_parallel.attention_all_gather_stage_costs(
                self.input_info,
                strategy=self.strategy,
                system=self.system,
                kv_head_num=self.kv_head_num,
                head_size=self.head_size,
                v_head_dim=self.v_head_dim,
                element_size=self.element_size,
                dtype_size=self.dtype_to_element_size[self.strategy.dtype],
            )
            self._cost_info.fwd_net_time += stage_costs["fwd_net_time"]
            self._cost_info.bwd_net_time += stage_costs["bwd_net_time"]
        elif context_parallel.attention_cp_enabled(self.strategy):
            raise NotImplementedError(f"cp_comm_type {self.strategy.cp_comm_type} not implemented yet.")

    def _can_use_tensor_modeling_flash_attention_contract(self):
        # CP attention is legacy-routed in mixed tensor-modeling mode until the
        # CP A2A Module/Schedule contract is migrated.
        return (
            tensor_cost_modeling_enabled(self.strategy)
            and self.strategy.cp_size <= 1
        )

    def _comp_leaf_act_info_impl(self):
        if self._can_use_tensor_modeling_flash_attention_contract():
            if not self.use_flash_sdp:
                raise NotImplementedError("math SDP tensor-cost path is not supported yet")
            out_mem = self.micro_output_grad_size * self.element_size
            _apply_function_contract_activation(
                self,
                flash_attention_function_contract(
                    self.input_info,
                    head_size=self.head_size,
                    head_num=self.head_num,
                    kv_head_num=self.kv_head_num,
                    dtype=self.strategy.dtype,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    saved_output_cache_mem=self._saved_output_cache_mem(out_mem),
                    bwd_workspace_mem=self._flash_attention_bwd_workspace_mem(),
                ),
            )
            return
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)

        q_size = batch_size * self.head_num * seq_len * self.head_size
        # repeat kv
        k_size = batch_size * self.kv_head_num * seq_len * self.head_size  # batch_size * self.kv_head_num * seq_len * self.head_size
        v_size = batch_size * self.kv_head_num * seq_len * self.head_size   # batch_size * self.kv_head_num * seq_len * self.head_size
        lse_size = batch_size * self.head_num * seq_len

        # output_grad_size = batch_size * seq_len * hidden_size
        output_grad_size = batch_size * seq_len * self.head_size * self.head_num
        qkv_mem = (q_size + k_size + v_size) * self.element_size
        if self.use_flash_sdp:
            lse_mem = lse_size * 4  # FlashAttention saves log-sum-exp in FP32.
            out_mem = output_grad_size * self.element_size
            saved_output_cache_mem = self._saved_output_cache_mem(out_mem)
            self._act_info.activation_mem_cache = (
                qkv_mem + lse_mem + saved_output_cache_mem
            )
            if self.activation_input_already_saved() and not self.saved_inputs_are_independent:
                self._act_info.activation_mem_cache -= qkv_mem

            self._act_info.fwd_peak_mem_no_cache = qkv_mem + lse_mem + out_mem
            self._act_info.bwd_peak_mem_no_cache = (
                2 * q_size + 2 * k_size + 2 * v_size + output_grad_size
            ) * self.element_size + lse_mem - saved_output_cache_mem
            self._act_info.bwd_peak_mem_no_cache += self._flash_attention_bwd_workspace_mem()

            if context_parallel.attention_a2a_enabled(self.strategy):
                # Peak semantics in SimuMax:
                # - fwd_peak_mem_no_cache is measured before this module's cache is folded into
                #   global_cache_mem, so the current module's saved cache may contribute here.
                # - bwd_peak_mem_no_cache is measured while this module's saved cache is already
                #   included in global_cache_mem, so saved cache must not be counted again.
                #
                # For cp=a2a + flash attention, model the module as:
                #   caller_qkv -> PreA2A -> q_cp/k_cp/v_cp -> FA -> out_cp -> PostA2A -> out
                # and take the max over the stage-local live sets.
                # Forward candidates.
                peak_info = self._comp_cp_a2a_flash_peak_info(
                    q_size * self.element_size,
                    k_size * self.element_size,
                    v_size * self.element_size,
                    out_mem,
                )
                peak_fwd_save = (
                    qkv_mem + self._act_info.activation_mem_cache
                )
                self._act_info.fwd_peak_mem_no_cache = max(
                    peak_info["peak_fwd_prea2a"],
                    peak_info["peak_fwd_fa"],
                    peak_info["peak_fwd_posta2a"],
                    peak_fwd_save,
                )

                # Backward candidates exclude this module's saved cache, because it is already
                # included in global_cache_mem before bwd_peak_mem_no_cache is evaluated.
                #
                # Important nuance for flash attention:
                # - Forward saves the FA output before PostA2A (`out_part`) for backward.
                # - Backward evaluates bwd_peak_mem_no_cache with cache_for_bwd_mem already
                #   in global_cache_mem, so the saved `out_part` must be excluded here.
                # - Helper-produced tensors outside cache (e.g. `dout_part` / A2A helpers)
                #   stay in bwd_peak_mem_no_cache as temporary/live memory.
                self._act_info.bwd_peak_mem_no_cache = max(
                    peak_info["peak_bwd_prea2a"],
                    peak_info["peak_bwd_fa"],
                    peak_info["peak_bwd_posta2a"],
                ) - (
                    self._act_info.activation_mem_cache
                    if context_parallel.attention_a2a_separate_attention_autograd(self.strategy)
                    else saved_output_cache_mem
                )

            elif context_parallel.attention_all_gather_enabled(self.strategy):
                kv_mem = (k_size + v_size) * self.element_size
                self._act_info.fwd_peak_mem_no_cache += kv_mem * (self.strategy.cp_size -1) # Forward temporary peak memory, which is the temporary memory after ag
                self._act_info.bwd_peak_mem_no_cache += 2 *kv_mem * (self.strategy.cp_size -1)
            # TODO(sherry): add cache outputs
            return
        # kv repeat
        softmax_size = batch_size * self.head_num * seq_len * seq_len
        self._act_info.activation_mem_cache = (
            q_size + k_size + v_size + softmax_size
        ) * self.element_size
        if self.activation_input_already_saved() and self.head_num == self.kv_head_num:
            # repeat activation
            self._act_info.activation_mem_cache -= (
                q_size + k_size + v_size
            ) * self.element_size
        self._act_info.fwd_peak_mem_no_cache = 2 * softmax_size * self.element_size
        bwd_soft_factor = 3  # naive impl: softmax output + output grad + input grad
        # TODO: mask and dropout will be added later
        if self.system.accelerator.backend == "cuda":
            # The sdp interface of a certain pytorch will use an extra memory,
            # not sure if it is fixed now
            bwd_soft_factor += 1
        elif self.use_math_sdp and self.system.accelerator.backend == "musa":
            # torch_musa sdp kernel reuse the output grad memory
            bwd_soft_factor -= 1
        self._act_info.bwd_peak_mem_no_cache = (
            bwd_soft_factor * softmax_size * self.element_size
        )

    def _comp_leaf_model_info_impl(self):
        self._model_info.dense_weight_bytes = 0
        self._model_info.dense_grad_bytes = 0
        self._model_info.dense_state_bytes = 0

    def _comp_leaf_flops_info(self):
        seq_len = self.input_info.tensors[0].size(1)
        if context_parallel.attention_a2a_enabled(self.strategy):
            assert self.head_num % self.strategy.cp_size == 0, (
                f"head_num {self.head_num} must be divisible by cp_size {self.strategy.cp_size}"
            )
            seq_len = seq_len * self.strategy.cp_size
            head_num = self.head_num // self.strategy.cp_size
        elif context_parallel.attention_all_gather_enabled(self.strategy):
            raise NotImplementedError(f"cp_comm_type {self.strategy.cp_comm_type} not implemented yet.")
        elif context_parallel.attention_cp_enabled(self.strategy):
            raise NotImplementedError(f"cp_comm_type {self.strategy.cp_comm_type} not implemented yet.")
        else:
            head_num = self.head_num
        batch_size = self.input_info.tensors[0].size(0)
        base_flops = (
            2 * batch_size * head_num * self.head_size * seq_len * seq_len
        )  # 1 bmm
        base_flops *= 1 - self.attention_sparse_ratio
        # fwd is calculated by 2 bmm, bwd is calculated by 4 bmm
        self._compute_info.fwd_flops = 2 * base_flops
        self._compute_info.recompute_flops = (
            self._compute_info.fwd_flops if self.enable_recompute else 0
        )
        self._compute_info.bwd_grad_act_flops = 4 * base_flops
        if self.use_flash_sdp:
            # flash attn need a extra bmm
            self._compute_info.bwd_grad_act_flops += base_flops
        self._compute_info.bwd_grad_w_flops = 0

    def _comp_leaf_mem_accessed_info(self):
        if self._can_use_tensor_modeling_flash_attention_contract():
            if not self.use_flash_sdp:
                raise NotImplementedError("math SDP tensor-cost path is not supported yet")
            out_mem = self.micro_output_grad_size * self.element_size
            _apply_function_contract_compute(
                self,
                flash_attention_function_contract(
                    self.input_info,
                    head_size=self.head_size,
                    head_num=self.head_num,
                    kv_head_num=self.kv_head_num,
                    dtype=self.strategy.dtype,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    saved_output_cache_mem=self._saved_output_cache_mem(out_mem),
                ),
            )
            return
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        q_size = batch_size * self.head_num * seq_len * self.head_size
        # GQA accessed-memory assumption: storage/cache use kv_head_num, but
        # kernel memory traffic models per-query-head K/V reads.
        k_size = q_size
        v_size = q_size
        # output_grad_size = batch_size * seq_len * hidden_size
        output_grad_size = batch_size * seq_len * self.head_num * self.head_size
        lse_size = batch_size * self.head_num * seq_len
        if self.use_flash_sdp:
            self._compute_info.fwd_accessed_mem = (
                q_size + k_size + v_size + output_grad_size
            ) * self.element_size + lse_size * 4
            self._compute_info.bwd_grad_act_accessed_mem = (
                2 * q_size + 2 * k_size + 2 * v_size + output_grad_size
            ) * self.element_size + lse_size * 4
            self._compute_info.bwd_grad_w_accessed_mem = 0
            self._compute_info.recompute_accessed_mem = (
                self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
            )
            return
        softmax_size = batch_size * self.head_num * seq_len * seq_len
        self._compute_info.fwd_accessed_mem += (
            q_size + k_size + softmax_size
        ) * self.element_size
        self._compute_info.fwd_accessed_mem += 2 * softmax_size * self.element_size
        self._compute_info.fwd_accessed_mem += (
            softmax_size + v_size + output_grad_size
        ) * self.element_size
        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )
        self._compute_info.bwd_grad_act_accessed_mem += (
            2 * (softmax_size + v_size + output_grad_size) * self.element_size
        )
        self._compute_info.bwd_grad_act_accessed_mem += (
            2 * softmax_size * self.element_size
        )
        self._compute_info.bwd_grad_act_accessed_mem += (
            2 * (q_size + k_size + softmax_size) * self.element_size
        )
        self._compute_info.bwd_grad_w_accessed_mem = 0

    def _comp_cost_info(self):
        _compute_leaf_cost_info(
            self,
            fwd_op="sdp_fwd",
            bwd_grad_act_op="sdp_bwd",
            bwd_grad_w_op="sdp_bwd",
        )

    def extra_repr(self) -> str:
        repr_info = (
            f"head_size={self.head_size},"
            f"head_num={self.head_num},"
            f"kv_head_num={self.kv_head_num},"
            f"use_math_sdp={self.use_math_sdp},"
            f"use_flash_sdp={self.use_flash_sdp},"
            f"enable_recompute={self.enable_recompute}"
        )
        return repr_info

class MLACoreAttention(CoreAttention):
    """Scaled Dot-Product Attention for MLA, which v_dim != k_dim"""

    def __init__(
        self,
        head_size: int,
        head_num: int,
        kv_head_num: int,
        use_math_sdp: bool,
        use_flash_sdp: bool,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
        specific_name='DotProductAttention',
        v_head_dim: int=None,
    ) -> None:
        super().__init__(
            head_size,
            head_num,
            kv_head_num,
            use_math_sdp,
            use_flash_sdp,
            enable_recompute,
            strategy,
            system,
            saved_input_owner=saved_input_owner,
            specific_name=specific_name,
        )
        self.v_head_dim = v_head_dim


    #TODO: memory and net usage need to specify while the implement is different from general core attention
    def _comp_leaf_flops_info(self):
        # query: [s, b, n, 192]
        # key: [s, b, n, 192]
        # key: [s, b, n, 128]

        seq_len = self.input_info.tensors[0].size(1) # b
        if context_parallel.attention_cp_enabled(self.strategy):
            assert self.head_num % self.strategy.cp_size == 0, (
                f"head_num {self.head_num} must be divisible by cp_size {self.strategy.cp_size}"
            )
            seq_len = seq_len * self.strategy.cp_size
            head_num = self.head_num // self.strategy.cp_size
        else:
            head_num = self.head_num
        batch_size = self.input_info.tensors[0].size(0) # s
        base_flops = (
            batch_size * head_num * self.head_size * seq_len * seq_len +
            batch_size * head_num * self.v_head_dim * seq_len * seq_len
        )  # 1 bmm
        base_flops *= 1 - self.attention_sparse_ratio
        # fwd is calculated by 2 bmm, bwd is calculated by 4 bmm
        self._compute_info.fwd_flops = 2 * base_flops
        self._compute_info.recompute_flops = (
            self._compute_info.fwd_flops if self.enable_recompute else 0
        )
        self._compute_info.bwd_grad_act_flops = 4 * base_flops
        if self.use_flash_sdp:
            # flash attn need a extra bmm  #TODO: remove from mfu compute
            self._compute_info.bwd_grad_act_flops += base_flops
        self._compute_info.bwd_grad_w_flops = 0

    def _output_tensor(self, query):
        query = _as_tensor(query)
        batch_size = query.size(0)
        seq_len = query.size(1)
        hidden_size = self.head_num * self.v_head_dim
        return TensorSize(shape=(batch_size, seq_len, hidden_size))

    def _pre_op(self):
        if len(self.input_info.tensors) == 3:
            self._act_info.checkpoint_mem = (
                sum(tensor.numel() for tensor in self.input_info.tensors)
                * self.element_size
            )
            return
        hidden_size = self.input_info.tensors[0].size(2)
        assert self.head_size * (self.kv_head_num + self.head_num) +self.kv_head_num*self.v_head_dim  == hidden_size, f"{self.head_size * (self.kv_head_num + self.head_num) +self.kv_head_num*self.v_head_dim} vs {hidden_size}"
        self._act_info.checkpoint_mem = self.micro_hidden_state_size * self.element_size

    def _comp_leaf_act_info_impl(self):
        if self._can_use_tensor_modeling_flash_attention_contract():
            if not self.use_flash_sdp:
                raise NotImplementedError("math SDP tensor-cost path is not supported yet")
            out_mem = self.micro_output_grad_size * self.element_size
            _apply_function_contract_activation(
                self,
                flash_attention_function_contract(
                    self.input_info,
                    head_size=self.head_size,
                    head_num=self.head_num,
                    kv_head_num=self.kv_head_num,
                    dtype=self.strategy.dtype,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    saved_output_cache_mem=self._saved_output_cache_mem(out_mem),
                    v_head_dim=self.v_head_dim,
                    bwd_workspace_mem=self._flash_attention_bwd_workspace_mem(),
                ),
            )
            return
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)

        q_size = batch_size * self.head_num * seq_len * self.head_size
        k_size = q_size
        v_size = batch_size * self.head_num * seq_len * self.v_head_dim
        # k_size = batch_size * self.kv_head_num * seq_len * self.head_size
        # v_size = batch_size * self.kv_head_num * seq_len * self.head_size

        lse_size = batch_size * self.head_num * seq_len
        # output_grad_size = batch_size * seq_len * hidden_size
        output_grad_size = batch_size * seq_len * self.v_head_dim * self.head_num #same as _comp_leaf_mem_accessed_info
        if self.use_flash_sdp:
            qkv_lse_cache_mem = (
                q_size + k_size + v_size
            ) * self.element_size + lse_size * 4
            out_mem = output_grad_size * self.element_size
            saved_output_cache_mem = self._saved_output_cache_mem(out_mem)
            self._act_info.activation_mem_cache = (
                qkv_lse_cache_mem
                + saved_output_cache_mem
            )
            if self.activation_input_already_saved() and not self.saved_inputs_are_independent:
                self._act_info.activation_mem_cache -= (
                    q_size + k_size + v_size
                ) * self.element_size

            q_mem = q_size * self.element_size
            k_mem = k_size * self.element_size
            v_mem = v_size * self.element_size
            qkv_mem = q_mem + k_mem + v_mem
            lse_mem = lse_size * 4
            self._act_info.fwd_peak_mem_no_cache = qkv_mem + lse_mem + out_mem
            self._act_info.bwd_peak_mem_no_cache = (
                2 * q_size + 2 * k_size + 2 * v_size + output_grad_size
            ) * self.element_size + lse_mem - saved_output_cache_mem
            self._act_info.bwd_peak_mem_no_cache += self._flash_attention_bwd_workspace_mem()

            if context_parallel.attention_a2a_enabled(self.strategy):
                peak_info = self._comp_cp_a2a_flash_peak_info(
                    q_mem,
                    k_mem,
                    v_mem,
                    out_mem,
                )
                peak_fwd_save = qkv_mem + self._act_info.activation_mem_cache
                self._act_info.fwd_peak_mem_no_cache = max(
                    peak_info["peak_fwd_prea2a"],
                    peak_info["peak_fwd_fa"],
                    peak_info["peak_fwd_posta2a"],
                    peak_fwd_save,
                )

                self._act_info.bwd_peak_mem_no_cache = max(
                    peak_info["peak_bwd_prea2a"],
                    peak_info["peak_bwd_fa"],
                    peak_info["peak_bwd_posta2a"],
                ) - (
                    self._act_info.activation_mem_cache
                    if context_parallel.attention_a2a_separate_attention_autograd(self.strategy)
                    else saved_output_cache_mem
                )
            return
        # kv repeat
        softmax_size = batch_size * self.head_num * seq_len * seq_len
        self._act_info.activation_mem_cache = (
            q_size + k_size + v_size + softmax_size
        ) * self.element_size
        if self.activation_input_already_saved() and self.head_num == self.kv_head_num:
            # repeat activation
            self._act_info.activation_mem_cache -= (
                q_size + k_size + v_size
            ) * self.element_size
        self._act_info.fwd_peak_mem_no_cache = 2 * softmax_size * self.element_size
        bwd_soft_factor = 3  # naive impl: softmax output + output grad + input grad
        # TODO: mask and dropout will be added later
        if self.system.accelerator.backend == "cuda":
            # The sdp interface of a certain pytorch will use an extra memory,
            # not sure if it is fixed now
            bwd_soft_factor += 1
        elif self.use_math_sdp and self.system.accelerator.backend == "musa":
            # torch_musa sdp kernel reuse the output grad memory
            bwd_soft_factor -= 1
        self._act_info.bwd_peak_mem_no_cache = (
            bwd_soft_factor * softmax_size * self.element_size
        )

    def _comp_leaf_mem_accessed_info(self):
        if self._can_use_tensor_modeling_flash_attention_contract():
            if not self.use_flash_sdp:
                raise NotImplementedError("math SDP tensor-cost path is not supported yet")
            out_mem = self.micro_output_grad_size * self.element_size
            _apply_function_contract_compute(
                self,
                flash_attention_function_contract(
                    self.input_info,
                    head_size=self.head_size,
                    head_num=self.head_num,
                    kv_head_num=self.kv_head_num,
                    dtype=self.strategy.dtype,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    saved_output_cache_mem=self._saved_output_cache_mem(out_mem),
                    v_head_dim=self.v_head_dim,
                ),
            )
            return
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        q_size = batch_size * self.head_num * seq_len * self.head_size
        k_size = q_size
        v_size = batch_size * self.head_num * seq_len * self.v_head_dim
        # output_grad_size = batch_size * seq_len * hidden_size
        ##output_grad_size seems to be the result of A@V, so shape[2] should be n_head*d_v. TODO: check this, and verify corresponding part in CoreAttention
        output_grad_size = batch_size * seq_len * self.v_head_dim * self.head_num
        lse_size = batch_size * self.head_num * seq_len
        if self.use_flash_sdp:
            self._compute_info.fwd_accessed_mem = (
                q_size + k_size + v_size + output_grad_size
            ) * self.element_size + lse_size * 4
            self._compute_info.bwd_grad_act_accessed_mem = (
                2 * q_size + 2 * k_size + 2 * v_size + output_grad_size
            ) * self.element_size + lse_size * 4
            self._compute_info.bwd_grad_w_accessed_mem = 0
            self._compute_info.recompute_accessed_mem = (
                self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
            )
            return
        softmax_size = batch_size * self.head_num * seq_len * seq_len
        self._compute_info.fwd_accessed_mem += (
            q_size + k_size + softmax_size
        ) * self.element_size
        self._compute_info.fwd_accessed_mem += 2 * softmax_size * self.element_size
        self._compute_info.fwd_accessed_mem += (
            softmax_size + v_size + output_grad_size
        ) * self.element_size
        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )
        self._compute_info.bwd_grad_act_accessed_mem += (
            2 * (softmax_size + v_size + output_grad_size) * self.element_size
        )
        self._compute_info.bwd_grad_act_accessed_mem += (
            2 * softmax_size * self.element_size
        )
        self._compute_info.bwd_grad_act_accessed_mem += (
            2 * (q_size + k_size + softmax_size) * self.element_size
        )
        self._compute_info.bwd_grad_w_accessed_mem = 0
