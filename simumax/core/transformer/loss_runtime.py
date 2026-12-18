"""Loss-related runtime leaf modules."""

import simumax.core.distributed as distributed
import simumax.core.tensor_parallel as tensor_parallel
from simumax.core.module_base import MetaModule
from simumax.core.tensor import TensorSize
from simumax.core.tensor_cost import (
    apply_function_contract_activation as _apply_function_contract_activation,
    apply_function_contract_compute as _apply_function_contract_compute,
    parallel_ce_function_contract,
    tensor_cost_modeling_enabled,
)
from simumax.core.module_info_aggregation import (
    compute_leaf_cost_info as _compute_leaf_cost_info,
)


class ParallelCE(MetaModule):
    """
    input_parallel  -> VocabParallelCrossEntropy(fp32/fp16)
    """

    def __init__(self, strategy, system, specific_name="") -> None:
        super().__init__(strategy, system, specific_name)
        self.enable_forward_runtime()
        self.configure_runtime_leaf_atom(bwd_cost_attr="bwd_grad_act_time")

    def _parallel_ce_all_reduce_costs(self):
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        comm_size1 = batch_size * seq_len * self.dtype_to_element_size["fp32"]
        # Megatron only all-reduces the target-token predicted logit, not the
        # full local-vocab logits tensor, so this payload is also [B, S] fp32.
        comm_size2 = batch_size * seq_len * self.dtype_to_element_size["fp32"]
        cost1 = tensor_parallel.tp_net_op_time(
            self.system,
            self.strategy,
            "all_reduce",
            comm_size1,
        )

        cost2 = tensor_parallel.tp_net_op_time(
            self.system,
            self.strategy,
            "all_reduce",
            comm_size2,
        )
        return [cost1, cost2, cost1]

    def _output_tensor(self):
        return TensorSize(shape=(1,))

    def _fused_ce_tp_payload(self):
        # System all-gather sizes use the full gathered tensor, not local input.
        tokens = self.input_info.tensors[0].size(0) * self.input_info.tensors[0].size(1)
        fields = 4 if self.strategy.resolved_te_ce_impl == "recompute" else 3
        local = TensorSize((int(tokens * fields),), dtype="fp32")
        gathered = TensorSize((self.strategy.tp_size, int(tokens * fields)), dtype="fp32")
        return local, gathered

    def forward(self, logits):
        self._record_default_runtime_leaf_atom()
        if self.strategy.cross_entropy_loss_fusion:
            if self.strategy.tp_size > 1:
                local, gathered = self._fused_ce_tp_payload()
                cost = tensor_parallel.tp_net_op_time(
                    self.system, self.strategy, "all_gather", gathered.mem_size,
                )
                distributed.all_gather_into_tensor(
                    gathered, local, group="tp", fwd_cost=cost, bwd_cost=0,
                    name="all_gather", model_info_name=self.__class__.__name__,
                )
        else:
            for cost in self._parallel_ce_all_reduce_costs():
                distributed.all_reduce(
                    logits, group="tp", fwd_cost=cost, bwd_cost=0,
                    name="all_reduce", model_info_name=self.__class__.__name__,
                )
        return self._output_tensor()

    def _comp_leaf_intra_net_info(self):
        if self.strategy.tp_size <= 1:
            return
        if self.strategy.cross_entropy_loss_fusion:
            _, gathered = self._fused_ce_tp_payload()
            self._cost_info.fwd_net_time += tensor_parallel.tp_net_op_time(
                self.system, self.strategy, "all_gather", gathered.mem_size,
                comm_stage="ParallelCE_FWD_TP",
            )
            return
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        scalar_comm_size = batch_size * seq_len * self.dtype_to_element_size["fp32"]
        # Unfused Megatron reduces max, target logit and sum_exp separately.
        for _ in range(3):
            self._cost_info.fwd_net_time += tensor_parallel.tp_net_op_time(
                self.system, self.strategy, "all_reduce", scalar_comm_size,
                comm_stage="ParallelCE_FWD_TP",
            )

    @property
    def saved_inputs_are_independent(self):
        if not self.strategy.cross_entropy_loss_fusion:
            return False
        impl = self.strategy.resolved_te_ce_impl
        return impl == "fp32_grad" or (
            impl == "recompute" and not self.strategy.te_ce_overwrite_input
        )

    def _comp_leaf_act_info_impl(self):
        # Both modeling paths consume the same implementation/lifetime contract.
        _apply_function_contract_activation(
            self,
            parallel_ce_function_contract(
                self.input_info.tensors[0],
                dtype=self.strategy.dtype,
                cross_entropy_loss_fusion=self.strategy.cross_entropy_loss_fusion,
                tp_size=self.strategy.tp_size,
                implementation=self.strategy.resolved_te_ce_impl,
                overwrite_input=self.strategy.te_ce_overwrite_input,
            ),
        )
        self._act_info_with_recomp = self._act_info

    def _comp_leaf_model_info_impl(self):
        self._model_info.dense_weight_bytes = 0
        self._model_info.dense_grad_bytes = 0
        self._model_info.dense_state_bytes = 0

    def _comp_leaf_flops_info(self):
        # ignore memory bound kernel flops for now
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
                parallel_ce_function_contract(
                    self.input_info.tensors[0],
                    dtype=self.strategy.dtype,
                    cross_entropy_loss_fusion=self.strategy.cross_entropy_loss_fusion,
                    tp_size=self.strategy.tp_size,
                    implementation=self.strategy.resolved_te_ce_impl,
                    overwrite_input=self.strategy.te_ce_overwrite_input,
                ),
            )
            return
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        vocab_size = self.input_info.tensors[0].size(2)
        # fwd: 1.max(logits) 2.logits - max 3.exp 4.sum 5.exp/sum_exp_logits
        logtis_size = batch_size * seq_len * vocab_size
        if self.strategy.cross_entropy_loss_fusion:
            # Preserve the logical I/O byte convention used to calibrate
            # ce_fusion efficiency (also used by test_ce_fusion_efficiency).
            # These timing bytes are not the FP32 saved-buffer allocation;
            # changing this convention requires matching recalibration.
            loss_size = batch_size * seq_len
            self._compute_info.fwd_accessed_mem = (
                2 * logtis_size * self.dtype_to_element_size[self.strategy.dtype]
                + loss_size * self.dtype_to_element_size["fp32"]
            )
            self._compute_info.bwd_grad_act_accessed_mem = (
                2 * logtis_size * self.dtype_to_element_size[self.strategy.dtype]
                + loss_size * self.dtype_to_element_size["fp32"]
            )
            self._compute_info.bwd_grad_w_accessed_mem = 0
            self._compute_info.recompute_accessed_mem = (
                self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
            )
            return

        self._compute_info.fwd_accessed_mem = (
            logtis_size * self.dtype_to_element_size["fp32"]
            + logtis_size * self.dtype_to_element_size["bf16"]
        )

        self._compute_info.fwd_accessed_mem += (
            logtis_size + batch_size * seq_len
        ) * self.dtype_to_element_size["fp32"]  # max

        self._compute_info.fwd_accessed_mem += (
            logtis_size + batch_size * seq_len + logtis_size
        ) * self.dtype_to_element_size["fp32"]  # logits - max

        self._compute_info.fwd_accessed_mem += (
            logtis_size * 2
        ) * self.dtype_to_element_size["fp32"]  # exp

        self._compute_info.fwd_accessed_mem += (
            logtis_size + batch_size
        ) * self.dtype_to_element_size["fp32"]  # sum

        self._compute_info.fwd_accessed_mem += (
            logtis_size + batch_size + logtis_size
        ) * self.dtype_to_element_size["fp32"]  # exp/sum_exp_logits
        # bwd: p_i = p_i - 1 or q_i
        self._compute_info.bwd_grad_act_accessed_mem = (
            logtis_size + batch_size + logtis_size
        ) * self.dtype_to_element_size["fp32"]  # only one subtraction operation
        self._compute_info.bwd_grad_act_accessed_mem += (
            logtis_size * self.dtype_to_element_size["fp32"]
            + logtis_size * self.dtype_to_element_size["bf16"]
        )
        self._compute_info.bwd_grad_w_accessed_mem = 0

        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )

    def _comp_cost_info(self):
        ce_op = "ce_fusion" if self.strategy.cross_entropy_loss_fusion else "ce"
        _compute_leaf_cost_info(
            self,
            fwd_op=ce_op,
            bwd_grad_act_op=ce_op,
            bwd_grad_w_op="default",
        )


__all__ = ["ParallelCE"]
