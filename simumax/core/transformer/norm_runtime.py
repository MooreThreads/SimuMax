"""Normalization leaf modules used by transformer composites."""

from simumax.core import optimizer_state
from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.module_base import MetaModule
from simumax.core.module_info_aggregation import (
    compute_leaf_cost_info as _compute_leaf_cost_info,
)
from simumax.core.tensor import TensorSize
from simumax.core.tensor_cost import (
    apply_function_contract_activation as _apply_function_contract_activation,
    apply_function_contract_compute as _apply_function_contract_compute,
    layernorm_function_contract,
    tensor_cost_modeling_enabled,
)
from simumax.core.transformer.tensor_shape_helpers import as_tensor as _as_tensor


class LayerNorm(MetaModule):
    """Normalization layer, Only support rms_norm now"""

    def __init__(
        self,
        norm_size: int,
        norm_type: str,
        use_fused_norm: bool,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
    ) -> None:
        super().__init__(strategy, system)
        assert norm_type in ["rms_norm"]
        self.norm_size = norm_size
        self.norm_type = norm_type
        self.use_fused_norm = use_fused_norm
        self.enable_recompute = enable_recompute
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        self.enable_forward_runtime()

    @property
    def micro_hidden_state_size(self):
        assert self.input_info is not None, "Please set input info"
        # [B, S, H]
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        return batch_size * seq_len * hidden_size

    @property
    def micro_output_grad_size(self):
        # [B, S, H]
        batch_size = self.output_info_.tensors[0].size(0)
        seq_len = self.output_info_.tensors[0].size(1)
        hidden_size = self.output_info_.tensors[0].size(2)
        return batch_size * seq_len * hidden_size

    def _output_tensor(self, hidden_states):
        return _as_tensor(hidden_states).new()

    def forward(self, hidden_states):
        self._record_default_runtime_leaf_atom()
        return self._output_tensor(hidden_states)

    @property
    def weight(self):
        return TensorSize(shape=(self.norm_size,))

    def _pre_op(self):
        hidden_size = self.input_info.tensors[0].size(2)
        assert self.norm_size == hidden_size

    def _comp_leaf_intra_net_info(self):
        pass

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_activation(
                self,
                layernorm_function_contract(
                    self.input_info.tensors[0],
                    norm_size=self.norm_size,
                    dtype=self.strategy.dtype,
                    use_fused_norm=self.use_fused_norm,
                    activation_input_already_saved=self.activation_input_already_saved(),
                ),
            )
            return
        # to_fp32 -> power_2 -> mean -> rsqrt -> mul -> to weight dtype -> mul
        input_size = self.micro_hidden_state_size * self.element_size
        output_size = self.micro_output_grad_size * self.element_size
        rstd_size = self.micro_hidden_state_size / self.norm_size * self.element_size

        if self.use_fused_norm:
            self._act_info.activation_mem_cache = (
                self.micro_hidden_state_size * self.element_size
            )
            if self.activation_input_already_saved():
                self._act_info.activation_mem_cache -= (
                    self.micro_hidden_state_size * self.element_size
                )
            self._act_info.fwd_peak_mem_no_cache = input_size + output_size
            self._act_info.bwd_peak_mem_no_cache = input_size + output_size + rstd_size
        else:
            input_fp32_size = (
                self.micro_hidden_state_size * self.dtype_to_element_size["fp32"]
            )
            output_fp32_size = input_fp32_size
            rstd_fp32_size = (
                self.micro_hidden_state_size
                / self.norm_size
                * self.dtype_to_element_size["fp32"]
            )
            # Only the main memory cached is counted, and the rest will be ignored
            self._act_info.activation_mem_cache += input_fp32_size  # exp
            self._act_info.activation_mem_cache += rstd_fp32_size  # rsqrt
            self._act_info.activation_mem_cache += (
                input_fp32_size + rstd_fp32_size
            )  # mul1
            self._act_info.activation_mem_cache += output_size  # mul2

            # peak point should be first mul operation
            self._act_info.fwd_peak_mem_no_cache = (
                input_fp32_size
                + rstd_fp32_size
                + input_fp32_size
                + output_fp32_size
                + rstd_fp32_size
            )
            # same as fwd
            self._act_info.bwd_peak_mem_no_cache = self._act_info.fwd_peak_mem_no_cache

        self._act_info_with_recomp = self._act_info

    def _comp_leaf_model_info_impl(self):
        weight_numel = self.norm_size
        self._model_info.weight_numel = weight_numel
        self._model_info.dense_weight_bytes = weight_numel * self.element_size
        self._model_info.dense_grad_bytes = weight_numel * self.main_grad_element_size
        self._model_info.dense_state_bytes = optimizer_state.leaf_state_bytes(
            self,
            [weight_numel],
            is_expert=False,
        )
        optimizer_group_size = self.strategy.dp_size * self.strategy.cp_size
        if self.strategy.zero_state >= 2:
            self._model_info.dense_grad_bytes /= optimizer_group_size
        if self.strategy.zero_state >= 3:
            self._model_info.dense_weight_bytes /= optimizer_group_size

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
                layernorm_function_contract(
                    self.input_info.tensors[0],
                    norm_size=self.norm_size,
                    dtype=self.strategy.dtype,
                    use_fused_norm=self.use_fused_norm,
                    activation_input_already_saved=self.activation_input_already_saved(),
                ),
            )
            return
        weight_size = self.norm_size * self.element_size
        input_size = self.micro_hidden_state_size * self.element_size
        output_size = self.micro_output_grad_size * self.element_size
        rstd_size = self.micro_hidden_state_size / self.norm_size * self.element_size
        if self.use_fused_norm:
            # FWD
            self._compute_info.fwd_accessed_mem = input_size + weight_size + output_size
            # 3 kernels (dx grad, dw partial grad, dw reduce-sum)
            # BWD gamma
            self._compute_info.bwd_grad_w_accessed_mem = (
                input_size + weight_size + weight_size
            )
            # BWD act
            self._compute_info.bwd_grad_act_accessed_mem = (
                input_size + weight_size + output_size + rstd_size
            )
        else:
            weight_size = self.norm_size * self.element_size
            input_fp32_size = (
                self.micro_hidden_state_size * self.dtype_to_element_size["fp32"]
            )
            output_fp32_size = input_fp32_size
            # FWD: to fp32 -> power_2 -> mean -> rsqrt -> mul -> to weight dtype -> mul
            if self.element_size != "fp32":
                # to fp32
                self._compute_info.fwd_accessed_mem += input_size + input_fp32_size
                self._compute_info.fwd_accessed_mem += output_fp32_size + output_size
            self._compute_info.fwd_accessed_mem += (
                4 * input_fp32_size + 4 * rstd_size + output_size + weight_size
            )
            # BWD
            self._compute_info.bwd_grad_w_accessed_mem = 2 * output_size + weight_size
            if self.element_size != "fp32":
                self._compute_info.bwd_grad_act_accessed_mem += (
                    output_size + output_fp32_size
                )
                self._compute_info.bwd_grad_act_accessed_mem += (
                    input_size + input_fp32_size
                )
            self._compute_info.bwd_grad_act_accessed_mem += (
                11 * input_fp32_size + 5 * rstd_size + input_size + weight_size
            )
        # Recompute
        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )

    def _comp_cost_info(self):
        _compute_leaf_cost_info(self)

    def extra_repr(self) -> str:
        repr_info = (
            f"norm_size={self.norm_size},"
            f"norm_type={self.norm_type},"
            f"use_fused_norm={self.use_fused_norm},"
            f"enable_recompute={self.enable_recompute}"
        )
        return repr_info
