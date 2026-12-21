"""Activation leaf modules used by transformer composites."""

from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.module_base import MetaModule
from simumax.core.module_info_aggregation import (
    compute_leaf_cost_info as _compute_leaf_cost_info,
)
from simumax.core.tensor_cost import (
    apply_function_contract_activation as _apply_function_contract_activation,
    apply_function_contract_compute as _apply_function_contract_compute,
    gelu_function_contract,
    swiglu_function_contract,
    tensor_cost_modeling_enabled,
)
from simumax.core.transformer.tensor_shape_helpers import (
    as_tensor as _as_tensor,
    clone_tensor_info as _clone_tensor_info,
)


class Swiglu(MetaModule):
    """Activation function Swish-Gated Linear Unit"""

    def __init__(
        self,
        is_fused: bool,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
        is_weighted_silu: bool = False,
    ) -> None:
        super().__init__(strategy, system)
        self.is_fused = is_fused
        self.enable_recompute = enable_recompute
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        self.is_weighted_silu = is_weighted_silu
        self.enable_forward_runtime()

    @property
    def micro_hidden_state_size(self):
        assert self.input_info is not None, "Please set input info"
        # [B, S, H] or [S, H]
        input_numel = self.input_info.tensors[0].numel()
        return input_numel

    @property
    def micro_output_grad_size(self):
        # [B, S, H]
        input_numel = self.output_info_.tensors[0].numel()
        return input_numel

    def checkpoint_input_cache_mem(self):
        if not self.is_weighted_silu:
            return super().checkpoint_input_cache_mem()
        assert self.input_info is not None, "Please set input info"
        return self.input_info.tensors[0].get_memory_size()

    def _output_tensor(self, hidden_states):
        tensor = _as_tensor(hidden_states)
        hidden_size = tensor.size(-1)
        assert hidden_size % 2 == 0, "hidden size should be even"
        return tensor.new_with_dim(-1, hidden_size // 2)

    def forward(self, hidden_states, weighted_probs=None):
        self._record_default_runtime_leaf_atom()
        return self._output_tensor(hidden_states)

    def _pre_op(self):
        self._act_info.checkpoint_mem = self.micro_hidden_state_size * self.element_size

    def _comp_leaf_intra_net_info(self):
        pass

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            weighted_probs_tensor = self.input_info.tensors[1] if self.is_weighted_silu else None
            _apply_function_contract_activation(
                self,
                swiglu_function_contract(
                    self.input_info.tensors[0],
                    dtype=self.strategy.dtype,
                    is_fused=self.is_fused,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    weighted_probs_tensor=weighted_probs_tensor,
                ),
            )
            return
        input_size = self.micro_hidden_state_size * self.element_size
        output_size = self.micro_output_grad_size * self.element_size
        # silu cache 1, mul cache 2
        if self.is_fused:
            self._act_info.activation_mem_cache = 2 * output_size
        else:
            self._act_info.activation_mem_cache = 3 * output_size
        if self.activation_input_already_saved():
            self._act_info.activation_mem_cache -= 2 * output_size
        self._act_info.fwd_peak_mem_no_cache = input_size + output_size
        self._act_info.bwd_peak_mem_no_cache = input_size + output_size

        if self.is_weighted_silu:
            probs_mem = self.input_info.tensors[1].mem_size
            # probs are cached in the Permutation
            self._act_info.fwd_peak_mem_no_cache += probs_mem
            self._act_info.bwd_peak_mem_no_cache += probs_mem

    def _comp_leaf_model_info_impl(self):
        self._model_info.dense_weight_bytes = 0
        self._model_info.dense_grad_bytes = 0
        self._model_info.dense_state_bytes = 0

    def _comp_leaf_flops_info(self):
        # ignore memory bound kernel flops for now
        self._compute_info.fwd_flops = 0
        self._compute_info.recompute_flops = 0
        self._compute_info.bwd_grad_act_flops = 0
        self._compute_info.bwd_grad_w_flops = 0

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            weighted_probs_tensor = self.input_info.tensors[1] if self.is_weighted_silu else None
            _apply_function_contract_compute(
                self,
                swiglu_function_contract(
                    self.input_info.tensors[0],
                    dtype=self.strategy.dtype,
                    is_fused=self.is_fused,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    weighted_probs_tensor=weighted_probs_tensor,
                ),
            )
            return
        input_size = self.micro_hidden_state_size * self.element_size
        output_size = self.micro_output_grad_size * self.element_size
        if self.is_fused:
            self._compute_info.fwd_accessed_mem = input_size + output_size
            self._compute_info.bwd_grad_act_accessed_mem = input_size + output_size
            self._compute_info.bwd_grad_w_accessed_mem = 0
        else:
            self._compute_info.fwd_accessed_mem = (
                2 * output_size + 3 * output_size
            )  # silu 2, mul 3
            self._compute_info.bwd_grad_act_accessed_mem = (
                2 * output_size + 2 * 3 * output_size
            )
            self._compute_info.bwd_grad_w_accessed_mem = 0

        if self.is_weighted_silu:
            probs_mem = self.input_info.tensors[1].mem_size
            self._compute_info.fwd_accessed_mem += probs_mem
            self._compute_info.bwd_grad_act_accessed_mem += probs_mem

        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )

    def _comp_cost_info(self):
        _compute_leaf_cost_info(self)

    def extra_repr(self) -> str:
        repr_info = f"is_fused={self.is_fused},enable_recompute={self.enable_recompute}"
        return repr_info


class Gelu(MetaModule):
    """Activation function Gelu"""

    def __init__(
        self,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
    ) -> None:
        super().__init__(strategy, system)
        self.enable_recompute = enable_recompute
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)

        self.enable_forward_runtime()

    @property
    def micro_hidden_state_size(self):
        assert self.input_info is not None, "Please set input info"
        # [B, S, H] or [B * S, H]
        input_numel = self.input_info.tensors[0].numel()
        return input_numel

    @property
    def micro_output_grad_size(self):
        # [B, S, H]
        input_numel = self.input_info.tensors[0].numel()
        return input_numel

    def _output_info(self, hidden_states, *extra_tensors):
        return _clone_tensor_info(hidden_states, *extra_tensors)

    def forward(self, hidden_states, *extra_tensors):
        self._record_default_runtime_leaf_atom()
        return self._output_info(hidden_states, *extra_tensors)

    def _pre_op(self):
        self._act_info.checkpoint_mem = self.micro_hidden_state_size * self.element_size

    def _comp_leaf_intra_net_info(self):
        pass

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_activation(
                self,
                gelu_function_contract(
                    self.input_info.tensors[0],
                    dtype=self.strategy.dtype,
                    activation_input_already_saved=self.activation_input_already_saved(),
                ),
            )
            return
        input_size = self.micro_hidden_state_size * self.element_size
        output_size = self.micro_output_grad_size * self.element_size
        # silu cache input, mul cache input1 and input2
        self._act_info.activation_mem_cache = 3 * output_size
        if self.activation_input_already_saved():
            self._act_info.activation_mem_cache -= input_size

        self._act_info.fwd_peak_mem_no_cache = input_size + output_size
        self._act_info.bwd_peak_mem_no_cache = input_size + output_size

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
                gelu_function_contract(
                    self.input_info.tensors[0],
                    dtype=self.strategy.dtype,
                    activation_input_already_saved=self.activation_input_already_saved(),
                ),
            )
            return
        input_size = self.micro_hidden_state_size * self.element_size

        self._compute_info.fwd_accessed_mem = 2 * input_size
        self._compute_info.bwd_grad_act_accessed_mem = 2 * input_size
        self._compute_info.bwd_grad_w_accessed_mem = 0

        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )

    def _comp_cost_info(self):
        _compute_leaf_cost_info(self)

    def extra_repr(self) -> str:
        repr_info = f"enable_recompute={self.enable_recompute}"
        return repr_info
