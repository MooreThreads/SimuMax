"""FP8 runtime leaf modules."""

from copy import deepcopy

from simumax.core.module_base import MetaModule
from simumax.core.tensor import Float8Tensor
from simumax.core.tensor_cost import (
    apply_function_contract_activation as _apply_function_contract_activation,
    apply_function_contract_compute as _apply_function_contract_compute,
    float8_quantizer_function_contract,
    tensor_cost_modeling_enabled,
)
from simumax.core.transformer.tensor_shape_helpers import (
    map_tensor_info as _map_tensor_info,
)


class Float8Quantizer(MetaModule):
    def __init__(
        self,
        enable_recompute,
        strategy,
        system,
        specific_name="",
        parent_module=None,
    ):
        super().__init__(strategy, system, specific_name, parent_module)
        self.enable_recompute = enable_recompute
        self.cache_outputs = False
        self.enable_forward_runtime()

    def _output_info(self, hidden_states):
        return _map_tensor_info(
            hidden_states,
            map_fn=lambda tensor: Float8Tensor(deepcopy(tensor.shape)),
        )

    def forward(self, hidden_states):
        self._record_default_runtime_leaf_atom()
        return self._output_info(hidden_states)

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_activation(
                self,
                float8_quantizer_function_contract(
                    self.input_info,
                    input_dtype=self.strategy.dtype,
                ),
            )
            return
        self._act_info.activation_mem_cache = 0.0
        self._act_info.fwd_peak_mem_no_cache = (
            self.all_input_element_num() + self.all_output_element_num()
        )
        self._act_info.bwd_peak_mem_no_cache = 0.0

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            _apply_function_contract_compute(
                self,
                float8_quantizer_function_contract(
                    self.input_info,
                    input_dtype=self.strategy.dtype,
                ),
            )
            return
        self._compute_info.fwd_accessed_mem = (
            self.all_input_element_num() + self.all_output_element_num()
        )
        self._compute_info.bwd_grad_act_accessed_mem = 0
        self._compute_info.bwd_grad_w_accessed_mem = 0
        self._compute_info.recompute_accessed_mem = 0

    def extra_repr(self):
        return f"enable_recompute={self.enable_recompute}"


__all__ = ["Float8Quantizer"]
