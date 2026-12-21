from functools import partial

from simumax.core import optimizer_state
from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.linear_base import GroupLinearBase
from simumax.core.module_info_aggregation import (
    compute_leaf_cost_info as _compute_leaf_cost_info,
)
from simumax.core.nn import ModuleList
from simumax.core.tensor import TensorSize
from simumax.core.tensor_cost import (
    apply_function_contract_activation as _apply_function_contract_activation,
    apply_function_contract_compute as _apply_function_contract_compute,
    grouped_linear_function_contract,
    tensor_cost_modeling_enabled,
)
from simumax.core.transformer.linear_runtime import LinearCol
from simumax.core.transformer.tensor_shape_helpers import (
    as_input_output_info as _shape_input_output_info,
    legacy_input_output_info as _legacy_input_output_info,
    as_tensor as _as_tensor,
    cat_tensor_sizes as _cat_tensor_sizes,
    shape_only_squeeze as _shape_only_squeeze,
    shape_only_unsqueeze as _shape_only_unsqueeze,
)


_as_input_output_info = partial(
    _legacy_input_output_info,
    error_prefix="MoE modules expect TensorSize or InputOutputInfo inputs",
)


def _serial_group_linear_forward(module, hidden_states, *extra_tensors):
    input_info = _as_input_output_info(hidden_states, *extra_tensors)
    inputs = input_info.tensors[0].chunk(module.local_expert_num, dim=0)
    outputs = []
    for i, input_tensor in enumerate(inputs):
        linear = module.expert_linears[i]
        x = _shape_only_unsqueeze(input_tensor, 0)
        x = linear(x)
        outputs.append(_shape_only_squeeze(_as_tensor(x), 0))
    return _cat_tensor_sizes(outputs, dim=0)


class GroupLinearCol(GroupLinearBase):
    """Multi Expert Linear Layer, Suport column parallelism"""

    def __init__(
        self,
        layer_idx,
        input_size: int,
        output_size: int,
        local_expert_num: int,
        use_bias: bool,
        enable_recompute: bool,
        mode:str,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
    ) -> None:
        super().__init__(local_expert_num, input_size, output_size, strategy, system)
        assert mode in ['parallel', 'serial']
        assert output_size % self.strategy.etp_size == 0
        self.layer_idx = layer_idx
        self.local_expert_num = local_expert_num
        self.input_size = input_size
        self.output_size = output_size // self.strategy.etp_size
        self.use_bias = use_bias  # for now unless
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        self.enable_recompute = enable_recompute
        self.mode = mode
        if self.strategy.fp8:
            self.w_dtype = "fp8"
            self.a_dtype = "fp8"
        else:
            self.w_dtype = self.strategy.dtype
            self.a_dtype = self.strategy.dtype

        self.w_element_size = self.dtype_to_element_size[self.w_dtype]
        self.a_element_size = self.dtype_to_element_size[self.a_dtype]

        if mode == "serial":
            expert_linears = []
            for i in range(self.local_expert_num):
                linear = LinearCol(
                    layer_idx=layer_idx,
                    input_size=input_size,
                    output_size=output_size,
                    use_bias=use_bias,
                    enable_recompute=enable_recompute,
                    strategy=strategy,
                    system=system,
                )
                setattr(self, f"linear_{i}", linear)
                expert_linears.append(linear)
            self.expert_linears = ModuleList(expert_linears)

    def forward(self, hidden_states, *extra_tensors):
        if self.mode == "parallel":
            self._record_default_runtime_leaf_atom()
            return self._output_info(hidden_states, *extra_tensors)

        return _serial_group_linear_forward(self, hidden_states, *extra_tensors)

    @property
    def micro_input_tensor(self):
        assert self.input_info is not None, "Please set input info"
        # [ep_size * local_expert_num, H]
        token_num = self.input_info.tensors[0].size(0)
        hidden_size = self.input_info.tensors[0].size(1)
        return TensorSize(shape = [token_num, hidden_size], dtype=self.input_info.tensors[0].dtype)

    @property
    def micro_hidden_state_size(self):
        assert self.input_info is not None, "Please set input info"
        # [ep_size * local_expert_num, H]
        # token_num = self.input_info.tensors[1].size(0)
        # hidden_size = self.input_info.tensors[1].size(1)
        token_num = self.input_info.tensors[0].size(0)
        hidden_size = self.input_info.tensors[0].size(1)
        # if self.strategy.enable_sequence_parallel:
        #     hidden_size *= self.strategy.etp_size
        return token_num * hidden_size

    @property
    def micro_output_grad_size(self):
        # [B, S, H]
        token_num = self.output_info_.tensors[0].size(0)
        return token_num * self.output_size

    def _output_info(self, hidden_states, *extra_tensors):
        input_info = _as_input_output_info(hidden_states, *extra_tensors)
        token_num = input_info.tensors[0].size(0)
        origin_input_info = input_info.tensors[1:]
        return _shape_input_output_info(
            TensorSize(shape=(token_num, self.output_size)),
            origin_input_info,
        )

    def _pre_op(self):
        hidden_size = self.input_info.tensors[0].size(1)
        assert self.input_size == hidden_size

    def _comp_leaf_intra_net_info(self):
        # tp comm is in Permuation
        pass

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            grad_size = (
                self.local_expert_num
                * self.input_size
                * self.output_size
                * self.dtype_to_element_size["fp32"]
            )
            input_size = self.micro_hidden_state_size * self.a_element_size
            _apply_function_contract_activation(
                self,
                grouped_linear_function_contract(
                    self.input_info.tensors[0],
                    output_shape=self.output_info_.tensors[0].shape,
                    input_size=self.input_size,
                    output_size=self.output_size,
                    local_expert_num=self.local_expert_num,
                    weight_dtype=self.w_dtype,
                    activation_dtype=self.a_dtype,
                    output_dtype=self.strategy.dtype,
                    use_fused_grad_accumulation=self.strategy.use_fused_grad_accumulation,
                    use_accm_weight=self.strategy.use_accm_weight,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    offload_inputs=self.offload_inputs,
                    bwd_extra_peak_mem=(grad_size if self.strategy.fp8 else 0)
                    + (input_size if self.offload_inputs else 0),
                ),
            )
            return

        self._act_info.activation_mem_cache = (
            self.micro_hidden_state_size * self.a_element_size # fp8
        )
        if self.activation_input_already_saved() or self.offload_inputs:
            self._act_info.activation_mem_cache = 0
        weight_size = (
            self.local_expert_num
            * self.input_size
            * self.output_size
            * self.w_element_size # fp8
        )
        grad_size = (
            self.local_expert_num
            * self.input_size
            * self.output_size
            * self.dtype_to_element_size['fp32'] # fp8
        )
        input_size = self.micro_hidden_state_size * self.a_element_size # fp8
        output_size = self.micro_output_grad_size * self.element_size   # bf16
        self._act_info.fwd_peak_mem_no_cache = input_size + output_size + (0 if self.strategy.use_accm_weight else weight_size)
        self._act_info.bwd_peak_mem_no_cache = input_size + output_size + (grad_size if self.strategy.fp8 else 0) + (input_size if self.offload_inputs else 0)

    def _comp_leaf_model_info_impl(self):
        weight_numel = self.local_expert_num * self.input_size * self.output_size
        self._model_info.moe_weight_numel = weight_numel * self.strategy.ep_size * self.strategy.etp_size # Statistics the parameters of all etp ranks and ep ranks
        self._model_info.moe_weight_bytes = weight_numel * self.w_element_size # fp8
        self._model_info.moe_grad_bytes = weight_numel * self.main_grad_element_size
        self._model_info.moe_state_bytes = optimizer_state.leaf_state_bytes(
            self,
            [self.input_size * self.output_size] * self.local_expert_num,
            is_expert=True,
            matrix_shape=(self.output_size, self.input_size),
        )
        optimizer_group_size = self.strategy.edp_size
        if self.strategy.zero_state >= 2:
            self._model_info.moe_grad_bytes /= optimizer_group_size
        if self.strategy.zero_state >= 3:
            self._model_info.moe_weight_bytes /= optimizer_group_size
        self._record_te_dummy_wgrad_shape(grouped_linear=True)

    def _comp_leaf_flops_info(self):
        token_num = self.input_info.tensors[0].size(0)
        base_flops = 2 * token_num * self.input_size * self.output_size
        self._compute_info.fwd_flops = base_flops
        self._compute_info.recompute_flops = (
            self._compute_info.fwd_flops if self.enable_recompute else 0
        )
        self._compute_info.bwd_grad_act_flops = base_flops
        self._compute_info.bwd_grad_w_flops = base_flops

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            grad_size = (
                self.local_expert_num
                * self.input_size
                * self.output_size
                * self.dtype_to_element_size["fp32"]
            )
            input_size = self.micro_hidden_state_size * self.a_element_size
            _apply_function_contract_compute(
                self,
                grouped_linear_function_contract(
                    self.input_info.tensors[0],
                    output_shape=self.output_info_.tensors[0].shape,
                    input_size=self.input_size,
                    output_size=self.output_size,
                    local_expert_num=self.local_expert_num,
                    weight_dtype=self.w_dtype,
                    activation_dtype=self.a_dtype,
                    output_dtype=self.strategy.dtype,
                    use_fused_grad_accumulation=self.strategy.use_fused_grad_accumulation,
                    use_accm_weight=self.strategy.use_accm_weight,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    offload_inputs=self.offload_inputs,
                    bwd_extra_peak_mem=(grad_size if self.strategy.fp8 else 0)
                    + (input_size if self.offload_inputs else 0),
                ),
            )
            return
        weight_size = (
            self.input_size
            * self.output_size
            * self.w_element_size  # fp8
            * self.local_expert_num
        )
        input_size = self.micro_hidden_state_size * self.a_element_size # fp8
        output_size = self.micro_output_grad_size * self.element_size # bf16

        self._compute_info.fwd_accessed_mem = input_size + weight_size + output_size
        self._compute_info.bwd_grad_act_accessed_mem = (
            weight_size + output_size + input_size
        )
        main_grad_size = self.input_size * self.output_size * 4 # fp32
        self._compute_info.bwd_grad_w_accessed_mem = (
            output_size + input_size + weight_size + (main_grad_size if self.strategy.use_fused_grad_accumulation else 0)
        )

        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )

    def _comp_cost_info(self):
        matmul_op = "fp8_group_matmul" if self.strategy.fp8 else "group_matmul"
        _compute_leaf_cost_info(self, fwd_op=matmul_op)


    def extra_repr(self) -> str:
        repr_info = (
            f"input_size={self.input_size},"
            f"output_size={self.output_size},"
            f"local_expert_num={self.local_expert_num},"
            f"use_bias={self.use_bias}"
        )
        return repr_info


class GroupLinearRow(GroupLinearBase):
    """Multi Expert Linear Layer, Suport row parallelism"""

    def __init__(
        self,
        layer_idx,
        input_size: int,
        output_size: int,
        local_expert_num: int,
        use_bias: bool,
        enable_recompute: bool,
        mode:str,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
    ) -> None:
        super().__init__(local_expert_num, input_size, output_size, strategy, system)
        assert mode in ['parallel', 'serial']
        assert input_size % self.strategy.etp_size == 0
        self.layer_idx = layer_idx
        self.local_expert_num = local_expert_num
        self.input_size = input_size // self.strategy.etp_size
        self.output_size = output_size
        self.use_bias = use_bias
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        self.enable_recompute = enable_recompute
        self.mode = mode
        if self.strategy.fp8:
            self.w_dtype = "fp8"
            self.a_dtype = "fp8"
        else:
            self.w_dtype = self.strategy.dtype
            self.a_dtype = self.strategy.dtype

        self.w_element_size = self.dtype_to_element_size[self.w_dtype]
        self.a_element_size = self.dtype_to_element_size[self.a_dtype]

        if mode == "serial":
            expert_linears = []
            for i in range(self.local_expert_num):
                linear = LinearCol(
                    layer_idx=layer_idx,
                    input_size=input_size,
                    output_size=output_size,
                    use_bias=use_bias,
                    enable_recompute=enable_recompute,
                    strategy=strategy,
                    system=system,
                )
                setattr(self, f"linear_{i}", linear)
                expert_linears.append(linear)
            self.expert_linears = ModuleList(expert_linears)

    def forward(self, hidden_states, *extra_tensors):
        if self.mode == "parallel":
            self._record_default_runtime_leaf_atom()
            return self._output_info(hidden_states, *extra_tensors)

        return _serial_group_linear_forward(self, hidden_states, *extra_tensors)

    @property
    def micro_input_tensor(self):
        assert self.input_info is not None, "Please set input info"
        # [ep_size * local_expert_num, H]
        token_num = self.input_info.tensors[0].size(0)
        hidden_size = self.input_info.tensors[0].size(1)
        return TensorSize(shape = [token_num, hidden_size], dtype=self.input_info.tensors[0].dtype)

    @property
    def micro_hidden_state_size(self):
        assert self.input_info is not None, "Please set input info"
        # [ep_size * local_expert_num, H]
        token_num = self.input_info.tensors[0].size(0)
        hidden_size = self.input_info.tensors[0].size(1)
        return token_num * hidden_size

    @property
    def micro_output_grad_size(self):
        # [B, S, H]
        token_num = self.output_info_.tensors[0].size(0)
        hidden_size = self.output_info_.tensors[0].size(1)
        # hidden_size = self.output_info.tensors[0].size(2)
        return token_num * hidden_size

    def _output_info(self, hidden_states, *extra_tensors):
        input_info = _as_input_output_info(hidden_states, *extra_tensors)
        token_num = input_info.tensors[0].size(0)
        origin_input_info = input_info.tensors[1:]
        return _shape_input_output_info(
            TensorSize(shape=(token_num, self.output_size)),
            origin_input_info,
        )

    def _pre_op(self):
        hidden_size = self.input_info.tensors[0].size(1)
        assert self.input_size == hidden_size, f"input_size {self.input_size} != hidden_size {hidden_size}"

    def _comp_leaf_intra_net_info(self):
        # tp comm is in UnPermuation
        pass

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            grad_size = (
                self.input_size
                * self.output_size
                * self.local_expert_num
                * self.dtype_to_element_size["fp32"]
            )
            _apply_function_contract_activation(
                self,
                grouped_linear_function_contract(
                    self.input_info.tensors[0],
                    output_shape=self.output_info_.tensors[0].shape,
                    input_size=self.input_size,
                    output_size=self.output_size,
                    local_expert_num=self.local_expert_num,
                    weight_dtype=self.w_dtype,
                    activation_dtype=self.a_dtype,
                    output_dtype=self.strategy.dtype,
                    use_fused_grad_accumulation=self.strategy.use_fused_grad_accumulation,
                    use_accm_weight=self.strategy.use_accm_weight,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    bwd_extra_peak_mem=grad_size if self.strategy.fp8 else 0,
                ),
            )
            return
        self._act_info.activation_mem_cache = (
            self.micro_hidden_state_size * self.a_element_size # fp8
        )
        if self.activation_input_already_saved():
            self._act_info.activation_mem_cache = 0
        weight_size = (
            self.input_size
            * self.output_size
            * self.local_expert_num
            * self.w_element_size # fp8
        )
        grad_size =  (
            self.input_size
            * self.output_size
            * self.local_expert_num
            * self.dtype_to_element_size['fp32'] # fp8
        )
        input_size = self.micro_hidden_state_size * self.a_element_size # fp8
        output_size = self.micro_output_grad_size * self.element_size # bf16
        self._act_info.fwd_peak_mem_no_cache = input_size + output_size + (0 if self.strategy.use_accm_weight else weight_size)
        self._act_info.bwd_peak_mem_no_cache = input_size + output_size +  (grad_size if self.strategy.fp8 else 0)

    def _comp_leaf_model_info_impl(self):
        weight_numel = self.input_size * self.output_size * self.local_expert_num
        self._model_info.moe_weight_numel = weight_numel * self.strategy.ep_size * self.strategy.etp_size # Statistics the parameters of all etp ranks and ep ranks
        self._model_info.moe_weight_bytes = weight_numel * self.w_element_size # fp8
        self._model_info.moe_grad_bytes = weight_numel * self.main_grad_element_size
        self._model_info.moe_state_bytes = optimizer_state.leaf_state_bytes(
            self,
            [self.input_size * self.output_size] * self.local_expert_num,
            is_expert=True,
            matrix_shape=(self.output_size, self.input_size),
        )
        optimizer_group_size = self.strategy.edp_size
        if self.strategy.zero_state >= 2:
            self._model_info.moe_grad_bytes /= optimizer_group_size
        if self.strategy.zero_state >= 3:
            self._model_info.moe_weight_bytes /= optimizer_group_size
        self._record_te_dummy_wgrad_shape(grouped_linear=True)

    def _comp_leaf_flops_info(self):
        token_num = self.input_info.tensors[0].size(0)
        base_flops = 2 * token_num * self.input_size * self.output_size
        self._compute_info.fwd_flops = base_flops
        self._compute_info.recompute_flops = (
            self._compute_info.fwd_flops if self.enable_recompute else 0
        )
        self._compute_info.bwd_grad_act_flops = base_flops
        self._compute_info.bwd_grad_w_flops = base_flops

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            grad_size = (
                self.input_size
                * self.output_size
                * self.local_expert_num
                * self.dtype_to_element_size["fp32"]
            )
            _apply_function_contract_compute(
                self,
                grouped_linear_function_contract(
                    self.input_info.tensors[0],
                    output_shape=self.output_info_.tensors[0].shape,
                    input_size=self.input_size,
                    output_size=self.output_size,
                    local_expert_num=self.local_expert_num,
                    weight_dtype=self.w_dtype,
                    activation_dtype=self.a_dtype,
                    output_dtype=self.strategy.dtype,
                    use_fused_grad_accumulation=self.strategy.use_fused_grad_accumulation,
                    use_accm_weight=self.strategy.use_accm_weight,
                    activation_input_already_saved=self.activation_input_already_saved(),
                    bwd_extra_peak_mem=grad_size if self.strategy.fp8 else 0,
                ),
            )
            return
        weight_size = (
            self.input_size
            * self.output_size
            * self.w_element_size # fp8
            * self.local_expert_num
        )
        input_size = self.micro_hidden_state_size * self.a_element_size  # fp8
        output_size = self.micro_output_grad_size * self.element_size   # bf16

        self._compute_info.fwd_accessed_mem = input_size + weight_size + output_size
        self._compute_info.bwd_grad_act_accessed_mem = (
            weight_size + output_size + input_size
        )
        main_grad_size = self.input_size * self.output_size * 4 # fp32
        self._compute_info.bwd_grad_w_accessed_mem = (
            output_size + input_size + weight_size + (main_grad_size if self.strategy.use_fused_grad_accumulation else 0)
        )

        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )

    def _comp_cost_info(self):
        matmul_op = "fp8_group_matmul" if self.strategy.fp8 else "group_matmul"
        _compute_leaf_cost_info(self, fwd_op=matmul_op)

    def extra_repr(self) -> str:
        repr_info = (
            f"input_size={self.input_size},"
            f"output_size={self.output_size},"
            f"local_expert_num={self.local_expert_num},"
            f"use_bias={self.use_bias}"
        )
        return repr_info
