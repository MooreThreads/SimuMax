"""Tensor-parallel linear leaf modules used by transformer composites."""

from simumax.core import optimizer_state
import simumax.core.distributed as distributed
import simumax.core.tensor_parallel as tensor_parallel
from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.linear_base import LinearBase
from simumax.core.module_info_aggregation import (
    compute_leaf_cost_info as _compute_leaf_cost_info,
)
from simumax.core.tensor import TensorSize
from simumax.core.tensor_cost import (
    apply_function_contract_activation as _apply_function_contract_activation,
    apply_function_contract_compute as _apply_function_contract_compute,
    linear_function_contract,
    tensor_cost_modeling_enabled,
)
from simumax.core.transformer.tensor_shape_helpers import as_tensor as _as_tensor
from simumax.core.tp_overlap_runtime import (
    apply_tp_linear_col_overlap_cost_info as _apply_tp_linear_col_overlap_cost_info,
    apply_tp_linear_row_overlap_cost_info as _apply_tp_linear_row_overlap_cost_info,
    linear_module_overlap_schedule as _linear_module_overlap_schedule,
    tp_module_overlap_enabled as _tp_module_overlap_enabled,
)


class LinearCol(LinearBase):
    """Support for column parallel linear layer"""

    def __init__(
        self,
        layer_idx,
        input_size: int,
        output_size: int,
        use_bias: bool,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
        enable_fp8: bool = True,
        disable_tensor_parallel=False,
        tp_overlap_impl: str = "te",
        specific_name="ColumnParallelLinear",
    ) -> None:
        super().__init__(input_size, output_size, strategy, system, specific_name)
        if tp_overlap_impl not in ("te", "megatron_native"):
            raise ValueError(f"unsupported TP overlap impl: {tp_overlap_impl}")
        self.tp_overlap_impl = tp_overlap_impl
        assert output_size % self.strategy.tp_size == 0
        self.layer_idx = layer_idx
        self.input_size = input_size
        self.output_size = (
            output_size
            if disable_tensor_parallel
            else output_size // self.strategy.tp_size
        )
        self.use_bias = use_bias  # FIXME(for now unless)
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        self.enable_recompute = enable_recompute
        if self.strategy.fp8 and enable_fp8:
            self.w_dtype = "fp8"
            self.a_dtype = "fp8"
        else:
            self.w_dtype = self.strategy.dtype
            self.a_dtype = self.strategy.dtype

        self.w_element_size = self.dtype_to_element_size[self.w_dtype]
        self.a_element_size = self.dtype_to_element_size[self.a_dtype]
        self.enable_forward_runtime()
        self.configure_runtime_leaf_atom(name="Linear")

    def _linear_col_tp_comm_cost(self, op_name):
        comm_size = (
            self.micro_hidden_state_size
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        return tensor_parallel.tp_net_op_time(
            self.system,
            self.strategy,
            op_name,
            comm_size,
        )

    def _output_tensor(self, hidden_states):
        hidden_states = _as_tensor(hidden_states)
        batch_size = hidden_states.size(0)
        seq_len = hidden_states.size(1)
        if self.strategy.enable_sequence_parallel:
            seq_len *= self.strategy.tp_size
        return TensorSize(shape=(batch_size, seq_len, self.output_size))

    def forward(self, hidden_states):
        output_tensor = self._output_tensor(hidden_states)
        if _linear_module_overlap_schedule(
            self.strategy,
            self.tp_overlap_impl,
            self.__class__.__name__,
        ):
            return output_tensor

        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            cost = self._linear_col_tp_comm_cost("all_gather")
            distributed.all_gather_into_tensor(
                output_tensor,
                _as_tensor(hidden_states),
                group="tp",
                fwd_cost=cost,
                bwd_cost=cost,
                model_info_name=self.__class__.__name__,
                layer_idx=self.layer_idx,
            )
        elif self.strategy.tp_size > 1:
            cost = self._linear_col_tp_comm_cost("all_reduce")
            tensor_parallel.copy_to_tensor_model_parallel_region(
                _as_tensor(hidden_states),
                tp_size=self.strategy.tp_size,
                bwd_cost=cost,
                model_info_name=self.__class__.__name__,
                layer_idx=self.layer_idx,
            )

        self._record_default_runtime_leaf_atom()

        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            cost = self._linear_col_tp_comm_cost("all_gather")
            tensor_parallel.gather_from_sequence_parallel_region_backward(
                output_tensor,
                tp_size=self.strategy.tp_size,
                bwd_cost=cost,
                model_info_name=self.__class__.__name__,
                layer_idx=self.layer_idx,
            )
        return output_tensor

    @property
    def micro_input_tensor(self):
        """
        full activation size
        """
        assert self.input_info is not None, "Please set input info"
        # [B, S, H]
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        if self.strategy.enable_sequence_parallel:
            # collect the full sequence data by all-gather
            seq_len *= self.strategy.tp_size
        return TensorSize(
            shape=[batch_size, seq_len, hidden_size],
            dtype=self.input_info.tensors[0].dtype,
        )

    @property
    def micro_hidden_state_size(self):
        """
        full activation size
        """
        assert self.input_info is not None, "Please set input info"
        # [B, S, H]
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        if self.strategy.enable_sequence_parallel:
            # collect the full sequence data by all-gather
            seq_len *= self.strategy.tp_size
        return batch_size * seq_len * hidden_size

    @property
    def micro_output_grad_size(self):
        # [B, S, H]
        batch_size = self.output_info_.tensors[0].size(0)
        seq_len = self.output_info_.tensors[0].size(1)
        return batch_size * seq_len * self.output_size

    def _pre_op(self):
        hidden_size = self.input_info.tensors[0].size(2)
        assert self.input_size == hidden_size

    def _comp_leaf_intra_net_info(self):
        # all-gather + matmul(fwd)
        # 1.FWD
        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            # Gather the hidden states of the full sequence from all tp ranks.
            comm_size = (
                self.micro_hidden_state_size
                * self.dtype_to_element_size[self.strategy.dtype]
            )
            self._cost_info.fwd_net_time += tensor_parallel.tp_net_op_time(
                self.system,
                self.strategy,
                "all_gather",
                comm_size,
                comm_stage="LinearCol_FWD_SP",
            )
        else:
            # identity operation
            pass

        # 2.Recompute
        if self.enable_recompute:
            self._cost_info.recompute_net_time = self._cost_info.fwd_net_time
        # 3.Bwd act
        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            comm_size = (
                self.micro_hidden_state_size
                * self.dtype_to_element_size[self.strategy.dtype]
            )
            self._cost_info.bwd_grad_act_net_time += tensor_parallel.tp_net_op_time(
                self.system,
                self.strategy,
                "reduce_scatter",
                comm_size,
                comm_stage="LinearCol_BWD_ACT_SP",
            )
        elif self.strategy.tp_size > 1:
            comm_size = (
                self.micro_hidden_state_size
                * self.dtype_to_element_size[self.strategy.dtype]
            )
            self._cost_info.bwd_grad_act_net_time += tensor_parallel.tp_net_op_time(
                self.system,
                self.strategy,
                "all_reduce",
                comm_size,
                comm_stage="LinearCol_BWD_ACT_TP",
            )
        # 4.Bwd weight
        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            comm_size = (
                self.micro_hidden_state_size
                * self.dtype_to_element_size[self.strategy.dtype]
            )
            self._cost_info.bwd_grad_w_net_time += tensor_parallel.tp_net_op_time(
                self.system,
                self.strategy,
                "all_gather",
                comm_size,
                comm_stage="LinearCol_BWD_W_SP",
            )

    def _comp_gemm_mem_accessed_size(self):
        weight_size = self.input_size * self.output_size * self.w_element_size
        input_size = self.micro_hidden_state_size * self.a_element_size
        output_size = self.micro_output_grad_size * self.element_size
        return weight_size, input_size, output_size

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            activation_mem_cache = self.micro_hidden_state_size * self.a_element_size
            if self.strategy.enable_sequence_parallel and not self.strategy.fp8:
                activation_mem_cache /= self.strategy.tp_size
            if self.activation_input_already_saved():
                activation_mem_cache = 0
            _apply_function_contract_activation(
                self,
                linear_function_contract(
                    self.micro_input_tensor,
                    input_size=self.input_size,
                    output_size=self.output_size,
                    weight_dtype=self.w_dtype,
                    activation_dtype=self.a_dtype,
                    output_dtype=self.strategy.dtype,
                    use_fused_grad_accumulation=self.strategy.use_fused_grad_accumulation,
                    use_accm_weight=self.strategy.use_accm_weight,
                    include_weight_in_bwd_w=True,
                    activation_mem_cache=activation_mem_cache,
                ),
            )
            self._act_info.bwd_peak_mem_no_cache += self._native_dummy_wgrad_peak_bytes()
            return
        self._act_info.activation_mem_cache = (
            self.micro_hidden_state_size * self.a_element_size
        )
        if self.strategy.enable_sequence_parallel and not self.strategy.fp8:
            self._act_info.activation_mem_cache /= self.strategy.tp_size
        if self.activation_input_already_saved():
            self._act_info.activation_mem_cache = 0
        weight_size, input_size, output_size = self._comp_gemm_mem_accessed_size()

        self._act_info.fwd_peak_mem_no_cache = input_size + output_size + (
            0 if self.strategy.use_accm_weight else weight_size
        )
        self._act_info.bwd_peak_mem_no_cache = input_size + output_size + (
            0 if self.strategy.use_accm_weight else weight_size
        ) + self._native_dummy_wgrad_peak_bytes()

    def _comp_leaf_model_info_impl(self):
        weight_numel = self.input_size * self.output_size
        self._model_info.weight_numel = weight_numel * self.strategy.tp_size
        self._model_info.dense_weight_bytes = weight_numel * self.w_element_size
        self._model_info.dense_grad_bytes = weight_numel * self.main_grad_element_size
        self._model_info.dense_state_bytes = optimizer_state.leaf_state_bytes(
            self,
            [weight_numel],
            is_expert=False,
            is_embedding_or_output=getattr(self, "is_embedding_or_output_parameter", False),
            matrix_shape=(self.output_size, self.input_size),
        )
        optimizer_group_size = self.strategy.dp_size * self.strategy.cp_size
        if self.strategy.zero_state >= 2:
            self._model_info.dense_grad_bytes /= optimizer_group_size
        if self.strategy.zero_state >= 3:
            self._model_info.dense_weight_bytes /= optimizer_group_size
        self._record_te_dummy_wgrad_shape()

    def _comp_leaf_flops_info(self):
        base_flops = 2 * self.micro_hidden_state_size * self.output_size
        self._compute_info.fwd_flops = base_flops
        self._compute_info.recompute_flops = (
            self._compute_info.fwd_flops if self.enable_recompute else 0
        )
        self._compute_info.bwd_grad_act_flops = base_flops
        self._compute_info.bwd_grad_w_flops = base_flops

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            activation_mem_cache = self.micro_hidden_state_size * self.a_element_size
            if self.strategy.enable_sequence_parallel and not self.strategy.fp8:
                activation_mem_cache /= self.strategy.tp_size
            if self.activation_input_already_saved():
                activation_mem_cache = 0
            _apply_function_contract_compute(
                self,
                linear_function_contract(
                    self.micro_input_tensor,
                    input_size=self.input_size,
                    output_size=self.output_size,
                    weight_dtype=self.w_dtype,
                    activation_dtype=self.a_dtype,
                    output_dtype=self.strategy.dtype,
                    use_fused_grad_accumulation=self.strategy.use_fused_grad_accumulation,
                    use_accm_weight=self.strategy.use_accm_weight,
                    include_weight_in_bwd_w=True,
                    activation_mem_cache=activation_mem_cache,
                ),
            )
            return
        weight_size, input_size, output_size = self._comp_gemm_mem_accessed_size()

        self._compute_info.fwd_accessed_mem = input_size + weight_size + output_size
        self._compute_info.bwd_grad_act_accessed_mem = (
            weight_size + output_size + input_size
        )
        main_grad_size = self.input_size * self.output_size * 4
        self._compute_info.bwd_grad_w_accessed_mem = (
            output_size
            + input_size
            + weight_size
            + (main_grad_size if self.strategy.use_fused_grad_accumulation else 0)
        )

        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )

    def _comp_cost_info(self):
        matmul_op = "fp8_matmul" if self.strategy.fp8 else "matmul"
        _compute_leaf_cost_info(self, fwd_op=matmul_op)
        if _tp_module_overlap_enabled(self.strategy, self.tp_overlap_impl):
            _apply_tp_linear_col_overlap_cost_info(self)

    def extra_repr(self):
        repr_info = (
            f"input_size={self.input_size},"
            f"output_size={self.output_size},"
            f"use_bias={self.use_bias},"
            f"enable_recompute={self.enable_recompute}, TP={self.strategy.tp_size}"
        )
        return repr_info


class LinearRow(LinearBase):
    """support row parallel linear layer"""

    def __init__(
        self,
        layer_idx,
        input_size: int,
        output_size: int,
        use_bias: bool,
        enable_recompute: bool,
        strategy: StrategyConfig,
        system: SystemConfig,
        saved_input_owner: str = None,
        tp_overlap_impl: str = "te",
        specific_name="RowParallelLinear",
    ) -> None:
        super().__init__(input_size, output_size, strategy, system, specific_name)
        if tp_overlap_impl not in ("te", "megatron_native"):
            raise ValueError(f"unsupported TP overlap impl: {tp_overlap_impl}")
        self.tp_overlap_impl = tp_overlap_impl
        assert input_size % self.strategy.tp_size == 0
        self.layer_idx = layer_idx
        self.input_size = input_size // self.strategy.tp_size
        self.output_size = output_size
        self.use_bias = use_bias  # FIXME(for now unless)
        self.enable_recompute = enable_recompute
        self.mark_activation_input_already_saved_by_owner(saved_input_owner)
        if self.strategy.fp8:
            self.w_dtype = "fp8"
            self.a_dtype = "fp8"
        else:
            self.w_dtype = self.strategy.dtype
            self.a_dtype = self.strategy.dtype

        self.w_element_size = self.dtype_to_element_size[self.w_dtype]
        self.a_element_size = self.dtype_to_element_size[self.a_dtype]
        self.enable_forward_runtime()
        self.configure_runtime_leaf_atom(name="Linear")

    def _linear_row_tp_comm_cost(self, op_name, output_tensor):
        batch_size = output_tensor.size(0)
        seq_len = output_tensor.size(1)
        hidden_size = output_tensor.size(2)
        if self.strategy.enable_sequence_parallel:
            seq_len *= self.strategy.tp_size
        comm_size = (
            batch_size
            * seq_len
            * hidden_size
            * self.dtype_to_element_size[self.strategy.dtype]
        )
        return tensor_parallel.tp_net_op_time(
            self.system,
            self.strategy,
            op_name,
            comm_size,
        )

    def _output_tensor(self, hidden_states):
        hidden_states = _as_tensor(hidden_states)
        batch_size = hidden_states.size(0)
        seq_len = hidden_states.size(1)
        if self.strategy.enable_sequence_parallel:
            seq_len /= self.strategy.tp_size
        return TensorSize(shape=(batch_size, seq_len, self.output_size))

    def forward(self, hidden_states):
        output_tensor = self._output_tensor(hidden_states)
        if _linear_module_overlap_schedule(
            self.strategy,
            self.tp_overlap_impl,
            self.__class__.__name__,
        ):
            return output_tensor

        self._record_default_runtime_leaf_atom()

        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            cost = self._linear_row_tp_comm_cost("reduce_scatter", output_tensor)
            distributed.reduce_scatter_tensor(
                output_tensor,
                _as_tensor(hidden_states),
                group="tp",
                fwd_cost=cost,
                bwd_cost=cost,
                model_info_name=self.__class__.__name__,
                layer_idx=self.layer_idx,
            )
        elif self.strategy.tp_size > 1:
            cost = self._linear_row_tp_comm_cost("all_reduce", output_tensor)
            distributed.all_reduce(
                output_tensor,
                group="tp",
                fwd_cost=cost,
                bwd_cost=0,
                model_info_name=self.__class__.__name__,
                layer_idx=self.layer_idx,
            )
        return output_tensor

    @property
    def micro_input_tensor(self):
        assert self.input_info is not None, "Please set input info"
        # [B, S, H]
        batch_size = self.input_info.tensors[0].size(0)
        seq_len = self.input_info.tensors[0].size(1)
        hidden_size = self.input_info.tensors[0].size(2)
        return TensorSize(
            shape=[batch_size, seq_len, hidden_size],
            dtype=self.input_info.tensors[0].dtype,
        )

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
        if self.strategy.enable_sequence_parallel:
            seq_len *= self.strategy.tp_size
        return batch_size * seq_len * hidden_size

    def _pre_op(self):
        hidden_size = self.input_info.tensors[0].size(2)
        assert (
            self.input_size == hidden_size
        ), f"input_size: {self.input_size} vs hidden_size: {hidden_size}"
        self._act_info.checkpoint_mem = self.micro_hidden_state_size * self.element_size

    def _comp_leaf_intra_net_info(self):
        # matmul + reduce-scatter/all-reduce
        # 1.FWD
        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            comm_size = (
                self.micro_output_grad_size
                * self.dtype_to_element_size[self.strategy.dtype]
            )
            self._cost_info.fwd_net_time += tensor_parallel.tp_net_op_time(
                self.system,
                self.strategy,
                "reduce_scatter",
                comm_size,
                comm_stage="LinearROW_FWD_SP",
            )
        elif self.strategy.tp_size > 1:
            comm_size = (
                self.micro_output_grad_size
                * self.dtype_to_element_size[self.strategy.dtype]
            )
            self._cost_info.fwd_net_time += tensor_parallel.tp_net_op_time(
                self.system,
                self.strategy,
                "all_reduce",
                comm_size,
                comm_stage="LinearROW_FWD_TP",
            )

        # 2.Recompute
        if self.enable_recompute:
            self._cost_info.recompute_net_time = self._cost_info.fwd_net_time
        # 3.Bwd act and weight
        if self.strategy.enable_sequence_parallel and self.strategy.tp_size > 1:
            comm_size = (
                self.micro_output_grad_size
                * self.dtype_to_element_size[self.strategy.dtype]
            )
            # all gather need for bwd_grad_act and bwd_grad_w, we put it here
            self._cost_info.bwd_grad_act_net_time += tensor_parallel.tp_net_op_time(
                self.system,
                self.strategy,
                "all_gather",
                comm_size,
                comm_stage="LinearROW_BWD_SP",
            )
        else:
            # identity operation
            pass

    def _comp_gemm_mem_accessed_size(self):
        weight_size = self.input_size * self.output_size * self.w_element_size
        input_size = self.micro_hidden_state_size * self.a_element_size
        output_size = self.micro_output_grad_size * self.element_size
        return weight_size, input_size, output_size

    def _comp_leaf_act_info_impl(self):
        if tensor_cost_modeling_enabled(self.strategy):
            activation_mem_cache = self.micro_hidden_state_size * self.a_element_size
            if self.activation_input_already_saved():
                activation_mem_cache -= self.micro_hidden_state_size * self.a_element_size
            _apply_function_contract_activation(
                self,
                linear_function_contract(
                    self.micro_input_tensor,
                    input_size=self.input_size,
                    output_size=self.output_size,
                    weight_dtype=self.w_dtype,
                    activation_dtype=self.a_dtype,
                    output_dtype=self.strategy.dtype,
                    use_fused_grad_accumulation=self.strategy.use_fused_grad_accumulation,
                    use_accm_weight=self.strategy.use_accm_weight,
                    include_weight_in_bwd_w=False,
                    activation_mem_cache=activation_mem_cache,
                    output_shape=self.output_info_.tensors[0].shape,
                    accessed_output_shape=tuple(self.micro_input_tensor.shape[:-1])
                    + (self.output_size,),
                ),
            )
            self._act_info.bwd_peak_mem_no_cache += self._native_dummy_wgrad_peak_bytes()
            return

        self._act_info.activation_mem_cache = (
            self.micro_hidden_state_size * self.a_element_size
        )
        if self.activation_input_already_saved():
            self._act_info.activation_mem_cache -= (
                self.micro_hidden_state_size * self.a_element_size
            )
        weight_size, input_size, output_size = self._comp_gemm_mem_accessed_size()
        self._act_info.fwd_peak_mem_no_cache = input_size + output_size + (
            0 if self.strategy.use_accm_weight else weight_size
        )
        self._act_info.bwd_peak_mem_no_cache = input_size + output_size + (
            0 if self.strategy.use_accm_weight else weight_size
        ) + self._native_dummy_wgrad_peak_bytes()

    def _comp_leaf_model_info_impl(self):
        weight_numel = self.input_size * self.output_size
        self._model_info.weight_numel = weight_numel * self.strategy.tp_size
        self._model_info.dense_weight_bytes = weight_numel * self.w_element_size
        self._model_info.dense_grad_bytes = weight_numel * self.main_grad_element_size
        self._model_info.dense_state_bytes = optimizer_state.leaf_state_bytes(
            self,
            [weight_numel],
            is_expert=False,
            is_embedding_or_output=getattr(self, "is_embedding_or_output_parameter", False),
            matrix_shape=(self.output_size, self.input_size),
        )
        optimizer_group_size = self.strategy.dp_size * self.strategy.cp_size
        if self.strategy.zero_state >= 2:
            self._model_info.dense_grad_bytes /= optimizer_group_size
        if self.strategy.zero_state >= 3:
            self._model_info.dense_weight_bytes /= optimizer_group_size
        self._record_te_dummy_wgrad_shape()

    def _comp_leaf_flops_info(self):
        base_flops = 2 * self.micro_hidden_state_size * self.output_size
        self._compute_info.fwd_flops = base_flops
        self._compute_info.recompute_flops = (
            self._compute_info.fwd_flops if self.enable_recompute else 0
        )
        self._compute_info.bwd_grad_act_flops = base_flops
        self._compute_info.bwd_grad_w_flops = base_flops

    def _comp_leaf_mem_accessed_info(self):
        if tensor_cost_modeling_enabled(self.strategy):
            activation_mem_cache = self.micro_hidden_state_size * self.a_element_size
            if self.activation_input_already_saved():
                activation_mem_cache -= self.micro_hidden_state_size * self.a_element_size
            _apply_function_contract_compute(
                self,
                linear_function_contract(
                    self.micro_input_tensor,
                    input_size=self.input_size,
                    output_size=self.output_size,
                    weight_dtype=self.w_dtype,
                    activation_dtype=self.a_dtype,
                    output_dtype=self.strategy.dtype,
                    use_fused_grad_accumulation=self.strategy.use_fused_grad_accumulation,
                    use_accm_weight=self.strategy.use_accm_weight,
                    include_weight_in_bwd_w=False,
                    activation_mem_cache=activation_mem_cache,
                    output_shape=self.output_info_.tensors[0].shape,
                    accessed_output_shape=tuple(self.micro_input_tensor.shape[:-1])
                    + (self.output_size,),
                ),
            )
            return
        weight_size, input_size, output_size = self._comp_gemm_mem_accessed_size()
        self._compute_info.fwd_accessed_mem = input_size + weight_size + output_size
        self._compute_info.bwd_grad_act_accessed_mem = (
            weight_size + output_size + input_size
        )
        main_grad_size = self.input_size * self.output_size * 4
        self._compute_info.bwd_grad_w_accessed_mem = (
            output_size
            + input_size
            + (main_grad_size if self.strategy.use_fused_grad_accumulation else 0)
        )
        self._compute_info.recompute_accessed_mem = (
            self._compute_info.fwd_accessed_mem if self.enable_recompute else 0
        )

    def _comp_cost_info(self):
        matmul_op = "fp8_matmul" if self.strategy.fp8 else "matmul"
        _compute_leaf_cost_info(self, fwd_op=matmul_op)
        if _tp_module_overlap_enabled(self.strategy, self.tp_overlap_impl):
            _apply_tp_linear_row_overlap_cost_info(self)

    def extra_repr(self) -> str:
        repr_info = (
            f"input_size={self.input_size},"
            f"output_size={self.output_size},"
            f"use_bias={self.use_bias},"
            f"enable_recompute={self.enable_recompute}, TP={self.strategy.tp_size}"
        )
        return repr_info
