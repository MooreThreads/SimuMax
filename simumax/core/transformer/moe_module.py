"""basic moe transformer module"""
from copy import deepcopy
from simumax.core import expert_parallel
from simumax.core.module_base import MetaModule
from simumax.core.config import StrategyConfig, SystemConfig, ModelConfig, MLPRecomputeConfig
from simumax.core.tensor import TensorSize
from simumax.core.megatron_runtime import (
    MegatronActivationCheckpoint,
    MegatronFineGrainedActivationOffloading,
)
from simumax.core.transformer.activation_runtime import Gelu, Swiglu
from simumax.core.transformer.dense_module import MLP
from simumax.core.transformer.fp8_runtime import Float8Quantizer
from simumax.core.transformer.tensor_shape_helpers import (
    as_tensor as _as_tensor,
)
from simumax.core.transformer.moe_memory import apply_deepep_eager_hidden_lifetime
from simumax.core.transformer.moe_runtime import (
    Router,
    Permutation,
    UnPermutation,
    GroupLinearCol,
    GroupLinearRow,
)


#region ------------------ Atomic module ------------------
#endregion 

#region ----------------- Composite module ----------------
class QuantizedGroupLinearCol(MetaModule):
    def __init__(self,
        layer_idx,
        input_size: int,
        output_size: int,
        local_expert_num: int,
        use_bias: bool,
        enable_recompute: bool,
        mode:str,
        strategy: StrategyConfig,
        system: SystemConfig,
        ):
        super().__init__(strategy, system)
        quantizer_recompute = False if strategy.cache_groupgemm_col_fp8_inputs else enable_recompute
        self.quantizer = Float8Quantizer(enable_recompute=quantizer_recompute, strategy=strategy, system=system)

        self.linear = GroupLinearCol(
            layer_idx,
            input_size,
            output_size,
            local_expert_num,
            use_bias,
            enable_recompute,
            mode,
            strategy,
            system,
        )
        self.configure_saved_input_already_saved_target(self.linear)
        if self.strategy.cache_groupgemm_col_fp8_inputs:
            self.configure_offload_inputs_target(self.linear)
        else:
            self.configure_offload_inputs_target(self.quantizer)
            self.configure_offload_inputs(self.strategy.offload_groupgemm_col_inputs)

    def forward(self, hidden_states):
        hidden_states = self.quantizer(hidden_states)
        hidden_states = self.linear(hidden_states)
        return hidden_states
    

class QuantizedGroupLinearRow(MetaModule):
    def __init__(self,
        layer_idx,
        input_size: int,
        output_size: int,
        local_expert_num: int,
        use_bias: bool,
        enable_recompute: bool,
        mode:str,
        strategy: StrategyConfig,
        system: SystemConfig,
        if_first_recompute: bool = False,
    ):
        super().__init__(strategy, system)
        self.quantizer = Float8Quantizer(enable_recompute=enable_recompute, strategy=strategy, system=system)
        self.linear = GroupLinearRow(
                    layer_idx,
                    input_size,
                    output_size,
                    local_expert_num,
                    use_bias,
                    enable_recompute,
                    mode,
                    strategy,
                    system,
                )
        self.configure_saved_input_already_saved_target(self.linear)

    def forward(self, hidden_states):
        hidden_states = self.quantizer(hidden_states)
        hidden_states = self.linear(hidden_states)
        return hidden_states


class ExpertMLP(MetaModule):
    """Expert MLP Layer"""

    def __init__(self,
                 layer_idx, 
                 config:ModelConfig, 
                 enable_recompute, 
                 mlp_recompute:MLPRecomputeConfig,
                 strategy:StrategyConfig, 
                 system:SystemConfig, 
                 specific_name='') -> None:
        super().__init__(strategy, system, specific_name)
        self.layer_idx = layer_idx
        self.config = config
        self.strategy = strategy
        self.system = system
        self.enable_recompute = enable_recompute  # for old version 
        self.fine_grained_activation_offloading = MegatronFineGrainedActivationOffloading(self)
        self.activation_checkpoint = MegatronActivationCheckpoint(self)
        self.expert_num = self.config.expert_num
        self.topk = self.config.topk
        self.local_expert_num = self.config.expert_num // self.strategy.ep_size
        ffn_hidden_size = (self.config.moe_ffn_hidden_size if self.config.moe_ffn_hidden_size is not None 
                        else self.config.intermediate_size)
        intermediate_size = (
            2 * ffn_hidden_size
            if self.config.use_swiglu
            else ffn_hidden_size
        )
        self.mlp_recompute = mlp_recompute
        megatron_moe = mlp_recompute.megatron_moe
        megatron_moe_act = mlp_recompute.megatron_moe_act and not megatron_moe
        self._full_moe_checkpoint_enabled = bool(megatron_moe)
        self._shared_experts_checkpoint_enabled = bool(
            self.strategy.megatron_recompute
            and mlp_recompute.shared_linear_recompute
            and not self._full_moe_checkpoint_enabled
        )
        self.uses_moe_act_recompute = bool(megatron_moe_act)
        self.shared_expert = None
        if getattr(self.config, "moe_shared_expert_intermediate_size", None) is not None:
            shared_expert_recompute = deepcopy(mlp_recompute)
            shared_expert_recompute.megatron_layernorm = False
            self.shared_expert = MLP(
                    layer_idx=f"{layer_idx}-shareExpert",
                    config=self.config,
                    enable_recompute=enable_recompute, # for old version 
                    mlp_recompute_conf=shared_expert_recompute,
                    strategy=strategy,
                    system=system,
                    intermediate_size=self.config.moe_shared_expert_intermediate_size
                )

        GroupLinearCol_ = QuantizedGroupLinearCol if self.strategy.fp8 else GroupLinearCol
        GroupLinearRow_ = QuantizedGroupLinearRow if self.strategy.fp8 else GroupLinearRow
        
        self.router = Router(
                layer_idx=layer_idx,
                hidden_size=self.config.hidden_size,
                expert_num=self.config.expert_num,
                topk=self.topk,
                moe_dispatcher_policy=self.strategy.moe_dispatcher_policy,
                enable_recompute=mlp_recompute.router_recompute or megatron_moe,
                strategy=strategy,
                system=system,
            )
        self.permutation = Permutation(
                layer_idx=layer_idx,
                expert_num=self.expert_num,
                local_expert_num=self.local_expert_num,
                topk=self.topk,
                moe_pad_expert_input_to_capacity=self.config.moe_pad_expert_input_to_capacity,
                capacity=self.config.capacity,
                moe_dispatcher_policy=self.strategy.moe_dispatcher_policy,
                enable_recompute=mlp_recompute.permutation_recompute or megatron_moe,
                strategy=strategy,
                system=system,
            )
        self.group_linear1 = GroupLinearCol_(
                layer_idx=layer_idx,
                input_size=self.config.hidden_size,
                output_size=intermediate_size,
                local_expert_num=self.local_expert_num,
                use_bias=False,
                enable_recompute=mlp_recompute.linear_recompute or megatron_moe,
                mode=self.config.group_linear_mode,
                strategy=strategy,
                system=system,
            )
        self.group_linear1.configure_offload_inputs(
            self.strategy.offload_groupgemm_col_inputs
        )
        # Semantic role shared with offload; never select by GEMM class name.
        self.group_linear1.wgrad_delay_module_name = "expert_fc1"
        if (self.strategy.wgrad_delay_enabled() or self.strategy.pp_overlap_wgrad) and self.config.group_linear_mode != "parallel":
            raise ValueError("deferred FC1 wgrad requires parallel grouped GEMM")
        
        if self.config.use_swiglu and self.strategy.muon_glu_split_enabled:
            self.group_linear1.muon_ns_row_split = (1, 1)
        if self.config.use_swiglu:
            self.expert_activation_layer = Swiglu(
                    is_fused=self.strategy.use_fused_swiglu,
                    enable_recompute=mlp_recompute.linear_recompute or megatron_moe_act or megatron_moe,
                    strategy=strategy,
                    system=system,
                    is_weighted_silu= self.strategy.dispatch_probs
                )
        else:
            self.expert_activation_layer =Gelu(
                    enable_recompute=mlp_recompute.linear_recompute or megatron_moe_act or megatron_moe,
                    strategy=strategy,
                    system=system,
                )
        self.group_linear2 = GroupLinearRow_(
                layer_idx=layer_idx,
                input_size=ffn_hidden_size,
                output_size=self.config.hidden_size,
                local_expert_num=self.local_expert_num,
                enable_recompute=mlp_recompute.linear_recompute or megatron_moe,
                mode=self.config.group_linear_mode,
                use_bias=False,
                strategy=strategy,
                system=system,
            )
        self.unpermutation = UnPermutation(
                layer_idx=layer_idx,
                expert_num=self.expert_num,
                local_expert_num=self.local_expert_num,
                topk=self.topk,
                moe_dispatcher_policy=self.strategy.moe_dispatcher_policy,
                enable_recompute=mlp_recompute.permutation_recompute or megatron_moe,
                strategy=strategy,
                system=system,
            )
        if (
            self.shared_expert is not None
            and not self._shared_experts_checkpoint_enabled
            and not self._full_moe_checkpoint_enabled
            and not mlp_recompute.router_recompute
            and not mlp_recompute.shared_linear_recompute
        ):
            # Megatron keeps the shared expert and router on the same
            # hidden-states tensor.  The router owns that input cache in the
            # non-recompute path, so shared_expert.linear_fc1 should not model
            # a second long-lived copy.  When shared_experts/moe checkpointing
            # is enabled, the checkpoint region owns its input cache instead.
            self.shared_expert.linear_fc1.configure_saved_input_already_saved(
                True,
                owner="shared_expert_router_input",
            )

        full_moe_checkpoint = megatron_moe or (
            mlp_recompute.router_recompute and
            mlp_recompute.permutation_recompute and
            mlp_recompute.linear_recompute and
            (self.shared_expert.recompute_granularity == "full" if self.shared_expert else True)
        )
        if not full_moe_checkpoint:
            self.recompute_granularity = "submodule"

    def forward(self, hidden_states):
        hidden_states = _as_tensor(hidden_states)
        ori_shape = hidden_states.shape.copy()

        with self.activation_checkpoint.checkpoint(
            self,
            name="moe",
            enabled=self._full_moe_checkpoint_enabled,
        ):
            if self.shared_expert:
                # Megatron checkpoints only the shared expert branch for
                # recompute_modules=["shared_experts"]. Legacy selective recompute
                # already models shared experts as part of the continuous MLP/norm
                # segment, so the wrapper is gated by _shared_experts_checkpoint_enabled.
                with self.activation_checkpoint.checkpoint(
                    self.shared_expert,
                    name="shared_experts",
                    enabled=self._shared_experts_checkpoint_enabled,
                ):
                    shared_out = self.shared_expert(hidden_states)
            probs = self.router(hidden_states) # add router scores
            uses_moe_act_recompute = self.uses_moe_act_recompute

            if self.strategy.dispatch_probs:
                permute_hidden_states = self.permutation(hidden_states, probs)
                permuted_probs = TensorSize(
                    shape=(self.permutation.permuted_token_num,),
                    dtype=self.permutation.probs_dtype,
                )
                with self.fine_grained_activation_offloading(self.group_linear1, name="expert_fc1") as expert_fc1_offload:
                    grou1_out = self.group_linear1(permute_hidden_states)
                expert_parallel.configure_deepep_moe_offload_runtime(expert_fc1_offload)
                grou1_out = expert_fc1_offload.group_offload(
                    grou1_out, forced_released_tensors=[permute_hidden_states]
                )
                with self.activation_checkpoint.checkpoint(
                    self.expert_activation_layer,
                    enabled=uses_moe_act_recompute,
                ):
                    with self.fine_grained_activation_offloading(self.expert_activation_layer, name="moe_act") as moe_act_offload:
                        act_out = self.expert_activation_layer(grou1_out, permuted_probs)
                group2_out = self.group_linear2(act_out)
                if uses_moe_act_recompute:
                    group2_out = self.activation_checkpoint.discard_output_and_register_recompute(
                        group2_out,
                        discard_output_module=self.group_linear2,
                        offload_group=moe_act_offload if moe_act_offload else None,
                    )
                expert_parallel.configure_deepep_moe_offload_runtime(moe_act_offload)
                group2_out = moe_act_offload.group_offload(
                    group2_out, forced_released_tensors=[grou1_out]
                )
                out = self.unpermutation(group2_out, ori_shape=ori_shape)

            else:
                permute_hidden_states = self.permutation(hidden_states, probs) # pass probs to Permutation to cache.
                with self.fine_grained_activation_offloading(self.group_linear1, name="expert_fc1") as expert_fc1_offload:
                    grou1_out = self.group_linear1(permute_hidden_states)
                expert_parallel.configure_deepep_moe_offload_runtime(expert_fc1_offload)
                grou1_out = expert_fc1_offload.group_offload(
                    grou1_out, forced_released_tensors=[permute_hidden_states]
                )
                with self.activation_checkpoint.checkpoint(
                    self.expert_activation_layer,
                    enabled=uses_moe_act_recompute,
                ):
                    with self.fine_grained_activation_offloading(self.expert_activation_layer, name="moe_act") as moe_act_offload:
                        act_out = self.expert_activation_layer(grou1_out)
                group2_out = self.group_linear2(act_out)
                if uses_moe_act_recompute:
                    group2_out = self.activation_checkpoint.discard_output_and_register_recompute(
                        group2_out,
                        discard_output_module=self.group_linear2,
                        offload_group=moe_act_offload if moe_act_offload else None,
                    )
                expert_parallel.configure_deepep_moe_offload_runtime(moe_act_offload)
                group2_out = moe_act_offload.group_offload(
                    group2_out, forced_released_tensors=[grou1_out]
                )
                out = self.unpermutation(group2_out, probs, ori_shape=ori_shape)

            if self.permutation.is_deepep_dispatcher:
                apply_deepep_eager_hidden_lifetime(self)

            # FIXME(sherry):  add mul, routed_expert hidden_states * router scores
            if self.shared_expert:
                return out.add(
                    shared_out,
                    enable_recompute=self.recompute_granularity == "full",
                    name='SharedExpertAddFunction',
                )
            return out


#endregion 
