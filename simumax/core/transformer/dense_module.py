"""basic dense transformer module"""

from copy import deepcopy
from simumax.core.tensor import TensorSize
from simumax.core.tensor_cost import tensor_cost_modeling_enabled
from simumax.core.module_base import MetaModule
from simumax.core.config import ModelConfig, StrategyConfig, SystemConfig, AttentionRecomputeConfig, MLPRecomputeConfig, ENABLE_SIMU_GRAPH
from simumax.core.linear_base import LinearBase
from simumax.core.model_struct import InputOutputInfo
from simumax.core.megatron_runtime import (
    MegatronActivationCheckpoint,
    MegatronFineGrainedActivationOffloading,
)
from simumax.core.transformer.tensor_shape_helpers import (
    as_tensor as _as_tensor,
    map_tensor_info as _map_tensor_info,
)
from simumax.core.transformer.attention_forward import (
    get_attention_query_key_value_tensors as _get_attention_query_key_value_tensors,
)
from simumax.core.transformer.mla_forward import (
    get_mla_query_key_value_tensors as _get_mla_query_key_value_tensors,
    mla_qkv_source_cache_module as _mla_qkv_source_cache_module,
    mla_qkv_start_module as _mla_qkv_start_module,
)
from simumax.core.transformer.activation_runtime import Gelu, Swiglu
from simumax.core.transformer.attention_runtime import CoreAttention, MLACoreAttention
from simumax.core.transformer.embedding_runtime import Embedding
from simumax.core.transformer.fp8_runtime import Float8Quantizer
from simumax.core.transformer.layout_runtime import Cat
from simumax.core.transformer.linear_runtime import LinearCol, LinearRow
from simumax.core.transformer.loss_runtime import ParallelCE
from simumax.core.transformer.norm_runtime import LayerNorm
from simumax.core.transformer.rotary_runtime import (
    FusedMLAKVRotaryEmbedding,
    RotaryEmbedding,
)

#region ------------------ Atomic module ------------------
#endregion

#region ----------------- Composite module ----------------
class QuantizedColLinear(MetaModule):
    def __init__(self,
                 layer_idx,
                 input_size,
                 output_size,
                 use_bias,
                 enable_recompute,
                 strategy,
                 system,
                 disable_tensor_parallel = False,
                 specific_name='QuantizedColLinear'):
        super().__init__(strategy, system, specific_name, parent_module=None)
        assert self.strategy.fp8, 'QuantizedColLinear only support fp8'
        self.quntizer = Float8Quantizer(enable_recompute=enable_recompute, strategy=strategy, system=system)
        self.linear = LinearCol(
            layer_idx=layer_idx,
            input_size=input_size,
            output_size=output_size,
            use_bias=use_bias,
            enable_recompute=enable_recompute,
            strategy=strategy,
            system=system,
            disable_tensor_parallel=disable_tensor_parallel,
        )
        self.configure_saved_input_already_saved_target(self.linear)

    def forward(self, hidden_states):
        hidden_states = _as_tensor(hidden_states)
        quntized_input_info = self.quntizer(hidden_states)
        output = self.linear(quntized_input_info)
        return output
class QuantizedRowLinear(MetaModule):
    def __init__(self,
                 layer_idx,
                 input_size,
                 output_size,
                 use_bias,
                 enable_recompute,
                 strategy,
                 system,
                 specific_name='QuantizedColLinear'):
        super().__init__(strategy, system, specific_name, parent_module=None)
        assert self.strategy.fp8, 'QuantizedColLinear only support fp8'
        self.quntizer = Float8Quantizer(enable_recompute=enable_recompute, strategy=strategy, system=system)
        self.linear = LinearRow(
            layer_idx=layer_idx,
            input_size=input_size,
            output_size=output_size,
            use_bias=use_bias,
            enable_recompute=enable_recompute,
            strategy=strategy,
            system=system,
        )
        self.configure_saved_input_already_saved_target(self.linear)

    def forward(self, hidden_states):
        hidden_states = _as_tensor(hidden_states)
        quntized_input_info = self.quntizer(hidden_states)
        output = self.linear(quntized_input_info)
        return output

class Attention(MetaModule):
    """Full Attention Layer"""

    def __init__(
        self,
        layer_idx,
        config: ModelConfig,
        enable_recompute: bool,
        attention_recompute_conf: AttentionRecomputeConfig,
        strategy: StrategyConfig,
        system: SystemConfig,
        specific_name='',
    ) -> None:
        super().__init__(strategy, system, specific_name)
        self.layer_idx = layer_idx
        self.activation_checkpoint = MegatronActivationCheckpoint(self)
        self.config = config
        self.strategy = strategy
        self.system = system
        self.attention_recompute_conf = attention_recompute_conf

        self._core_attn_checkpoint_enabled = bool(
            attention_recompute_conf.core_attn_recompute
            and strategy.is_megatron_selective_recompute
            and strategy.use_flash_sdp
        )
        self._core_attn_checkpoint_without_output = bool(
            self._core_attn_checkpoint_enabled
            and strategy.megatron_core_attn_checkpoint_without_output
        )
        if self._core_attn_checkpoint_without_output and strategy.cp_size > 1:
            raise NotImplementedError(
                "FA CheckpointWithoutOutput currently supports CP1; set "
                "megatron_core_attn_checkpoint_without_output=False for legacy CP modeling"
            )


        self.enable_recompute = enable_recompute   # for old version
        output_size = (
            self.config.head_num * self.config.head_size
            + 2 * self.config.kv_head_num * self.config.head_size
        )
        if self.strategy.recompute_granularity == "sdp_only":
            self.recompute_granularity = "submodule"
        # if not (attention_recompute.qkv_recompute and
        #         attention_recompute.attn_recompute and
        #         attention_recompute.out_recompute):
        #     self.recompute_granularity = "submodule"


        # support selective recompute
        LinearCol_ = QuantizedColLinear if self.strategy.fp8 else LinearCol
        LinearRow_ = QuantizedRowLinear if self.strategy.fp8 else LinearRow
        self.linear_qkv = LinearCol_(
                layer_idx=layer_idx,
                input_size=self.config.hidden_size,
                output_size=output_size,
                use_bias=False,
                enable_recompute=attention_recompute_conf.q_up_recompute,
                strategy=strategy,
                system=system
            )
        self.q_rotary_pos_emb = RotaryEmbedding(
                enable_recompute=attention_recompute_conf.rope_recompute,
                strategy=strategy,
                system=system,
                specific_name="QRotaryEmbedding",
            )
        self.k_rotary_pos_emb = RotaryEmbedding(
                enable_recompute=attention_recompute_conf.rope_recompute,
                strategy=strategy,
                system=system,
                specific_name="KRotaryEmbedding",
            )
        
        self.attention = CoreAttention(
                head_size=config.head_size,
                head_num=config.head_num,
                kv_head_num=config.kv_head_num,
                use_math_sdp=self.strategy.use_math_sdp,
                use_flash_sdp=self.strategy.use_flash_sdp,
                enable_recompute=attention_recompute_conf.core_attn_recompute,
                strategy=strategy,
                system=system,
            )
        linear_out_input_size = self.config.head_num * self.config.head_size
        self.linear_out = LinearRow_(
                layer_idx=layer_idx,
                input_size=linear_out_input_size,
                output_size=self.config.hidden_size,
                enable_recompute=attention_recompute_conf.out_recompute,
                use_bias=False,
                strategy=strategy,
                system=system
            )
        self.attention.configure_cached_outputs(
            self.strategy.use_flash_sdp and self.strategy.fp8
        )
        self.fine_grained_activation_offloading = MegatronFineGrainedActivationOffloading(self)

    def forward(self, hidden_states):
        hidden_states = _as_tensor(hidden_states)
        with self.fine_grained_activation_offloading(self.linear_qkv, name="qkv_linear") as qkv_linear_offload:
            qkv = self.linear_qkv(hidden_states)
        qkv = qkv_linear_offload.group_offload(qkv)
        if tensor_cost_modeling_enabled(self.strategy):
            query, key, value = _get_attention_query_key_value_tensors(self, qkv)
            if self.strategy.apply_rope_fusion:
                self.q_rotary_pos_emb(query)
                self.k_rotary_pos_emb(key)
            else:
                query = self.q_rotary_pos_emb(query)
                key = self.k_rotary_pos_emb(key)
            with self.activation_checkpoint.checkpoint(
                self.attention, name="core_attn",
                enabled=self._core_attn_checkpoint_enabled,
            ):
                attn = self.attention(query, key, value)
        else:
            with self.activation_checkpoint.checkpoint(
                self.attention, name="core_attn",
                enabled=self._core_attn_checkpoint_enabled,
            ):
                attn = self.attention(qkv)
        with self.fine_grained_activation_offloading(self.linear_out, name="attn_proj") as attn_proj_offload:
            out = self.linear_out(attn)
        if self._core_attn_checkpoint_without_output:
            out = self.activation_checkpoint.discard_output_and_register_recompute(
                out, recompute_module=self.attention,
                discard_output_module=self.linear_out,
            )
        out = attn_proj_offload.group_offload(out)
        return out


class MLAAttention(MetaModule):
    """Multi latent Attention Layer"""

    def __init__(
        self,
        layer_idx,
        config: ModelConfig,
        enable_recompute: bool,
        attention_recompute_conf: AttentionRecomputeConfig,
        strategy: StrategyConfig,
        system: SystemConfig,
        specific_name='',
    ) -> None:
        super().__init__(strategy, system, specific_name)
        assert strategy.tp_size==1, "MLA do not support Tensor Parallel"
        self.layer_idx = layer_idx
        self.config = config
        self.strategy = strategy
        self.system = system
        self.attention_recompute_conf = attention_recompute_conf  # for old version 

        self._core_attn_checkpoint_enabled = bool(
            attention_recompute_conf.core_attn_recompute
            and strategy.is_megatron_selective_recompute
            and strategy.use_flash_sdp
        )
        self._core_attn_checkpoint_without_output = bool(
            self._core_attn_checkpoint_enabled
            and strategy.megatron_core_attn_checkpoint_without_output
        )
        if self._core_attn_checkpoint_without_output and strategy.cp_size > 1:
            raise NotImplementedError(
                "FA CheckpointWithoutOutput currently supports CP1; set "
                "megatron_core_attn_checkpoint_without_output=False for legacy CP modeling"
            )
        self.enable_recompute = enable_recompute 
        self.fine_grained_activation_offloading = MegatronFineGrainedActivationOffloading(self)
        self.activation_checkpoint = MegatronActivationCheckpoint(self)
        self.recompute_up_proj = attention_recompute_conf.megatron_mla_up_proj
        query_projection_size = self.config.v_head_dim * self.config.head_num
        self.q_head_dim = self.config.qk_head_dim + self.config.qk_pos_emb_head_dim
        self.num_attention_heads_per_partition = self.config.head_num // self.strategy.tp_size
        # only_enable_sdp = False
        if self.strategy.recompute_granularity == "sdp_only":
            self.recompute_granularity = "submodule"
        #     only_enable_sdp = True
        # if not (attention_recompute.qkv_recompute and
        #          attention_recompute.qkv_norm_recompute and 
        #          attention_recompute.attn_recompute and 
        #          attention_recompute.out_recompute):
        #     self.recompute_granularity = "submodule"

        
        LinearCol_ = QuantizedColLinear if self.strategy.fp8 else LinearCol
        
        if self.config.q_lora_rank is None:
            self.linear_q_proj = LinearCol_(
                    layer_idx=layer_idx,
                    input_size=self.config.hidden_size,
                    output_size=self.config.head_num * self.q_head_dim,
                    use_bias=False,
                    enable_recompute=attention_recompute_conf.q_up_recompute,
                    strategy=strategy,
                    system=system
                )
        else:
            self.linear_q_down_proj = LinearCol_(
                layer_idx=layer_idx,
                input_size=self.config.hidden_size,
                output_size=self.config.q_lora_rank,
                use_bias=False,
                enable_recompute=attention_recompute_conf.q_down_recompute,
                # disable_tensor_parallel=True,
                strategy=strategy,
                system=system
            )

            self.q_layernorm = LayerNorm(
                    norm_size=self.config.q_lora_rank,
                    norm_type="rms_norm",
                    use_fused_norm=self.strategy.use_fused_norm,
                    enable_recompute=attention_recompute_conf.q_layernorm_recompute,
                    strategy=strategy,
                    system=system
                )
            self.linear_q_up_proj = LinearCol_(
                    layer_idx=layer_idx,
                    input_size=self.config.q_lora_rank,
                    output_size=self.config.head_num * self.q_head_dim, 
                    use_bias=False,
                    enable_recompute=attention_recompute_conf.q_up_recompute,
                    strategy=strategy,
                    system=system
                )
        
        self.linear_kv_down_proj = LinearCol_(
                layer_idx=layer_idx,
                input_size=self.config.hidden_size,
                output_size=self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim,
                use_bias=False,
                enable_recompute=attention_recompute_conf.kv_down_recompute,
                strategy=strategy,
                system=system
            )
        self.linear_kv_down_proj.configure_saved_input_already_saved(
            True,
            owner="mla_kv_down_input",
        )
    
        self.kv_layernorm = LayerNorm(
                norm_size=self.config.kv_lora_rank,
                norm_type="rms_norm",
                use_fused_norm=self.strategy.use_fused_norm,
                enable_recompute=attention_recompute_conf.kv_layernorm_recompute,
                strategy=strategy,
                system=system
            )
        self.linear_kv_up_proj = LinearCol_(
                layer_idx=layer_idx,
                input_size=self.config.kv_lora_rank,
                output_size=self.config.head_num * (self.config.qk_head_dim +
                                                                self.config.v_head_dim),
                use_bias=False,
                enable_recompute=attention_recompute_conf.kv_up_recompute,
                strategy=strategy,
                system=system,
            )
        if self.strategy.muon_split_mla:
            if self.config.q_lora_rank is not None:
                self.linear_q_up_proj.muon_ns_row_split = (
                    self.config.qk_head_dim,
                    self.config.qk_pos_emb_head_dim,
                )
            self.linear_kv_up_proj.muon_ns_row_split = (
                self.config.qk_head_dim,
                self.config.v_head_dim,
            )
        self.rotary_pos_emb = RotaryEmbedding(
                enable_recompute=attention_recompute_conf.rope_recompute,
                # enable_recompute=False,
                strategy=strategy,
                system=system
            )
        self.q_rotary_pos_emb = RotaryEmbedding(
                enable_recompute=attention_recompute_conf.rope_recompute,
                strategy=strategy,
                system=system,
                rotary_dim=self.config.qk_pos_emb_head_dim,
                specific_name="QRotaryEmbedding",
            )
        self.fused_mla_kv_rotary_pos_emb = FusedMLAKVRotaryEmbedding(
                qk_head_dim=self.config.qk_head_dim,
                qk_pos_emb_head_dim=self.config.qk_pos_emb_head_dim,
                v_head_dim=self.config.v_head_dim,
                enable_recompute=attention_recompute_conf.rope_recompute,
                strategy=strategy,
                system=system,
            )

        self.core_attention = MLACoreAttention(
                head_size=self.q_head_dim,
                head_num=config.head_num,
                kv_head_num=config.kv_head_num,
                use_math_sdp=self.strategy.use_math_sdp,
                use_flash_sdp=self.strategy.use_flash_sdp,
                enable_recompute=attention_recompute_conf.core_attn_recompute,
                strategy=strategy,
                system=system,
                v_head_dim=config.v_head_dim
            )
        # TODO(sherry): in selective recompute, linear_out does not recompute yet
        self.linear_out_proj = LinearCol_(
                layer_idx=layer_idx,
                input_size=query_projection_size,
                output_size=self.config.hidden_size,
                enable_recompute=attention_recompute_conf.out_recompute, # TODO: enable_out_recompute
                use_bias=False,
                strategy=strategy,
                system=system
            )
        if ENABLE_SIMU_GRAPH:
            ...
        else:
            self.core_attention.configure_cached_outputs(
                self.strategy.use_flash_sdp and self.strategy.fp8
            )

    def forward(self, hidden_states: TensorSize):
        # ref: Megatron-LM/megatron/core/transformer/multi_latent_attention.py:306
        # hidden_states = input_info[0]
        if isinstance(hidden_states, InputOutputInfo):
            hidden_states = hidden_states[0]
        with self.fine_grained_activation_offloading(
            _mla_qkv_start_module(self),
            name="qkv_linear",
            source_cache_module=_mla_qkv_source_cache_module(self),
        ) as qkv_linear_offload:
            query, key, value, q_compressed, kv_compressed = (
                _get_mla_query_key_value_tensors(self, hidden_states)
            )
        # Opening core_attn changes the checkpoint helper's last-region pointer.
        up_proj_body = (self.activation_checkpoint._last_checkpoint_module
                        if self.recompute_up_proj else None)
        query = qkv_linear_offload.group_offload(
            query, forced_released_tensors=[hidden_states]
        )

        # TODO(sherry): contiguous
        # query = query.contiguous()
        # key = key.contiguous()
        # value = value.contiguous()
        with self.activation_checkpoint.checkpoint(
            self.core_attention, name="core_attn",
            enabled=self._core_attn_checkpoint_enabled,
        ):
            attention_out = self.core_attention(query, key, value)
        if self.recompute_up_proj and not self._core_attn_checkpoint_without_output:
            attention_out = self.activation_checkpoint.discard_output_and_register_recompute(
                attention_out,
                recompute_module=up_proj_body,
                discard_output_module=self.core_attention,
                offload_group=qkv_linear_offload if qkv_linear_offload else None,
            )

        with self.fine_grained_activation_offloading(self.linear_out_proj, name="attn_proj") as attn_proj_offload:
            out = self.linear_out_proj(attention_out)
        if self._core_attn_checkpoint_without_output and self.recompute_up_proj:
            # MUSA registers QKV replay on output-projection output before the
            # FA replay hook, so discarded Q/K/V exist when FA is replayed.
            out = self.activation_checkpoint.discard_output_and_register_recompute(
                out, recompute_module=up_proj_body,
                discard_output_module=self.linear_out_proj,
                discarded_output_consumer_modules=[self.core_attention],
                offload_group=qkv_linear_offload if qkv_linear_offload else None,
            )
        if self._core_attn_checkpoint_without_output:
            out = self.activation_checkpoint.discard_output_and_register_recompute(
                out, recompute_module=self.core_attention,
                discard_output_module=self.linear_out_proj,
            )
        out = attn_proj_offload.group_offload(out)
        return out
   


class MLP(MetaModule):
    """normal mlp layers"""

    def __init__(self, layer_idx, 
        config:ModelConfig, 
        enable_recompute:bool, 
        mlp_recompute_conf:MLPRecomputeConfig,
        strategy:StrategyConfig, 
        system:SystemConfig, 
        intermediate_size=None
        ) -> None:
        super().__init__(strategy, system)
        self.layer_idx = layer_idx
        self.config = config
        self.strategy = strategy
        self.system = system
        self.enable_recompute = enable_recompute # for old version 
        is_shared_expert = isinstance(layer_idx, str) and ('shareExpert' in layer_idx)
        self.megatron_mlp_checkpoint = bool(
            mlp_recompute_conf.megatron_mlp and not is_shared_expert
        )
        dense_mlp_checkpoint = mlp_recompute_conf.linear_recompute or (
            self.megatron_mlp_checkpoint
        )
        shared_expert_checkpoint = mlp_recompute_conf.shared_linear_recompute or (
            mlp_recompute_conf.megatron_moe and is_shared_expert
        )
        if not (dense_mlp_checkpoint or shared_expert_checkpoint):
            self.recompute_granularity = "submodule"
        
        local_intermediate_size = (intermediate_size if intermediate_size is not None 
                             else self.config.intermediate_size)
        intermediate_size = (
            2 * local_intermediate_size
            if self.config.use_swiglu
            else local_intermediate_size
        )
        LinearCol_ = QuantizedColLinear if self.strategy.fp8 else LinearCol
        LinearRow_ = QuantizedRowLinear if self.strategy.fp8 else LinearRow

        # support selective recompute
        enable_recompute = shared_expert_checkpoint if is_shared_expert else dense_mlp_checkpoint
        self.linear_fc1 = LinearCol_(
                layer_idx=layer_idx,
                input_size=self.config.hidden_size,
                output_size=intermediate_size,
                use_bias=False,
                enable_recompute=enable_recompute,
                strategy=strategy,
                system=system,
            )
        self.linear_fc2 = LinearRow_(
                layer_idx=layer_idx,
                input_size=local_intermediate_size,
                output_size=self.config.hidden_size,
                enable_recompute=enable_recompute,
                use_bias=False,
                strategy=strategy,
                system=system,
            )
        if self.config.use_swiglu and self.strategy.muon_glu_split_enabled:
            self.linear_fc1.muon_ns_row_split = (1, 1)
        if self.config.use_swiglu:
            self.activation_layer = Swiglu(
                    is_fused=self.strategy.use_fused_swiglu,
                    enable_recompute=enable_recompute,
                    strategy=strategy,
                    system=system,
                )
        else:
            self.activation_layer = Gelu(
                    enable_recompute=enable_recompute,
                    strategy=strategy,
                    system=system,
                )
    def forward(self, hidden_states):
        hidden_states = _as_tensor(hidden_states)
        x = self.activation_layer(self.linear_fc1(hidden_states))
        out = self.linear_fc2(x)
        return out

#endregion
