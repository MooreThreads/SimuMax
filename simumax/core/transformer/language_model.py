"""models for language model"""

from copy import deepcopy
from simumax.core.module_base import MetaModule
from simumax.core.config import ModelConfig, StrategyConfig, SystemConfig, AttentionRecomputeConfig, MLPRecomputeConfig, ENABLE_SIMU_GRAPH
from simumax.core.nn import ModuleList
from simumax.core.tensor import cat
from simumax.core.transformer.dense_module import Embedding, Attention, MLAAttention, LayerNorm, LinearCol, MLP, ParallelCE
from simumax.core.transformer.moe_module import ExpertMLP
from simumax.core.transformer.tensor_shape_helpers import as_tensor as _as_tensor
from simumax.core.tensor_cost import tensor_cost_modeling_enabled
from simumax.core.transformer.language_model_analysis import (
    PeakPoint,
    collect_all_gemm_cost_info,
    collect_op_info,
    comp_bwd_activations,
    comp_bwd_only_activations,
    comp_fwd_activations,
    compute_model_activations,
    fine_grained_offload_memory_specs,
    iter_module_tree,
)
from simumax.core.transformer.language_model_runtime import (
    configure_llm_block_runtime,
    configure_llm_model_runtime,
    prepare_model_recompute_status,
    register_model_runtime_finalizer,
)
from simumax.core.megatron_runtime import (
    MegatronActivationCheckpoint,
    MegatronFineGrainedActivationOffloading,
)


class LLMBlock(MetaModule):
    """Single block of LLM"""

    def __init__(
        self,
        layer_idx: int,
        enable_recompute: bool,
        attention_recompute:AttentionRecomputeConfig,
        mlp_recompute: MLPRecomputeConfig,
        config: ModelConfig,
        strategy: StrategyConfig,
        system: SystemConfig,
        use_dense: bool=False,
        specific_name='TransformerLayer'
    ) -> None:
        super().__init__(strategy, system, specific_name)
        self.config = deepcopy(config)
        self.layer_idx = layer_idx
        configure_llm_block_runtime(self, layer_idx)
        self.enable_recompute = enable_recompute
        self.fine_grained_activation_offloading = MegatronFineGrainedActivationOffloading(self)
        self.activation_checkpoint = MegatronActivationCheckpoint(self)
        self._attn_norm_recompute_active = bool(attention_recompute.megatron_layernorm)
        self._mlp_norm_recompute_active = bool(mlp_recompute.megatron_layernorm)
        self.recompute_granularity = (
            "full"
            if self.strategy.recompute_granularity == "full_block"
            else "submodule"
        )
        self.enable_block_recompute_schedule = self.enable_recompute
        # enable_norm_recompute = self.enable_recompute and any(
        #     x in self.strategy.recompute_granularity for x in ["full_block"]
        # )
        self.layernorm_input = LayerNorm(
                norm_size=self.config.hidden_size,
                norm_type="rms_norm",
                use_fused_norm=self.strategy.use_fused_norm,
                enable_recompute=attention_recompute.input_layernorm_recompute,
                strategy=strategy,
                system=system,
            )

        enable_attn_recompute = self.enable_recompute and any(
            x in self.strategy.recompute_granularity
            for x in ["full_block", "attn_only", "sdp_only"]
        )  # for old version 
        self.attention_residual_recompute = enable_attn_recompute
        if getattr(self.config, 'attention_type', None)=='mla':
            self.attention = MLAAttention(
                    layer_idx=layer_idx,
                    config=self.config,
                    enable_recompute=enable_attn_recompute,  # for old version 
                    attention_recompute_conf = attention_recompute,
                    strategy=strategy,
                    system=system,
                    specific_name='SelfAttention'
                )
        else:
            self.attention = Attention(
                    layer_idx=layer_idx,
                    config=self.config,
                    enable_recompute=enable_attn_recompute,  # for old version 
                    attention_recompute_conf = attention_recompute,
                    strategy=strategy,
                    system=system,
                    specific_name='SelfAttention'
                )
        self.pre_mlp_layernorm = LayerNorm(
                norm_size=self.config.hidden_size,
                norm_type="rms_norm",
                use_fused_norm=self.strategy.use_fused_norm,
                enable_recompute=mlp_recompute.pre_mlp_norm_recompute,
                strategy=strategy,
                system=system,
            )

        enable_mlp_recompute = self.enable_recompute and any(
            x in self.strategy.recompute_granularity for x in ["full_block", "mlp_only"]
        )
        self.mlp_residual_recompute = enable_mlp_recompute
        if self.config.expert_num == 1 or use_dense:
            self.mlp = MLP(
                    layer_idx=layer_idx,
                    config=self.config,
                    enable_recompute=enable_mlp_recompute,  # for old version 
                    mlp_recompute_conf = mlp_recompute,
                    strategy=strategy,
                    system=system,
                )
        else:
            self.mlp = ExpertMLP(
                    layer_idx=layer_idx,
                    config=self.config,
                    enable_recompute=enable_mlp_recompute,  # for old version 
                    mlp_recompute = mlp_recompute,
                    strategy=strategy,
                    system=system,
                    specific_name='MoELayer'
                )
        self._dense_mlp_recompute_active = bool(
            getattr(self.mlp, "megatron_mlp_checkpoint", False)
        )

    def forward(self, hidden_states):
        hidden_states = _as_tensor(hidden_states)
        if not tensor_cost_modeling_enabled(self.strategy):
            with self.activation_checkpoint.checkpoint(
                self.layernorm_input,
                enabled=self._attn_norm_recompute_active,
            ):
                with self.fine_grained_activation_offloading(self.layernorm_input, name="attn_norm") as attn_norm_offload:
                    hidden_state = self.layernorm_input(hidden_states)
            hidden_state = self.attention(hidden_state)
            if self._attn_norm_recompute_active:
                hidden_state = self.activation_checkpoint.discard_output_and_register_recompute(
                    hidden_state,
                    discard_output_module=self.attention.last_leaf(),
                    recompute_module=self.layernorm_input,
                    offload_group=attn_norm_offload if attn_norm_offload else None,
                )
            hidden_state = attn_norm_offload.group_offload(hidden_state)
            with self.activation_checkpoint.checkpoint(
                self.pre_mlp_layernorm,
                enabled=self._mlp_norm_recompute_active,
            ):
                with self.fine_grained_activation_offloading(self.pre_mlp_layernorm, name="mlp_norm") as mlp_norm_offload:
                    hidden_state = self.pre_mlp_layernorm(hidden_state)
            with self.activation_checkpoint.checkpoint(
                self.mlp,
                name="mlp",
                enabled=self._dense_mlp_recompute_active,
            ):
                out = self.mlp(hidden_state)
            if self._mlp_norm_recompute_active:
                out = self.activation_checkpoint.discard_output_and_register_recompute(
                    out,
                    discard_output_module=self.mlp.last_leaf(),
                    recompute_module=self.pre_mlp_layernorm,
                    offload_group=mlp_norm_offload if mlp_norm_offload else None,
                )
            out = mlp_norm_offload.group_offload(out)
            return out

        residual = hidden_states
        with self.activation_checkpoint.checkpoint(
            self.layernorm_input,
            enabled=self._attn_norm_recompute_active,
        ):
            with self.fine_grained_activation_offloading(self.layernorm_input, name="attn_norm") as attn_norm_offload:
                hidden_state = self.layernorm_input(hidden_states)
        attention_out = self.attention(hidden_state)
        if self._attn_norm_recompute_active:
            attention_out = self.activation_checkpoint.discard_output_and_register_recompute(
                attention_out,
                discard_output_module=self.attention.last_leaf(),
                recompute_module=self.layernorm_input,
                offload_group=attn_norm_offload if attn_norm_offload else None,
            )
        hidden_state = attention_out.add(
            residual,
            enable_recompute=self.attention_residual_recompute,
            name="AttentionResidualAdd",
        )
        hidden_state = attn_norm_offload.group_offload(
            hidden_state, forced_released_tensors=[residual]
        )

        residual = hidden_state
        with self.activation_checkpoint.checkpoint(
            self.pre_mlp_layernorm,
            enabled=self._mlp_norm_recompute_active,
        ):
            with self.fine_grained_activation_offloading(self.pre_mlp_layernorm, name="mlp_norm") as mlp_norm_offload:
                hidden_state = self.pre_mlp_layernorm(hidden_state)
        with self.activation_checkpoint.checkpoint(
            self.mlp,
            name="mlp",
            enabled=self._dense_mlp_recompute_active,
        ):
            mlp_out = self.mlp(hidden_state)
        if self._mlp_norm_recompute_active:
            mlp_out = self.activation_checkpoint.discard_output_and_register_recompute(
                mlp_out,
                discard_output_module=self.mlp.last_leaf(),
                recompute_module=self.pre_mlp_layernorm,
                offload_group=mlp_norm_offload if mlp_norm_offload else None,
            )
        out = mlp_out.add(
            residual,
            enable_recompute=self.mlp_residual_recompute,
            name="MLPResidualAdd",
        )
        out = mlp_norm_offload.group_offload(out, forced_released_tensors=[residual])
        return out
    
class LLMModel(MetaModule):
    """Full model of LLM"""

    def __init__(
        self,
        layer_num: int,
        dense_layers: int=0,
        preprocess=True,
        postprocess=True,
        mtp_layer_num: int = 0,
        mtp_layer_start: int = None,
        mtp_process: bool = False,
        loss_process: bool = None,
        lm_loss_process: bool = None,
        mtp_loss_process: bool = None,
        final_layernorm_process: bool = None,
        mtp_input_factor: int = 1,
        mtp_embedding_process: bool = False,
        mtp_external_embedding: bool = False,
        mtp_owns_embedding_copy=None,
        mtp_use_dense: bool = None,
        model_config: ModelConfig = None,
        strategy: StrategyConfig = None,
        system: SystemConfig = None,
        specific_name = 'GPTModel_0'
    ) -> None:
        super().__init__(strategy, system, specific_name)
        # self.chunk_idx = chunk_idx
        self.model_config = deepcopy(model_config)
        self.recompute_granularity = "submodule"
        self.layer_num = layer_num
        self.preprocess = preprocess
        legacy_loss_process = postprocess if loss_process is None else loss_process
        self.lm_loss_process = (
            bool(legacy_loss_process)
            if lm_loss_process is None
            else bool(lm_loss_process)
        )
        self.mtp_loss_process = (
            bool(legacy_loss_process and (model_config.mtp_num_layers or 0))
            if mtp_loss_process is None
            else bool(mtp_loss_process)
        )
        self.loss_process = bool(self.lm_loss_process or self.mtp_loss_process)
        self.postprocess = self.loss_process
        self.final_layernorm_process = (
            self.loss_process
            if final_layernorm_process is None
            else bool(final_layernorm_process)
        )
        self.mtp_layer_num = int(mtp_layer_num or 0)
        self.mtp_process = bool(mtp_process or self.mtp_layer_num > 0)
        self.mtp_input_factor = max(1, int(mtp_input_factor or 1))
        self.mtp_embedding_process = bool(mtp_embedding_process)
        self.mtp_external_embedding = bool(mtp_external_embedding)
        self.mtp_owns_embedding_copy = (
            not preprocess if mtp_owns_embedding_copy is None else mtp_owns_embedding_copy
        )
        self.output_sequence_factor = (
            1 + self.mtp_layer_num
            if self.mtp_process and not self.loss_process
            else 1
        )
        self.input_sequence_factor = self.mtp_input_factor
        if self.mtp_embedding_process and not self.mtp_process:
            self.output_sequence_factor = 1 + int(model_config.mtp_num_layers or 0)
        self.activation_checkpoint = MegatronActivationCheckpoint(self)
        configure_llm_model_runtime(self)
        self.status_ready = False
        if preprocess:
            self.embedding = Embedding(
                    hidden_size=self.model_config.hidden_size,
                    vocab_size=self.model_config.vocab_size,
                    strategy=self.strategy,
                    system=self.system,
                    specific_name='LanguageModelEmbedding_0'
                )
        layer_modules = []
        for i in range(layer_num):
            enable_recompute = self.strategy.is_megatron_full_recompute_layer(i) or (
                self.strategy.is_megatron_selective_recompute
                and i < self.strategy.recompute_layer_num
            )
            attention_recompute_config = self.strategy.parse_attention_recompute(i)
            mlp_recompute_config = self.strategy.parse_mlp_recompute(i)
            layer = LLMBlock(
                    layer_idx=i,
                    enable_recompute=enable_recompute,
                    attention_recompute = attention_recompute_config,
                    mlp_recompute = mlp_recompute_config,
                    config=self.model_config,
                    strategy=self.strategy,
                    system=self.system,
                    use_dense=(i < dense_layers),
                )
            setattr(self, f'layer_{i}', layer)
            layer_modules.append(layer)
        self.layers = ModuleList(layer_modules)
        if self.mtp_embedding_process and not self.mtp_process:
            from simumax.core.transformer.mtp_module import MTPEmbeddingBlock

            self.mtp_embedding = MTPEmbeddingBlock(
                self.model_config, strategy, system,
                owns_embedding_copy=self.mtp_owns_embedding_copy,
            )
        if self.mtp_process:
            from simumax.core.transformer.mtp_module import MultiTokenPredictionBlock

            mtp_layer_start = (
                self.model_config.layer_num
                if mtp_layer_start is None
                else mtp_layer_start
            )
            if mtp_use_dense is None:
                mtp_use_dense = (self.model_config.layer_num - 1) < self.model_config.dense_layers
            self.mtp = MultiTokenPredictionBlock(
                layer_start=mtp_layer_start,
                layer_num=self.mtp_layer_num,
                config=self.model_config,
                strategy=strategy,
                system=system,
                use_dense=mtp_use_dense,
                # Megatron keeps a tied embedding replica on an MTP-only stage.
                # It has local optimizer state even though checkpoint metadata
                # marks it as shared with the pre-process embedding.
                owns_embedding_copy=self.mtp_owns_embedding_copy,
                external_embedding=self.mtp_external_embedding,
            )
            from simumax.core.native_linear_memory import share_weight
            embedding_owner = self.embedding if preprocess else None
            for mtp_layer in self.mtp.layers:
                if mtp_layer.embedding is not None:
                    if embedding_owner is None:
                        embedding_owner = mtp_layer.embedding
                    else:
                        share_weight(mtp_layer.embedding, embedding_owner)
        if self.final_layernorm_process:
            self.layernorm = LayerNorm(
                    norm_size=self.model_config.hidden_size,
                    norm_type="rms_norm",
                    use_fused_norm=self.strategy.use_fused_norm,
                    enable_recompute=False,
                    strategy=strategy,
                    system=system,
                )
        if self.loss_process:
            from simumax.core.transformer.mtp_module import TiedLinearCol

            output_linear_cls = (
                TiedLinearCol
                if self.model_config.share_embeddings_and_output_weights and preprocess
                else LinearCol
            )
            if self.lm_loss_process:
                self.linear_out = output_linear_cls(
                    layer_idx=-1,
                    input_size=self.model_config.hidden_size,
                    output_size=self.model_config.vocab_size,
                    use_bias=False,
                    enable_recompute=False,
                    strategy=strategy,
                    system=system,
                    specific_name='ColumnParallelLinear',
                    enable_fp8 = False,
                    tp_overlap_impl="megatron_native",
                )
                # Megatron's is_embedding_or_output_parameter: Muon leaves it to Adam.
                self.linear_out.is_embedding_or_output_parameter = True
                self.parallel_ce = ParallelCE(strategy=self.strategy, system=self.system, specific_name='_VocabParallelCrossEntropy')
            # A split auxiliary-loss stage needs a local output-weight replica.
            # Sharing with the main loss only removes a copy when that loss is
            # local; subsequent prediction depths reuse the first local head.
            mtp_loss_count = (
                self.model_config.mtp_num_layers or 0
                if self.mtp_loss_process
                else 0
            )
            mtp_linear_out_layers = []
            mtp_parallel_ce_layers = []
            for mtp_idx in range(mtp_loss_count):
                mtp_linear_cls = (
                    output_linear_cls
                    if mtp_idx == 0 and not self.lm_loss_process
                    else TiedLinearCol
                )
                linear_out = mtp_linear_cls(
                    layer_idx=-(mtp_idx + 2),
                    input_size=self.model_config.hidden_size,
                    output_size=self.model_config.vocab_size,
                    use_bias=False,
                    enable_recompute=False,
                    strategy=strategy,
                    system=system,
                    specific_name=f"MTPColumnParallelLinear_{mtp_idx}",
                    enable_fp8=False,
                    tp_overlap_impl="megatron_native",
                )
                linear_out.is_embedding_or_output_parameter = True
                parallel_ce = ParallelCE(
                    strategy=self.strategy,
                    system=self.system,
                    specific_name=f"MTPVocabParallelCrossEntropy_{mtp_idx}",
                )
                setattr(self, f"mtp_linear_out_{mtp_idx}", linear_out)
                setattr(self, f"mtp_parallel_ce_{mtp_idx}", parallel_ce)
                mtp_linear_out_layers.append(linear_out)
                mtp_parallel_ce_layers.append(parallel_ce)
            self.mtp_linear_out = ModuleList(mtp_linear_out_layers)
            self.mtp_parallel_ce = ModuleList(mtp_parallel_ce_layers)
            # Declare parameter sharing; runtime use counts determine the
            # accumulator lifetime independently of names or branch order.
            from simumax.core.native_linear_memory import share_weight
            output_uses = ([self.linear_out] if self.lm_loss_process else []) + mtp_linear_out_layers
            for output_use in output_uses[1:]:
                share_weight(output_use, output_uses[0])
            if self.model_config.share_embeddings_and_output_weights and preprocess and output_uses:
                share_weight(output_uses[0], self.embedding)
                for output_use in output_uses[1:]:
                    share_weight(output_use, self.embedding)
            # TODO(sherry): add loss reduce cost

    def forward(self, input_ids):
        input_ids = _as_tensor(input_ids)
        if self.preprocess:
            hidden_states = self.embedding(input_ids)
        else:
            hidden_states = input_ids

        mtp_decoder_inputs = None
        if self.mtp_external_embedding:
            factor = 1 + int(self.model_config.mtp_num_layers or 0)
            seq = hidden_states.size(1)
            if seq % factor:
                raise ValueError(
                    "MTP embedding boundary must contain hidden state and each lookup output"
                )
            parts = hidden_states.split(
                [seq // factor] * factor, dim=1, name="MTPEmbeddingBoundarySplit",
            )
            hidden_states, mtp_decoder_inputs = parts[0], parts[1:]

        mtp_hidden_parts = None
        if (
            self.loss_process
            and not self.mtp_process
            and self.mtp_input_factor > 1
        ):
            seq_dim = 1
            tensor = _as_tensor(hidden_states)
            section = tensor.size(seq_dim) // self.mtp_input_factor
            mtp_hidden_parts = tensor.split(
                [section] * self.mtp_input_factor,
                dim=seq_dim,
                name="MTPLossSplit",
            )
            hidden_states = mtp_hidden_parts[0]
        
        if self.strategy.is_megatron_full_uniform_recompute:
            chunk_size = self.strategy.recompute_layer_num
            layer_idx = 0
            while layer_idx < self.layer_num:
                chunk_end = min(layer_idx + chunk_size, self.layer_num)
                with self.activation_checkpoint.checkpoint(
                    name=f"full_layer_{layer_idx}_{chunk_end}",
                    enabled=True,
                ):
                    for chunk_layer_idx in range(layer_idx, chunk_end):
                        hidden_states = self.layers[chunk_layer_idx](hidden_states)
                layer_idx = chunk_end
        elif self.strategy.is_megatron_full_block_recompute:
            recompute_layers = min(
                self.strategy.recompute_layer_num,
                self.layer_num,
            )
            for layer_idx, layer in enumerate(self.layers):
                with self.activation_checkpoint.checkpoint(
                    name=f"full_block_layer_{layer_idx}",
                    enabled=layer_idx < recompute_layers,
                ):
                    hidden_states = layer(hidden_states)
        else:
            for layer in self.layers:
                hidden_states = layer(hidden_states)

        if self.final_layernorm_process:
            hidden_states = self.layernorm(hidden_states)

        if self.mtp_process:
            mtp_hidden_parts = (
                self.mtp(hidden_states) if mtp_decoder_inputs is None
                else self.mtp(hidden_states, mtp_decoder_inputs)
            )
        
        if self.loss_process:
            out = hidden_states
            if mtp_hidden_parts is not None:
                hidden_states = mtp_hidden_parts[0]
                out = hidden_states
            if self.lm_loss_process:
                lm_logits = self.linear_out(hidden_states)
                out = self.parallel_ce(lm_logits)
            if self.mtp_loss_process and mtp_hidden_parts is not None:
                for mtp_idx, mtp_tensor in enumerate(mtp_hidden_parts[1:]):
                    mtp_logits = self.mtp_linear_out[mtp_idx](mtp_tensor)
                    self.mtp_parallel_ce[mtp_idx](mtp_logits)
        elif self.mtp_process and mtp_hidden_parts is not None:
            out = cat(
                list(mtp_hidden_parts),
                dim=1,
                name="MTPBlockOutputConcat",
            )
        elif self.mtp_embedding_process:
            out = self.mtp_embedding(hidden_states)
        else:
            out = hidden_states
        return out
