"""Multi-token prediction modules."""

from copy import deepcopy

from simumax.core.module_base import MetaModule
from simumax.core.config import ModelConfig, StrategyConfig, SystemConfig
from simumax.core.megatron_runtime import MegatronActivationCheckpoint
from simumax.core.nn import ModuleList
from simumax.core.tensor import cat
from simumax.core.transformer.dense_module import Embedding, LayerNorm, LinearCol
from simumax.core.transformer.language_model import LLMBlock
from simumax.core.transformer.mtp_forward import (
    mtp_token_input_for_hidden as _mtp_token_input_for_hidden,
)
from simumax.core.transformer.mtp_runtime import (
    SequenceParallelScatter,
    TiedEmbedding,
    TiedLinearCol,
    TensorParallelGatherLastDim,
    configure_mtp_projection_runtime,
)
from simumax.core.transformer.tensor_shape_helpers import as_tensor as _as_tensor


class MTPProjection(MetaModule):
    """ColumnParallelLinear(2H -> H/tp) plus Megatron's explicit TP gather."""

    def __init__(
        self,
        layer_idx: int,
        config: ModelConfig,
        strategy: StrategyConfig,
        system: SystemConfig,
        enable_recompute: bool = False,
    ):
        super().__init__(strategy, system, specific_name="MTPProjection")
        self.config = deepcopy(config)
        configure_mtp_projection_runtime(self, enable_recompute)
        self.eh_proj = LinearCol(
            layer_idx=layer_idx,
            input_size=self.config.hidden_size * 2,
            output_size=self.config.hidden_size,
            use_bias=False,
            enable_recompute=False,
            strategy=strategy,
            system=system,
            specific_name="eh_proj",
            enable_fp8=True,
            tp_overlap_impl="megatron_native",
        )
        self.tp_gather = TensorParallelGatherLastDim(strategy, system)
        if self.strategy.enable_sequence_parallel:
            self.sp_scatter = SequenceParallelScatter(strategy, system)

    def forward(self, hidden_states):
        with self.activation_checkpoint.checkpoint(
            self,
            name="mtp_projection",
            enabled=self._projection_checkpoint_enabled,
        ):
            hidden_states = self.eh_proj(hidden_states)
            hidden_states = self.tp_gather(hidden_states)
            if self.strategy.enable_sequence_parallel:
                hidden_states = self.sp_scatter(hidden_states)
        return hidden_states


class MultiTokenPredictionLayer(MetaModule):
    """SimuMax model of Megatron's MultiTokenPredictionLayer."""

    def __init__(
        self,
        layer_idx: int,
        depth_idx: int,
        config: ModelConfig,
        strategy: StrategyConfig,
        system: SystemConfig,
        use_dense: bool,
        embedding_counts_weight: bool,
        external_embedding: bool = False,
    ):
        super().__init__(strategy, system, specific_name=f"MultiTokenPredictionLayer_{depth_idx}")
        self.config = deepcopy(config)
        self.layer_idx = layer_idx
        self.depth_idx = depth_idx
        self.recompute_granularity = "submodule"
        self.activation_checkpoint = MegatronActivationCheckpoint(self)
        # Megatron currently applies MTP full recompute only to ``uniform``.
        # ``block`` controls decoder layers on the local pipeline stage and
        # leaves MTP unrecomputed.
        self._full_checkpoint_enabled = (
            self.strategy.is_megatron_full_uniform_recompute
        )
        if (
            self._full_checkpoint_enabled
            and self.strategy.recompute_layer_num != 1
        ):
            # Megatron 0.19 MultiTokenPredictionBlock._checkpointed_forward:
            # "recompute_num_layers must be 1 for MTP recompute".
            raise ValueError(
                "full uniform recompute with MTP requires recompute_layer_num=1 "
                f"(got {self.strategy.recompute_layer_num})"
            )
        embedding_cls = Embedding if embedding_counts_weight else TiedEmbedding
        self.embedding = None if external_embedding else embedding_cls(
            hidden_size=self.config.hidden_size,
            vocab_size=self.config.vocab_size,
            strategy=strategy,
            system=system,
            specific_name="MTPSharedEmbedding" if embedding_counts_weight else "MTPSharedEmbeddingCompute",
        )
        self.enorm = LayerNorm(
            norm_size=self.config.hidden_size,
            norm_type="rms_norm",
            use_fused_norm=self.strategy.use_fused_norm,
            enable_recompute=False,
            strategy=strategy,
            system=system,
        )
        self.hnorm = LayerNorm(
            norm_size=self.config.hidden_size,
            norm_type="rms_norm",
            use_fused_norm=self.strategy.use_fused_norm,
            enable_recompute=False,
            strategy=strategy,
            system=system,
        )
        enable_recompute = self.strategy.is_megatron_full_uniform_recompute or (
            self.strategy.is_megatron_selective_recompute
            and layer_idx < self.strategy.recompute_layer_num
        )
        # Megatron does not checkpoint MTPProjection as an independent region.
        # For full MTP recompute, projection is inside mtp_full_layer_*;
        # selective recompute applies to the MTP transformer submodules only.
        # Keeping a second projection checkpoint here produced a spurious
        # MTPProjection/recompute_fwd pair in the trace.
        projection_recompute = False
        self.proj = MTPProjection(
            layer_idx,
            self.config,
            strategy,
            system,
            projection_recompute,
        )
        self.transformer_layer = LLMBlock(
            layer_idx=layer_idx,
            enable_recompute=enable_recompute,
            attention_recompute=self.strategy.parse_attention_recompute(layer_idx),
            mlp_recompute=self.strategy.parse_mlp_recompute(layer_idx),
            config=self.config,
            strategy=strategy,
            system=system,
            use_dense=use_dense,
            specific_name="MTPTransformerLayer",
        )
        self.final_layernorm = LayerNorm(
            norm_size=self.config.hidden_size,
            norm_type="rms_norm",
            use_fused_norm=self.strategy.use_fused_norm,
            enable_recompute=False,
            strategy=strategy,
            system=system,
        )

    def forward(self, hidden_states, decoder_input=None):
        hidden_states = _as_tensor(hidden_states)
        if decoder_input is None:
            if self.embedding is None:
                raise ValueError("MTP requires the embedding payload from its preceding stage")
            decoder_input = self.embedding(_mtp_token_input_for_hidden(self, hidden_states))
        decoder_input = self.enorm(decoder_input)
        hidden_states = self.hnorm(hidden_states)
        with self.activation_checkpoint.checkpoint(
            name=f"mtp_full_layer_{self.depth_idx}",
            enabled=self._full_checkpoint_enabled,
        ):
            hidden_states = cat(
                [decoder_input, hidden_states],
                dim=-1,
                name="MTPConcatEmbeddingHidden",
            )
            hidden_states = self.proj(hidden_states)
            hidden_states = self.transformer_layer(hidden_states)
        hidden_states = self.final_layernorm(hidden_states)
        return hidden_states


class MultiTokenPredictionBlock(MetaModule):
    """Sequential MTP depths plus optional concatenated PP output."""

    def __init__(
        self,
        layer_start: int,
        layer_num: int,
        config: ModelConfig,
        strategy: StrategyConfig,
        system: SystemConfig,
        use_dense: bool,
        owns_embedding_copy: bool,
        external_embedding: bool = False,
    ):
        super().__init__(strategy, system, specific_name="MultiTokenPredictionBlock")
        self.layer_num = max(0, int(layer_num or 0))
        self.recompute_granularity = "submodule"
        layers = []
        for i in range(self.layer_num):
            layer = MultiTokenPredictionLayer(
                layer_idx=layer_start + i,
                depth_idx=i,
                config=config,
                strategy=strategy,
                system=system,
                use_dense=use_dense,
                embedding_counts_weight=owns_embedding_copy and i == 0,
                external_embedding=external_embedding,
            )
            setattr(self, f"mtp_layer_{i}", layer)
            layers.append(layer)
        self.layers = ModuleList(layers)

    def forward(self, hidden_states, decoder_inputs=None):
        hidden_states = _as_tensor(hidden_states)
        outputs = [hidden_states]
        for index, layer in enumerate(self.layers):
            hidden_states = (
                layer(hidden_states) if decoder_inputs is None
                else layer(hidden_states, decoder_inputs[index])
            )
            outputs.append(hidden_states)
        return outputs


class MTPEmbeddingBlock(MetaModule):
    """Produce MTP lookup activations on the immediately preceding PP stage."""

    def __init__(self, config, strategy, system, *, owns_embedding_copy=True):
        super().__init__(strategy, system, specific_name="MTPEmbeddingBlock")
        embeddings = []
        for index in range(int(config.mtp_num_layers or 0)):
            cls = Embedding if owns_embedding_copy and index == 0 else TiedEmbedding
            embedding = cls(
                config.hidden_size, config.vocab_size, strategy, system,
                specific_name=f"MTPSharedEmbedding_{index}",
            )
            setattr(self, f"embedding_{index}", embedding)
            embeddings.append(embedding)
        from simumax.core.native_linear_memory import share_weight
        for embedding in embeddings[1:]:
            share_weight(embedding, embeddings[0])
        self.embeddings = ModuleList(embeddings)

    def forward(self, hidden_states):
        token_input = _mtp_token_input_for_hidden(self, hidden_states)
        outputs = [hidden_states] + [
            embedding(token_input) for embedding in self.embeddings
        ]
        return cat(outputs, dim=1, name="MTPEmbeddingBoundaryConcat")
