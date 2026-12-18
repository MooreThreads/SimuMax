"""Pipeline layout helpers for LLM perf assembly."""

from __future__ import annotations

import json
import warnings
from copy import deepcopy
from dataclasses import fields

from simumax.core.config import StrategyConfig
from simumax.core.perf_profiles import (
    LAYOUT_DECODER,
    LAYOUT_EMBEDDING,
    LAYOUT_LOSS,
    LAYOUT_MTP,
    LAYOUT_MTP_EMBEDDING,
    LAYOUT_MTP_LOSS,
    StageLayout,
    _expand_layout_expr,
)

FIRST_CHUNK = "first_stage_chunk"
MIDDLE_CHUNK = "middle_stage_chunk"
LAST_CHUNK = "last_stage_chunk"

_RECOMPUTE_CONFIG_FIELDS = {
    "enable_recompute",
    "recompute_granularity",
    "recompute_method",
    "megatron_recompute",
    "megatron_recompute_modules",
}

_RECOMPUTE_OVERRIDE_FIELDS = {
    "megatron_core_attn_checkpoint_without_output",
    "enable_recompute",
    "recompute_granularity",
    "recompute_layer_num",
    "recompute_method",
    "recompute_variance",
    "attn_recompute",
    "mla_rms_recompute",
    "mlp_recompute",
    "mlp_rms_recompute",
    "megatron_recompute",
    "megatron_recompute_modules",
}
_STAGE_STRATEGY_OVERRIDE_BLOCKLIST = {
    "stage_recompute_overrides",
    "stage_strategy_overrides",
    # W readiness/drain and the H1 order are physical-rank scheduler choices.
    "split_gemm_backward",
    "pp_overlap_wgrad",
    "overlap_moe_expert_parallel_comm",
    "wgrad_delay_schedule",
    "zbh1_warmup_rank_multiplier",
    "wgrad_delay_modules",
    "defer_routed_expert_fc1_wgrad",
}


class PerfPipelineLayoutMixin:
    """PP/VPP stage layout and stage override helpers for PerfLLM."""

    def _vp_size(self) -> int:
        layout = getattr(self.strategy, "pipeline_model_parallel_layout", None)
        if layout:
            flat = _expand_layout_expr(layout)
            if len(flat) % self.strategy.pp_size != 0:
                raise ValueError(
                    "pipeline_model_parallel_layout stage count must be divisible by pp_size, "
                    f"got stages={len(flat)}, pp_size={self.strategy.pp_size}"
                )
            return len(flat) // self.strategy.pp_size
        return max(1, int(self.strategy.interleaving_size))

    def _pipeline_layout_matrix(self):
        layout = getattr(self.strategy, "pipeline_model_parallel_layout", None)
        if not layout:
            return None
        flat = _expand_layout_expr(layout)
        if len(flat) % self.strategy.pp_size != 0:
            raise ValueError(
                "pipeline_model_parallel_layout stage count must be divisible by pp_size, "
                f"got stages={len(flat)}, pp_size={self.strategy.pp_size}"
            )
        vp_size = len(flat) // self.strategy.pp_size
        if self.strategy.interleaving_size not in (None, 1, vp_size):
            raise ValueError(
                "interleaving_size conflicts with pipeline_model_parallel_layout: "
                f"{self.strategy.interleaving_size=} vs layout vp_size={vp_size}"
            )
        return [
            [
                flat[vp_rank * self.strategy.pp_size + pp_rank]
                for vp_rank in range(vp_size)
            ]
            for pp_rank in range(self.strategy.pp_size)
        ]

    @staticmethod
    def _pipeline_layout_has_mtp_loss_split(matrix) -> bool:
        return any(
            LAYOUT_MTP_LOSS in stage
            for row in matrix
            for stage in row
        )

    def _warn_experimental_mtp_loss_split(self) -> None:
        layout_matrix = self._pipeline_layout_matrix()
        if layout_matrix is None or not self._pipeline_layout_has_mtp_loss_split(layout_matrix):
            return
        warnings.warn(
            "pipeline_model_parallel_layout token 'M' splits MTP auxiliary loss "
            "from the main LM loss. This is experimental initial support: "
            "compute/memory are modeled for a simple stage split, but extra "
            "cross-stage tied lm-head communication, optimizer sharding, and "
            "full Megatron runtime validation are not fully covered yet.",
            UserWarning,
            stacklevel=3,
        )

    def _validate_pipeline_layout_matrix(self, matrix):
        flat = [
            item
            for vp_rank in range(len(matrix[0]))
            for pp_rank in range(len(matrix))
            for item in matrix[pp_rank][vp_rank]
        ]
        mtp_num_layers = int(getattr(self.model_config, "mtp_num_layers", 0) or 0)
        if flat.count(LAYOUT_EMBEDDING) != 1:
            raise ValueError("pipeline_model_parallel_layout must contain exactly one embedding/E")
        if flat.count(LAYOUT_LOSS) != 1:
            raise ValueError("pipeline_model_parallel_layout must contain exactly one loss/L")
        if flat.count(LAYOUT_MTP_LOSS) > 1:
            raise ValueError("pipeline_model_parallel_layout supports at most one MTP-loss/M")
        if flat.count(LAYOUT_MTP_LOSS) and mtp_num_layers <= 0:
            raise ValueError("pipeline_model_parallel_layout MTP-loss/M requires mtp_num_layers > 0")
        if (
            flat.count(LAYOUT_MTP_LOSS)
            and getattr(self.model_config, "share_embeddings_and_output_weights", False)
        ):
            raise ValueError(
                "pipeline_model_parallel_layout MTP-loss/M does not support "
                "share_embeddings_and_output_weights=True"
            )
        if flat[0] != LAYOUT_EMBEDDING:
            raise ValueError("pipeline_model_parallel_layout first layer must be embedding/E")
        if flat[-1] != LAYOUT_LOSS:
            raise ValueError("pipeline_model_parallel_layout last layer must be loss/L")
        if flat.count(LAYOUT_DECODER) != self.model_config.layer_num:
            raise ValueError(
                "pipeline_model_parallel_layout decoder/t count must match model layer_num, "
                f"got {flat.count(LAYOUT_DECODER)} vs {self.model_config.layer_num}"
            )
        if flat.count(LAYOUT_MTP) != mtp_num_layers:
            raise ValueError(
                "pipeline_model_parallel_layout mtp/m count must match model mtp_num_layers, "
                f"got {flat.count(LAYOUT_MTP)} vs {mtp_num_layers}"
            )
        if flat.count(LAYOUT_MTP_EMBEDDING) > 1:
            raise ValueError("pipeline layout accepts at most one MTP embedding token 'e'")
        if LAYOUT_MTP_EMBEDDING in flat:
            pp_size, vp_size = len(matrix), len(matrix[0])
            if not mtp_num_layers:
                raise ValueError("MTP embedding token 'e' requires mtp_num_layers > 0")
            e_index = flat.index(LAYOUT_MTP_EMBEDDING)
            m_index = flat.index(LAYOUT_MTP)
            if e_index > m_index or any(item == LAYOUT_DECODER for item in flat[e_index:]):
                raise ValueError("place MTP embedding 'e' after all decoder layers and before 'm'")
            stages = [matrix[pp_rank][vp_rank] for vp_rank in range(vp_size)
                      for pp_rank in range(pp_size)]
            producer = next(i for i, stage in enumerate(stages) if LAYOUT_MTP_EMBEDDING in stage)
            consumer = next(i for i, stage in enumerate(stages) if LAYOUT_MTP in stage)
            if consumer - producer not in (0, 1) or producer // pp_size != consumer // pp_size:
                raise ValueError(
                    "MTP embedding 'e' must share the 'm' stage or immediately precede "
                    "it within the same virtual chunk round"
                )
        first_mtp = next((i for i, item in enumerate(flat) if item == LAYOUT_MTP), None)
        if first_mtp is not None and LAYOUT_DECODER in flat[first_mtp:]:
            raise ValueError("decoder/t layers must be placed before MTP/m layers")
        if first_mtp is not None and flat.index(LAYOUT_LOSS) < first_mtp:
            raise ValueError("loss/L must be placed after MTP/m layers")
        if flat.count(LAYOUT_MTP_LOSS):
            if first_mtp is None:
                raise ValueError("MTP-loss/M must be placed after MTP/m layers")
            if flat.index(LAYOUT_MTP_LOSS) < first_mtp:
                raise ValueError("MTP-loss/M must be placed after MTP/m layers")
            if flat.index(LAYOUT_LOSS) < flat.index(LAYOUT_MTP_LOSS):
                raise ValueError("loss/L must be placed after MTP-loss/M")
        for pp_rank, row in enumerate(matrix):
            for stage in row:
                if LAYOUT_MTP in stage and stage.count(LAYOUT_MTP) != mtp_num_layers:
                    raise ValueError("all MTP/m layers must be in one virtual pipeline stage")

    def _vpp_chunk_name(self, stage_name: str, virtual_rank: int) -> str:
        return f"{stage_name}_v{virtual_rank}"

    def _legacy_stage_key_for_pp_rank(self, pp_rank: int):
        if pp_rank == 0:
            return FIRST_CHUNK
        if pp_rank == self.strategy.pp_size - 1:
            return LAST_CHUNK
        return MIDDLE_CHUNK

    def _stage_name_for_pp_rank(self, pp_rank: int):
        stage_key = self._legacy_stage_key_for_pp_rank(pp_rank)
        if stage_key == FIRST_CHUNK:
            return "first"
        if stage_key == LAST_CHUNK:
            return "last"
        return "middle"

    @staticmethod
    def _dense_layers_in_range(layer_start: int, layer_num: int, dense_layers: int):
        layer_end = layer_start + layer_num
        return max(0, min(layer_end, dense_layers) - min(layer_start, dense_layers))

    def _custom_layout_virtual_final_layernorm(self, matrix, pp_rank: int):
        """Return the virtual chunks that own Megatron's final decoder layernorm."""

        if int(getattr(self.model_config, "mtp_num_layers", 0) or 0) <= 0:
            return tuple(
                LAYOUT_LOSS in matrix[pp_rank][virtual_rank]
                for virtual_rank in range(len(matrix[pp_rank]))
            )
        final_decoder_idx = self.model_config.layer_num - 1
        if final_decoder_idx < 0:
            return tuple(False for _ in range(len(matrix[pp_rank])))
        decoder_offset = 0
        result = []
        for virtual_rank in range(len(matrix[pp_rank])):
            owns_final_layernorm = False
            for cur_pp_rank in range(self.strategy.pp_size):
                decoder_count = matrix[cur_pp_rank][virtual_rank].count(LAYOUT_DECODER)
                if (
                    cur_pp_rank == pp_rank
                    and decoder_offset <= final_decoder_idx < decoder_offset + decoder_count
                ):
                    owns_final_layernorm = True
                decoder_offset += decoder_count
            result.append(owns_final_layernorm)
        return tuple(result)

    def _default_virtual_final_layernorm_for_pp_rank(self, pp_rank: int):
        vp_size = self._vp_size()
        if int(getattr(self.model_config, "mtp_num_layers", 0) or 0) <= 0:
            if pp_rank != self.strategy.pp_size - 1:
                return tuple(False for _ in range(vp_size))
            return tuple(virtual_rank == vp_size - 1 for virtual_rank in range(vp_size))
        if vp_size <= 1:
            layer_start = sum(
                self.get_num_layers_to_build(
                    self.strategy,
                    self.model_config,
                    self._stage_name_for_pp_rank(rank),
                )
                for rank in range(pp_rank)
            )
            layer_num = self.get_num_layers_to_build(
                self.strategy,
                self.model_config,
                self._stage_name_for_pp_rank(pp_rank),
            )
            final_decoder_idx = self.model_config.layer_num - 1
            return (layer_start <= final_decoder_idx < layer_start + layer_num,)
        final_decoder_idx = self.model_config.layer_num - 1
        if final_decoder_idx < 0:
            return tuple(False for _ in range(vp_size))
        result = []
        for virtual_rank in range(vp_size):
            layer_start = self._vpp_virtual_layer_start(pp_rank, virtual_rank)
            layer_num = self.get_num_layers_to_build(
                self.strategy,
                self.model_config,
                self._stage_name_for_pp_rank(pp_rank),
                virtual_pp_rank=virtual_rank,
            )
            result.append(layer_start <= final_decoder_idx < layer_start + layer_num)
        return tuple(result)

    def _vpp_virtual_layer_start(self, pp_rank: int, virtual_rank: int):
        """Megatron-style global decoder-layer offset for a virtual PP chunk."""

        vp_size = self._vp_size()
        assert vp_size > 1
        layout_matrix = self._pipeline_layout_matrix()
        if layout_matrix is not None:
            self._validate_pipeline_layout_matrix(layout_matrix)
            offset = 0
            for vpp_rank in range(virtual_rank + 1):
                pp_stop = self.strategy.pp_size if vpp_rank < virtual_rank else pp_rank
                for cur_pp_rank in range(pp_stop):
                    offset += layout_matrix[cur_pp_rank][vpp_rank].count(LAYOUT_DECODER)
            return offset
        if (
            self.strategy.num_layers_in_first_pipeline_stage is not None
            or self.strategy.num_layers_in_last_pipeline_stage is not None
        ):
            first_layers = self.strategy.num_layers_in_first_pipeline_stage or 0
            last_layers = self.strategy.num_layers_in_last_pipeline_stage or 0
            middle_stage_count = self.strategy.pp_size
            if self.strategy.num_layers_in_first_pipeline_stage is not None:
                middle_stage_count -= 1
            if self.strategy.num_layers_in_last_pipeline_stage is not None:
                middle_stage_count -= 1
            middle_layers = self.model_config.layer_num - first_layers - last_layers

            first_layers_per_virtual = (
                0
                if self.strategy.num_layers_in_first_pipeline_stage is None
                else first_layers // vp_size
            )
            last_layers_per_virtual = (
                0
                if self.strategy.num_layers_in_last_pipeline_stage is None
                else last_layers // vp_size
            )
            middle_layers_per_virtual = middle_layers // vp_size
            total_layers_per_virtual_stage = (
                first_layers_per_virtual
                + middle_layers_per_virtual
                + last_layers_per_virtual
            )

            if pp_rank == 0:
                return virtual_rank * total_layers_per_virtual_stage

            middle_pp_rank = (
                pp_rank
                if self.strategy.num_layers_in_first_pipeline_stage is None
                else pp_rank - 1
            )
            middle_layers_per_rank_per_virtual = (
                middle_layers_per_virtual // middle_stage_count
                if middle_stage_count > 0
                else 0
            )
            return (
                virtual_rank * total_layers_per_virtual_stage
                + first_layers_per_virtual
                + middle_pp_rank * middle_layers_per_rank_per_virtual
            )

        num_layers = self.model_config.layer_num
        if self.strategy.account_for_embedding_in_pipeline_split:
            num_layers += 1
        if self.strategy.account_for_loss_in_pipeline_split:
            num_layers += 1
        assert num_layers % self.strategy.pp_size == 0
        num_layers_per_pipeline_rank = num_layers // self.strategy.pp_size
        assert num_layers_per_pipeline_rank % vp_size == 0
        num_layers_per_virtual_rank = num_layers_per_pipeline_rank // vp_size
        total_layers_per_virtual_stage = num_layers // vp_size
        offset = (
            virtual_rank * total_layers_per_virtual_stage
            + pp_rank * num_layers_per_virtual_rank
        )
        if self.strategy.account_for_embedding_in_pipeline_split and not (
            virtual_rank == 0 and pp_rank == 0
        ):
            offset -= 1
        return offset

    def _vpp_virtual_dense_layers_for_pp_rank(self, pp_rank: int):
        if self._vp_size() <= 1:
            return ()

        stage_name = self._stage_name_for_pp_rank(pp_rank)
        return tuple(
            self._dense_layers_in_range(
                self._vpp_virtual_layer_start(pp_rank, virtual_rank),
                self.get_num_layers_to_build(
                    self.strategy,
                    self.model_config,
                    stage_name,
                    virtual_pp_rank=virtual_rank,
                ),
                self.model_config.dense_layers,
            )
            for virtual_rank in range(self._vp_size())
        )

    def _stage_dense_layers_for_layout(
        self,
        pp_rank: int,
        layer_start: int,
        layer_num: int,
        virtual_dense_layers: tuple,
    ):
        if self._vp_size() <= 1:
            return self._dense_layers_in_range(
                layer_start,
                layer_num,
                self.model_config.dense_layers,
            )

        return sum(virtual_dense_layers)

    def _has_stage_overrides(self):
        return bool(
            getattr(self.strategy, "stage_recompute_overrides", None)
            or getattr(self.strategy, "stage_strategy_overrides", None)
        )

    def _has_stage_recompute_overrides(self):
        return self._has_stage_overrides()

    def _stage_recompute_key_candidates(
        self,
        *,
        pp_rank: int,
        stage_key: str,
        chunk_name: str = None,
        virtual_rank: int = None,
        vpp_chunk_name: str = None,
    ):
        stage_name = self._stage_name_for_pp_rank(pp_rank)
        result_stage_key = {
            FIRST_CHUNK: "first_stage",
            MIDDLE_CHUNK: "middle_stage",
            LAST_CHUNK: "last_stage",
        }.get(stage_key, stage_key)
        candidates = [
            "all",
            "default",
            stage_name,
            result_stage_key,
            stage_key,
            f"pp_stage_{pp_rank}",
            str(pp_rank),
        ]
        if chunk_name:
            candidates.append(chunk_name)
        if virtual_rank is not None:
            virtual_candidates = []
            for candidate in candidates:
                virtual_candidates.extend(
                    [
                        f"{candidate}.v{virtual_rank}",
                        f"{candidate}_v{virtual_rank}",
                    ]
                )
            candidates.extend(virtual_candidates)
        if vpp_chunk_name:
            candidates.append(vpp_chunk_name)
        return candidates

    def _stage_override_for_map(
        self,
        overrides,
        *,
        pp_rank: int,
        stage_key: str,
        chunk_name: str = None,
        virtual_rank: int = None,
        vpp_chunk_name: str = None,
    ):
        merged = {}
        for key in self._stage_recompute_key_candidates(
            pp_rank=pp_rank,
            stage_key=stage_key,
            chunk_name=chunk_name,
            virtual_rank=virtual_rank,
            vpp_chunk_name=vpp_chunk_name,
        ):
            value = overrides.get(key)
            if value:
                merged.update(deepcopy(value))
        return merged

    def _stage_recompute_override(
        self,
        *,
        pp_rank: int,
        stage_key: str,
        chunk_name: str = None,
        virtual_rank: int = None,
        vpp_chunk_name: str = None,
    ):
        return self._stage_override_for_map(
            getattr(self.strategy, "stage_recompute_overrides", None) or {},
            pp_rank=pp_rank,
            stage_key=stage_key,
            chunk_name=chunk_name,
            virtual_rank=virtual_rank,
            vpp_chunk_name=vpp_chunk_name,
        )

    def _stage_strategy_override(
        self,
        *,
        pp_rank: int,
        stage_key: str,
        chunk_name: str = None,
        virtual_rank: int = None,
        vpp_chunk_name: str = None,
    ):
        return self._stage_override_for_map(
            getattr(self.strategy, "stage_strategy_overrides", None) or {},
            pp_rank=pp_rank,
            stage_key=stage_key,
            chunk_name=chunk_name,
            virtual_rank=virtual_rank,
            vpp_chunk_name=vpp_chunk_name,
        )

    def _normalize_stage_recompute_strategy(
        self,
        local_strategy: StrategyConfig,
        *,
        override: dict,
        layer_num: int,
    ):
        if not override:
            return local_strategy

        if (
            "recompute_granularity" in override
            and "enable_recompute" not in override
            and override["recompute_granularity"] is not None
        ):
            local_strategy.enable_recompute = True

        # Only an override that touches the recompute configuration resets
        # the recompute layer count to the stage's layers.
        recompute_overridden = bool(_RECOMPUTE_CONFIG_FIELDS & set(override))
        granularity_changed = (
            "recompute_granularity" in override
            and override["recompute_granularity"] != self.strategy.recompute_granularity
        )
        if (
            local_strategy.recompute_granularity == "selective_recompute"
            and "recompute_method" not in override
        ):
            # A full_block -> selective override must not inherit block/uniform.
            local_strategy.recompute_method = None
        if "recompute_layer_num" not in override and local_strategy.recompute_granularity:
            if (
                local_strategy.recompute_granularity == "full_block"
                and local_strategy.recompute_method == "uniform"
            ):
                # Uniform recompute_layer_num is the checkpoint chunk size, not a
                # layer count: keep the inherited value, or Megatron's 1 when the
                # override switches into uniform full recompute.
                if granularity_changed or "recompute_method" in override:
                    local_strategy.recompute_layer_num = 1
            elif recompute_overridden:
                local_strategy.recompute_layer_num = layer_num
            # Otherwise keep the inherited count; it is clamped to the local
            # layer count below.

        if not local_strategy.enable_recompute:
            local_strategy.recompute_granularity = None
            local_strategy.recompute_layer_num = 0
            local_strategy.recompute_variance = False
            local_strategy.attn_recompute = False
            local_strategy.mla_rms_recompute = False
            local_strategy.mlp_recompute = False
            local_strategy.mlp_rms_recompute = False
            local_strategy.megatron_recompute = False
            local_strategy.megatron_recompute_modules = None
            return local_strategy

        if local_strategy.recompute_granularity not in (
            "selective_recompute",
            "full_block",
        ):
            local_strategy.megatron_recompute = False
            local_strategy.megatron_recompute_modules = None
        if (
            local_strategy.recompute_granularity == "full_block"
            and granularity_changed
            and "recompute_method" not in override
        ):
            # Preserve the rejection for a stage override that only flips
            # selective -> full_block.  Megatron full recompute must name its
            # method explicitly: ``block`` or ``uniform``.
            local_strategy.megatron_recompute = False
            local_strategy.megatron_recompute_modules = None

        if not local_strategy.is_megatron_full_uniform_recompute:
            local_layer_limit = (
                layer_num
                if layer_num > 0
                else int(local_strategy.recompute_layer_num)
            )
            local_strategy.recompute_layer_num = max(
                0,
                min(
                    int(local_strategy.recompute_layer_num),
                    local_layer_limit,
                ),
            )
        if local_strategy.recompute_granularity == "full_block":
            local_strategy.recompute_variance = False
        return local_strategy

    def _validate_recompute_strategy(self, strategy: StrategyConfig):
        assert strategy.recompute_granularity is None or (
            strategy.recompute_granularity in strategy.valid_recompute_granularity
        ), (
            f"recompute_granularity {strategy.recompute_granularity} must be in "
            f"[{','.join(strategy.valid_recompute_granularity)}]"
        )
        assert strategy.recompute_layer_num >= 0
        if strategy.has_active_legacy_recompute_config:
            raise NotImplementedError(
                "Legacy recompute is no longer supported in stage overrides. "
                "Use megatron_recompute=True with megatron_recompute_modules."
            )
        if strategy.has_legacy_recompute_flags and not strategy.megatron_recompute:
            raise NotImplementedError(
                "Legacy selective recompute flags are no longer supported in "
                "stage overrides."
            )
        if not strategy.megatron_recompute:
            assert not strategy.megatron_recompute_module_set, (
                "megatron_recompute_modules requires megatron_recompute=True"
            )
            return

        strategy.sanity_check()

    @staticmethod
    def _stage_strategy_signature(strategy: StrategyConfig):
        return tuple(
            (field, json.dumps(getattr(strategy, field), sort_keys=True))
            for field in sorted(PerfPipelineLayoutMixin._stage_strategy_override_fields())
        )

    @staticmethod
    def _recompute_strategy_signature(strategy: StrategyConfig):
        return PerfPipelineLayoutMixin._stage_strategy_signature(strategy)

    @staticmethod
    def _stage_strategy_override_fields():
        return {
            field.name
            for field in fields(StrategyConfig)
            if field.name not in _STAGE_STRATEGY_OVERRIDE_BLOCKLIST
        }

    def _strategy_for_stage(
        self,
        *,
        pp_rank: int,
        stage_key: str,
        layer_num: int,
        chunk_name: str = None,
        virtual_rank: int = None,
        vpp_chunk_name: str = None,
    ):
        recompute_override = self._stage_recompute_override(
            pp_rank=pp_rank,
            stage_key=stage_key,
            chunk_name=chunk_name,
            virtual_rank=virtual_rank,
            vpp_chunk_name=vpp_chunk_name,
        )
        strategy_override = self._stage_strategy_override(
            pp_rank=pp_rank,
            stage_key=stage_key,
            chunk_name=chunk_name,
            virtual_rank=virtual_rank,
            vpp_chunk_name=vpp_chunk_name,
        )
        if recompute_override:
            unknown_recompute_fields = set(recompute_override) - _RECOMPUTE_OVERRIDE_FIELDS
            assert not unknown_recompute_fields, (
                f"stage_recompute_overrides only supports recompute fields, "
                f"got {sorted(unknown_recompute_fields)}"
            )
        if strategy_override:
            unknown_strategy_fields = (
                set(strategy_override) - self._stage_strategy_override_fields()
            )
            assert not unknown_strategy_fields, (
                f"stage_strategy_overrides only supports StrategyConfig fields, "
                f"got {sorted(unknown_strategy_fields)}"
            )
        override = {}
        override.update(recompute_override)
        override.update(strategy_override)
        if not override:
            return self.strategy

        local_strategy = deepcopy(self.strategy)
        for field, value in override.items():
            setattr(local_strategy, field, deepcopy(value))
        local_strategy = self._normalize_stage_recompute_strategy(
            local_strategy,
            override=override,
            layer_num=layer_num,
        )
        local_strategy.sanity_check()
        self._validate_recompute_strategy(local_strategy)
        return local_strategy

    def _stage_recompute_signature(self, pp_rank: int, stage_key: str, layer_num: int):
        strategy = self._strategy_for_stage(
            pp_rank=pp_rank,
            stage_key=stage_key,
            layer_num=layer_num,
        )
        return self._recompute_strategy_signature(strategy)

    def _mtp_layer_uses_dense(self):
        if int(getattr(self.model_config, "mtp_num_layers", 0) or 0) <= 0:
            return False
        if self.model_config.layer_num <= 0:
            return False
        return (self.model_config.layer_num - 1) < self.model_config.dense_layers

    def _build_physical_stage_layouts(self):
        layout_matrix = self._pipeline_layout_matrix()
        if layout_matrix is not None:
            self._validate_pipeline_layout_matrix(layout_matrix)
            split_mtp_loss = self._pipeline_layout_has_mtp_loss_split(layout_matrix)
            split_mtp_embedding = any(
                LAYOUT_MTP_EMBEDDING in stage for row in layout_matrix for stage in row
            )
            layouts = []
            decoder_offset = 0
            mtp_offset = 0
            prev_output_factor = 1
            for pp_rank in range(self.strategy.pp_size):
                stage_key = self._legacy_stage_key_for_pp_rank(pp_rank)
                row = layout_matrix[pp_rank]
                items = [item for stage in row for item in stage]
                layer_start = decoder_offset
                layer_num = items.count(LAYOUT_DECODER)
                dense_layers = self._dense_layers_in_range(
                    layer_start,
                    layer_num,
                    self.model_config.dense_layers,
                )
                if self._vp_size() <= 1:
                    virtual_dense_layers = (dense_layers,)
                else:
                    virtual_dense_layers = tuple(
                        self._dense_layers_in_range(
                            self._vpp_virtual_layer_start(pp_rank, virtual_rank),
                            row[virtual_rank].count(LAYOUT_DECODER),
                            self.model_config.dense_layers,
                        )
                        for virtual_rank in range(self._vp_size())
                    )
                mtp_layer_num = items.count(LAYOUT_MTP)
                virtual_mtp_layers = tuple(
                    stage.count(LAYOUT_MTP) for stage in row
                )
                virtual_final_layernorm = self._custom_layout_virtual_final_layernorm(
                    layout_matrix,
                    pp_rank,
                )
                mtp_process = mtp_layer_num > 0
                mtp_embedding_process = LAYOUT_MTP_EMBEDDING in items
                mtp_external_embedding = (
                    split_mtp_embedding and mtp_process and not mtp_embedding_process
                )
                lm_loss_process = LAYOUT_LOSS in items
                mtp_loss_process = (
                    LAYOUT_MTP_LOSS in items
                    or (lm_loss_process and not split_mtp_loss)
                )
                loss_process = lm_loss_process or mtp_loss_process
                output_factor = (
                    1 + mtp_layer_num
                    if mtp_process and not loss_process
                    else 1
                )
                if mtp_embedding_process and not mtp_process:
                    output_factor = 1 + int(self.model_config.mtp_num_layers or 0)
                layouts.append(
                    StageLayout(
                        pp_rank=pp_rank,
                        stage_key=stage_key,
                        layer_start=layer_start,
                        layer_num=layer_num,
                        dense_layers=dense_layers,
                        virtual_dense_layers=virtual_dense_layers,
                        preprocess=(LAYOUT_EMBEDDING in items),
                        postprocess=loss_process,
                        final_layernorm_process=any(virtual_final_layernorm),
                        recompute_signature=self._stage_recompute_signature(
                            pp_rank,
                            stage_key,
                            layer_num,
                        ),
                        mtp_layer_start=mtp_offset,
                        mtp_layer_num=mtp_layer_num,
                        virtual_mtp_layers=virtual_mtp_layers,
                        virtual_final_layernorm=virtual_final_layernorm,
                        mtp_process=mtp_process,
                        loss_process=loss_process,
                        lm_loss_process=lm_loss_process,
                        mtp_loss_process=mtp_loss_process,
                        mtp_input_factor=prev_output_factor,
                        mtp_embedding_process=mtp_embedding_process,
                        mtp_external_embedding=mtp_external_embedding,
                    )
                )
                decoder_offset += layer_num
                mtp_offset += mtp_layer_num
                prev_output_factor = output_factor
            assert decoder_offset == self.model_config.layer_num
            assert mtp_offset == int(getattr(self.model_config, "mtp_num_layers", 0) or 0)
            return layouts

        layouts = []
        layer_start = 0
        mtp_num_layers = int(getattr(self.model_config, "mtp_num_layers", 0) or 0)
        for pp_rank in range(self.strategy.pp_size):
            stage_key = self._legacy_stage_key_for_pp_rank(pp_rank)
            stage_name = self._stage_name_for_pp_rank(pp_rank)
            layer_num = self.get_num_layers_to_build(
                self.strategy,
                self.model_config,
                stage_name,
            )
            virtual_dense_layers = self._vpp_virtual_dense_layers_for_pp_rank(pp_rank)
            dense_layers = self._stage_dense_layers_for_layout(
                pp_rank,
                layer_start,
                layer_num,
                virtual_dense_layers,
            )
            virtual_final_layernorm = self._default_virtual_final_layernorm_for_pp_rank(pp_rank)
            layouts.append(
                StageLayout(
                    pp_rank=pp_rank,
                    stage_key=stage_key,
                    layer_start=layer_start,
                    layer_num=layer_num,
                    dense_layers=dense_layers,
                    virtual_dense_layers=virtual_dense_layers,
                    preprocess=(pp_rank == 0),
                    postprocess=(pp_rank == self.strategy.pp_size - 1),
                    final_layernorm_process=any(virtual_final_layernorm),
                    recompute_signature=self._stage_recompute_signature(
                        pp_rank,
                        stage_key,
                        layer_num,
                    ),
                    mtp_layer_start=0,
                    mtp_layer_num=(
                        mtp_num_layers
                        if pp_rank == self.strategy.pp_size - 1
                        else 0
                    ),
                    virtual_mtp_layers=(
                        tuple(
                            mtp_num_layers if virtual_rank == self._vp_size() - 1 else 0
                            for virtual_rank in range(self._vp_size())
                        )
                        if pp_rank == self.strategy.pp_size - 1
                        else tuple(0 for _ in range(self._vp_size()))
                    ),
                    virtual_final_layernorm=virtual_final_layernorm,
                    mtp_process=(
                        mtp_num_layers > 0 and pp_rank == self.strategy.pp_size - 1
                    ),
                    loss_process=(pp_rank == self.strategy.pp_size - 1),
                    lm_loss_process=(pp_rank == self.strategy.pp_size - 1),
                    mtp_loss_process=(
                        mtp_num_layers > 0 and pp_rank == self.strategy.pp_size - 1
                    ),
                    mtp_input_factor=1,
                )
            )
            layer_start += layer_num
        assert layer_start == self.model_config.layer_num, (
            f"PP stage layout covers {layer_start} transformer layers, "
            f"expected {self.model_config.layer_num}"
        )
        return layouts

    def _canonical_middle_signature(self, layouts):
        middle_layouts = [layout for layout in layouts if layout.stage_key == MIDDLE_CHUNK]
        if not middle_layouts:
            return None
        counts = {}
        max_rank = {}
        for layout in middle_layouts:
            counts[layout.signature] = counts.get(layout.signature, 0) + 1
            max_rank[layout.signature] = max(max_rank.get(layout.signature, -1), layout.pp_rank)
        return max(counts, key=lambda sig: (counts[sig], max_rank[sig]))

    def _chunk_name_for_layout(self, layout: StageLayout, canonical_middle_signature, signature_to_chunk):
        if layout.stage_key == FIRST_CHUNK:
            return FIRST_CHUNK
        if layout.stage_key == LAST_CHUNK:
            return LAST_CHUNK
        if layout.signature == canonical_middle_signature:
            return MIDDLE_CHUNK
        if layout.signature not in signature_to_chunk:
            signature_to_chunk[layout.signature] = f"pp_stage_{layout.pp_rank}_chunk"
        return signature_to_chunk[layout.signature]

    def _pp_rank_chunk_name(self, pp_rank: int):
        return self.pp_stage_chunk_names.get(
            pp_rank,
            self._legacy_stage_key_for_pp_rank(pp_rank),
        )

    def _iter_pp_rank_chunks(self):
        for pp_rank in range(self.strategy.pp_size):
            yield pp_rank, self._pp_rank_chunk_name(pp_rank)

    def _ordered_model_chunk_names(self):
        seen = set()
        names = []
        for _, chunk_name in self._iter_pp_rank_chunks():
            if chunk_name not in seen and chunk_name in self.model_chunk_dict:
                seen.add(chunk_name)
                names.append(chunk_name)
        for chunk_name in self.model_chunk_dict:
            if chunk_name not in seen:
                names.append(chunk_name)
        return names

    def _uses_legacy_stage_result_keys(self):
        if self.strategy.pp_size <= 2:
            return True
        return all(
            self._pp_rank_chunk_name(pp_rank) == MIDDLE_CHUNK
            for pp_rank in range(1, self.strategy.pp_size - 1)
        )
