"""Perf-side layout and profile-cache helpers for LLM analysis."""

from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, Tuple

from simumax.core.model_struct import ActivationInfo
from simumax.core.transformer.language_model import (
    LLMModel,
    PeakPoint,
    collect_all_gemm_cost_info,
)

STRAGGLER_BASE_FACTOR = 0.09

LAYOUT_EMBEDDING = "embedding"
LAYOUT_DECODER = "decoder"
LAYOUT_MTP = "mtp"
LAYOUT_MTP_EMBEDDING = "mtp_embedding"
LAYOUT_MTP_LOSS = "mtp_loss"
LAYOUT_LOSS = "loss"


# Search-only caches should be keyed by every strategy field that can change a
# unit's own local single-batch behavior. Candidate assembly knobs such as
# `pp_size` / `micro_batch_num` / PP networking stay out so they can be
# recomputed per layout.
_SEARCH_CACHE_ASSEMBLY_ONLY_STRATEGY_FIELDS = {
    "world_size",
    "pp_size",
    "micro_batch_num",
    "num_layers_in_first_pipeline_stage",
    "num_layers_in_last_pipeline_stage",
    "account_for_embedding_in_pipeline_split",
    "account_for_loss_in_pipeline_split",
    "interleaving_size",
    "microbatch_group_size_per_vp_stage",
    # Whole-chunk cache keys carry the resolved stage contents and local
    # strategy separately. Keeping global layout/override maps here would
    # prevent reuse of an identical stage across neighboring layouts.
    "pipeline_model_parallel_layout",
    "stage_recompute_overrides",
    "stage_strategy_overrides",
    "pp_comm_async",
    "enable_straggler_model",
    "straggler_base_factor",
    "pp_net",
    "pp_backend",
    "dp_net",
    "edp_net",
    # Derived assembly/report fields; keeping them would only fragment hits.
    "global_batch_size",
    "parallelism",
    "recompute_status",
    "shard_size",
    "net",
}


def _expand_layout_expr(layout_str: str) -> list:
    """Parse E/t/m/M/L layouts and SimuMax's MTP-embedding extension e."""
    layout_str = re.sub(r"\s+", "", layout_str.replace(",", ""))
    patterns = [
        r'\(([^)]+)\)\*(\d+)',
        r'(.)\*(\d+)',
    ]
    changed = True
    while changed:
        changed = False
        for pattern in patterns:
            new_value = re.sub(
                pattern,
                lambda match: match.group(1) * int(match.group(2)),
                layout_str,
            )
            if new_value != layout_str:
                changed = True
                layout_str = new_value
    char_map = {
        "E": LAYOUT_EMBEDDING,
        "t": LAYOUT_DECODER,
        "m": LAYOUT_MTP,
        "e": LAYOUT_MTP_EMBEDDING,
        "M": LAYOUT_MTP_LOSS,
        "L": LAYOUT_LOSS,
    }
    stages = []
    for stage in layout_str.split("|"):
        items = []
        for char in stage:
            if char not in char_map:
                raise ValueError(
                    f"Invalid pipeline_model_parallel_layout character {char!r}; "
                    "expected one of E, t, e, m, M, L."
                )
            items.append(char_map[char])
        stages.append(items)
    return stages


class CachedChunkProfile:
    # Keep only summary objects here. Reusing a full LLMModel across layout tasks
    # leaks the old strategy/system references and can corrupt later assembly.
    def __init__(
        self,
        *,
        layer_num: int,
        main_grad_element_size: int,
        model_info,
        compute_info,
        cost_info,
        all_gemm_cost_info,
        miss_efficiency=None,
        input_sequence_factor: int = 1,
        output_sequence_factor: int = 1,
    ) -> None:
        self.layer_num = layer_num
        self.main_grad_element_size = main_grad_element_size
        self.input_sequence_factor = input_sequence_factor
        self.output_sequence_factor = output_sequence_factor
        self._model_info = model_info
        self._compute_info = compute_info
        self._cost_info = cost_info
        self._all_gemm_cost_info = deepcopy(all_gemm_cost_info)
        self._miss_efficiency = deepcopy(miss_efficiency or {})
        # Search-only runtime descriptions; never retain a mutable model tree.
        self.offload_groups = None
        self.offload_backward_points = None
        self.forward_runtime_stream_summary = None
        self.offload_timing_summary = None
        self.offload_timing_enabled = False
        self._overlap_schedule_records = []

    @classmethod
    def from_model_chunk(cls, model_chunk: LLMModel, miss_efficiency=None):
        profile = cls(
            layer_num=model_chunk.layer_num,
            main_grad_element_size=model_chunk.main_grad_element_size,
            model_info=model_chunk.get_model_info(),
            compute_info=model_chunk.get_compute_info(),
            cost_info=model_chunk.get_cost_info(),
            all_gemm_cost_info=collect_all_gemm_cost_info(model_chunk),
            miss_efficiency=miss_efficiency,
            input_sequence_factor=model_chunk.input_sequence_factor,
            output_sequence_factor=model_chunk.output_sequence_factor,
        )
        profile._overlap_schedule_records = model_chunk.get_overlap_schedule_records()
        from simumax.core.gemm_backward import candidate_wgrad_specs

        profile.wgrad_candidate_specs = candidate_wgrad_specs(model_chunk)
        if model_chunk.strategy.overlap_moe_expert_parallel_comm:
            from simumax.core.ep_overlap_perf import ep_transfer_times
            profile.ep_transfer_ms = ep_transfer_times(model_chunk)
        return profile

    def get_overlap_schedule_records(self):
        return deepcopy(self._overlap_schedule_records)

    def get_model_info(self):
        return self._model_info

    def get_compute_info(self):
        return self._compute_info

    def get_cost_info(self):
        return self._cost_info

    def get_all_gemm_cost_info(self):
        return deepcopy(self._all_gemm_cost_info)

    @property
    def miss_efficiency(self):
        return self._miss_efficiency


@dataclass(frozen=True)
class StageLayout:
    pp_rank: int
    stage_key: str
    layer_start: int
    layer_num: int
    dense_layers: int
    virtual_dense_layers: tuple
    preprocess: bool
    postprocess: bool
    final_layernorm_process: bool = False
    recompute_signature: tuple = ()
    mtp_layer_start: int = 0
    mtp_layer_num: int = 0
    virtual_mtp_layers: tuple = ()
    virtual_final_layernorm: tuple = ()
    mtp_process: bool = False
    loss_process: bool = False
    lm_loss_process: bool = False
    mtp_loss_process: bool = False
    mtp_input_factor: int = 1
    mtp_embedding_process: bool = False
    mtp_external_embedding: bool = False

    @property
    def signature(self):
        return (
            self.layer_num,
            self.dense_layers,
            self.virtual_dense_layers,
            self.preprocess,
            self.postprocess,
            self.final_layernorm_process,
            self.recompute_signature,
            self.mtp_layer_num,
            self.virtual_mtp_layers,
            self.virtual_final_layernorm,
            self.mtp_process,
            self.loss_process,
            self.lm_loss_process,
            self.mtp_loss_process,
            self.mtp_input_factor,
            self.mtp_embedding_process,
            self.mtp_external_embedding,
        )


@dataclass(frozen=True)
class CachedDiscardReplayLeaf:
    leaf_index: int
    full_name: str
    current_full_module_path: str
    fwd_peak_mem_no_cache: float


@dataclass(frozen=True)
class CachedLeafActivationProfile:
    full_name: str
    current_full_module_path: str
    enable_recompute: bool
    recompute_status: str
    offload_inputs: bool
    input_mem_bytes: float
    checkpoint_input_cache_bytes: float
    activation_mem_cache: float
    fwd_peak_mem_no_cache: float
    bwd_peak_mem_no_cache: float
    forward_cache_bytes: float
    checkpoint_extra_input_cache_bytes: int
    uses_segment_recompute: bool
    discard_regions: Tuple[Tuple[CachedDiscardReplayLeaf, ...], ...]


class CachedUnitRuntimeProfile:
    def __init__(
        self,
        *,
        compute_info,
        cost_info,
        all_gemm_cost_info,
        leaf_profiles,
        miss_efficiency,
    ) -> None:
        self._compute_info = compute_info
        self._cost_info = cost_info
        self._all_gemm_cost_info = deepcopy(all_gemm_cost_info)
        self._leaf_profiles = tuple(leaf_profiles)
        self._miss_efficiency = deepcopy(miss_efficiency)

    @classmethod
    def from_model_chunk(cls, model_chunk: LLMModel):
        leaf_profiles = []
        leaves = model_chunk.get_all_leaf_modules()
        leaf_indices = {id(leaf): index for index, leaf in enumerate(leaves)}
        for leaf in leaves:
            act_info = leaf.get_act_info()
            leaf_profiles.append(
                CachedLeafActivationProfile(
                    full_name=leaf.full_name,
                    current_full_module_path=leaf.current_full_module_path,
                    enable_recompute=leaf.enable_recompute,
                    recompute_status=leaf.recompute_status,
                    offload_inputs=leaf.offload_inputs,
                    input_mem_bytes=leaf.all_input_element_num(),
                    checkpoint_input_cache_bytes=leaf.effective_checkpoint_input_cache_mem(),
                    activation_mem_cache=act_info.activation_mem_cache,
                    fwd_peak_mem_no_cache=act_info.fwd_peak_mem_no_cache,
                    bwd_peak_mem_no_cache=act_info.bwd_peak_mem_no_cache,
                    forward_cache_bytes=leaf.forward_activation_cache_mem(),
                    checkpoint_extra_input_cache_bytes=int(
                        getattr(leaf, "checkpoint_extra_input_cache_bytes", 0)
                    ),
                    uses_segment_recompute=model_chunk._uses_segment_recompute(leaf),
                    discard_regions=tuple(
                        tuple(CachedDiscardReplayLeaf(
                            leaf_index=leaf_indices[id(body_leaf)],
                            full_name=body_leaf.full_name,
                            current_full_module_path=body_leaf.current_full_module_path,
                            fwd_peak_mem_no_cache=body_leaf.get_act_info().fwd_peak_mem_no_cache,
                        ) for body_leaf in region.leaves
                          if not model_chunk._is_recompute_transparent_leaf(body_leaf))
                        for region in getattr(leaf, "megatron_discard_recompute_regions", [])
                    ),
                )
            )
        return cls(
            compute_info=model_chunk.get_compute_info(),
            cost_info=model_chunk.get_cost_info(),
            all_gemm_cost_info=collect_all_gemm_cost_info(model_chunk),
            leaf_profiles=leaf_profiles,
            miss_efficiency=deepcopy(getattr(model_chunk.system, "miss_efficiency", {})),
        )

    @property
    def compute_info(self):
        return self._compute_info

    @property
    def cost_info(self):
        return self._cost_info

    @property
    def all_gemm_cost_info(self):
        return deepcopy(self._all_gemm_cost_info)

    @property
    def leaf_profiles(self):
        return self._leaf_profiles

    @property
    def miss_efficiency(self):
        return self._miss_efficiency


class CachedUnitModelProfile:
    def __init__(self, *, main_grad_element_size: int, model_info) -> None:
        self.main_grad_element_size = main_grad_element_size
        self._model_info = model_info

    @classmethod
    def from_model_chunk(cls, model_chunk: LLMModel):
        return cls(
            main_grad_element_size=model_chunk.main_grad_element_size,
            model_info=model_chunk.get_model_info(),
        )

    @property
    def model_info(self):
        return self._model_info


class _SearchLeafState:
    def __init__(
        self,
        leaf_profile: CachedLeafActivationProfile,
        *,
        layer_idx: int | None = None,
        unit_tag: str = "",
    ) -> None:
        display_prefix = unit_tag
        if layer_idx is not None:
            display_prefix = f"{display_prefix}layer_{layer_idx}"
        if display_prefix:
            display_prefix = f"[{display_prefix}] "

        self.full_name = f"{display_prefix}{leaf_profile.full_name}"
        self.current_full_module_path = f"{display_prefix}{leaf_profile.current_full_module_path}"
        self.enable_recompute = leaf_profile.enable_recompute
        self.recompute_status = leaf_profile.recompute_status
        self.offload_inputs = leaf_profile.offload_inputs
        self._input_mem_bytes = leaf_profile.input_mem_bytes
        self._checkpoint_input_cache_bytes = leaf_profile.checkpoint_input_cache_bytes
        self._forward_cache_bytes = leaf_profile.forward_cache_bytes
        self.checkpoint_extra_input_cache_bytes = leaf_profile.checkpoint_extra_input_cache_bytes
        self.uses_segment_recompute = leaf_profile.uses_segment_recompute
        self.megatron_discard_recompute_regions = []
        self.is_recompute_forward_finished = False
        self.is_leaf_module = True

        act_info = ActivationInfo(
            activation_mem_cache=leaf_profile.activation_mem_cache,
            fwd_peak_mem_no_cache=leaf_profile.fwd_peak_mem_no_cache,
        )
        act_info.bwd_peak_mem_no_cache = leaf_profile.bwd_peak_mem_no_cache
        self._act_info = act_info

    def get_act_info(self):
        return self._act_info

    def all_input_element_num(self):
        return self._input_mem_bytes

    def checkpoint_input_cache_mem(self):
        return self._checkpoint_input_cache_bytes

    def effective_checkpoint_input_cache_mem(self):
        return self._checkpoint_input_cache_bytes

    def forward_activation_cache_mem(self):
        return self._forward_cache_bytes


@dataclass(frozen=True)
class _SearchRecomputeRegion:
    # Per-candidate views; the cache stores pure replay-leaf descriptions.
    leaves: tuple


class _SearchDiscardReplayState:
    def __init__(self, profile, prefix):
        self.full_name = prefix + profile.full_name
        self.current_full_module_path = prefix + profile.current_full_module_path
        self._act_info = ActivationInfo(fwd_peak_mem_no_cache=profile.fwd_peak_mem_no_cache)

    def get_act_info(self):
        return self._act_info


class _SearchActivationModel:
    full_name = "search_chunk"

    def __init__(self, leaves):
        self.leaves = leaves

    def get_all_leaf_modules(self):
        return self.leaves

    @staticmethod
    def _uses_segment_recompute(leaf):
        return leaf.uses_segment_recompute


_LLM_CHUNK_PROFILE_CACHE: Dict[Tuple, Tuple[CachedChunkProfile, PeakPoint]] = {}
_LLM_UNIT_RUNTIME_PROFILE_CACHE: Dict[Tuple, CachedUnitRuntimeProfile] = {}
_LLM_UNIT_MODEL_PROFILE_CACHE: Dict[Tuple, CachedUnitModelProfile] = {}


def get_effective_straggler_sample_count(
    world_size: int,
    num_per_node: int,
    dp_size: int,
    edp_size: int,
) -> int:
    """Estimate the number of independent machine-level straggler samples.

    SimuMax assumes GPUs on the same node are performance-stable, while node-to-
    node runtime can fluctuate. Under that assumption, the effective sample
    count should be limited by:

    - how many nodes are present
    - how many dense-DP replicas are active
    - how many expert-DP replicas are active

    Using min(node_count, dp_size, edp_size) keeps single-node and small-scale
    runs from exaggerating straggler inflation.
    """

    safe_num_per_node = max(1, int(num_per_node))
    node_count = max(1, math.ceil(int(world_size) / safe_num_per_node))
    return max(1, min(node_count, int(dp_size), int(edp_size)))


def estimate_straggler_increase_ratio(
    worker_count: int, base_factor: float | None = None,
) -> float:
    """Empirical machine-level straggler inflation ratio.

    The formula preserves the expected sqrt(log n) growth of the maximum over
    many machines, while damping small-n behavior to match local simulations.
    """

    if base_factor is None:
        base_factor = STRAGGLER_BASE_FACTOR
    if (isinstance(base_factor, bool) or not isinstance(base_factor, (int, float))
            or not math.isfinite(base_factor) or base_factor < 0):
        raise ValueError("straggler_base_factor must be a finite non-negative number")
    n = max(1, int(worker_count))
    if n <= 1:
        return 1.0
    n_straggler = math.log2(n)
    return 1.0 + n_straggler / (n_straggler + 1.0) * base_factor * math.sqrt(n_straggler)
