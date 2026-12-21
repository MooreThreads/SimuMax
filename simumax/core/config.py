"""Configuration classes for SimuMax """
import os
import time
from dataclasses import dataclass, asdict, field
from typing import Optional, Dict, Any, List
from collections import OrderedDict
import json
import copy
import math
import warnings
import re

from simumax.core.utils import to_json_string

DEFAULT_MULTIPROCESSOR_COUNT = 60

RETIRED_DEEPEP_OFFLOAD_OPTIONS = frozenset({
    "enable_offload_deepep_serial_stream",
    "enable_module_offload_h2d_after_tensor_pop",
    "enable_moe_offload_deepep_d2h_anchor",
})


def reject_retired_deepep_offload_options(config):
    retired = RETIRED_DEEPEP_OFFLOAD_OPTIONS.intersection(config)
    if retired:
        raise ValueError(
            f"Retired DeepEP offload options: {sorted(retired)}; remove them and "
            "use offload_deepep_no_overlap=True for MUSA scheduling"
        )


def effective_pipeline_vp_size(strategy, vp_size=None):
    effective_vp = max(getattr(strategy, "interleaving_size", 1), vp_size or 1)
    layout = getattr(strategy, "pipeline_model_parallel_layout", None)
    if layout:
        from simumax.core.perf_profiles import _expand_layout_expr

        effective_vp = max(effective_vp, len(_expand_layout_expr(layout)) // strategy.pp_size)
    return effective_vp


def validate_pp_schedule_support(strategy, vp_size=None):
    effective_vp = effective_pipeline_vp_size(strategy, vp_size)
    if getattr(strategy, "pp_defer_output_deallocation", False):
        if (strategy.pp_size <= 1 or effective_vp <= 1
                or not strategy.pp_comm_async or not strategy.pp_deallocate_pipeline_outputs):
            raise ValueError("pp_defer_output_deallocation requires async VPP and pp_deallocate_pipeline_outputs=True")
        if getattr(strategy, "overlap_moe_expert_parallel_comm", False):
            raise ValueError("pp_defer_output_deallocation does not support EP overlap")
    backend = getattr(strategy, "pp_backend", "nccl")
    if backend not in ("nccl", "mooncake"):
        raise ValueError("pp_backend must be 'nccl' or 'mooncake'")
    if getattr(strategy, "overlap_moe_expert_parallel_comm", False):
        if strategy.ep_size <= 1:
            raise ValueError("EP overlap requires ep_size > 1")
        if strategy.pp_size > 1 and effective_vp <= 1:
            raise ValueError("EP overlap requires interleaved VPP when pp_size > 1")
        if strategy.pp_overlap_wgrad or strategy.wgrad_delay_enabled():
            raise ValueError("EP overlap uses its own wgrad slots; disable pp_overlap_wgrad and wgrad delay")
    if (getattr(strategy, "pp_size", 1) > 1 and effective_vp > 1
            and not getattr(strategy, "pp_comm_async", True)):
        raise RuntimeError(
            "sync PP with VPP > 1 is unsupported; set pp_comm_async=True "
            "or interleaving_size=1 with a matching pipeline layout."
        )
    if effective_vp > 1 and backend != "mooncake":
        raise ValueError("VPP requires pp_backend='mooncake'; set pp_backend='mooncake'.")


capture_graph_only = False
ENABLE_SIMU_GRAPH = int(os.environ.get("ENABLE_SIMU_GRAPH", "0"))
SIMU_CHECK = int(os.environ.get("SIMU_CHECK", "0"))
SIMU_DEBUG = int(os.environ.get('SIMU_DEBUG', '0'))
SIMU_TMP_PATH_OVERRIDE = os.environ.get("SIMUMAX_TMP_PATH", "").strip()
if SIMU_TMP_PATH_OVERRIDE:
    TMP_PATH = SIMU_TMP_PATH_OVERRIDE
elif SIMU_CHECK:
    TMP_PATH = "tmp_check"
else:
    TMP_PATH = "tmp" + time.strftime("_%Y%m%d_%H%M%S", time.localtime())

kNetOp = (
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "p2p",
    "mooncake_pp",
    "all2all",
    "deepep_dispatch",
    "deepep_combine",
)


def set_capture_graph_only(value: bool):
    global capture_graph_only
    capture_graph_only = value

def get_capture_graph_only():
    return capture_graph_only

class ParameterExtractor:
    def __init__(self, param_patterns: Dict[str, Any]):
        # Parameter patterns and default values.
        self.param_patterns = param_patterns
    
    def extract_parameters(self, input_string):
        """Extract all configured parameters from input string."""
        parameters = {}
        
        for param_name, (pattern, default_value) in self.param_patterns.items():
            match = re.search(pattern, input_string)
            if match:
                parameters[param_name] = int(match.group(1))
            elif default_value is not None:
                parameters[param_name] = default_value
                print(f"Warning: parameter {param_name} not found, use default {default_value}")

        return parameters
    
    def extract_single_parameter(self, input_string, param_name, default_value=None):
        """Extract a single parameter by name."""
        if param_name not in self.param_patterns:
            raise ValueError(f"Unknown parameter: {param_name}")
        
        pattern, default = self.param_patterns[param_name]
        if default_value is not None:
            default = default_value
        
        match = re.search(pattern, input_string)
        if match:
            return int(match.group(1))
        else:
            print(f"Warning: parameter {param_name} not found, use default {default}")
            return default
@dataclass
class Config:
    """
    Base class for all configuration
    """

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes this instance to a Python dictionary.
        Automatically includes properties and fields.
        """
        def _normalize_jsonable(value):
            if isinstance(value, dict):
                return {
                    key: _normalize_jsonable(val)
                    for key, val in value.items()
                }
            if isinstance(value, list):
                return [_normalize_jsonable(item) for item in value]
            if isinstance(value, tuple):
                return tuple(_normalize_jsonable(item) for item in value)
            if isinstance(value, set):
                return [_normalize_jsonable(item) for item in sorted(value)]
            return value

        # Start with the regular dataclass fields
        output = asdict(self)

        # Use reflection to automatically add all @property attributes
        for attr_name in dir(self):
            attr_value = getattr(self.__class__, attr_name, None)
            if isinstance(attr_value, property):
                output[attr_name] = _normalize_jsonable(getattr(self, attr_name))

        return _normalize_jsonable(output)

    def sanity_check(self) -> None:
        # Implement basic sanity checks here
        pass

    def to_json_string(self) -> str:
        """Serializes this instance to a JSON string."""
        return to_json_string(self.to_dict())

    def __str__(self):
        return self.to_json_string()

    def __repr__(self):
        return f"{self.__class__.__name__}({self.to_dict()})"

    @classmethod
    def init_from_dict(cls, config_dict: Dict[str, Any]):
        """
        Initializes an instance from a dictionary.
        It handles nested dictionaries recursively.
        """
        reject_retired_deepep_offload_options(config_dict)
        return cls(**config_dict)

    @staticmethod
    def read_json_file(json_file: str) -> Dict[str, Any]:
        """Reads a JSON file and returns a dictionary."""
        with open(json_file, "r", encoding="utf-8") as reader:
            return json.load(reader)

    @classmethod
    def init_from_config_file(cls, config_file: str):
        """Initializes an instance from a JSON config file."""
        config_dict = cls.read_json_file(config_file)
        return cls.init_from_dict(config_dict)

@dataclass
class AttentionRecomputeConfig(Config):
    # input_norm_recompute:bool = False
    # qkv_norm_recompute:bool = False
    # qkv_recompute:bool = False
    # attn_recompute:bool = False
    # out_recompute:bool = False

    input_layernorm_recompute:bool = False

    q_down_recompute:bool = False
    kv_down_recompute:bool = False
    q_up_recompute:bool = False
    kv_up_recompute:bool = False

    q_layernorm_recompute:bool = False
    kv_layernorm_recompute:bool = False

    rope_recompute:bool = False
    core_attn_recompute:bool = False

    out_recompute:bool = False

    megatron_layernorm: bool = False
    megatron_mla_up_proj: bool = False

    def set_all_status(self, status:bool):
        self.input_layernorm_recompute = status
        self.q_down_recompute = status
        self.kv_down_recompute = status
        self.q_up_recompute = status
        self.kv_up_recompute = status
        self.q_layernorm_recompute = status
        self.kv_layernorm_recompute = status
        self.rope_recompute = status
        self.core_attn_recompute = status
        self.out_recompute = status

    @property
    def is_recompute_all(self):
        return all(self.__dict__.values())

@dataclass
class MLPRecomputeConfig(Config):
    pre_mlp_norm_recompute:bool = False
    shared_linear_recompute:bool = False
    linear_recompute:bool = False # Noraml MLP and grouped MLP
    router_recompute:bool = False
    permutation_recompute:bool = False

    megatron_layernorm: bool = False
    megatron_mlp: bool = False
    megatron_moe: bool = False
    megatron_moe_act: bool = False
    
    @property
    def is_recompute_all(self):
        return (self.pre_mlp_norm_recompute and 
                self.linear_recompute and 
                self.router_recompute and 
                self.permutation_recompute)
@dataclass
class StrategyConfig(Config):
    """
    Training strategy configuration
    """

    seq_len: Optional[int] = None
    micro_batch_size: Optional[int] = None
    micro_batch_num: Optional[int] = None
    dtype: Optional[int] = 'bf16'
    fp8: Optional[bool] = False
    
    # dist strategy
    world_size: Optional[int] = 8
    tp_size: int = 1
    cp_size: int = 1
    pp_size: int = 1
    ep_size: int = 1
    etp_size: int = 1
    cp_comm_type: str = "a2a"
    # Runtime implementation determines saved-output, backward communication
    # and autograd lifetimes together. Independent of GPU/network selection.
    cp_attention_impl: str = "transformer_engine"
    cp_a2a_mode: str = "async_cp"
    order_of_paralielism: str = "tp-cp-ep-dp-pp"
    moe_dispatcher_policy: str = "all2all"
    num_layers_in_first_pipeline_stage: Optional[int] = None
    num_layers_in_last_pipeline_stage: Optional[int] = None
    account_for_embedding_in_pipeline_split: bool = False
    account_for_loss_in_pipeline_split: bool = False
    # Megatron-style --pipeline-model-parallel-layout string. Supported
    # symbols are documented in docs/strategy*.md; experimental `M` splits
    # MTP auxiliary loss from the main LM loss; SimuMax's `e` extension moves
    # MTP embedding lookup to the preceding stage.
    pipeline_model_parallel_layout: Optional[str] = None

    # memory optimization
    grad_reduce_in_bf16: bool = False
    tensor_stats_mode: str = "eager"
    tensor_stats_hidden_states: bool = False
    cache_groupgemm_col_fp8_inputs: Optional[bool] = False
    offload_groupgemm_col_inputs: Optional[bool] = False
    # Explicit GEMM backward phases; costs still come from the same D/W models.
    split_gemm_backward: bool = False
    # Move modeled W (GEMM, norm, embedding) after this B's PP send. H1
    # modules keep their independent cross-microbatch W slots.
    pp_overlap_wgrad: bool = False
    # VPP H1 rank warmup factor; 2 matches Megatron native warmup.
    zbh1_warmup_rank_multiplier: int = 1
    wgrad_delay_schedule: str = "none"
    wgrad_delay_modules: List[str] = field(default_factory=list)
    # Compatibility shorthand for zbh1 + ["expert_fc1"].
    defer_routed_expert_fc1_wgrad: bool = False
    enable_tensor_cost_modeling: Optional[bool] = None
    enable_tensor_cost_modeling_auto: Optional[bool] = None
    require_tensor_modeling_coverage: bool = False

    attn_recompute: bool = False
    mla_rms_recompute: bool = False 
    mlp_recompute: bool  = False
    mlp_rms_recompute: bool = False

    enable_sequence_parallel: bool = True
    interleaving_size: int = 1
    microbatch_group_size_per_vp_stage: Optional[int] = None
    # Async PP uses independent send/recv endpoint streams and consumer waits
    # in both perf scheduling and simulator replay.
    pp_comm_async: bool = True
    # Megatron overlap_p2p_comm_warmup_flush and deallocate_pipeline_outputs.
    pp_overlap_p2p_comm_warmup_flush: bool = True
    pp_deallocate_pipeline_outputs: bool = True
    # Keep each forward-send source until the next local forward post, or its
    # own backward if earlier. Join the matching Work before releasing storage.
    pp_defer_output_deallocation: bool = False
    # Shared by perf and simulator: inflate pipeline work, excluding DP/optimizer.
    enable_straggler_model: bool = True
    # Empirical c in 1 + c * log2(n)/(log2(n)+1) * sqrt(log2(n)).
    straggler_base_factor: float = 0.09
    zero_state: int = 1
    # "adam" (DistributedOptimizer, byte-wise sharded state) or "muon"
    # (LayerWiseDistributedOptimizer, whole-param sharded state).
    optimizer: str = "adam"
    # Megatron's legacy LayerWise path (selected by
    # --no-use-layer-wise-param-layout) flattens and all-gathers all local
    # bf16 parameters after the optimizer step.  The default precomputed
    # layout uses the DDP parameter buffer and needs no extra flatten buffers.
    use_layer_wise_param_layout: bool = True
    # Megatron-MUSA --expert-dist-opt: owner-major expert RS and parameter
    # all-gather directly into the persistent BF16 bucket. Dense LayerWise
    # sync is unchanged; no legacy expert flatten/receive workspace remains.
    expert_dist_opt: bool = False
    # Megatron-MUSA PR89: byte-shard dense Adam fallback under legacy Muon.
    adam_param_distopt: bool = False
    # Muon Newton-Schulz: --muon-num-ns-steps, and Megatron-MUSA
    # --muon-split-glu / --muon-split-mla, which orthogonalize the gate/up
    # halves of fc1 and the [nope; rope] / [k_nope; v] blocks of the MLA up
    # projections as separate matrices.
    muon_num_ns_steps: int = 5
    muon_split_glu: bool = False
    muon_split_mla: bool = False
    # Model the distributed-optimizer checkpoint format as ``fully_reshardable``
    # instead of Megatron's default ``fully_sharded_model_space``.  This is
    # required by the legacy LayerWise path because the latter has no stable
    # DDP model-space shard metadata.  It also enables the one-time checkpoint
    # load workspace in the cumulative memory peak.
    fully_reshardable: bool = False
    # Megatron DDP layout controls, expressed in parameter elements.  ``None``
    # builds one bucket per buffer group.  These matter for Muon's precomputed
    # whole-parameter layout because every bucket contains one equal-sized
    # shard per (expert) data-parallel rank.
    ddp_bucket_size: Optional[int] = None
    ddp_pad_buckets_for_high_nccl_busbw: bool = False
    # Megatron LOCAL_OP_GRAD_DROP scans each local gradient before reduction.
    local_op_grad_drop: bool = False

    # experimental module-level overlap modeling
    enable_module_overlap: bool = False
    overlap_scope: str = "module"
    overlap_families: List[str] = field(default_factory=list)
    tp_comm_overlap: bool = False
    tp_comm_async_op: bool = False
    tp_comm_overlap_ag: bool = True
    tp_comm_overlap_rs: bool = True
    tp_comm_overlap_rs_dgrad: bool = False
    tp_comm_bulk_dgrad: bool = True
    tp_comm_bulk_wgrad: bool = True
    fine_grained_activation_offloading: bool = False
    offload_modules: List[str] = field(default_factory=list)
    # Megatron saved-tensor threshold in elements, independent of dtype.
    min_offloaded_tensor_size: int = 1024 * 1024
    activation_offload_fraction: float = 1.0
    delta_offload_bytes_across_pp_ranks: int = 0
    fine_grained_offloading_max_inflight_offloads: Optional[int] = None
    export_offload_schedule_summary: bool = False
    enable_offload_timing_modeling: Optional[bool] = None
    enable_offload_timing_modeling_auto: Optional[bool] = None
    offload_deepep_no_overlap: bool = False
    # Keep moe_act resident until the next original forward SelfAttention.
    offload_moe_act_d2h_at_attention_start: bool = False
    cuda_graph_impl: str = "none"
    # Combined 1F1B: interleave independent F/B layers to cover EP communication.
    overlap_moe_expert_parallel_comm: bool = False

    attention_sparse_ratio: float = (
        0.0  # 0.0 means dense attention; 0.5 means compute optimize for causal attention
    )
    enable_dropout: bool = False
    use_fp32_accum_grad: bool = True
    use_accm_weight:bool = True # TODO(sherry): if True, No need to generate temporary variables of weight
    compact_embedding_wgrad: bool = False

    # recompute
    enable_recompute: bool = True
    recompute_granularity: Optional[str] = None
    recompute_layer_num: int = 0
    # Megatron full recompute:
    # - ``uniform`` checkpoints every consecutive group of
    #   ``recompute_layer_num`` local transformer layers;
    # - ``block`` checkpoints the first ``recompute_layer_num`` local
    #   transformer layers independently.
    recompute_method: Optional[str] = None
    recompute_variance: bool = False
    megatron_recompute: bool = False
    # MUSA Core selective FA checkpoint without retaining its output.
    # False models the previous, output-retaining checkpoint implementation.
    megatron_core_attn_checkpoint_without_output: bool = True
    megatron_mla_qkv_recompute_share_storage: Optional[bool] = None
    megatron_recompute_modules: Optional[List[str]] = None
    megatron_version: str = "0.14"
    stage_recompute_overrides: Optional[Dict[str, Dict[str, Any]]] = None
    stage_strategy_overrides: Optional[Dict[str, Dict[str, Any]]] = None

    # fused kernel
    use_flash_sdp: bool = True
    use_math_sdp: bool = False
    use_fused_norm: bool = True
    use_fused_swiglu: bool = True
    use_fused_grad_accumulation: bool = True
    apply_rope_fusion: bool = False
    cross_entropy_loss_fusion: bool = False
    moe_permute_fusion: bool = False
    overlap_grad_reduce: bool = True

    # TE release audit:
    # - regular linear starts using get_dummy_wgrad in release_v2.3
    # - CP A2A attention starts saving pre-PostA2A O in release_v2.8
    # - grouped linear starts using get_dummy_wgrad in release_v2.10
    te_version: Optional[str] = None
    te_dummy_wgrad_min_version: str = "2.3.0"
    te_cp_a2a_save_pre_posta2a_min_version: str = "2.8.0"
    te_grouped_linear_dummy_wgrad_min_version: str = "2.10.0"
    # auto: 2.2--2.17 inplace, 2.18 FP32 gradient, >=2.19 recompute.
    # TE 2.0/unspecified retains the rc6.post1 vendor-backport default.
    # Explicit implementation selection handles other vendor backports.
    te_ce_impl: str = "auto"  # auto, inplace, fp32_grad, recompute, unavailable
    te_ce_overwrite_input: bool = False  # upstream >=2.19 opt-in

    # network strategy
    # TODO: auto choose network strategy
    tp_net: Optional[str] = "auto"
    cp_net: Optional[str] = "auto"
    pp_net: Optional[str] = "auto"
    pp_backend: str = "nccl"  # nccl or mooncake; VPP requires mooncake
    dp_net: Optional[str] = "auto"
    ep_net: Optional[str] = "auto"
    etp_net: Optional[str] = "auto"
    edp_net: Optional[str] = "auto"
    _inferred_networks = frozenset()

    # Megatron related
    dispatch_probs: bool = False # The new version of Megatron combines probs in Silu after Groupgemm1 in ExpertMLP
    moe_router_dtype: str = "fp32"

    mem_factor: float = 0.94
    
    valid_recompute_granularity = [
            "full_block",
            "attn_only",
            "mlp_only",
            "sdp_only",
            "selective_recompute"
        ]
    valid_megatron_recompute_modules = [
        "core_attn",
        "layernorm",
        "mla_up_proj",
        "moe_act",
        "mlp",
        "moe",
        "shared_experts",
    ]
    valid_megatron_versions = ["0.14", "0.16", "0.19"]
    valid_fine_grained_offload_modules = [
        "attn_norm",
        "qkv_linear",
        "core_attn",
        "attn_proj",
        "mlp_norm",
        "expert_fc1",
        "moe_act",
    ]
    supported_fine_grained_offload_modules = [
        "attn_norm",
        "qkv_linear",
        "mlp_norm",
        "expert_fc1",
        "moe_act",
    ]
    valid_cp_a2a_modes = [
        "async_cp",
        "sync_cp",
    ]

    def __post_init__(self):
        if self.enable_tensor_cost_modeling_auto is None:
            auto_mode = self.enable_tensor_cost_modeling is None
        else:
            auto_mode = bool(self.enable_tensor_cost_modeling_auto)
        object.__setattr__(self, "enable_tensor_cost_modeling_auto", auto_mode)
        object.__setattr__(self, "_resolving_tensor_modeling_default", False)
        if self.enable_offload_timing_modeling_auto is None:
            offload_timing_auto_mode = self.enable_offload_timing_modeling is None
        else:
            offload_timing_auto_mode = bool(self.enable_offload_timing_modeling_auto)
        object.__setattr__(
            self,
            "enable_offload_timing_modeling_auto",
            offload_timing_auto_mode,
        )
        object.__setattr__(self, "_resolving_offload_timing_default", False)

    def __setattr__(self, name, value):
        if name in RETIRED_DEEPEP_OFFLOAD_OPTIONS:
            raise ValueError(f"Retired DeepEP offload option {name}; use offload_deepep_no_overlap")
        object.__setattr__(self, name, value)
        if name in self._inferred_networks:
            object.__setattr__(self, "_inferred_networks", self._inferred_networks - {name})
        if (
            name == "enable_tensor_cost_modeling"
            and hasattr(self, "enable_tensor_cost_modeling_auto")
            and not getattr(self, "_resolving_tensor_modeling_default", False)
        ):
            object.__setattr__(
                self,
                "enable_tensor_cost_modeling_auto",
                value is None,
            )
        if (
            name == "enable_offload_timing_modeling"
            and hasattr(self, "enable_offload_timing_modeling_auto")
            and not getattr(self, "_resolving_offload_timing_default", False)
        ):
            object.__setattr__(
                self,
                "enable_offload_timing_modeling_auto",
                value is None,
            )

    def _resolve_network(self, name, inferred_net, re_analysis=False):
        # Keep the resolved name available to cost callers while remembering
        # which choices can be refreshed for a different topology.
        if getattr(self, name) in (None, "auto") or (re_analysis and name in self._inferred_networks):
            object.__setattr__(self, name, inferred_net)
            object.__setattr__(self, "_inferred_networks", self._inferred_networks | {name})
    
    @classmethod
    def init_from_format_strings(cls, strs):
        """
        Docstring for init_from_format_strings
        parse format like:
        find
        seq{self.seq_len}.mbs{self.micro_batch_size}.mbc{self.micro_batch_num}.gbs{self.global_batch_size} tp{self.tp_size}.ep{self.ep_size}.pp{self.pp_size}.dp{self.dp_size}.etp{self.etp_size}.edp{self.edp_size}, world_size:{self.world_size}

        :param cls: Description
        :param strs: Description
        :return: Description
        :rtype: Any
        """
        param_patterns = {
            'seq_len': (r'seq(\d+)', 4096),
            'micro_batch_size': (r'mbs(\d+)', 1),
            'micro_batch_num': (r'mbc(\d+)', 1),
            'global_batch_size': (r'gbs(\d+)', 8),
            'tp_size': (r'tp(\d+)', 1),
            'cp_size': (r'cp(\d+)', 1),
            'ep_size': (r'ep(\d+)', 1),
            'pp_size': (r'pp(\d+)', 1),
            'world_size': (r'world_size:(\d+)', 8)
        }
        extractor = ParameterExtractor(param_patterns=param_patterns)
        params = extractor.extract_parameters(strs)
        global_batch_size = params.pop('global_batch_size')
        strategty = StrategyConfig(**params)
        strategty.reset_global_batch_size(global_batch_size)
        return strategty
        
    @property
    def shard_size(self):
        return self.pp_size * self.tp_size * self.cp_size

    @property
    def dp_size(self):
        assert self.world_size % self.shard_size == 0
        return self.world_size // self.shard_size

    @property
    def global_batch_size(self):
        global_batch_size = self.micro_batch_size * self.micro_batch_num * self.dp_size
        return global_batch_size

    @property
    def edp_size(self):
        return self.world_size // (self.ep_size * self.etp_size * self.pp_size)

    @property
    def muon_glu_split_enabled(self):
        # Megatron-MUSA skips its fused splits when TP > 1 (and when GTP > 1,
        # which SimuMax does not model).  MLA asserts TP == 1 already.
        return self.muon_split_glu and self.tp_size == 1
    
    @property
    def parallelism(self):
        sp_tag = f'sp{self.tp_size}.' if self.enable_sequence_parallel else ''
        return f'seq{self.seq_len}.mbs{self.micro_batch_size}.mbc{self.micro_batch_num}.gbs{self.global_batch_size} tp{self.tp_size}.{sp_tag}cp{self.cp_size}.ep{self.ep_size}.pp{self.pp_size}.dp{self.dp_size}.etp{self.etp_size}.edp{self.edp_size}, world_size:{self.world_size}'

    @property
    def megatron_recompute_module_set(self):
        return set(self.megatron_recompute_modules or [])

    @classmethod
    def init_from_dict(cls, config_dict):
        options = dict(config_dict)
        retired = {
            "legacy_1f1b_grad_refs",
            "megatron_mla_up_proj_fused_norm",
            "megatron_pipeline_backward_refs",
            "mla_flash_backward_output_live",
            "musa_flash_attention_bshd_wrapper",
            "observation_qk_histogram_bins",
            "observation_qk_layer_count",
            "offload_retain_until_d2h",
            "tensor_stats_metric_buffers",
            "tensor_stats_router_presigmoid",
        }.intersection(options)
        if retired:
            warnings.warn(
                f"Remove obsolete simulator options: {', '.join(sorted(retired))}. "
                "Memory accounting now uses internal defaults and the training configuration.",
                FutureWarning, stacklevel=2,
            )
            for key in retired:
                options.pop(key)
        return super().init_from_dict(options)

    @property
    def megatron_recompute_share_storage(self):
        if self.megatron_mla_qkv_recompute_share_storage is not None:
            return self.megatron_mla_qkv_recompute_share_storage
        return (self._version_tuple(self.normalized_megatron_version) or ()) >= (0, 17, 0)

    @property
    def normalized_megatron_version(self):
        version = str(self.megatron_version or "0.14")
        if version.startswith("0.14"):
            return "0.14"
        if version.startswith("0.16"):
            return "0.16"
        if version.startswith("0.19"):
            return "0.19"
        return version

    @property
    def megatron_mla_norm_inside_checkpoint(self):
        return (self._version_tuple(self.normalized_megatron_version) or ()) >= (0, 14, 0)

    @property
    def enable_tp_module_overlap(self):
        return (
            self.enable_module_overlap
            and self.overlap_scope == "module"
            and "tp" in set(self.overlap_families or [])
            and (self.tp_comm_overlap or self.tp_comm_async_op)
        )

    @property
    def enable_offload_module_overlap(self):
        return (
            self.enable_module_overlap
            and self.overlap_scope in {"module", "layer"}
            and "offload" in set(self.overlap_families or [])
            and self.fine_grained_activation_offloading
        )

    @staticmethod
    def _version_tuple(version: Optional[str]):
        if not version:
            return None
        parts = re.findall(r"\d+", str(version))
        if not parts:
            return None
        nums = [int(part) for part in parts[:3]]
        while len(nums) < 3:
            nums.append(0)
        return tuple(nums)

    @property
    def te_dummy_wgrad_memory_enabled(self):
        cur = self._version_tuple(self.te_version)
        min_ver = self._version_tuple(self.te_dummy_wgrad_min_version)
        if cur is None or min_ver is None:
            return False
        return cur >= min_ver

    @property
    def te_grouped_linear_dummy_wgrad_memory_enabled(self):
        cur = self._version_tuple(self.te_version)
        min_ver = self._version_tuple(self.te_grouped_linear_dummy_wgrad_min_version)
        if cur is None or min_ver is None:
            return False
        return cur >= min_ver

    @property
    def te_cp_a2a_saves_pre_posta2a_output(self):
        cur = self._version_tuple(self.te_version)
        min_ver = self._version_tuple(self.te_cp_a2a_save_pre_posta2a_min_version)
        if cur is None or min_ver is None:
            return False
        return cur >= min_ver

    @property
    def resolved_te_ce_impl(self):
        implementations = {"auto", "inplace", "fp32_grad", "recompute", "unavailable"}
        if self.te_ce_impl not in implementations:
            raise ValueError(f"Invalid te_ce_impl: {self.te_ce_impl!r}")
        if self.te_ce_impl != "auto":
            result = self.te_ce_impl
        else:
            version = self._version_tuple(self.te_version)
            if version is None or version[:2] == (2, 0):
                # Compatibility with rc6.post1's TE 2.0.0+b260a55d.
                # Pure upstream 2.0 has no fused CE; select unavailable for it.
                result = "fp32_grad"
            elif version < (2, 2, 0):
                result = "unavailable"
            elif version < (2, 18, 0):
                result = "inplace"
            elif version < (2, 19, 0):
                result = "fp32_grad"
            else:
                result = "recompute"
        if self.cross_entropy_loss_fusion:
            if result == "unavailable":
                raise ValueError(
                    f"TE {self.te_version!r} has no upstream fused CE; disable "
                    "cross_entropy_loss_fusion or select te_ce_impl for a vendor backport"
                )
            if self.te_ce_overwrite_input and result != "recompute":
                raise ValueError("te_ce_overwrite_input requires te_ce_impl='recompute'")
        return result

    @property
    def te_ce_recomputes_grad(self):
        return self.resolved_te_ce_impl == "recompute"

    @property
    def is_megatron_selective_recompute(self):
        return (
            self.enable_recompute
            and self.recompute_layer_num > 0
            and self.recompute_granularity == "selective_recompute"
            and self.megatron_recompute
            and bool(self.megatron_recompute_module_set)
        )

    @property
    def is_megatron_full_recompute(self):
        return (
            self.enable_recompute
            and self.recompute_layer_num > 0
            and self.recompute_granularity == "full_block"
            and self.recompute_method in ("uniform", "block")
            and self.megatron_recompute
        )

    @property
    def is_megatron_full_uniform_recompute(self):
        return self.is_megatron_full_recompute and self.recompute_method == "uniform"

    @property
    def is_megatron_full_block_recompute(self):
        return self.is_megatron_full_recompute and self.recompute_method == "block"

    def is_megatron_full_recompute_layer(self, layer_idx: int):
        if self.is_megatron_full_uniform_recompute:
            return True
        return (
            self.is_megatron_full_block_recompute
            and layer_idx < self.recompute_layer_num
        )
    
    @property
    def is_recompute(self):
        return (
            self.is_megatron_selective_recompute
            or self.is_megatron_full_recompute
        )

    @property
    def has_legacy_recompute_flags(self):
        return any(
            [
                self.attn_recompute,
                self.mla_rms_recompute,
                self.mlp_recompute,
                self.mlp_rms_recompute,
                self.recompute_variance,
            ]
        )

    @property
    def has_active_legacy_recompute_config(self):
        return bool(
            self.enable_recompute
            and self.recompute_layer_num > 0
            and not self.megatron_recompute
            and (
                self.recompute_granularity is not None
                or self.has_legacy_recompute_flags
            )
        )
    
    @property
    def recompute_status(self):
        if not self.is_recompute:
            return 'No Recompute'
        if self.is_megatron_selective_recompute:
            modules = ",".join(sorted(self.megatron_recompute_module_set))
            return (
                f"{self.recompute_granularity}, recompute_layer_num={self.recompute_layer_num}, "
                f"megatron_recompute=True, modules=[{modules}]"
            )
        if self.is_megatron_full_recompute:
            return (
                f"{self.recompute_granularity}, "
                f"recompute_method={self.recompute_method}, "
                f"recompute_layer_num={self.recompute_layer_num}, "
                "megatron_recompute=True"
            )
        return 'Unknown Recompute Status'
    @property
    def net(self):
        return f"pp_net={self.pp_net}, tp_net={self.tp_net}, cp_net={self.cp_net}, dp_net={self.dp_net}, ep_net={self.ep_net}, etp_net={self.etp_net}"
    
    def parse_attention_recompute(self, layer_idx):
        if self.recompute_granularity is None or layer_idx >= self.recompute_layer_num:
            return AttentionRecomputeConfig()
        conf = AttentionRecomputeConfig()
        if self.is_megatron_selective_recompute:
            modules = self.megatron_recompute_module_set
            conf.megatron_layernorm = "layernorm" in modules
            conf.megatron_mla_up_proj = "mla_up_proj" in modules
            conf.input_layernorm_recompute = conf.megatron_layernorm
            conf.q_down_recompute = False
            conf.kv_down_recompute = False
            # Megatron checkpoint regions own MLA replay membership.  These
            # per-leaf flags are only construction defaults; captured leaves are
            # marked recompute by MegatronActivationCheckpoint.
            norm_inside_mla_checkpoint = self.megatron_mla_norm_inside_checkpoint
            conf.q_up_recompute = conf.megatron_mla_up_proj
            conf.kv_up_recompute = conf.megatron_mla_up_proj
            conf.q_layernorm_recompute = (
                conf.megatron_mla_up_proj and norm_inside_mla_checkpoint
            )
            conf.kv_layernorm_recompute = (
                conf.megatron_mla_up_proj and norm_inside_mla_checkpoint
            )
            conf.rope_recompute = conf.megatron_mla_up_proj
            conf.core_attn_recompute = "core_attn" in modules
            return conf
        if self.has_active_legacy_recompute_config:
            raise NotImplementedError(
                "Legacy recompute is no longer supported. Use "
                "megatron_recompute=True with megatron_recompute_modules."
            )
        return conf
    
    def parse_mlp_recompute(self, layer_idx):
        if self.recompute_granularity is None or layer_idx >= self.recompute_layer_num:
            return MLPRecomputeConfig()
        if self.is_megatron_selective_recompute:
            modules = self.megatron_recompute_module_set
            megatron_moe = "moe" in modules
            megatron_moe_act = "moe_act" in modules and not megatron_moe
            megatron_mlp = "mlp" in modules
            megatron_shared_experts = "shared_experts" in modules and not megatron_moe
            megatron_layernorm = "layernorm" in modules
            return MLPRecomputeConfig(
                pre_mlp_norm_recompute=megatron_layernorm,
                shared_linear_recompute=megatron_shared_experts,
                linear_recompute=False,
                router_recompute=False,
                permutation_recompute=False,
                megatron_layernorm=megatron_layernorm,
                megatron_mlp=megatron_mlp,
                megatron_moe=megatron_moe,
                megatron_moe_act=megatron_moe_act,
            )
        if self.has_active_legacy_recompute_config:
            raise NotImplementedError(
                "Legacy recompute is no longer supported. Use "
                "megatron_recompute=True with megatron_recompute_modules."
            )
        return MLPRecomputeConfig()

    def get_mesh_size(self, order="tp-dp-pp"):
        """According to the order to return the mesh size"""
        res = []
        for x in order.split("-"):
            assert x in (
                "tp",
                "dp",
                "pp",
                "ep",
                "etp",
                "edp",
            ), f"order {x} is not supported"
            res.append(getattr(self, f"{x}_size"))
        return res

    def tensor_modeling_late_stage_status(self):
        """Return feature-parity status for the Stage 14+ migration plan.

        This migration-only status surface is observational metadata.  It must
        not change validation, timing, memory, or simulator behavior, and
        should be removed or folded into stable docs during Phase 4 cleanup.
        """
        def feature_record(
            family,
            phase,
            active,
            legacy_supported,
            strict_supported,
            default_flip_blocker,
            tensor_modeling_status,
            detail,
        ):
            return OrderedDict(
                [
                    ("family", family),
                    ("phase", phase),
                    ("active", bool(active)),
                    ("legacy_supported", bool(legacy_supported)),
                    ("strict_coverage_supported", bool(strict_supported)),
                    ("default_flip_blocker", bool(default_flip_blocker)),
                    ("tensor_modeling_status", tensor_modeling_status),
                    ("detail", detail),
                ]
            )

        cp_active = self.cp_size > 1
        fp8_active = bool(self.fp8)
        fused_permutation_active = bool(self.moe_permute_fusion)
        deepep_active = self.moe_dispatcher_policy == "deepep"
        module_overlap_active = bool(self.enable_module_overlap)
        overlap_families = set(self.overlap_families or [])
        offload_only_module_overlap = (
            module_overlap_active
            and overlap_families == {"offload"}
            and bool(self.fine_grained_activation_offloading)
        )
        module_overlap_default_blocker = (
            module_overlap_active and not offload_only_module_overlap
        )
        math_sdp_attention_active = not bool(self.use_flash_sdp)

        return [
            feature_record(
                family="fp8",
                phase="2A",
                active=fp8_active,
                legacy_supported=True,
                strict_supported=True,
                default_flip_blocker=False,
                tensor_modeling_status=(
                    "migrated_supported_subset" if fp8_active else "inactive"
                ),
                detail=(
                    "FP8 quantizer and existing dense/grouped-GEMM contracts are "
                    "covered for the current SimuMax FP8 surface. Recipe-specific "
                    "TE timing, FP8 parameter gather, and first/last bf16 layer "
                    "semantics remain separate migration items if exposed by the "
                    "strategy contract."
                ),
            ),
            feature_record(
                family="cp",
                phase="2B",
                active=cp_active,
                legacy_supported=True,
                strict_supported=not cp_active,
                default_flip_blocker=cp_active,
                tensor_modeling_status=(
                    "legacy_routed"
                    if cp_active and self.enable_tensor_cost_modeling
                    else "legacy_only"
                    if cp_active
                    else "inactive"
                ),
                detail=(
                    f"cp_size={self.cp_size}, cp_comm_type={self.cp_comm_type}, "
                    f"cp_a2a_mode={self.cp_a2a_mode}; CP attention remains on "
                    "the legacy Module/Schedule formulas in mixed tensor-modeling "
                    "mode, and strict coverage still rejects it."
                ),
            ),
            feature_record(
                family="moe_fused_permutation",
                phase="2C",
                active=fused_permutation_active,
                legacy_supported=True,
                strict_supported=True,
                default_flip_blocker=False,
                tensor_modeling_status=(
                    "migrated_supported_subset"
                    if fused_permutation_active
                    else "inactive"
                ),
                detail=(
                    "MoE fused token permutation/unpermutation is covered as a "
                    "single fused local movement contract. The fused path uses "
                    "dedicated memory op names while preserving the existing "
                    "SimuMax memory definitions."
                ),
            ),
            feature_record(
                family="moe_deepep_dispatcher",
                phase="2C",
                active=deepep_active,
                legacy_supported=True,
                strict_supported=True,
                default_flip_blocker=False,
                tensor_modeling_status=(
                    "migrated_supported_subset"
                    if deepep_active
                    else "inactive"
                ),
                detail=(
                    "DeepEP uses measured fused dispatch/combine operators plus "
                    "separate local expert permutation/restoration. Tensor-modeling "
                    "contracts cover the local movement while communication remains "
                    "owned by the existing Module/Schedule runtime."
                ),
            ),
            feature_record(
                family="module_overlap",
                phase="2D",
                active=module_overlap_active,
                legacy_supported=True,
                strict_supported=not module_overlap_active,
                default_flip_blocker=module_overlap_default_blocker,
                tensor_modeling_status=(
                    "offload_schedule_special_case"
                    if offload_only_module_overlap
                    else "schedule_special_case"
                    if module_overlap_active
                    else "inactive"
                ),
                detail=(
                    "Module overlap remains a Schedule special case. TP/EP/CP "
                    "overlap still blocks the tensor-modeling default flip, but "
                    "fine-grained activation offload can coexist with the "
                    "tensor-modeling local-op path because offload owns only the "
                    "explicit D2H/H2D schedule records. Strict tensor-modeling "
                    "coverage should still reject module overlap until stream and "
                    "schedule ownership are explicitly modeled."
                ),
            ),
            feature_record(
                family="math_sdp_attention",
                phase="2D",
                active=math_sdp_attention_active,
                legacy_supported=True,
                strict_supported=not math_sdp_attention_active,
                default_flip_blocker=math_sdp_attention_active,
                tensor_modeling_status=(
                    "guarded"
                    if math_sdp_attention_active and self.enable_tensor_cost_modeling
                    else "legacy_only"
                    if math_sdp_attention_active
                    else "inactive"
                ),
                detail=(
                    "The tensor-modeling attention contract currently covers "
                    "flash attention only. Math SDP stays on the legacy path "
                    "until a separate formula and validation matrix exists."
                ),
            ),
        ]

    def _tensor_modeling_default_blockers(self):
        return [
            record
            for record in self.tensor_modeling_late_stage_status()
            if record["active"] and record["default_flip_blocker"]
        ]

    def _resolve_tensor_modeling_default(self):
        if (
            self.enable_tensor_cost_modeling is not None
            and not bool(self.enable_tensor_cost_modeling_auto)
        ):
            return
        object.__setattr__(self, "enable_tensor_cost_modeling_auto", True)
        if self.require_tensor_modeling_coverage:
            resolved = True
        else:
            resolved = len(self._tensor_modeling_default_blockers()) == 0

        object.__setattr__(self, "_resolving_tensor_modeling_default", True)
        try:
            self.enable_tensor_cost_modeling = resolved
        finally:
            object.__setattr__(self, "_resolving_tensor_modeling_default", False)
            object.__setattr__(self, "enable_tensor_cost_modeling_auto", True)

    def resolved_wgrad_delay(self):
        """Resolve without mutating user fields, including after config edits.

        Module names are semantic roles, not class names or MB/layer keys.
        New roles require operand/offload and perf validation before admission.
        """
        if (type(self.zbh1_warmup_rank_multiplier) is not int
                or self.zbh1_warmup_rank_multiplier not in (1, 2)):
            raise ValueError("zbh1_warmup_rank_multiplier must be 1 or 2")
        schedule, modules = self.wgrad_delay_schedule, self.wgrad_delay_modules
        if schedule not in ("none", "zbh1"):
            raise ValueError("wgrad_delay_schedule must be 'none' or 'zbh1'")
        if not isinstance(modules, list) or any(not isinstance(name, str) for name in modules):
            raise ValueError("wgrad_delay_modules must be a list of module names")
        if len(set(modules)) != len(modules):
            raise ValueError("wgrad_delay_modules contains duplicate module names")
        unsupported = set(modules) - {"expert_fc1"}
        if unsupported:
            raise ValueError(f"Unsupported wgrad_delay_modules: {sorted(unsupported)}; "
                             "currently only expert_fc1 is supported")
        if self.defer_routed_expert_fc1_wgrad:
            if schedule == "none" and not modules:
                return "zbh1", ("expert_fc1",)
            if schedule != "zbh1" or modules != ["expert_fc1"]:
                raise ValueError("defer_routed_expert_fc1_wgrad conflicts with "
                                 "wgrad_delay_schedule/wgrad_delay_modules; use the "
                                 "legacy shorthand alone or an equivalent complete pair")
        if (schedule == "zbh1") != bool(modules):
            raise ValueError("wgrad_delay_schedule='zbh1' requires nonempty "
                             "wgrad_delay_modules; schedule='none' requires []")
        return schedule, tuple(modules)

    def wgrad_delay_enabled(self):
        return self.resolved_wgrad_delay()[0] != "none"

    def disable_wgrad_delay(self):
        """Disable all selectors in private perf control/sample strategies."""
        self.wgrad_delay_schedule = "none"
        self.wgrad_delay_modules = []
        self.defer_routed_expert_fc1_wgrad = False

    def sanity_check(self):
        if (isinstance(self.straggler_base_factor, bool)
                or not isinstance(self.straggler_base_factor, (int, float))
                or not math.isfinite(self.straggler_base_factor)
                or self.straggler_base_factor < 0):
            raise ValueError("straggler_base_factor must be a finite non-negative number")
        # Resolve and validate the fused-CE implementation after config edits.
        _ = self.resolved_te_ce_impl
        validate_pp_schedule_support(self)
        delay_enabled = self.wgrad_delay_enabled()
        split_gemm_enabled = (
            self.split_gemm_backward
            or delay_enabled
            or self.pp_overlap_wgrad
            or self.overlap_moe_expert_parallel_comm
        )
        if split_gemm_enabled:
            if self.fp8 or self.tp_comm_overlap or (
                self.enable_module_overlap and set(self.overlap_families or []) - {"offload"}
            ):
                raise ValueError("split GEMM backward currently requires non-FP8 eager GEMMs")
        if delay_enabled and self.offload_groupgemm_col_inputs:
            raise ValueError("deferred FC1 wgrad requires fine-grained offload, not offload_groupgemm_col_inputs")
        if self.pp_overlap_wgrad and self.offload_groupgemm_col_inputs:
            raise ValueError("pp_overlap_wgrad requires fine-grained offload, not offload_groupgemm_col_inputs")
        if self.overlap_moe_expert_parallel_comm and self.offload_groupgemm_col_inputs:
            raise ValueError("EP overlap requires fine-grained offload, not offload_groupgemm_col_inputs")
        self._resolve_tensor_modeling_default()
        if self.tensor_stats_mode not in ("eager", "fused"):
            raise ValueError(f"Unknown tensor_stats_mode: {self.tensor_stats_mode!r}")
        if self.order_of_paralielism != "tp-cp-ep-dp-pp":
            raise ValueError(f"Invalid order_of_paralielism, we only support tp-cp-ep-dp-pp now, but got {self.order_of_paralielism}")
        if self.cp_attention_impl not in ("transformer_engine", "musa"):
            raise ValueError(
                "cp_attention_impl must be 'transformer_engine' or 'musa', "
                f"got {self.cp_attention_impl!r}"
            )
        if (self.cp_attention_impl == "musa" and self.cp_size > 1
                and self.cp_comm_type != "a2a"):
            raise ValueError("cp_attention_impl='musa' currently requires cp_comm_type='a2a'")
        assert self.cp_a2a_mode in self.valid_cp_a2a_modes, (
            f"cp_a2a_mode {self.cp_a2a_mode} must be in [{','.join(self.valid_cp_a2a_modes)}]"
        )
        if self.enable_tensor_cost_modeling and not self.use_flash_sdp:
            raise NotImplementedError(
                "enable_tensor_cost_modeling=True with use_flash_sdp=False is "
                "not supported yet. The tensor-modeling attention contract "
                "currently covers flash attention only; keep tensor modeling "
                "off for math SDP configs for now."
            )
        if self.require_tensor_modeling_coverage and not self.enable_tensor_cost_modeling:
            raise ValueError(
                "require_tensor_modeling_coverage=True requires "
                "enable_tensor_cost_modeling=True"
            )
        if self.require_tensor_modeling_coverage:
            if self.cp_size > 1:
                raise NotImplementedError(
                    "require_tensor_modeling_coverage=True does not support CP yet. "
                    "The legacy static CP A2A model remains available with strict "
                    "coverage disabled; CP tensor modeling is planned as a later "
                    "Module/Schedule special case."
                )
            if self.enable_module_overlap:
                raise NotImplementedError(
                    "require_tensor_modeling_coverage=True does not support "
                    "module-level overlap yet. Overlap remains a Schedule special "
                    "case until tensor records and stream dependencies are modeled."
                )
        if self.cache_groupgemm_col_fp8_inputs:
            assert self.fp8, "cache_groupgemm_col_fp8_inputs requires fp8"
            
        if self.offload_groupgemm_col_inputs:
            assert self.recompute_granularity != 'full_block', "offload_groupgemm_col_inputs is not allowed when recompute_granularity = 'full_block'"

        # Nondefault standard policies require discovery inventory or per-name
        # event FIFOs beyond the current steady-state model. Accept their
        # defaults and fail explicitly for the unsupported values.
        if self.activation_offload_fraction != 1.0:
            raise NotImplementedError(
                "activation_offload_fraction currently supports only 1.0"
            )
        if self.delta_offload_bytes_across_pp_ranks != 0:
            raise NotImplementedError(
                "delta_offload_bytes_across_pp_ranks currently supports only 0"
            )
        if self.fine_grained_offloading_max_inflight_offloads is not None:
            raise NotImplementedError(
                "fine_grained_offloading_max_inflight_offloads currently supports only None"
            )
        offload_module_set = set(self.offload_modules or [])
        if offload_module_set and not self.fine_grained_activation_offloading:
            raise AssertionError(
                "offload_modules requires fine_grained_activation_offloading=True"
            )
        offload_timing_auto = bool(self.enable_offload_timing_modeling_auto)
        if offload_timing_auto:
            object.__setattr__(self, "_resolving_offload_timing_default", True)
            object.__setattr__(self, "enable_offload_timing_modeling", False)
            object.__setattr__(self, "_resolving_offload_timing_default", False)
        if self.enable_offload_timing_modeling:
            if not self.fine_grained_activation_offloading:
                raise AssertionError(
                    "enable_offload_timing_modeling requires "
                    "fine_grained_activation_offloading=True"
                )
            if self.pp_size > 1 and self.pp_comm_async and effective_pipeline_vp_size(self) <= 1:
                raise NotImplementedError(
                    "enable_offload_timing_modeling does not support async PP "
                    "without VPP; use async VPP or sync PP without VPP"
                )
        invalid_offload_modules = offload_module_set.difference(
            self.valid_fine_grained_offload_modules
        )
        if invalid_offload_modules:
            raise AssertionError(
                f"invalid offload_modules: {sorted(invalid_offload_modules)}"
            )
        if self.fine_grained_activation_offloading:
            if not self.enable_module_overlap or "offload" not in set(self.overlap_families or []):
                raise AssertionError(
                    "fine_grained_activation_offloading requires "
                    "enable_module_overlap=True and overlap_families containing 'offload'"
                )
            if self.overlap_scope not in {"module", "layer"}:
                raise AssertionError(
                    "fine_grained_activation_offloading requires overlap_scope "
                    "to be 'module' or 'layer'"
                )
            if self.min_offloaded_tensor_size < 0:
                raise AssertionError("min_offloaded_tensor_size must be non-negative")
            # Megatron Core 0.19.2 requires the projection input and the saved
            # core-attention output to share offload ownership.
            if "attn_proj" in offload_module_set and "core_attn" not in offload_module_set:
                raise ValueError(
                    "attn_proj cannot be offloaded alone without core_attn"
                )
            if (
                self.enable_recompute
                and self.megatron_recompute
                and self.recompute_granularity == "selective_recompute"
                and "moe" in self.megatron_recompute_module_set
            ):
                offload_inside_moe = offload_module_set.intersection(
                    {"expert_fc1", "moe_act"}
                )
                if offload_inside_moe:
                    raise ValueError(
                        f"Cannot offload {sorted(offload_inside_moe)} while "
                        "recomputing the entire MoE layer"
                    )
            unsupported = offload_module_set.difference(
                self.supported_fine_grained_offload_modules
            )
            if unsupported:
                raise NotImplementedError(
                    "SimuMax fine-grained activation offload currently supports "
                    f"only {self.supported_fine_grained_offload_modules}. "
                    f"Unsupported offload_modules: {sorted(unsupported)}"
                )
            if self.cp_size > 1:
                raise NotImplementedError(
                    "fine_grained_activation_offloading does not support CP yet"
                )
            if self.fp8:
                raise NotImplementedError(
                    "fine_grained_activation_offloading does not support FP8 yet"
                )
            if self.recompute_granularity == "full_block":
                raise NotImplementedError(
                    "fine_grained_activation_offloading does not support "
                    "full/layer recompute yet"
                )
            if offload_timing_auto:
                timing_supported = not (
                    self.pp_size > 1 and self.pp_comm_async
                    and effective_pipeline_vp_size(self) <= 1
                )
                if not timing_supported:
                    warnings.warn(
                        "enable_offload_timing_modeling auto mode is disabled "
                        "for async PP fine-grained activation offload configs; "
                        "set pp_comm_async=False or explicitly set "
                        "enable_offload_timing_modeling=True to require perf "
                        "offload timing.",
                        UserWarning,
                    )
                object.__setattr__(self, "_resolving_offload_timing_default", True)
                object.__setattr__(
                    self,
                    "enable_offload_timing_modeling",
                    timing_supported,
                )
                object.__setattr__(self, "_resolving_offload_timing_default", False)
        if (self.enable_offload_timing_modeling and self.pp_size > 1
                and self.pp_comm_async and effective_pipeline_vp_size(self) <= 1):
            raise NotImplementedError(
                "enable_offload_timing_modeling does not support async PP "
                "without VPP; use async VPP or sync PP without VPP"
            )
        if self.offload_deepep_no_overlap:
            if not (self.fine_grained_activation_offloading
                    and self.moe_dispatcher_policy == "deepep"):
                raise ValueError("offload_deepep_no_overlap requires fine-grained offloading and flex/DeepEP (moe_dispatcher_policy='deepep')")
            if not set(self.offload_modules) <= {"expert_fc1", "moe_act"}:
                raise ValueError("offload_deepep_no_overlap supports expert_fc1 and moe_act only")
            if self.cuda_graph_impl != "none" or self.overlap_moe_expert_parallel_comm:
                raise ValueError("offload_deepep_no_overlap requires eager execution without EP overlap")
        if self.offload_moe_act_d2h_at_attention_start:
            if not (self.fine_grained_activation_offloading
                    and self.offload_deepep_no_overlap
                    and self.moe_dispatcher_policy == "deepep"
                    and "moe_act" in (self.offload_modules or [])):
                raise ValueError(
                    "offload_moe_act_d2h_at_attention_start requires fine-grained "
                    "moe_act offload and offload_deepep_no_overlap with DeepEP"
                )
        assert self.seq_len % self.cp_size == 0, f"seq_len must be divisible by cp_size, but seq_len = {self.seq_len}, cp_size = {self.cp_size}"
        assert (
            self.world_size % self.shard_size == 0
        ), f"world_size must be divisible by pp_size * tp_size * cp_szie, but world_size = {self.world_size}, pp_size = {self.pp_size}, tp_size = {self.tp_size}, cp_size={self.cp_size}"
        assert self.zero_state in [0, 1, 2, 3], "zero_state must be in [0, 1, 2, 3]"
        assert self.optimizer in ("adam", "muon"), (
            f"optimizer must be 'adam' or 'muon', got {self.optimizer}"
        )
        if self.optimizer == "muon":
            # Muon via emerging optimizers + LayerWiseDistributedOptimizer (and
            # its precomputed param layout) is modeled on Megatron 0.19.
            assert self.normalized_megatron_version == "0.19", (
                "optimizer='muon' is modeled on Megatron 0.19; set megatron_version='0.19'"
            )
            assert self.zero_state >= 1, (
                "optimizer='muon' uses LayerWiseDistributedOptimizer; zero_state must be >= 1"
            )
        if (
            self.optimizer == "muon"
            and not self.use_layer_wise_param_layout
            and not self.fully_reshardable
        ):
            raise ValueError(
                "Legacy LayerWise Muon (--no-use-layer-wise-param-layout) "
                "does not support the default fully_sharded_model_space "
                "checkpoint format. Set fully_reshardable=True."
            )
        if self.compact_embedding_wgrad and (
            self.tp_size != 1 or self.dtype != 'bf16' or not self.use_accm_weight
        ):
            raise ValueError(
                'Compact embedding is not applicable: use TP1, BF16 and FP32 main-grad '
                'accumulation, or disable compact_embedding_wgrad.'
            )
        if self.adam_param_distopt and (
            self.optimizer != "muon" or self.use_layer_wise_param_layout
            or self.overlap_grad_reduce or self.zero_state < 1
            or self.dtype != 'bf16'
        ):
            raise ValueError(
                "adam_param_distopt needs legacy Muon (use_layer_wise_param_layout=False), "
                "overlap_grad_reduce=False, zero_state>=1 and BF16 params"
            )
        if self.expert_dist_opt and (
            self.optimizer != "muon"
            or self.use_layer_wise_param_layout
            or self.overlap_grad_reduce
        ):
            # Megatron-MUSA reduce-scatters one owner-major expert bucket of
            # the legacy LayerWise layout and raises otherwise.
            raise ValueError(
                "expert_dist_opt needs optimizer='muon', "
                "use_layer_wise_param_layout=False and overlap_grad_reduce=False "
                "(a single expert grad bucket)."
            )
        assert self.recompute_granularity is None or self.recompute_granularity in self.valid_recompute_granularity, f"recompute_granularity {self.recompute_granularity} must be in [{','.join(self.valid_recompute_granularity)}]"
        assert self.recompute_layer_num >= 0
        assert self.normalized_megatron_version in self.valid_megatron_versions, (
            f"megatron_version {self.megatron_version} must be in "
            f"[{','.join(self.valid_megatron_versions)}]"
        )
        if self.has_active_legacy_recompute_config:
            raise NotImplementedError(
                "Legacy recompute is no longer supported. Use "
                "megatron_recompute=True with megatron_recompute_modules."
            )
        if self.has_legacy_recompute_flags and not self.megatron_recompute:
            raise NotImplementedError(
                "Legacy selective recompute flags are no longer supported: "
                "attn_recompute, mla_rms_recompute, mlp_recompute, "
                "mlp_rms_recompute, and recompute_variance require migration "
                "to megatron_recompute_modules."
            )
        if not self.megatron_recompute:
            assert not self.megatron_recompute_module_set, (
                "megatron_recompute_modules requires megatron_recompute=True"
            )
        else:
            assert self.enable_recompute, "megatron_recompute requires enable_recompute=True"
            assert self.recompute_layer_num > 0, (
                "megatron_recompute requires recompute_layer_num > 0"
            )
            invalid_modules = self.megatron_recompute_module_set.difference(
                self.valid_megatron_recompute_modules
            )
            assert not invalid_modules, (
                f"invalid megatron_recompute_modules: {sorted(invalid_modules)}"
            )
            if self.recompute_granularity == "selective_recompute":
                assert self.recompute_method is None, (
                    "selective megatron_recompute requires recompute_method=None"
                )
                assert self.megatron_recompute_module_set, (
                    "selective megatron_recompute requires non-empty "
                    "megatron_recompute_modules"
                )
                if "core_attn" in self.megatron_recompute_module_set:
                    if not self.use_flash_sdp:
                        raise NotImplementedError("Megatron core_attn recompute currently requires use_flash_sdp=True")
            elif self.recompute_granularity == "full_block":
                assert self.recompute_method in ("uniform", "block"), (
                    "full_block megatron_recompute requires recompute_method "
                    "to be 'uniform' or 'block'"
                )
                assert not self.megatron_recompute_module_set, (
                    "full_block megatron_recompute does not use "
                    "megatron_recompute_modules"
                )
            else:
                raise AssertionError(
                    "megatron_recompute requires recompute_granularity to be "
                    "'selective_recompute' or 'full_block'"
                )
            assert not any(
                [
                    self.attn_recompute,
                    self.mla_rms_recompute,
                    self.mlp_recompute,
                    self.mlp_rms_recompute,
                    self.recompute_variance,
                ]
            ), (
                "megatron_recompute is mutually exclusive with legacy selective flags "
                "and recompute_variance"
            )
        assert (
            self.world_size % (self.ep_size * self.etp_size * self.pp_size) == 0
        ), f"world_size must be divisible by ep_size * etp_size * pp_size, but world_size = {self.world_size}, ep_size = {self.ep_size}, etp_size = {self.etp_size}, pp_size = {self.pp_size}"
        assert self.moe_dispatcher_policy in [
            "all2all",
            "all2all-seq",
            "deepep",
        ], (
            "moe_dispatcher_policy must be 'all2all' or 'deepep' "
            "(legacy alias 'all2all-seq' is accepted with warning)"
        )
        if self.moe_dispatcher_policy == "all2all-seq":
            warnings.warn(
                "moe_dispatcher_policy='all2all-seq' is no longer supported. "
                "Falling back to 'all2all'."
            )
            self.moe_dispatcher_policy = "all2all"
        assert self.moe_router_dtype in [
            "fp32",
            "fp16",
            "bf16",
        ], "moe_router_dtype must be one of 'fp32', 'fp16', or 'bf16'"
        if self.moe_dispatcher_policy == "deepep":
            assert self.ep_size * self.etp_size > 1, (
                "moe_dispatcher_policy='deepep' requires ep_size * etp_size > 1"
            )
            assert self.moe_router_dtype == "fp32", (
                "moe_dispatcher_policy='deepep' requires moe_router_dtype='fp32'"
            )
            assert self.dispatch_probs, (
                "moe_dispatcher_policy='deepep' follows the Megatron 0.16 "
                "DeepEP/Flex path and requires dispatch_probs=True"
            )
        assert self.interleaving_size >= 1, "interleaving_size must be >= 1"
        if self.interleaving_size > 1:
            assert self.pp_size > 1, "interleaving_size > 1 requires pp_size > 1"
            assert self.pp_comm_async or self.pp_size > 2, (
                "When interleaved schedule is used and p2p communication overlap is disabled, "
                "pipeline-model-parallel size should be greater than 2 to avoid having multiple "
                "p2p sends and recvs between same 2 ranks per communication batch"
            )
            if self.microbatch_group_size_per_vp_stage is None:
                self.microbatch_group_size_per_vp_stage = self.pp_size
            assert self.microbatch_group_size_per_vp_stage >= self.pp_size, (
                "microbatch_group_size_per_vp_stage must be >= pp_size "
                f"(got {self.microbatch_group_size_per_vp_stage} < {self.pp_size})"
            )
            warnings.warn(
                "interleaving_size is enabled. VPP-aware timing/simulation paths are active; "
                "validate target configs with smoke/probe cases when introducing new schedules."
            )
        if self.enable_dropout:
            warnings.warn(
                "enable_dropout is not supported yet, the configuration will be ignored."
            )
        if self.enable_recompute:
            warnings.warn("Recompute is currently in experimental feature.")
        if self.zero_state in [2, 3]:
            warnings.warn(
                "zero_state 2 and 3 are not supported yet, the configuration will be ignored."
            )

        if self.recompute_granularity == "full_block":
            self.recompute_variance = False # megatron-LM's full recompute does not support variance
    def reset_global_batch_size(self, global_batch_size):
        assert global_batch_size % (self.dp_size * self.micro_batch_size)==0, f"global_batch_size {global_batch_size} must be divisible by dp_size*miro_batch_size(dp_size={self.dp_size}, micro_batch_size={self.micro_batch_size})"
        self.micro_batch_num = global_batch_size // (self.dp_size * self.micro_batch_size)
        
@dataclass
class BandwidthConfig:
    gbps: int
    efficient_factor: int
    latency_us: int
    fixed_latency: float = 0
    fixed_latency_us_by_comm_num: Dict[str, float] = None


@dataclass
class CompOpConfig:
    tflops: int
    efficient_factor: int
    accurate_efficient_factor:dict = None


@dataclass
class AcceleratorConfig:
    backend: str
    mem_gbs: int
    bandwidth: Dict[str, BandwidthConfig]
    op: Dict[str, CompOpConfig]
    mode: str
    multiprocessor_count: int = DEFAULT_MULTIPROCESSOR_COUNT


@dataclass
class OpConfig:
    scale: float
    offset: float
    eff: float


@dataclass
class NetOpConfig:
    scale: float
    offset: float
    efficient_factor: float = None
    latency_us: float = None
    fixed_latency_us: float = None
    fixed_latency_us_by_comm_num: Dict[str, float] = None
    dp_fixed_bw: float = None


@dataclass
class NetworkConfig:
    processor_usage: float  # for overlap
    bandwidth: BandwidthConfig
    op: Dict[str, NetOpConfig]
    op_by_comm_num: Dict[str, Dict[str, NetOpConfig]] = field(default_factory=dict)


@dataclass
class SystemConfig(Config):
    """Accelerator system configuration"""

    sys_name: str = "null"
    num_per_node: int = 8
    accelerator: AcceleratorConfig = None
    networks: Dict[str, NetworkConfig] = None
    real_comm_bw: dict = field(default_factory=OrderedDict)
    FC8: bool = False
    intra_with_pcie: bool = False
    miss_efficiency: dict = field(default_factory=OrderedDict)
    hit_efficiency: dict = field(default_factory=OrderedDict)
    offload_d2h_bandwidth_gbps: float = 25.0
    offload_h2d_bandwidth_gbps: float = 25.0
    offload_transfer_latency_us: float = 0.0

    @classmethod
    def init_from_dict(cls, config_dict: Dict[str, Any]):
        config_dict = copy.deepcopy(config_dict)
        accelerator = config_dict.pop("accelerator")
        sys_name = config_dict.pop("sys_name")
        num_per_node = config_dict.pop("num_per_node")
        networks = config_dict.pop("networks")
        offload_d2h_bandwidth_gbps = config_dict.pop("offload_d2h_bandwidth_gbps", 25.0)
        offload_h2d_bandwidth_gbps = config_dict.pop("offload_h2d_bandwidth_gbps", 25.0)
        offload_transfer_latency_us = config_dict.pop("offload_transfer_latency_us", 0.0)
        intra_with_pcie = networks.pop('intra_with_pcie') if "intra_with_pcie" in networks else False
        accelerator = AcceleratorConfig(
            backend=accelerator["backend"],
            mem_gbs=accelerator["mem_gbs"],
            bandwidth={k: BandwidthConfig(**v) for k, v in accelerator["bandwidth"].items()},
            op={k: CompOpConfig(**v) for k, v in accelerator["op"].items()},
            mode=accelerator["mode"],
            multiprocessor_count=accelerator.get("multiprocessor_count", DEFAULT_MULTIPROCESSOR_COUNT),
        )
        for fused_op, source_op in (
            ("moe_fused_permute_fwd", "permute_fwd"),
            ("moe_fused_permute_bwd", "permute_bwd"),
        ):
            if fused_op not in accelerator.bandwidth and source_op in accelerator.bandwidth:
                accelerator.bandwidth[fused_op] = copy.deepcopy(
                    accelerator.bandwidth[source_op]
                )
        networks = {
            net_name: NetworkConfig(
                processor_usage=network["processor_usage"],
                bandwidth=BandwidthConfig(**network["bandwidth"]),
                op={k: NetOpConfig(**v) for k, v in network["op"].items()},
                op_by_comm_num={
                    op_name: {size: NetOpConfig(**values) for size, values in groups.items()}
                    for op_name, groups in network.get("op_by_comm_num", {}).items()
                },
            )
            for net_name, network in networks.items()
        }
        FC8 = config_dict.pop("FC8", False)
        return cls(
            sys_name=sys_name,
            num_per_node=num_per_node,
            accelerator=accelerator,
            networks=networks,
            FC8=FC8,
            intra_with_pcie = intra_with_pcie,
            offload_d2h_bandwidth_gbps=offload_d2h_bandwidth_gbps,
            offload_h2d_bandwidth_gbps=offload_h2d_bandwidth_gbps,
            offload_transfer_latency_us=offload_transfer_latency_us,
        )
    
    def record_miss_efficiency(self, op_name:str, flops:int, shape_desc:str, use_eff):
        if shape_desc:
            if op_name not in self.miss_efficiency:
                self.miss_efficiency[op_name] = {}
            self.miss_efficiency[op_name][f'shape={shape_desc}'] = {
                'flops': flops,
                'use_eff': use_eff
            }
    def record_net_bw(self, op_name:str, net, comm_num, comm_stage:str, base_bw, real_bw, eff_factor, total_time, comm_size, latency):
        if op_name not in self.real_comm_bw:
            self.real_comm_bw[op_name] = {}
        self.real_comm_bw[op_name][comm_stage.lower()] = {"net":net, "base_bw":base_bw, "real_bw":real_bw, "eff_factor":eff_factor, "comm_num":comm_num, "comm_size":comm_size, "total_time":total_time, "latency": latency, "FC8":self.FC8} 

    def record_hit_efficiency(self, op_name:str, flops:int, shape_desc:str, eff):
        if op_name not in self.hit_efficiency:
            self.hit_efficiency[op_name] = {}
        self.hit_efficiency[op_name][shape_desc] = (flops, eff)

    def reset_record_info(self):
        self.miss_efficiency.clear()
        self.hit_efficiency.clear()
        self.real_comm_bw.clear()

    def compute_op_accuracy_time(self, op_name:str, flops:int, shape_desc:str, reture_detail=False):
        """
        compute float point operation time,
        return time in ms

        matmul_input_shapes: list of input shapes, e.g. "[1, 16384, 4096] x [1, 4096, 128256]" 
        """
        if flops == 0:
            if reture_detail:
                return dict(op_name=op_name, 
                                tflops=None, 
                                efficient_factor=None,
                                compute_only_time = 0.0)
            else:
                return 0
            
        op = self.accelerator.op.get(op_name, None)
        if op is None:
            warnings.warn(
                f"{op_name} not exist on {self.accelerator.op.keys()}, use default value"
            )
            op = self.accelerator.op.get("default", None)
            assert op is not None, f"default not exist on {self.accelerator.op}"
            self.record_miss_efficiency(op_name, flops, shape_desc, None)

        if ( op.accurate_efficient_factor is not None ) and \
        (op.accurate_efficient_factor.get(shape_desc, None) is not None):
            # marmul use accurate efficient factor to get accurate time
            efficient_factor = op.accurate_efficient_factor[shape_desc]
            self.record_hit_efficiency(op_name, flops, shape_desc, efficient_factor) 
            if SIMU_DEBUG:
                print(f"=== \033[32m{op_name} input shape {shape_desc} use accurate compute efficient factor {efficient_factor}\033[0m, flops={flops}")
        else:
            efficient_factor = op.efficient_factor
            self.record_miss_efficiency(op_name, flops, shape_desc, efficient_factor)

            if SIMU_DEBUG:
                print(f"{op_name} input shape {shape_desc} use default compute efficient factor {efficient_factor}, flops={flops}")

        time = flops / (op.tflops * 1e12 * efficient_factor) * 1e3
        if reture_detail:
            return dict(op_name=op_name, 
                            tflops=op.tflops, 
                            efficient_factor=efficient_factor,
                            compute_only_time = time)
        else:
            return time

    def compute_mem_access_time(self, op_name, mem_bytes: int, reture_detail=False):
        """
        compute memory access time,
        return time in ms
        """
        
        op = self.accelerator.bandwidth.get(op_name, None)
        if op is None:
            op = self.accelerator.bandwidth.get("default", None)
        else:
            if op_name != "default" and SIMU_DEBUG:
                print(f'{op_name} use accurate memory bw efficiency {op.efficient_factor}')
        
        time = (
            mem_bytes
            / (
                op.gbps
                * 1024**3
                * op.efficient_factor
            )
            * 1e3
        )
        time += op.latency_us / 1e3
        if mem_bytes == 0:
            time = 0
        if reture_detail:
            return dict(gbps=op.gbps, 
                            efficient_factor=op.efficient_factor,
                            latency_us=op.latency_us,
                            io_time = time)
        return time

    def compute_offload_transfer_time(self, mem_bytes: int, direction: str = "d2h"):
        """Return host-device offload transfer time in ms."""

        if mem_bytes <= 0:
            return 0.0
        if direction == "d2h":
            gbps = self.offload_d2h_bandwidth_gbps
        elif direction == "h2d":
            gbps = self.offload_h2d_bandwidth_gbps
        else:
            raise ValueError(f"unknown offload transfer direction: {direction}")
        return mem_bytes / (gbps * 1024**3) * 1e3 + self.offload_transfer_latency_us / 1e3

    @staticmethod
    def _lookup_comm_num_value(values: Dict[str, Any], comm_num: int, default=None):
        if not values:
            return default
        for key in (str(comm_num), comm_num):
            if key in values:
                return values[key]
        return default

    def compute_net_op_time(
        self, op_name: str, size: int, comm_num: int, net="", comm_stage="unkonw",
        strategy: StrategyConfig = None,
    ):
        """Return network time in milliseconds.

        An operation key such as `all_gather:tp` can select a group-specific
        calibration while using the base operation's cost model.
        """
        op_key = op_name
        op_name = op_key.partition(":")[0]
        # Using ring alg for now
        assert op_name in kNetOp, f"{op_name} not exist on {kNetOp}"
        net_data = self.networks.get(net, None)
        assert net_data is not None, f"{net} not exist on {self.networks.keys()}, op_name={op_name}"
        op = self._lookup_comm_num_value(net_data.op_by_comm_num.get(op_key), comm_num)
        if op is None:
            op = net_data.op.get(op_name)
        assert op is not None, f"{op_name} not exist on {net_data}"
        scale, offset, eff_factor = op.scale, op.offset, op.efficient_factor
        
        # Calculate the actual communication data based on the scale and offset of the communication operator
        if eff_factor is None:
            eff_factor = net_data.bandwidth.efficient_factor
        actual_size = size * scale
        chunk_size = actual_size / comm_num
        actual_size += chunk_size * offset

        # Specially adapted to the dense-dp-family communication bandwidth of
        # A100 PCIe. `dp_cp` is Megatron's dense optimizer/data-parallel group
        # with context parallel folded in, so it should reuse the same dense-DP
        # bandwidth family here.
        is_dense_dp_stage = comm_stage in {"dp", "dp_cp"}

        if 'pcie' in net and is_dense_dp_stage and op.dp_fixed_bw and op.dp_fixed_bw.get(str(comm_num), None):
            dp_fixed_bw = op.dp_fixed_bw.get(str(comm_num))
            self.real_comm_bw[op_name + "_dp"] = {"net":net, "bw":f"{dp_fixed_bw} GB/S", "comm_num":comm_num, "latency": None} 
            return actual_size / (dp_fixed_bw * 1024**3)  * 1000
        
        # Intra Bandwidth decision
        bw = net_data.bandwidth.gbps
        if self.FC8 and net == "high_intra_node": # If the internal bandwidth is FC8 mode, the bandwidth changes according to the number of communications.
            bw *= (comm_num-1)/7

        # Inter Bandwidth decision
        if net == "inter_node":
            # 1. pp
            if op_name in ("p2p", "mooncake_pp"):
                bw /= self.num_per_node
                
            # 2. ep & a2a cp
            if op_name == "all2all":
                if "ep" in comm_stage.lower():
                    # Only consider the case where ep is an integer multiple of num_per_node
                    # K machines cross ep, the total communication size = (k-1)/k *actual_size, 1 piece of data is sent to the self. 
                    # At the same time, cross-machine a2a will use one network card, so the bw is the bw of the single network card
                    
                    # decision comm_size
                    k = max(1, math.ceil(comm_num / self.num_per_node))
                    actual_size = (k-1)/k * actual_size
                    
                    # decision bw
                    bw /= self.num_per_node # bw of the single network card 
                elif "cp" in comm_stage.lower(): 
                    # Similar to ep all2all: when cp spans multiple nodes, only cross-node
                    # traffic contributes to inter-node transfer and each group is limited by one NIC.
                    k = max(1, math.ceil(comm_num / self.num_per_node))
                    actual_size = (k - 1) / k * actual_size
                    bw /= self.num_per_node
            
            # 3. tp+sp & ag cp & dp
            if op_name in ["all_reduce", "all_gather", "reduce_scatter"]:
                if strategy is not None: 
                    if is_dense_dp_stage:
                        # zero0: all_reduce 
                        # zero1: reduce_scatter & all_gather
                        # num_per_node = 8
                        # TP1, each DP group uses all 8 IBs
                        # TP2, each DP group uses 4 IBs, ...
                        #
                        # Distinguish two semantics:
                        # - `dp_cp`: dense optimizer group with CP folded into
                        #   the group itself, so per-node group multiplicity is
                        #   still driven by TP only.
                        # - `dp`: pure dense DP group. If CP is present, each
                        #   `(tp, cp)` slice owns its own DP group, so the
                        #   inter-node contention factor grows with `tp * cp`.
                        dense_group_multiplicity = strategy.tp_size
                        if comm_stage == "dp":
                            dense_group_multiplicity *= strategy.cp_size
                        bw /= min(self.num_per_node, dense_group_multiplicity)
                    elif comm_stage == "edp":
                        # Same as dp
                        bw /= min(self.num_per_node, strategy.ep_size*strategy.etp_size)
                    elif comm_stage == "embedding":
                        # Two-rank group between stages: one NIC.
                        bw /= self.num_per_node
                    

        base_latency = op.latency_us if op.latency_us is not None else net_data.bandwidth.latency_us
        fixed_latency = self._lookup_comm_num_value(
            op.fixed_latency_us_by_comm_num,
            comm_num,
            op.fixed_latency_us,
        )
        if fixed_latency is None:
            fixed_latency = self._lookup_comm_num_value(
                net_data.bandwidth.fixed_latency_us_by_comm_num,
                comm_num,
                net_data.bandwidth.fixed_latency,
            )
        latency = base_latency
        if comm_num == 1:
            return 0
        if self.num_per_node == 8 and op_name in ["all_reduce", "all_gather", "reduce_scatter", "all2all"]:
            latency = base_latency * (comm_num + offset) * scale
        time = (
            actual_size / (bw * 1024**3 * eff_factor) * 1e3
            + (latency+fixed_latency) / 1e3
        )
        if SIMU_DEBUG:
            if net == "high_intra_node" and op_name=="reduce_scatter":
                print(f"op_name={op_name}, comm_num={comm_num}, net={net}, bw={bw*eff_factor} GB/S, latency={latency} us size={size}")
        self.record_net_bw(op_name, net, comm_num, comm_stage, net_data.bandwidth.gbps, bw*eff_factor, eff_factor, time*1e3, actual_size, latency)
        return time

    def compute_end2end_time(self, compute_time, mem_time):
        """
        According to the accelerator mode, return the end2end time.
        Users can plug in other methods here to simulate
        """
        assert self.accelerator.mode in ["only_compute", "roofline"]
        if self.accelerator.mode == "only_compute":
            # when compute time equal zero, backoff to mem_time
            total_time = compute_time
            if total_time == 0:
                total_time = mem_time
        elif self.accelerator.mode == "roofline":
            total_time = max(compute_time, mem_time)
        else:
            raise NotImplementedError(f"{self.accelerator.mode} is not supported")

        return total_time

    def sanity_check(self):
        pass


@dataclass
class ModelConfig(Config):
    """Transformer model(decode-only) configuration"""
    hidden_size: int
    head_num: int
    kv_head_num: int
    model_type:str = None
    model_name:str = None
    head_size: int = None
    intermediate_size: int = None
    layer_num: int = None
    vocab_size: int = None
    orig_vocab_size: int = None
    use_swiglu: bool = None
    expert_num: int = 1
    topk: int = None
    attention_type: str = 'mha'
    moe_ffn_hidden_size: int = None
    moe_shared_expert_intermediate_size: int = None
    v_head_dim: int = None
    qk_head_dim: int = None
    qk_pos_emb_head_dim: int = None
    q_lora_rank: int = None
    kv_lora_rank: int = None
    dense_layers: int = 0 # number of dense layers in moe model
    mtp_num_layers: int = 0
    mtp_loss_scaling_factor: float = 0.1
    share_embeddings_and_output_weights: bool = False
    # Soft-deprecated: retained for config compatibility. SimuMax now always
    # uses the balanced token budget controlled by `capacity`.
    moe_pad_expert_input_to_capacity:bool = True
    capacity:int = 1
    group_linear_mode:str = "parallel"
    make_vocab_size_divisible_by = 128 # default is 128 in megatron
    padded_vocab_size = True # When tokinzer is NullTokenizer, pad vocab size to make it divisible by make_vocab_size_divisible_by * tp_size in Megatron
    

    def __post_init__(self):
        if self.capacity is None:
            self.capacity = 1
        if self.capacity < 1:
            raise ValueError(
                "capacity must be >= 1. SimuMax uses capacity as the balanced "
                "MoE token budget scale; moe_pad_expert_input_to_capacity is "
                "accepted for compatibility but no longer changes routed token shapes."
            )
        if self.moe_ffn_hidden_size is None:
            self.moe_ffn_hidden_size = self.intermediate_size
        if self.model_type is None:
            if self.expert_num > 1:
                self.model_type = 'moe'
            else:
                self.model_type = 'dense'

    @classmethod
    def init_from_config_file(cls, config_file: str):
        """Initializes an instance from a JSON config file."""
        config_dict = cls.read_json_file(config_file)
        if config_dict.get('moe_ffn_hidden_size') is None:
            config_dict['moe_ffn_hidden_size'] = config_dict['intermediate_size']
        return cls.init_from_dict(config_dict)
    
 
    def maybe_pad_vocab_size(self, tp_size, log=False):
        """ref Megatron-LM: Megatron-LM/megatron/training/tokenizer/tokenizer.py:105
        Pad vocab size so it is divisible by model parallel size and
        still having GPU friendly size."""
        if self.padded_vocab_size:
            if self.orig_vocab_size is None:
                self.orig_vocab_size = self.vocab_size
            multiple = self.make_vocab_size_divisible_by * tp_size
            after = int(math.ceil(self.orig_vocab_size / multiple) * multiple)
            if log:
                print(
                    ' > padded vocab (size: {}) with {} dummy tokens '
                    '(new size: {})'.format(self.orig_vocab_size, after - self.orig_vocab_size, after),
                    flush=True,
                )
            self.vocab_size = after
    
    def set_vocab_size(self, vocab_size):
        self.orig_vocab_size = vocab_size 
        self.vocab_size = vocab_size
        
    @property
    def param_numel(self):
        return (
            2 * self.vocab_elements
            + self.layer_elements * self.layer_num
            + self.norm_elements
        )

    @property
    def activated_param_numel(self):
        return (
            2 * self.vocab_elements
            + self.layer_act_elements * self.layer_num
            + self.norm_elements
        )

    def flops_per_token(self, context_seq_len, with_attn=True):
        """compute theoretical FLOPs per token"""
        attn_matmul = (
            3 * 2 * self.layer_num * (self.qkv_proj_elements + self.attn_proj_elements)
        )
        factor = 1
        res = 0
        if self.topk is not None and self.topk > 1:
            factor += self.topk - 1
            attn_router = 3 * 2 * self.layer_num * self.hidden_size * self.expert_num
            res += attn_router
        if self.moe_shared_expert_intermediate_size is not None:
            factor += self.moe_shared_expert_intermediate_size / self.moe_ffn_hidden_size
        mlp_matmul = 3 * 2 * self.layer_num * self.mlp_elements * factor
        res += attn_matmul + mlp_matmul
        if with_attn:
            attn_sdp = 3 * 2 * self.layer_num * (2 * context_seq_len * self.hidden_size)
            if self.attention_type == 'mla':
                attn_sdp = 3 * 2 * self.layer_num * (context_seq_len * (self.qk_head_dim+self.qk_pos_emb_head_dim) * self.head_num+
                                                     context_seq_len * self.v_head_dim * self.head_num)
            res += attn_sdp
            if SIMU_DEBUG:
                print(f"1layer mlp_matmul={mlp_matmul/self.layer_num}; 1layer attn_matmul={attn_matmul/self.layer_num}; 1layer attn_sdp={attn_sdp/self.layer_num}")

            # res += attn_sdp*7/6  #for fa addition bmm; in this case mfu_6nd_with_attn is equal to mean mfu bwtween pp stages
        if SIMU_DEBUG:
            print(f"1layer={res/self.layer_num}; embdedding={3 * 2 * (self.hidden_size * self.vocab_size)}")
        res += 3 * 2 * (self.hidden_size * self.vocab_size)  #for linear in ce
        return res

    @property
    def mlp_elements(self):
        mlp_weight_factor = 3 if self.use_swiglu else 2
        mlp_elements = mlp_weight_factor * self.hidden_size * self.moe_ffn_hidden_size
        return mlp_elements

    @property
    def base_proj_elements(self):
        if self.attention_type=='mla':
            return self.v_head_dim * self.head_num * self.hidden_size
        attn_proj_elements = self.hidden_size * self.hidden_size
        return attn_proj_elements

    @property
    def attn_proj_elements(self):
        return self.base_proj_elements

    @property
    def norm_elements(self):
        # consider rms norm for now
        return self.hidden_size

    @property
    def qkv_proj_elements(self):
        assert self.head_num is not None

        kv_head_num = self.head_num if self.kv_head_num is None else self.kv_head_num
        if self.attention_type=='mla':
            if self.q_lora_rank is None:
                elements = self.hidden_size * self.head_num * (self.qk_head_dim + self.qk_pos_emb_head_dim)
            else:
                elements = self.hidden_size * self.q_lora_rank  #q_down
                elements += self.q_lora_rank * self.head_num * (self.qk_head_dim + self.qk_pos_emb_head_dim) #q_up
            elements += self.hidden_size * (self.kv_lora_rank + self.qk_pos_emb_head_dim)  #kv_down
            elements += self.kv_lora_rank * self.head_num * (self.qk_head_dim + self.v_head_dim) #kv_up
            return elements
        else:
            proj_size = self.head_size * self.head_num + 2 * self.head_size * kv_head_num
            return self.hidden_size * proj_size

    @property
    def vocab_elements(self):
        return self.vocab_size * self.hidden_size

    @property
    def layer_elements(self):
        return (
            self.qkv_proj_elements
            + 2 * self.norm_elements
            + self.attn_proj_elements
            + self.expert_num * self.mlp_elements
        )

    @property
    def layer_act_elements(self):
        factor = 1
        if self.topk is not None and self.topk > 1:
            factor += self.topk - 1
        return (
            self.qkv_proj_elements
            + 2 * self.norm_elements
            + self.attn_proj_elements
            + factor * self.mlp_elements
        )

    def sanity_check(self):
        if not self.v_head_dim: 
            # not used for MLA
            # assert self.head_num * self.head_size == self.hidden_size
            ...
