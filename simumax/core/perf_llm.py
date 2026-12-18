"""performance model for LLM"""

from abc import ABC, abstractmethod
import os
import math
import json
from copy import deepcopy
from typing import List, Union, Dict, Tuple
from sympy import divisors
from pprint import pprint
import pandas as pd
from simumax.core.config import validate_pp_schedule_support, StrategyConfig, SystemConfig, ModelConfig, set_capture_graph_only, TMP_PATH, SIMU_CHECK, SIMU_DEBUG, ENABLE_SIMU_GRAPH
from simumax.core.model_struct import (
    ModuleMemoryInfo,
    PathDebugContext,
    Result,
)
from simumax.core.tensor import TensorSize
from simumax.core.optimizer_state import uses_layer_wise_sharding
from simumax.core import module_forward_call
from simumax.core.transformer.language_model import (
    LLMModel,
    PeakPoint,
    collect_all_gemm_cost_info,
    compute_model_activations,
)
from simumax.core.transformer.language_model_analysis import (
    comp_fwd_activations,
    comp_bwd_activations,
)
import simumax.core.pipeline_parallel as pipeline_parallel
from simumax.core.graph import SimuONNXGraphBuilder, visualize_with_graphviz
from simumax.core.runtime_perf import (
    build_interleaved_pp_schedule_job_queues,
    calculate_1f1b_bubble_schedule,
    chunk_time_summary,
    dp_optim_exposed_time,
    dp_times,
    optimizer_memory_times,
    parameter_numel_summary,
    phase_fwd_bwd_time,
    pp_1f1b_total_time,
    run_interleaved_pp_schedule_job_queues,
    single_batch_phase_inputs,
    stage_duration_times,
    throughput_metrics,
)
from simumax.core.simu_runner import run_simulation
from simumax.core.trace_export import (
    export_pipeline_schedule_trace,
    normalize_schedule_records,
)
from simumax.core.perf_profiles import (
    CachedChunkProfile,
    CachedLeafActivationProfile,
    CachedUnitModelProfile,
    CachedUnitRuntimeProfile,
    LAYOUT_DECODER,
    LAYOUT_EMBEDDING,
    LAYOUT_LOSS,
    LAYOUT_MTP,
    LAYOUT_MTP_EMBEDDING,
    LAYOUT_MTP_LOSS,
    StageLayout,
    _LLM_CHUNK_PROFILE_CACHE,
    _LLM_UNIT_MODEL_PROFILE_CACHE,
    _LLM_UNIT_RUNTIME_PROFILE_CACHE,
    _SEARCH_CACHE_ASSEMBLY_ONLY_STRATEGY_FIELDS,
    _SearchLeafState,
    _SearchRecomputeRegion,
    _SearchDiscardReplayState,
    _SearchActivationModel,
    estimate_straggler_increase_ratio,
    get_effective_straggler_sample_count,
)

from simumax.core.perf_pipeline_layout import (
    FIRST_CHUNK,
    LAST_CHUNK,
    MIDDLE_CHUNK,
    PerfPipelineLayoutMixin,
)
from simumax.core.perf_runtime_summary import PerfRuntimeSummaryMixin
from simumax.core.perf_memory_analysis import PerfMemoryAnalysisMixin
from simumax.core.utils import (
    HumanReadableSize,
    human_readable_bytes,
    convert_final_result_to_human_format,
    get_pp_p2p_comm_size,
    merge_dict,
    rm_tmp
)

class PerfBase(ABC):
    """
    Abstract class for performance model
    """

    dtype_to_element_size = {"fp32": 4, "fp16": 2, "bf16": 2}

    def __init__(self) -> None:
        self.is_configured = False
        self.strategy = None
        self.model_config = None
        self.system = None
        self.graph = None

        self.debug_points = []
        self.debug_points_last_stage = []

    @abstractmethod
    def build(self):
        pass

    @abstractmethod
    def _run(self):
        pass

    def _set_strategy_config(self, strategy: StrategyConfig):
        strategy.sanity_check()
        self.strategy = strategy

    def _set_model_config(self, model_config: ModelConfig):
        model_config.sanity_check()
        self.model_config = model_config
        # self.model_config.maybe_pad_vocab_size(self.strategy.tp_size, True)

    def _set_system_config(self, system: SystemConfig):
        system.sanity_check()
        self.system = system

    def _warn_experimental_mtp_loss_split(self) -> None:
        return

    @abstractmethod
    def search_max_micro_batch_size(self):
        pass

    def configure(
        self,
        strategy_config: Union[StrategyConfig, str] = None,
        model_config: Union[ModelConfig, str] = None,
        system_config: Union[SystemConfig, str] = None,
        debug_points: List[str] = None,
        debug_points_last_stage=None,
    ):
        """
        Configure the performance model, including strategy, model and system config.
        And check the sanity of the configuration.
        """
        if not isinstance(strategy_config, StrategyConfig):
            strategy_config = StrategyConfig.init_from_config_file(strategy_config)
        self._set_strategy_config(strategy_config)

        if not isinstance(model_config, ModelConfig):
            model_config = ModelConfig.init_from_config_file(model_config)
        self._set_model_config(model_config)
        

        if not isinstance(system_config, SystemConfig):
            system_config = SystemConfig.init_from_config_file(system_config)
        self._set_system_config(system_config)
        

        self.debug_points = debug_points if debug_points is not None else []
        self.debug_points_last_stage = (
            debug_points_last_stage if debug_points_last_stage is not None else []
        )

        self._cross_sanity_check()
        self._warn_experimental_mtp_loss_split()
        self.is_configured = True

    def _network_group_widths(self):
        strategy = self.strategy
        return {
            "tp_net": strategy.tp_size,
            "cp_net": strategy.tp_size * strategy.cp_size,
            "dp_net": strategy.tp_size * strategy.cp_size * strategy.dp_size,
            "etp_net": strategy.etp_size,
            "ep_net": strategy.etp_size * strategy.ep_size,
            "edp_net": strategy.etp_size * strategy.ep_size * strategy.edp_size,
        }

    def analysis_pcie_net(self, re_analysis):
        widths = self._network_group_widths()
        widths["pp_net"] = self.strategy.world_size
        for name, width in widths.items():
            net = "inter_node"
            for limit in (2, 4, 8):
                if width <= limit:
                    net = f"intra_node_pcie_{limit}x"
                    break
            self.strategy._resolve_network(name, net, re_analysis)

    def analysis_high_link_net(self, re_analysis):
        num_per_node = self.system.num_per_node
        for name, width in self._network_group_widths().items():
            net = "high_intra_node" if width <= num_per_node else "inter_node"
            self.strategy._resolve_network(name, net, re_analysis)

        pp_width = self.strategy.world_size // self.strategy.pp_size
        net = "high_intra_node" if pp_width < num_per_node else "inter_node"
        self.strategy._resolve_network("pp_net", net, re_analysis)

    def analysis_net(self, re_analysis = False):
        if self.system.intra_with_pcie:
            self.analysis_pcie_net(re_analysis)
        else:
            self.analysis_high_link_net(re_analysis)
    
    def capture(self, save_path):
        os.makedirs(save_path, exist_ok=True)
        print("Capture graph...")
        builder = SimuONNXGraphBuilder()
        builder.reset()
        try:
            set_capture_graph_only(True)
            self._run()
        finally:
            set_capture_graph_only(False)
        graph = builder.graph
        graph.export_json(os.path.join(save_path, 'model_graph.json'))
        print("Capture graph done.")
        return graph
    
    def run_estimate(self, capture_graph = False, save_path='./'):
        assert self.is_configured, "should call configure() first"
        validate_pp_schedule_support(self.strategy)
        self.model_config.maybe_pad_vocab_size(
            self.strategy.tp_size, log=getattr(self, "_search_verbose", True)
        )
        self.analysis_net(re_analysis = True)
        self.build()
        if capture_graph:
            self.graph = self.capture(save_path)
            self.build()

        self._run()
class PerfLLM(PerfMemoryAnalysisMixin, PerfRuntimeSummaryMixin, PerfPipelineLayoutMixin, PerfBase):

    """Performance model for LLM"""

    def __init__(self) -> None:
        super().__init__()
        self.model_chunk_dict = {}
        self.vpp_chunk_dict = {}
        self.vpp_stage_chunk_names = {}
        self.pp_stage_chunk_names = {}
        self.chunk_stage_ranks = {}
        self.chunk_base_stage_key = {}
        self.chunk_strategy_dict = {}
        self.vpp_chunk_strategy_dict = {}
        self.stage_layouts = []
        self.pp_rank_vpp_chunk_names = {}
        self.path_debug_context = PathDebugContext()
        self.path_debug_context_last_stage = PathDebugContext()
        self.pp_state_peak_point = dict(
            first_stage_chunk=dict(),
            middle_stage_chunk=dict(),
            last_stage_chunk=dict()
        )
        self.enable_chunk_profile_cache = False
        self.enable_search_unit_profile_cache = False
        self._prepared_chunk_names = set()
        self._chunk_profile_model_key = None
        self._chunk_profile_system_key = None
        self._offload_timing_cache = None
        # os.makedirs(TMP_PATH, exist_ok=True)

    @staticmethod
    def _profile_path_debug_context(target_point=None):
        return PathDebugContext(
            point_datas={},
            point_datas_with_recomp={},
            target_point=list(target_point or []),
            path_list=[],
        )

    def _run_model_forward_for_profile(
        self,
        model_chunk,
        input_tensor,
        *,
        target_point=None,
        context_attr: str = None,
    ):
        path_debug_context = self._profile_path_debug_context(target_point)
        if context_attr is not None:
            setattr(self, context_attr, path_debug_context)
        with module_forward_call.bind_path_debug_context(path_debug_context):
            return model_chunk(input_tensor)


    def __del__(self):
        # try:
        #     import shutil
        #     if not SIMU_CHECK:
        #         if os.path.exists(TMP_PATH):
        #             shutil.rmtree(TMP_PATH)
        # except Exception as e:
        #     print(f"删除文件时出错: {e}")
        pass
    
    def get_num_layers_to_build(
        self,
        config: StrategyConfig,
        model_conf: ModelConfig,
        parallel_stage="first",
        virtual_pp_rank: int = None,
    ) -> int:
        """
        Determine the number of transformer layers to build for the current pipeline stage.
        Args:
            config (TransformerConfig): Configuration object containing transformer model parameters.

        Returns:
            int: The number of layers to be built for the current pipeline stage.
        """
        layout_matrix = self._pipeline_layout_matrix()
        if layout_matrix is not None:
            stage_to_rank = {"first": 0, "last": config.pp_size - 1}
            if parallel_stage == "middle":
                pp_rank = 1
            else:
                pp_rank = stage_to_rank.get(parallel_stage)
            if isinstance(parallel_stage, int):
                pp_rank = parallel_stage
            if pp_rank is None:
                raise ValueError(f"cannot map parallel_stage={parallel_stage!r} to layout rank")
            if virtual_pp_rank is None:
                return sum(stage.count(LAYOUT_DECODER) for stage in layout_matrix[pp_rank])
            return layout_matrix[pp_rank][virtual_pp_rank].count(LAYOUT_DECODER)
        if (
            config.num_layers_in_first_pipeline_stage is not None
            or config.num_layers_in_last_pipeline_stage is not None
        ):

            assert not (
                config.account_for_embedding_in_pipeline_split
                or config.account_for_loss_in_pipeline_split
            ), " \
            Does not support standalone embedding stage and standalone loss stage with uneven pp"
            # Number of layers to distribute over rest of pipeline stages
            layers_to_distribute = model_conf.layer_num
            # Number of pipeline stages left for distributing transformer layers
            # pipeline_stages_left = parallel_state.get_pipeline_model_parallel_world_size()
            pipeline_stages_left = config.pp_size

            # If the uneven first (last) pipeline stage is enabled, remove the specified number
            # of layers to calculate the number of layers on each middle pipeline stage.
            if config.num_layers_in_first_pipeline_stage is not None:
                layers_to_distribute -= config.num_layers_in_first_pipeline_stage
                pipeline_stages_left -= 1

            if config.num_layers_in_last_pipeline_stage is not None:
                layers_to_distribute -= config.num_layers_in_last_pipeline_stage
                pipeline_stages_left -= 1

            # Megatron treats pp_size <= 2 as a no-middle-stage uneven-PP case.
            # In that case both first/last can be specified and there is no
            # remaining stage count to divide by.
            if pipeline_stages_left > 0:
                assert (
                    layers_to_distribute % pipeline_stages_left == 0
                ), f"With uneven pipelineing the left over layers must be divisible by left over stages, layers_to_distribute={layers_to_distribute}, pipeline_stages_left={pipeline_stages_left}"
                num_layers_per_pipeline_rank = layers_to_distribute // pipeline_stages_left
            else:
                num_layers_per_pipeline_rank = 0

            # If the uneven first (last) pipeline stage is enabled, return the specified number
            # of layers for all virtual pipeline parallel stages within the first (last) pipeline
            # parallel stage.
            if (
                parallel_stage == "first"
                and config.num_layers_in_first_pipeline_stage is not None
            ):
                num_layers_per_pipeline_rank = config.num_layers_in_first_pipeline_stage

            if (
                parallel_stage == "last"
                and config.num_layers_in_last_pipeline_stage is not None
            ):
                num_layers_per_pipeline_rank = config.num_layers_in_last_pipeline_stage
        else:
            # Include the embedding layer and loss layer into pipeline parallelism partition
            num_layers = model_conf.layer_num
            if config.account_for_embedding_in_pipeline_split:
                num_layers += 1

            if config.account_for_loss_in_pipeline_split:
                num_layers += 1

            assert (
                num_layers % config.pp_size == 0
            ), f"num_layers should be divisible by pipeline_model_parallel_size, but got {num_layers} and {config.pp_size}"
            num_layers_per_pipeline_rank = num_layers // config.pp_size

        # Non-interleaved pipeline parallelism:
        # Each stage gets a contiguous set of layers.
        num_layers_to_build = num_layers_per_pipeline_rank

        # Preserve legacy behavior when querying whole physical stage.
        if virtual_pp_rank is None:
            if parallel_stage == "first" and config.account_for_embedding_in_pipeline_split:
                num_layers_to_build -= 1
                assert num_layers_to_build >= 0, "Not enough layers in the first pipeline stage"

            if parallel_stage == "last" and config.account_for_loss_in_pipeline_split:
                num_layers_to_build -= 1
                assert num_layers_to_build >= 0, "Not enough layers in the last pipeline stage"
            if SIMU_DEBUG:
                print(f"Building {num_layers_to_build} layers for {parallel_stage} stage")
            return num_layers_to_build

        # Interleaved case: split a physical stage into virtual pipeline chunks.
        vp_size = max(1, int(config.interleaving_size))
        assert 0 <= virtual_pp_rank < vp_size, (
            f"virtual_pp_rank should be in [0, {vp_size - 1}], got {virtual_pp_rank}"
        )
        assert (
            num_layers_per_pipeline_rank % vp_size == 0
        ), (
            f"num_layers_per_pipeline_rank={num_layers_per_pipeline_rank} must be divisible "
            f"by interleaving_size={vp_size}"
        )
        num_layers_to_build = num_layers_per_pipeline_rank // vp_size

        # Keep Megatron-like placement for embedding/loss partition adjustments:
        # embedding subtraction at first virtual chunk; loss subtraction at last virtual chunk.
        if (
            parallel_stage == "first"
            and config.account_for_embedding_in_pipeline_split
            and virtual_pp_rank == 0
        ):
            num_layers_to_build -= 1
        if (
            parallel_stage == "last"
            and config.account_for_loss_in_pipeline_split
            and virtual_pp_rank == vp_size - 1
        ):
            num_layers_to_build -= 1
        assert num_layers_to_build >= 0, (
            f"Not enough layers in virtual pipeline stage: stage={parallel_stage}, "
            f"virtual_pp_rank={virtual_pp_rank}"
        )
        # if parallel_stage == "middle":
        #     num_layers_to_build += sum([config.account_for_embedding_in_pipeline_split, config.account_for_loss_in_pipeline_split])
        if SIMU_DEBUG:
            print(
                f"Building {num_layers_to_build} layers for {parallel_stage} stage "
                f"(virtual_pp_rank={virtual_pp_rank})"
            )
        return num_layers_to_build

    def build(self):
        """
        build first stage model chunk and last stage model chunk
        """
        self.strategy.sanity_check()
        self.model_chunk_dict:Dict[str, LLMModel] = {}
        self.vpp_chunk_dict = {}
        self.pp_stage_chunk_names = {}
        self.chunk_stage_ranks = {}
        self.chunk_base_stage_key = {}
        self.stage_layouts = []
        self.pp_rank_vpp_chunk_names = {}
        self._prepared_chunk_names = set()
        self.vpp_stage_chunk_names = {
            FIRST_CHUNK: [],
            MIDDLE_CHUNK: [],
            LAST_CHUNK: [],
        }

        def _register_chunk(
            *,
            chunk_name: str,
            layer_num: int,
            dense_layers: int,
            preprocess: bool,
            postprocess: bool,
            final_layernorm_process: bool,
            mtp_layer_num: int,
            mtp_layer_start: int,
            mtp_process: bool,
            loss_process: bool,
            lm_loss_process: bool,
            mtp_loss_process: bool,
            mtp_input_factor: int,
            mtp_embedding_process: bool,
            mtp_external_embedding: bool,
            mtp_owns_embedding_copy,
            specific_name: str,
            strategy: StrategyConfig,
        ):
            self.chunk_strategy_dict[chunk_name] = strategy
            if self._chunk_profile_cache_enabled():
                chunk_profile, peak_point = self._get_cached_chunk_profile(
                    layer_num=layer_num,
                    dense_layers=dense_layers,
                    preprocess=preprocess,
                    postprocess=postprocess,
                    final_layernorm_process=final_layernorm_process,
                    mtp_layer_num=mtp_layer_num,
                    mtp_layer_start=mtp_layer_start,
                    mtp_process=mtp_process,
                    loss_process=loss_process,
                    lm_loss_process=lm_loss_process,
                    mtp_loss_process=mtp_loss_process,
                    mtp_input_factor=mtp_input_factor,
                    mtp_embedding_process=mtp_embedding_process,
                    mtp_external_embedding=mtp_external_embedding,
                    mtp_owns_embedding_copy=mtp_owns_embedding_copy,
                    mtp_use_dense=self._mtp_layer_uses_dense(),
                    specific_name=specific_name,
                    strategy=strategy,
                    chunk_name=chunk_name,
                )
                self.model_chunk_dict[chunk_name] = chunk_profile
                self.pp_state_peak_point[chunk_name] = peak_point
                self.system.miss_efficiency = self._merge_missing_efficiency(
                    deepcopy(getattr(self.system, "miss_efficiency", {})),
                    deepcopy(chunk_profile.miss_efficiency),
                )
                self._prepared_chunk_names.add(chunk_name)
                return

            self.model_chunk_dict[chunk_name] = LLMModel(
                layer_num=layer_num,
                preprocess=preprocess,
                postprocess=postprocess,
                final_layernorm_process=final_layernorm_process,
                mtp_layer_num=mtp_layer_num,
                mtp_layer_start=mtp_layer_start,
                mtp_process=mtp_process,
                loss_process=loss_process,
                lm_loss_process=lm_loss_process,
                mtp_loss_process=mtp_loss_process,
                mtp_input_factor=mtp_input_factor,
                mtp_embedding_process=mtp_embedding_process,
                mtp_external_embedding=mtp_external_embedding,
                mtp_owns_embedding_copy=mtp_owns_embedding_copy,
                mtp_use_dense=self._mtp_layer_uses_dense(),
                model_config=self.model_config,
                strategy=strategy,
                system=self.system,
                dense_layers=dense_layers,
                specific_name=specific_name,
            )

        self.stage_layouts = self._build_physical_stage_layouts()
        canonical_middle_signature = self._canonical_middle_signature(self.stage_layouts)
        signature_to_chunk = {}
        registered_chunks = set()

        def _specific_name(chunk_name: str, layout: StageLayout):
            if chunk_name == FIRST_CHUNK:
                return "GPTModel_first_pp_stage"
            if chunk_name == MIDDLE_CHUNK:
                return "GPTModel_middle_pp_stage"
            if chunk_name == LAST_CHUNK:
                return "GPTModel_last_pp_stage"
            return f"GPTModel_pp_stage_{layout.pp_rank}"

        for layout in self.stage_layouts:
            chunk_name = self._chunk_name_for_layout(
                layout,
                canonical_middle_signature,
                signature_to_chunk,
            )
            self.pp_stage_chunk_names[layout.pp_rank] = chunk_name
            self.chunk_stage_ranks.setdefault(chunk_name, []).append(layout.pp_rank)
            self.chunk_base_stage_key[chunk_name] = layout.stage_key
            if chunk_name in registered_chunks:
                continue
            chunk_strategy = self._strategy_for_stage(
                pp_rank=layout.pp_rank,
                stage_key=layout.stage_key,
                layer_num=layout.layer_num,
                chunk_name=chunk_name,
            )
            _register_chunk(
                chunk_name=chunk_name,
                layer_num=layout.layer_num,
                preprocess=layout.preprocess,
                postprocess=layout.postprocess,
                final_layernorm_process=layout.final_layernorm_process,
                mtp_layer_num=layout.mtp_layer_num,
                mtp_layer_start=layout.mtp_layer_start,
                mtp_process=layout.mtp_process,
                loss_process=layout.loss_process,
                lm_loss_process=layout.lm_loss_process,
                mtp_loss_process=layout.mtp_loss_process,
                mtp_input_factor=layout.mtp_input_factor,
                mtp_embedding_process=layout.mtp_embedding_process,
                mtp_external_embedding=layout.mtp_external_embedding,
                mtp_owns_embedding_copy=None,
                dense_layers=layout.dense_layers,
                specific_name=_specific_name(chunk_name, layout),
                strategy=chunk_strategy,
            )
            registered_chunks.add(chunk_name)

        # Build virtual chunks for interleaving-aware timing (kept alongside physical chunks).
        vp_size = self._vp_size()
        if vp_size > 1:
            vpp_signature_to_chunk = {}
            used_vpp_chunk_names = set()

            def _unique_vpp_chunk_name(base_name: str, layout: StageLayout, virtual_rank: int):
                if base_name not in used_vpp_chunk_names:
                    return base_name
                return f"{layout.stage_key}_pp{layout.pp_rank}_v{virtual_rank}"

            def _build_stage_vpp(layout: StageLayout, chunk_name: str):
                stage_name = self._stage_name_for_pp_rank(layout.pp_rank)
                self.pp_rank_vpp_chunk_names.setdefault(layout.pp_rank, [])
                for virtual_rank in range(vp_size):
                    layer_num_virtual = self.get_num_layers_to_build(
                        self.strategy,
                        self.model_config,
                        layout.pp_rank if self._pipeline_layout_matrix() is not None else stage_name,
                        virtual_pp_rank=virtual_rank,
                    )
                    dense_layers_virtual = self._dense_layers_in_range(
                        self._vpp_virtual_layer_start(layout.pp_rank, virtual_rank),
                        layer_num_virtual,
                        self.model_config.dense_layers,
                    )
                    layout_matrix = self._pipeline_layout_matrix()
                    mtp_layer_num_virtual = (
                        layout.virtual_mtp_layers[virtual_rank]
                        if layout.virtual_mtp_layers
                        else 0
                    )
                    mtp_process_virtual = mtp_layer_num_virtual > 0
                    mtp_embedding_process_virtual = bool(
                        layout_matrix is not None
                        and LAYOUT_MTP_EMBEDDING in layout_matrix[layout.pp_rank][virtual_rank]
                    )
                    mtp_external_embedding_virtual = bool(
                        mtp_process_virtual
                        and layout_matrix is not None
                        and any(
                            LAYOUT_MTP_EMBEDDING in stage
                            for row in layout_matrix for stage in row
                        )
                        and not mtp_embedding_process_virtual
                    )
                    lm_loss_process_virtual = (
                        layout.lm_loss_process
                        and (
                            layout_matrix is None
                            and virtual_rank == vp_size - 1
                            or (
                                layout_matrix is not None
                                and LAYOUT_LOSS
                                in layout_matrix[layout.pp_rank][virtual_rank]
                            )
                        )
                    )
                    mtp_loss_process_virtual = (
                        layout.mtp_loss_process
                        and (
                            layout_matrix is None
                            and virtual_rank == vp_size - 1
                            or (
                                layout_matrix is not None
                                and (
                                    LAYOUT_MTP_LOSS
                                    in layout_matrix[layout.pp_rank][virtual_rank]
                                    or (
                                        LAYOUT_LOSS
                                        in layout_matrix[layout.pp_rank][virtual_rank]
                                        and not self._pipeline_layout_has_mtp_loss_split(
                                            layout_matrix
                                        )
                                    )
                                )
                            )
                        )
                    )
                    loss_process_virtual = lm_loss_process_virtual or mtp_loss_process_virtual
                    preprocess_virtual = (
                        layout.preprocess
                        and (
                            layout_matrix is None
                            and virtual_rank == 0
                            or (
                                layout_matrix is not None
                                and LAYOUT_EMBEDDING
                                in layout_matrix[layout.pp_rank][virtual_rank]
                            )
                        )
                    )
                    final_layernorm_process_virtual = (
                        layout.virtual_final_layernorm[virtual_rank]
                        if layout.virtual_final_layernorm
                        else loss_process_virtual
                    )
                    mtp_input_factor_virtual = (
                        layout.mtp_input_factor
                        if loss_process_virtual and not mtp_process_virtual
                        else 1
                    )
                    if mtp_external_embedding_virtual:
                        mtp_input_factor_virtual = 1 + int(
                            self.model_config.mtp_num_layers or 0
                        )
                    vpp_strategy = self._strategy_for_stage(
                        pp_rank=layout.pp_rank,
                        stage_key=layout.stage_key,
                        layer_num=layer_num_virtual,
                        chunk_name=chunk_name,
                        virtual_rank=virtual_rank,
                    )
                    base_vpp_chunk_name = self._vpp_chunk_name(chunk_name, virtual_rank)
                    vpp_signature = (
                        chunk_name,
                        virtual_rank,
                        layer_num_virtual,
                        dense_layers_virtual,
                        preprocess_virtual,
                        loss_process_virtual,
                        final_layernorm_process_virtual,
                        layout.mtp_layer_start,
                        mtp_layer_num_virtual,
                        mtp_process_virtual,
                        lm_loss_process_virtual,
                        mtp_loss_process_virtual,
                        mtp_input_factor_virtual,
                        mtp_embedding_process_virtual,
                        mtp_external_embedding_virtual,
                        self._recompute_strategy_signature(vpp_strategy),
                    )
                    vpp_chunk_name = vpp_signature_to_chunk.get(vpp_signature)
                    if vpp_chunk_name is None:
                        vpp_chunk_name = _unique_vpp_chunk_name(
                            base_vpp_chunk_name,
                            layout,
                            virtual_rank,
                        )
                        vpp_signature_to_chunk[vpp_signature] = vpp_chunk_name
                        used_vpp_chunk_names.add(vpp_chunk_name)

                    self.pp_rank_vpp_chunk_names[layout.pp_rank].append(vpp_chunk_name)
                    stage_vpp_chunks = self.vpp_stage_chunk_names.setdefault(chunk_name, [])
                    if vpp_chunk_name not in stage_vpp_chunks:
                        stage_vpp_chunks.append(vpp_chunk_name)
                    self.chunk_base_stage_key[vpp_chunk_name] = layout.stage_key
                    if vpp_chunk_name in self.vpp_chunk_dict:
                        continue
                    self.vpp_chunk_strategy_dict[vpp_chunk_name] = vpp_strategy
                    vpp_chunk = LLMModel(
                        layer_num=layer_num_virtual,
                        preprocess=preprocess_virtual,
                        postprocess=loss_process_virtual,
                        final_layernorm_process=final_layernorm_process_virtual,
                        mtp_layer_num=mtp_layer_num_virtual,
                        mtp_layer_start=layout.mtp_layer_start,
                        mtp_process=mtp_process_virtual,
                        loss_process=loss_process_virtual,
                        lm_loss_process=lm_loss_process_virtual,
                        mtp_loss_process=mtp_loss_process_virtual,
                        mtp_input_factor=mtp_input_factor_virtual,
                        mtp_embedding_process=mtp_embedding_process_virtual,
                        mtp_external_embedding=mtp_external_embedding_virtual,
                        mtp_owns_embedding_copy=(
                            layout.pp_rank != 0
                            if mtp_embedding_process_virtual else None
                        ),
                        mtp_use_dense=self._mtp_layer_uses_dense(),
                        model_config=self.model_config,
                        strategy=vpp_strategy,
                        system=self.system,
                        dense_layers=dense_layers_virtual,
                        specific_name=f"{vpp_chunk_name}_model",
                    )
                    self.vpp_chunk_dict[vpp_chunk_name] = vpp_chunk

            for layout in self.stage_layouts:
                chunk_name = self.pp_stage_chunk_names[layout.pp_rank]
                _build_stage_vpp(layout, chunk_name)

    def _chunk_profile_cache_enabled(self) -> bool:
        return self.enable_chunk_profile_cache and self._vp_size() == 1

    def _search_unit_profile_cache_enabled(self) -> bool:
        if self.strategy.tensor_stats_hidden_states:
            return False
        if int(getattr(self.model_config, "mtp_num_layers", 0) or 0) > 0:
            return False
        if getattr(self.strategy, "pipeline_model_parallel_layout", None):
            return False
        if getattr(self.strategy, "enable_offload_module_overlap", False):
            return False
        return (
            self.enable_search_unit_profile_cache
            and self._vp_size() == 1
            and not self._has_stage_recompute_overrides()
        )

    def _search_unit_fast_path_enabled_for_chunk(self, *, layer_num: int) -> bool:
        if (self.strategy.wgrad_delay_enabled() or self.strategy.pp_overlap_wgrad
                or self.strategy.overlap_moe_expert_parallel_comm):
            # Unit-summed profiles do not carry individual W shapes or EP descriptors.
            # Fall back to the complete chunk profile (which stores pure specs).
            return False
        if not self._search_unit_profile_cache_enabled():
            return False
        if self.strategy.is_megatron_full_recompute:
            # Full-recompute regions can span layers; single-layer units cannot
            # describe their boundaries. Selective regions remain unit-local.
            return False
        return True

    def _search_cache_strategy_projection(self, strategy=None):
        strategy_dict = deepcopy((strategy or self.strategy).to_dict())
        for field in _SEARCH_CACHE_ASSEMBLY_ONLY_STRATEGY_FIELDS:
            strategy_dict.pop(field, None)
        return json.dumps(strategy_dict, sort_keys=True)

    def _search_unit_local_strategy(self, layer_idx: int | None):
        if layer_idx is None:
            return self.strategy

        local_strategy = deepcopy(self.strategy)
        local_recompute_enabled = (
            self.strategy.enable_recompute
            and self.strategy.recompute_granularity is not None
            and layer_idx < self.strategy.recompute_layer_num
        )
        local_strategy.recompute_layer_num = 1 if local_recompute_enabled else 0
        return local_strategy

    def _chunk_profile_cache_key(
        self,
        *,
        layer_num: int,
        dense_layers: int,
        preprocess: bool,
        postprocess: bool,
        final_layernorm_process: bool = None,
        mtp_layer_num: int = 0,
        mtp_layer_start: int = None,
        mtp_process: bool = False,
        loss_process: bool = False,
        lm_loss_process: bool = False,
        mtp_loss_process: bool = False,
        mtp_input_factor: int = 1,
        mtp_embedding_process: bool = False,
        mtp_external_embedding: bool = False,
        mtp_owns_embedding_copy=None,
        mtp_use_dense: bool = None,
        strategy: StrategyConfig = None,
    ):
        local_key = (
            layer_num,
            dense_layers,
            preprocess,
            postprocess,
            final_layernorm_process,
            mtp_layer_num,
            mtp_layer_start,
            mtp_process,
            loss_process,
            lm_loss_process,
            mtp_loss_process,
            mtp_input_factor,
            mtp_embedding_process,
            mtp_external_embedding,
            mtp_owns_embedding_copy,
            mtp_use_dense,
        )
        return (
            self._search_cache_strategy_projection(strategy),
            self._chunk_profile_model_key,
            self._chunk_profile_system_key,
            local_key,
        )

    def _search_unit_runtime_cache_key(self, unit_kind: str, layer_idx: int | None = None):
        local_strategy = self._search_unit_local_strategy(layer_idx)
        return (
            self._search_cache_strategy_projection(local_strategy),
            self._chunk_profile_model_key,
            self._chunk_profile_system_key,
            unit_kind,
        )

    def _search_unit_model_cache_key(self, unit_kind: str, layer_idx: int | None = None):
        local_strategy = self._search_unit_local_strategy(layer_idx)
        return (
            self._search_cache_strategy_projection(local_strategy),
            self._chunk_profile_model_key,
            unit_kind,
        )

    def _build_chunk_input_tensor(
        self,
        preprocess: bool,
        input_sequence_factor: int = 1,
    ):
        if preprocess:
            return TensorSize(
                shape=(
                    self.strategy.micro_batch_size,
                    self.strategy.seq_len // self.strategy.cp_size,
                )
            )
        seq_len = (
            self.strategy.seq_len // self.strategy.tp_size
            if self.strategy.enable_sequence_parallel
            else self.strategy.seq_len
        )
        return TensorSize(
            shape=(
                self.strategy.micro_batch_size,
                seq_len // self.strategy.cp_size * max(1, input_sequence_factor),
                self.model_config.hidden_size,
            )
        )

    def _empty_gemm_cost_info(self):
        return {
            "Module": [],
            "type": [],
            "B": [],
            "M": [],
            "K": [],
            "N": [],
            "layout": [],
            "accumulate": [],
            "out_dtype": [],
            "compute_cost": [],
            "memory_cost": [],
            "cost": [],
            "bound": [],
        }

    def _merge_gemm_cost_info(self, left: dict, right: dict):
        if not left:
            return deepcopy(right)
        if not right:
            return left
        merged = deepcopy(left)
        for key, values in right.items():
            merged.setdefault(key, [])
            merged[key].extend(values)
        return merged

    def _merge_missing_efficiency(self, current: dict, incoming: dict):
        if not incoming:
            return current
        for key, value in incoming.items():
            if isinstance(value, dict):
                current[key] = self._merge_missing_efficiency(
                    deepcopy(current.get(key, {})),
                    value,
                )
            else:
                current[key] = value
        return current

    def _diff_missing_efficiency(self, current: dict, previous: dict):
        delta = {}
        for key, value in current.items():
            prev_value = previous.get(key)
            if isinstance(value, dict):
                if not isinstance(prev_value, dict):
                    delta[key] = deepcopy(value)
                    continue
                nested_delta = self._diff_missing_efficiency(value, prev_value)
                if nested_delta:
                    delta[key] = nested_delta
            elif key not in previous or prev_value != value:
                delta[key] = value
        return delta

    def _build_search_unit_model_chunk(self, unit_kind: str, strategy=None):
        strategy = strategy or self.strategy
        if unit_kind == "preprocess":
            return LLMModel(
                layer_num=0,
                preprocess=True,
                postprocess=False,
                model_config=self.model_config,
                strategy=strategy,
                system=self.system,
                dense_layers=0,
                specific_name="search_unit_preprocess",
            )
        if unit_kind == "postprocess":
            return LLMModel(
                layer_num=0,
                preprocess=False,
                postprocess=True,
                model_config=self.model_config,
                strategy=strategy,
                system=self.system,
                dense_layers=0,
                specific_name="search_unit_postprocess",
            )
        if unit_kind == "dense_block":
            return LLMModel(
                layer_num=1,
                preprocess=False,
                postprocess=False,
                model_config=self.model_config,
                strategy=strategy,
                system=self.system,
                dense_layers=1,
                specific_name="search_unit_dense_block",
            )
        if unit_kind == "moe_block":
            dense_layers = 1 if self.model_config.expert_num == 1 else 0
            return LLMModel(
                layer_num=1,
                preprocess=False,
                postprocess=False,
                model_config=self.model_config,
                strategy=strategy,
                system=self.system,
                dense_layers=dense_layers,
                specific_name="search_unit_moe_block",
            )
        raise ValueError(f"unsupported search unit kind: {unit_kind}")

    def _build_search_unit_profiles(self, unit_kind: str, layer_idx: int | None = None):
        local_strategy = self._search_unit_local_strategy(layer_idx)
        model_chunk = self._build_search_unit_model_chunk(unit_kind, strategy=local_strategy)
        input_tensor = self._build_chunk_input_tensor(unit_kind == "preprocess")
        self._run_model_forward_for_profile(model_chunk, input_tensor)
        _ = compute_model_activations(model_chunk)
        return (
            CachedUnitRuntimeProfile.from_model_chunk(model_chunk),
            CachedUnitModelProfile.from_model_chunk(model_chunk),
        )

    def _get_cached_search_unit_profile(self, unit_kind: str, layer_idx: int | None = None):
        runtime_key = self._search_unit_runtime_cache_key(unit_kind, layer_idx)
        model_key = self._search_unit_model_cache_key(unit_kind, layer_idx)
        runtime_profile = _LLM_UNIT_RUNTIME_PROFILE_CACHE.get(runtime_key)
        model_profile = _LLM_UNIT_MODEL_PROFILE_CACHE.get(model_key)
        if runtime_profile is None or model_profile is None:
            runtime_profile, model_profile = self._build_search_unit_profiles(unit_kind, layer_idx)
            _LLM_UNIT_RUNTIME_PROFILE_CACHE[runtime_key] = runtime_profile
            _LLM_UNIT_MODEL_PROFILE_CACHE[model_key] = model_profile
        return runtime_profile, model_profile

    def _instantiate_search_leaf_states(
        self,
        *,
        unit_kind: str,
        leaf_profiles: Tuple[CachedLeafActivationProfile, ...],
        layer_idx: int | None,
    ):
        states = [
            _SearchLeafState(profile, layer_idx=layer_idx, unit_tag=unit_kind)
            for profile in leaf_profiles
        ]
        for state, profile in zip(states, leaf_profiles):
            state.megatron_discard_recompute_regions = [
                _SearchRecomputeRegion(tuple(
                    states[replay_leaf.leaf_index]
                    for replay_leaf in region
                ))
                for region in profile.discard_regions
            ]
        return states

    def _compute_peak_point_from_search_leaf_states(self, leaf_states):
        # Use the canonical lifecycle rules, including explicit checkpoint
        # boundaries, effective saved inputs and discard-region replay triggers.
        model = _SearchActivationModel(leaf_states)
        peak_point = PeakPoint()
        cache_mem = comp_fwd_activations(
            model, self.strategy.enable_recompute, leaf_states, 0, peak_point,
        )
        cache_mem = comp_bwd_activations(
            model, self.strategy.enable_recompute, cache_mem, peak_point,
        )
        assert cache_mem == 0, (
            f"search unit-profile activation assembly should end with zero cache, got {cache_mem}"
        )
        assert all(leaf.get_act_info().cache_for_bwd_mem == 0 for leaf in leaf_states)
        return peak_point

    def _prepare_chunk_profile_from_search_units(
        self,
        *,
        layer_num: int,
        dense_layers: int,
        preprocess: bool,
        postprocess: bool,
    ):
        model_info = None
        compute_info = None
        cost_info = None
        all_gemm_cost_info = self._empty_gemm_cost_info()
        leaf_states = []
        main_grad_element_size = None

        def _accumulate_unit(unit_kind: str, layer_idx: int | None = None):
            nonlocal model_info, compute_info, cost_info, all_gemm_cost_info, leaf_states, main_grad_element_size
            runtime_profile, model_profile = self._get_cached_search_unit_profile(unit_kind, layer_idx=layer_idx)
            model_info = (
                deepcopy(model_profile.model_info)
                if model_info is None
                else model_info + model_profile.model_info
            )
            compute_info = (
                deepcopy(runtime_profile.compute_info)
                if compute_info is None
                else compute_info + runtime_profile.compute_info
            )
            cost_info = (
                deepcopy(runtime_profile.cost_info)
                if cost_info is None
                else cost_info + runtime_profile.cost_info
            )
            all_gemm_cost_info = self._merge_gemm_cost_info(
                all_gemm_cost_info,
                runtime_profile.all_gemm_cost_info,
            )
            if main_grad_element_size is None:
                main_grad_element_size = model_profile.main_grad_element_size
            self.system.miss_efficiency = self._merge_missing_efficiency(
                deepcopy(getattr(self.system, "miss_efficiency", {})),
                deepcopy(runtime_profile.miss_efficiency),
            )
            leaf_states.extend(
                self._instantiate_search_leaf_states(
                    unit_kind=unit_kind,
                    leaf_profiles=runtime_profile.leaf_profiles,
                    layer_idx=layer_idx,
                )
            )

        if preprocess:
            _accumulate_unit("preprocess")
        for layer_idx in range(layer_num):
            unit_kind = "dense_block" if layer_idx < dense_layers else "moe_block"
            _accumulate_unit(unit_kind, layer_idx=layer_idx)
        if postprocess:
            _accumulate_unit("postprocess")

        peak_point = self._compute_peak_point_from_search_leaf_states(leaf_states)
        return (
            CachedChunkProfile(
                layer_num=layer_num,
                main_grad_element_size=main_grad_element_size or self.dtype_to_element_size[self.strategy.dtype],
                model_info=model_info,
                compute_info=compute_info,
                cost_info=cost_info,
                all_gemm_cost_info=all_gemm_cost_info,
            ),
            peak_point,
        )

    def _prepare_chunk_profile(
        self,
        *,
        layer_num: int,
        dense_layers: int,
        preprocess: bool,
        postprocess: bool,
        final_layernorm_process: bool = None,
        mtp_layer_num: int = 0,
        mtp_layer_start: int = None,
        mtp_process: bool = False,
        loss_process: bool = False,
        lm_loss_process: bool = False,
        mtp_loss_process: bool = False,
        mtp_input_factor: int = 1,
        mtp_embedding_process: bool = False,
        mtp_external_embedding: bool = False,
        mtp_owns_embedding_copy=None,
        mtp_use_dense: bool = None,
        specific_name: str = None,
        strategy: StrategyConfig = None,
        chunk_name: str = None,
    ):
        strategy = strategy or self.strategy
        previous_missing_efficiency = deepcopy(getattr(self.system, "miss_efficiency", {}))
        if self._search_unit_fast_path_enabled_for_chunk(layer_num=layer_num):
            chunk_profile, peak_point = self._prepare_chunk_profile_from_search_units(
                layer_num=layer_num,
                dense_layers=dense_layers,
                preprocess=preprocess,
                postprocess=postprocess,
            )
            chunk_profile._miss_efficiency = self._diff_missing_efficiency(
                getattr(self.system, "miss_efficiency", {}),
                previous_missing_efficiency,
            )
            return chunk_profile, peak_point

        model_chunk = LLMModel(
            layer_num=layer_num,
            preprocess=preprocess,
            postprocess=postprocess,
            final_layernorm_process=final_layernorm_process,
            mtp_layer_num=mtp_layer_num,
            mtp_layer_start=mtp_layer_start,
            mtp_process=mtp_process,
            loss_process=loss_process,
            lm_loss_process=lm_loss_process,
            mtp_loss_process=mtp_loss_process,
            mtp_input_factor=mtp_input_factor,
            mtp_embedding_process=mtp_embedding_process,
            mtp_external_embedding=mtp_external_embedding,
            mtp_owns_embedding_copy=mtp_owns_embedding_copy,
            mtp_use_dense=mtp_use_dense,
            model_config=self.model_config,
            strategy=strategy,
            system=self.system,
            dense_layers=dense_layers,
            specific_name=specific_name,
        )
        input_tensor = self._build_chunk_input_tensor(
            preprocess,
            input_sequence_factor=mtp_input_factor,
        )
        self._run_model_forward_for_profile(model_chunk, input_tensor)
        peak_point = compute_model_activations(model_chunk)
        miss_efficiency = self._diff_missing_efficiency(
            getattr(self.system, "miss_efficiency", {}),
            previous_missing_efficiency,
        )
        profile = CachedChunkProfile.from_model_chunk(
            model_chunk, miss_efficiency=miss_efficiency,
        )
        profile.offload_timing_enabled = bool(strategy.enable_offload_timing_modeling)
        if strategy.enable_module_overlap:
            profile.forward_runtime_stream_summary = (
                self._collect_forward_runtime_stream_summary(model_chunk)
            )
        if strategy.enable_offload_timing_modeling:
            if strategy.offload_deepep_no_overlap:
                from simumax.core.musa_offload_perf import replay_local_offload_timing
                ranks = self.chunk_stage_ranks[chunk_name]
                profile.offload_timing_summary = replay_local_offload_timing(
                    model_chunk, pp_rank=min(ranks),
                )
            else:
                profile.offload_groups = self._collect_offload_timing_groups(model_chunk)
                profile.offload_backward_points = self._backward_replay_points(model_chunk)
        return profile, peak_point

    def _get_cached_chunk_profile(
        self,
        *,
        layer_num: int,
        dense_layers: int,
        preprocess: bool,
        postprocess: bool,
        final_layernorm_process: bool = None,
        mtp_layer_num: int = 0,
        mtp_layer_start: int = None,
        mtp_process: bool = False,
        loss_process: bool = False,
        lm_loss_process: bool = False,
        mtp_loss_process: bool = False,
        mtp_input_factor: int = 1,
        mtp_embedding_process: bool = False,
        mtp_external_embedding: bool = False,
        mtp_owns_embedding_copy=None,
        mtp_use_dense: bool = None,
        specific_name: str = None,
        strategy: StrategyConfig = None,
        chunk_name: str = None,
    ):
        local_strategy = strategy or self.strategy
        key_strategy = local_strategy
        if (
            local_strategy.enable_offload_timing_modeling
            and local_strategy.megatron_recompute
            and local_strategy.recompute_granularity == "selective_recompute"
            and layer_num > 0
            and not int(getattr(self.model_config, "mtp_num_layers", 0) or 0)
        ):
            # A selective region is local to this chunk. A global limit beyond
            # its last layer describes the same fully recomputed chunk.
            key_strategy = deepcopy(local_strategy)
            key_strategy.recompute_layer_num = min(
                local_strategy.recompute_layer_num, layer_num,
            )
        cache_key = self._chunk_profile_cache_key(
            layer_num=layer_num,
            dense_layers=dense_layers,
            preprocess=preprocess,
            postprocess=postprocess,
            final_layernorm_process=final_layernorm_process,
            mtp_layer_num=mtp_layer_num,
            mtp_layer_start=mtp_layer_start,
            mtp_process=mtp_process,
            loss_process=loss_process,
            lm_loss_process=lm_loss_process,
            mtp_loss_process=mtp_loss_process,
            mtp_input_factor=mtp_input_factor,
            mtp_embedding_process=mtp_embedding_process,
            mtp_external_embedding=mtp_external_embedding,
            mtp_owns_embedding_copy=mtp_owns_embedding_copy,
            mtp_use_dense=mtp_use_dense,
            strategy=key_strategy,
        )
        if local_strategy.enable_offload_timing_modeling:
            # Standard timing is assembled from pure-data groups per candidate.
            # MUSA replay also depends on physical rank and the sampled schedule.
            cache_key += ("offload-runtime-v1", specific_name)
            if local_strategy.offload_deepep_no_overlap:
                cache_key += (
                    local_strategy.pp_size, local_strategy.micro_batch_num,
                    local_strategy.world_size, min(self.chunk_stage_ranks[chunk_name]),
                )
        cached = _LLM_CHUNK_PROFILE_CACHE.get(cache_key)
        if cached is None:
            cached = self._prepare_chunk_profile(
                layer_num=layer_num,
                dense_layers=dense_layers,
                preprocess=preprocess,
                postprocess=postprocess,
                final_layernorm_process=final_layernorm_process,
                mtp_layer_num=mtp_layer_num,
                mtp_layer_start=mtp_layer_start,
                mtp_process=mtp_process,
                loss_process=loss_process,
                lm_loss_process=lm_loss_process,
                mtp_loss_process=mtp_loss_process,
                mtp_input_factor=mtp_input_factor,
                mtp_embedding_process=mtp_embedding_process,
                mtp_external_embedding=mtp_external_embedding,
                mtp_owns_embedding_copy=mtp_owns_embedding_copy,
                mtp_use_dense=mtp_use_dense,
                specific_name=specific_name,
                strategy=strategy,
                chunk_name=chunk_name,
            )
            _LLM_CHUNK_PROFILE_CACHE[cache_key] = cached
        return cached

    def _cross_sanity_check(self) -> bool:
        # assert (
        #     self.model_config.layer_num % self.strategy.pp_size == 0
        # ), "layer num should be divisible by pp_size"

        assert self.debug_points is None or isinstance(
            self.debug_points, list
        ), "debug_points should be a list"
        if self.strategy.megatron_recompute:
            modules = self.strategy.megatron_recompute_module_set
            if "mla_up_proj" in modules:
                assert getattr(self.model_config, "attention_type", None) == "mla", (
                    "megatron_recompute mla_up_proj is only supported with MLA attention"
                )
            if "moe_act" in modules:
                assert self.model_config.expert_num > 1, (
                    "megatron_recompute moe_act is only supported on MoE models"
                )
                assert self.model_config.group_linear_mode == "parallel", (
                    "megatron_recompute moe_act is only supported with grouped-gemm MoE"
                )
            if self.strategy.fp8:
                unsupported_fp8_modules = modules & {"layernorm", "moe_act"}
                assert not unsupported_fp8_modules, (
                    "megatron_recompute layernorm and moe_act cannot work with fp8"
                )
        assert (
            self.model_config.head_num % self.strategy.tp_size == 0
        ), f"head_num {self.model_config.head_num} should be divisible by tp_size {self.strategy.tp_size}"
        if self.model_config.kv_head_num is not None:
            assert (
                self.model_config.kv_head_num % self.strategy.tp_size == 0
            ), f"kv_head_num {self.model_config.kv_head_num} should be divisible by tp_size {self.strategy.tp_size}"
        assert (
            self.model_config.expert_num % self.strategy.ep_size == 0
        ), f"expert num {self.model_config.expert_num} should be divisible by ep_size {self.strategy.ep_size}"  # pylint: disable=line-too-long
        if self.strategy.cp_size > 1 and self.strategy.cp_comm_type == "a2a":
            assert self.model_config.head_num % self.strategy.cp_size == 0, (
                f"head_num {self.model_config.head_num} must be divisible by cp_size {self.strategy.cp_size} when cp_comm_type='a2a'"
            )
            if self.model_config.kv_head_num is not None:
                assert self.model_config.kv_head_num % self.strategy.cp_size == 0, (
                    f"kv_head_num {self.model_config.kv_head_num} must be divisible by cp_size {self.strategy.cp_size} when cp_comm_type='a2a'"
                )

    def configure(
        self,
        strategy_config: Union[StrategyConfig, str] = None,
        model_config: Union[ModelConfig, str] = None,
        system_config: Union[SystemConfig, str] = None,
        debug_points: List[str] = None,
        debug_points_last_stage=None,
    ):
        super().configure(
            strategy_config=strategy_config,
            model_config=model_config,
            system_config=system_config,
            debug_points=debug_points,
            debug_points_last_stage=debug_points_last_stage,
        )
        self._chunk_profile_model_key = json.dumps(
            self.model_config.to_dict(), sort_keys=True
        )
        self._chunk_profile_system_key = json.dumps(
            self.system.to_dict(), sort_keys=True
        )

    @property
    def global_hidden_states_size(self):
        hidden_states_size = (
            self.strategy.global_batch_size
            * self.strategy.seq_len
            * self.model_config.hidden_size
        )
        return hidden_states_size

    @property
    def micro_hidden_states_size(self):
        hidden_states_size = (
            self.strategy.micro_batch_size
            * self.strategy.seq_len
            * self.model_config.hidden_size
        )
        return hidden_states_size

    def _compute_bubble_time(self, fwd_bwd_time):
        # TODO: support uneven divide && interleaving
        bubble_time = fwd_bwd_time * (self.strategy.pp_size - 1)
        return bubble_time
    def _model_info_for_stage_accounting(self, model_name, pp_rank=None):
        if (
            pp_rank is not None
            and self._vp_size() > 1
            and self.pp_rank_vpp_chunk_names.get(pp_rank)
        ):
            model_info = ModuleMemoryInfo()
            for chunk_name in self.pp_rank_vpp_chunk_names[pp_rank]:
                model_info += self.vpp_chunk_dict[chunk_name].get_model_info()
            return model_info
        return self.model_chunk_dict[model_name].get_model_info()

    def _main_grad_element_size_for_model_name(self, model_name, pp_rank=None):
        if (
            pp_rank is not None
            and self._vp_size() > 1
            and self.pp_rank_vpp_chunk_names.get(pp_rank)
        ):
            first_chunk = self.pp_rank_vpp_chunk_names[pp_rank][0]
            return self.vpp_chunk_dict[first_chunk].main_grad_element_size
        return self.model_chunk_dict[model_name].main_grad_element_size

    def _stage_chunk_model_infos(self, model_name, pp_rank=None):
        """Model info of each DDP model chunk on the stage (one per VPP chunk)."""
        if (
            pp_rank is not None
            and self._vp_size() > 1
            and self.pp_rank_vpp_chunk_names.get(pp_rank)
        ):
            return [
                self.vpp_chunk_dict[chunk_name].get_model_info()
                for chunk_name in self.pp_rank_vpp_chunk_names[pp_rank]
            ]
        return [self.model_chunk_dict[model_name].get_model_info()]

    def _compute_optim_time(self, model_name, pp_rank=None):
        # we use the chunk weight accessed time as the optim time
        model_info = self._model_info_for_stage_accounting(model_name, pp_rank=pp_rank)
        return optimizer_memory_times(
            self.system,
            model_info,
            self.strategy,
            chunk_model_infos=self._stage_chunk_model_infos(model_name, pp_rank),
        )

    def _compute_dp_time(self, model_name, pp_rank=None):
        # TODO: support overlap
        main_grad_element_size = self._main_grad_element_size_for_model_name(
            model_name,
            pp_rank=pp_rank,
        )
        model_info = self._model_info_for_stage_accounting(model_name, pp_rank=pp_rank)
        chunk_model_infos = self._stage_chunk_model_infos(model_name, pp_rank)
        if pp_rank is None:
            pp_rank = next(r for r, n in self._iter_pp_rank_chunks() if n == model_name)
        chunk_names = self.pp_rank_vpp_chunk_names.get(pp_rank, []) if self._vp_size() > 1 else []
        stage_strategy = self._strategy_for_model_name(chunk_names[0] if chunk_names else model_name)
        if any(self._strategy_for_model_name(name).expert_dist_opt != stage_strategy.expert_dist_opt
               for name in chunk_names[1:]):
            raise ValueError(
                "expert_dist_opt must agree across VPP chunks on PP stage "
                f"{pp_rank}; use a physical-stage override"
            )
        stages = self.embedding_group_stages()
        embedding_numel = (
            self.model_config.vocab_size * self.model_config.hidden_size / stage_strategy.tp_size
            if pp_rank in stages
            else 0
        )
        return dp_times(
            self.system,
            stage_strategy,
            model_type=self.model_config.model_type,
            model_info=model_info,
            dtype_size=self.dtype_to_element_size[stage_strategy.dtype],
            main_grad_element_size=main_grad_element_size,
            embedding_grad_bytes=embedding_numel * main_grad_element_size,
            embedding_group_size=len(stages),
            chunk_model_infos=chunk_model_infos,
        )

    def embedding_group_stages(self):
        """PP ranks of Megatron's embedding group: the first stage plus every
        stage holding a copy of its word embedding (an MTP stage, or a tied
        output layer); empty when no other stage holds one."""
        tied = self.model_config.share_embeddings_and_output_weights
        holders = [
            layout.pp_rank
            for layout in self.stage_layouts
            if not layout.preprocess
            and (layout.mtp_embedding_process
                 or (layout.mtp_process and not layout.mtp_external_embedding)
                 or (tied and layout.lm_loss_process))
        ]
        return [0] + holders if holders else []


    def _analysis_single_batch_cost_impl(  # pylint: disable=invalid-name
        self, enable_recompute=None, model_name="first_stage_chunk"
    ):
        # compute time = module fwd time + module bwd time + update time
        # comm time = tp time + pp_time + dp_time
        result = {"compute_info": None, "cost_info": None}
        cost_batch_stat = {
            "fwd_compute_time": 0,
            "bwd_compute_time": 0,
            "recompute_compute_time": 0,
            "fwd_net_time": 0,
            "bwd_net_time": 0,
            "recompute_net_time": 0,
            "fwd_net_exposed_time": 0,
            "bwd_net_exposed_time": 0,
            "recompute_net_exposed_time": 0,
            "fwd_time": 0,
            "bwd_time": 0,
            "recompute_time": 0,
        }
        compute_batch_stat = {
            "fwd_flops": 0,
            "recompute_flops": 0,
            "bwd_flops": 0,
            "fwd_accessed_mem": 0,
            "recompute_accessed_mem": 0,
            "bwd_accessed_mem": 0,
        }

        compute_info = self.model_chunk_dict[model_name].get_compute_info()
        cost_info = self.model_chunk_dict[model_name].get_cost_info()
        if enable_recompute is None:
            enable_recompute = self._strategy_for_model_name(model_name).enable_recompute

        cost_batch_stat["fwd_time"] = cost_info.fwd_time
        cost_batch_stat["bwd_time"] = cost_info.bwd_time
        cost_batch_stat["recompute_time"] = (
            cost_info.recompute_time if enable_recompute else 0
        )
        cost_batch_stat["fwd_compute_time"] = cost_info.fwd_compute_time
        cost_batch_stat["bwd_compute_time"] = cost_info.bwd_compute_time
        cost_batch_stat["recompute_compute_time"] = cost_info.recompute_compute_time

        cost_batch_stat["fwd_net_time"] = cost_info.fwd_net_time
        cost_batch_stat["bwd_net_time"] = cost_info.bwd_net_time
        cost_batch_stat["recompute_net_time"] = cost_info.recompute_net_time

        cost_batch_stat["fwd_net_exposed_time"] = cost_info.fwd_net_exposed_time
        cost_batch_stat["bwd_net_exposed_time"] = cost_info.bwd_net_exposed_time
        cost_batch_stat["recompute_net_exposed_time"] = (
            cost_info.recompute_net_exposed_time
        )
        result["cost_info"] = cost_batch_stat

        compute_batch_stat["fwd_flops"] = compute_info.fwd_flops
        compute_batch_stat["recompute_flops"] = (
            compute_info.recompute_flops if enable_recompute else 0
        )
        compute_batch_stat["bwd_flops"] = compute_info.bwd_flops
        compute_batch_stat["fwd_accessed_mem"] = compute_info.fwd_accessed_mem
        compute_batch_stat["recompute_accessed_mem"] = (
            compute_info.recompute_accessed_mem if enable_recompute else 0
        )
        compute_batch_stat["bwd_accessed_mem"] = compute_info.bwd_accessed_mem
        result["compute_info"] = compute_batch_stat
        return result

    def _analysis_gbs_compute_time(self, batch_stat, model_name):
        result = {}
        micro_batch_num = self.strategy.micro_batch_num
        # skip_ckpt_micro_batch_num = self.strategy.skip_ckpt_micro_batch_num
        result["batch_compute_stat"] = batch_stat

        result["fwd_compute_time"] = (
            batch_stat["cost_info"]["fwd_compute_time"] * micro_batch_num
        )
        result["recompute_time"] = (
            batch_stat["cost_info"]["recompute_compute_time"] * micro_batch_num
        )
        result["bwd_compute_time"] = (
            batch_stat["cost_info"]["bwd_compute_time"] * micro_batch_num
        )
        optim_result = self._compute_optim_time(model_name)
        result["optim_time"] = optim_result
        result["fwd_flops"] = batch_stat["compute_info"]["fwd_flops"] * micro_batch_num
        result["recompute_flops"] = (
            batch_stat["compute_info"]["recompute_flops"] * micro_batch_num
        )
        result["bwd_flops"] = batch_stat["compute_info"]["bwd_flops"] * micro_batch_num
        result["model_flops"] = result["fwd_flops"] + result["bwd_flops"]
        return result

    def _analysis_gbs_comm_time(self, batch_stat, model_name):
        result = {}
        micro_batch_num = self.strategy.micro_batch_num
        dp_comm_result = self._compute_dp_time(model_name)
        # TODO: add ckpt bubble and add strategy extra comm time, # e.g sp grad reduce
        intra_exposed_time = sum(  # pylint: disable=invalid-name
            batch_stat["cost_info"][k]
            for k in ["fwd_net_time", "bwd_net_time", "recompute_net_time"]
        )
        if self.strategy.pp_size > 1:
            phase = self._compute_single_batch_phase_inputs(model_name)
            inter_exposed_time_per_batch = (
                phase["fwd_recv"]
                + phase["fwd_send"]
                + phase["bwd_recv"]
                + phase["bwd_send"]
            )
        else:
            inter_exposed_time_per_batch = 0

        inter_exposed_time = inter_exposed_time_per_batch * micro_batch_num
        result["dp_comm_time"] = dp_comm_result
        # Now we don't consider the mix of recompute and non-recompute
        intra_exposed_time_per_batch = intra_exposed_time
        intra_exposed_time = intra_exposed_time_per_batch * micro_batch_num
        
        result["intra_comm_time"] = {
            "intra_exposed_time_per_batch": intra_exposed_time_per_batch,
            "intra_exposed_time": intra_exposed_time,
        }
        result["inter_comm_time"] = {
            "inter_exposed_time_per_batch": inter_exposed_time_per_batch,
            "inter_exposed_time": inter_exposed_time,
        }
        return result
    
    def calculate_1f1b_bubble(self, pp, mbc, forward_times, backward_times, draw=False, stage_phases=None, return_schedules=False):
        max_time, schedules = calculate_1f1b_bubble_schedule(
            pp,
            mbc,
            forward_times,
            backward_times,
            stage_phases=stage_phases,
        )

        if draw:
            output_json_path = draw if isinstance(draw, str) else os.path.abspath("corrected_1F1B_pipeline_trace.json")
            export_pipeline_schedule_trace(schedules, output_json_path, title=f"perf_1f1b_pp{pp}_mbc{mbc}")

        schedules = normalize_schedule_records(schedules)
        if return_schedules:
            return max_time, schedules
        return max_time

    def _get_vpp_chunk_phase_inputs(self, pp_rank: int, chunk_idx: int):
        fallback_name = self._pp_rank_chunk_name(pp_rank)
        chunk_names = self.pp_rank_vpp_chunk_names.get(pp_rank, [])
        model_name = chunk_names[chunk_idx] if chunk_idx < len(chunk_names) else fallback_name
        return model_name, self._compute_single_batch_phase_inputs(model_name)

    def _compute_interleaved_sync_schedule(self, return_schedules=False, draw=False):
        return self._compute_interleaved_sync_schedule_from_ppschedule(return_schedules=return_schedules, draw=draw)

    def _compute_interleaved_sync_schedule_from_ppschedule(self, return_schedules=False, draw=False):
        validate_pp_schedule_support(self.strategy, self._vp_size())
        pp_size = self.strategy.pp_size
        vp_size = self._vp_size()
        mbc = self.strategy.micro_batch_num
        assert pp_size > 1 and vp_size > 1
        if self.strategy.pp_comm_async:
            raise RuntimeError(
                "perf interleaved sync schedule does not support async VPP; "
                "disable pp_comm_async or use simulate() for async VPP runtime behavior"
            )
        group_size_per_vp_stage = getattr(
            self.strategy, "microbatch_group_size_per_vp_stage", None
        )
        if group_size_per_vp_stage is None:
            group_size_per_vp_stage = pp_size
        if group_size_per_vp_stage > mbc or group_size_per_vp_stage < pp_size:
            raise RuntimeError(
                "perf sync VPP schedule requires "
                "microbatch_group_size_per_vp_stage to be in "
                f"[pp_size={pp_size}, micro_batch_num={mbc}], got "
                f"{group_size_per_vp_stage}."
            )
        final_microbatch_group_size = mbc % group_size_per_vp_stage
        if 0 < final_microbatch_group_size < pp_size:
            raise RuntimeError(
                "perf sync VPP schedule requires the final partial microbatch "
                "group size to be either 0 or at least pp_size. "
                f"Got micro_batch_num={mbc}, "
                f"microbatch_group_size_per_vp_stage={group_size_per_vp_stage}, "
                f"final_microbatch_group_size={final_microbatch_group_size}, "
                f"pp_size={pp_size}. This matches Megatron's interleaved "
                "pipeline guard and avoids dependency bubbles/unmatched "
                "blocking p2p rendezvous."
            )
        job_queues = build_interleaved_pp_schedule_job_queues(
            strategy=self.strategy,
            system=self.system,
            hidden_size=self.model_config.hidden_size,
            vp_size=vp_size,
            pp_rank_vpp_chunk_names=self.pp_rank_vpp_chunk_names,
            get_vpp_chunk_phase_inputs=self._get_vpp_chunk_phase_inputs,
        )
        max_time, schedules = run_interleaved_pp_schedule_job_queues(job_queues)
        if draw:
            output_json_path = draw if isinstance(draw, str) else os.path.abspath("corrected_vpp_1F1B_pipeline_trace.json")
            export_pipeline_schedule_trace(
                schedules,
                output_json_path,
                title=f"perf_sync_vpp_pp{pp_size}_vp{vp_size}_mbc{mbc}",
                serialize_comm_lanes=False,
            )
        schedules = normalize_schedule_records(schedules)
        if return_schedules:
            return max_time, schedules
        return max_time

    def _compute_async_pp_schedule(self, return_schedules=False, *, defer_wgrad=False,
                                   overlap_wgrad=None):
        from simumax.core.perf_async_pp import build_async_pp_queues, run_async_pp_queues

        stage_specs = []
        for pp_rank in range(self.strategy.pp_size):
            names = self.pp_rank_vpp_chunk_names.get(pp_rank, [])
            if self._vp_size() <= 1 or not names:
                names = [self._pp_rank_chunk_name(pp_rank)]
            specs = []
            for name in names:
                model = self._model_obj_for_chunk_name(name)
                specs.append((
                    name, self._compute_single_batch_phase_inputs(name),
                    getattr(model, "input_sequence_factor", 1),
                    getattr(model, "output_sequence_factor", 1),
                ))
            stage_specs.append(specs)
        from copy import copy

        schedule_strategy = copy(self.strategy)
        if not defer_wgrad:
            schedule_strategy.disable_wgrad_delay()
        if overlap_wgrad is not None:
            schedule_strategy.pp_overlap_wgrad = overlap_wgrad
        if schedule_strategy.pp_overlap_wgrad and not defer_wgrad and self.strategy.wgrad_delay_enabled():
            # The control must restore the selected H1 W to this local tail.
            stage_specs = [[(name, {**phase, 'pp_wgrad_ms': phase.get('pp_wgrad_ms', 0.0)
                            + sum(phase.get('deferred_fc1_wgrad_times', ()))}, inf, outf)
                            for name, phase, inf, outf in specs] for specs in stage_specs]
        queues = build_async_pp_queues(
            strategy=schedule_strategy, system=self.system,
            hidden_size=self.model_config.hidden_size, stage_specs=stage_specs,
        )
        duration, schedules = run_async_pp_queues(
            queues, defer_wgrad=defer_wgrad,
        )
        return (duration, schedules) if return_schedules else duration

    def export_pp_schedule_trace(self, output_json_path):
        validate_pp_schedule_support(self.strategy, self._vp_size())
        output_json_path = os.path.abspath(output_json_path)
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        vp_size = self._vp_size()
        if (self.strategy.wgrad_delay_enabled() or self.strategy.pp_overlap_wgrad
                or self.strategy.overlap_moe_expert_parallel_comm):
            _, schedules = self._compute_async_pp_schedule(return_schedules=True,
                defer_wgrad=self.strategy.wgrad_delay_enabled())
            export_pipeline_schedule_trace(
                schedules, output_json_path,
                title=("perf_coarse_ep_overlap" if self.strategy.overlap_moe_expert_parallel_comm
                       else "perf_coarse_pp_wgrad_overlap" if self.strategy.pp_overlap_wgrad
                       else "perf_coarse_deferred_fc1_wgrad"),
                serialize_comm_lanes=False,
            )
            return output_json_path
        if self.strategy.pp_size > 1 and self.strategy.pp_comm_async:
            _, schedules = self._compute_async_pp_schedule(return_schedules=True)
            export_pipeline_schedule_trace(
                schedules, output_json_path,
                title=f"perf_async_pp{self.strategy.pp_size}_vp{vp_size}_mbc{self.strategy.micro_batch_num}",
                serialize_comm_lanes=False,
            )
            return output_json_path
        if vp_size > 1 and self.pp_rank_vpp_chunk_names.get(0):
            _, schedules = self._compute_interleaved_sync_schedule(return_schedules=True)
            export_pipeline_schedule_trace(
                schedules,
                output_json_path,
                title=f"perf_sync_vpp_pp{self.strategy.pp_size}_vp{vp_size}_mbc{self.strategy.micro_batch_num}",
                serialize_comm_lanes=False,
            )
            return output_json_path

        stage_phases = [
            self._compute_single_batch_phase_inputs(chunk_name)
            for _, chunk_name in self._iter_pp_rank_chunks()
        ]
        _, schedules = self.calculate_1f1b_bubble(
            self.strategy.pp_size,
            self.strategy.micro_batch_num,
            forward_times=[sum((spec["fwd_recv"], spec["fwd_compute"], spec["fwd_send"])) for spec in stage_phases],
            backward_times=[sum((spec["bwd_recv"], spec["bwd_compute"], spec["bwd_send"])) for spec in stage_phases],
            stage_phases=stage_phases,
            return_schedules=True,
        )
        export_pipeline_schedule_trace(schedules, output_json_path, title=f"perf_sync_pp{self.strategy.pp_size}_mbc{self.strategy.micro_batch_num}")
        return output_json_path
    def _chunk_stage_key(self, model_name):
        if model_name in self.chunk_base_stage_key:
            return self.chunk_base_stage_key[model_name]
        if model_name in (FIRST_CHUNK, MIDDLE_CHUNK, LAST_CHUNK):
            return model_name
        for stage_key, chunk_names in self.vpp_stage_chunk_names.items():
            if model_name in chunk_names:
                return self.chunk_base_stage_key.get(stage_key, stage_key)
        return model_name

    def _strategy_for_model_name(self, model_name):
        if model_name in getattr(self, "vpp_chunk_strategy_dict", {}):
            return self.vpp_chunk_strategy_dict[model_name]
        if model_name in getattr(self, "chunk_strategy_dict", {}):
            return self.chunk_strategy_dict[model_name]
        return self.strategy

    def _chunk_stage_multiplicity(self, model_name):
        if model_name in self.vpp_chunk_dict:
            count = 0
            for chunk_names in self.pp_rank_vpp_chunk_names.values():
                if model_name in chunk_names:
                    count += 1
            return max(1, count)
        return len(self.chunk_stage_ranks.get(model_name, [model_name]))

    @staticmethod
    def _vpp_chunk_index_from_name(model_name):
        marker = "_v"
        if marker not in str(model_name):
            return None
        try:
            return int(str(model_name).rsplit(marker, 1)[1])
        except ValueError:
            return None


    def _compute_single_batch_phase_inputs(self, model_name):
        model_obj = self._model_obj_for_chunk_name(model_name)
        cost_info = model_obj.get_cost_info()

        def _p2p_time(factor=1):
            if self.strategy.pp_size <= 1 or factor <= 0:
                return 0.0
            pp_comm_size = get_pp_p2p_comm_size(
                self.strategy,
                self.model_config.hidden_size,
                self.dtype_to_element_size[self.strategy.dtype],
            ) * max(1, int(factor))
            return pipeline_parallel.pp_net_op_time(
                self.system,
                self.strategy,
                pp_comm_size,
            )

        input_p2p_time = _p2p_time(getattr(model_obj, "input_sequence_factor", 1))
        output_p2p_time = _p2p_time(getattr(model_obj, "output_sequence_factor", 1))

        stage_key = self._chunk_stage_key(model_name)
        offload_exposed_wait_ms = 0.0
        offload_fwd_exposed_wait_ms = 0.0
        if self._offload_timing_enabled_for_model(model_obj):
            summary = self._estimate_single_batch_offload_timing(model_name)
            offload_exposed_wait_ms = summary.get("bwd_exposed_wait_ms", summary["exposed_wait_ms"])
            offload_fwd_exposed_wait_ms = summary.get("fwd_exposed_wait_ms", 0.0)

        phase = single_batch_phase_inputs(
            cost_info,
            pp_size=self.strategy.pp_size,
            is_first_stage=stage_key == FIRST_CHUNK,
            is_last_stage=stage_key == LAST_CHUNK,
            input_p2p_time=input_p2p_time,
            output_p2p_time=output_p2p_time,
            offload_exposed_wait_ms=offload_exposed_wait_ms,
            offload_fwd_exposed_wait_ms=offload_fwd_exposed_wait_ms,
        )
        if self.strategy.overlap_moe_expert_parallel_comm:
            from simumax.core.ep_overlap_perf import ep_transfer_times
            phase['ep_fwd_ms'], phase['ep_bwd_ms'] = ep_transfer_times(model_obj)
        if self.strategy.wgrad_delay_enabled():
            from simumax.core.gemm_backward import deferred_wgrad_specs

            specs = list(reversed(deferred_wgrad_specs(model_obj, self.strategy)))
            phase["deferred_fc1_wgrad_times"] = tuple(spec['duration_ms'] for spec in specs)
            phase['deferred_fc1_h2d_times'] = tuple(spec.get('h2d_ms', 0.0) for spec in specs)
        if self.strategy.pp_overlap_wgrad:
            from simumax.core.gemm_backward import pp_wgrad_specs
            phase['pp_wgrad_ms'] = sum(spec['duration_ms'] for spec in pp_wgrad_specs(model_obj, self.strategy))
        return phase

    def _compute_single_batch_fwd_bwd_time(self, model_name, chunk = False):
            phase = self._compute_single_batch_phase_inputs(model_name)
            return phase_fwd_bwd_time(phase, collapse=chunk)
    
    def _compute_pp_total_time(self):
        if self.strategy.overlap_moe_expert_parallel_comm:
            return self._compute_async_pp_schedule(overlap_wgrad=False)
        baseline = self._compute_pp_total_time_without_wgrad_deferral()
        if not self.strategy.wgrad_delay_enabled() and not self.strategy.pp_overlap_wgrad:
            return baseline
        # Compare the same coarse schedule with and without movable W. Keep
        # existing PP baseline semantics; do not invoke the full simulator.
        coarse = self._compute_async_pp_schedule(overlap_wgrad=False)
        deferred = self._compute_async_pp_schedule(defer_wgrad=self.strategy.wgrad_delay_enabled())
        return baseline + deferred - coarse

    def _compute_pp_total_time_without_wgrad_deferral(self):
        vp_size = self._vp_size()
        validate_pp_schedule_support(self.strategy, vp_size)
        if self.strategy.pp_size > 1 and self.strategy.pp_comm_async:
            return self._compute_async_pp_schedule(overlap_wgrad=False)
        if vp_size > 1 and self.pp_rank_vpp_chunk_names.get(0):
            return self._compute_interleaved_sync_schedule()

        stage_phases = [
            self._compute_single_batch_phase_inputs(chunk_name)
            for _, chunk_name in self._iter_pp_rank_chunks()
        ]

        single_iter_time = pp_1f1b_total_time(
            self.strategy.pp_size,
            self.strategy.micro_batch_num,
            stage_phases,
        )
        return single_iter_time
    
    def _straggler_increase_ratio(self, *, enabled=None):
        """Shared pipeline inflation for scalar perf and full simulator replay."""
        if enabled is None:
            enabled = self.strategy.enable_straggler_model
        if not enabled:
            return 1.0
        effective_worker_count = get_effective_straggler_sample_count(
            world_size=self.strategy.world_size,
            num_per_node=self.system.num_per_node,
            dp_size=self.strategy.dp_size,
            edp_size=self.strategy.edp_size,
        )
        return estimate_straggler_increase_ratio(
            effective_worker_count,
            base_factor=getattr(self.strategy, "straggler_base_factor", None),
        )

    def _straggler_timing_reference(
        self, pipeline_end_ms, iteration_time_ms, *, synchronization=None
    ):
        """Counterfactual on-time from one unscaled replay, preserving overlap.

        At a common optimizer-entry synchronization, retain each rank's
        unscaled gradient-finalize offset and re-evaluate the latest arrival.
        Otherwise retain the aggregate exposed tail as a fallback. Neither
        statistic reschedules the communication DAG or produces another trace.
        """
        if self.strategy.enable_straggler_model:
            raise ValueError("Straggler reference requires an off replay")
        if not 0 <= pipeline_end_ms <= iteration_time_ms:
            raise ValueError("Expected 0 <= pipeline end <= iteration end")
        ratio = self._straggler_increase_ratio(enabled=True)
        tail = iteration_time_ms - pipeline_end_ms
        reference = {
            "straggler_ratio": ratio,
            "pipeline_without_straggler_ms": pipeline_end_ms,
            "unchanged_exposed_tail_ms": tail,
            "estimated_iteration_time_ms": pipeline_end_ms * ratio + tail,
            "basis": "off pipeline scaled by framework ratio + unchanged off exposed tail",
        }
        if synchronization and synchronization["common_completion"]:
            participants = synchronization["participants"]
            sync_end = synchronization["end_ms"]
            if not participants or not pipeline_end_ms <= sync_end <= iteration_time_ms:
                raise ValueError("Invalid optimizer-entry synchronization boundary")
            arrival = max(
                row["pipeline_end_ms"] * ratio + row["gradient_finalize_ms"]
                for row in participants
            )
            sync_reference = arrival + synchronization["service_ms"]
            post_sync = iteration_time_ms - sync_end
            reference.update(
                synchronization_end_reference_ms=sync_reference,
                unchanged_post_sync_optimizer_ms=post_sync,
                estimated_iteration_time_ms=sync_reference + post_sync,
                basis=("latest rank arrival after scaling its pipeline only; "
                       "unchanged gradient-finalize, sync service and post-sync tail"),
            )
        return reference

    def _analysis_single_iter_cost_impl(self):
        # we construct the result in the following hierarchy:
        # first level: useful FlopS、mfu、all FlopS、throughput、duration_per_iter
        # second level: time break down = compute time + comm_time + bubble_time
        # third level-0:  compute time = fwd time + recom_time + bwd_time + optim update time
        # third level-1:  comm_time_: tp_time(tp_time、tp_time_can_overlap) + pp_time
        all_result = {}
        single_batch_cost = self._analysis_single_batch_cost_impl(model_name=FIRST_CHUNK)
        # 1.comm_result： dp_time + fwd/bwd/recompute net time + pp_time
        gbs_comm_in_first_stage = self._analysis_gbs_comm_time(single_batch_cost, model_name = FIRST_CHUNK)
        # 2.compute result: 
        gbs_compute_cost_in_first_stage = self._analysis_gbs_compute_time(
            single_batch_cost, model_name = FIRST_CHUNK
        )
        # 3. all time
        # can't be overlap for now
        chunk_time = self._compute_single_batch_fwd_bwd_time(FIRST_CHUNK, chunk=True)
        if self.strategy.pp_size > 1:
            single_batch_cost = self._analysis_single_batch_cost_impl(
                model_name=self._pp_rank_chunk_name(self.strategy.pp_size - 1),
            )
            gbs_comm_result_in_last_stage = self._analysis_gbs_comm_time(
                single_batch_cost, model_name=self._pp_rank_chunk_name(self.strategy.pp_size - 1)
            )
            gbs_compute_result_in_last_stage = self._analysis_gbs_compute_time(
                single_batch_cost, model_name=self._pp_rank_chunk_name(self.strategy.pp_size - 1)
            )
            chunk_time_lstage = self._compute_single_batch_fwd_bwd_time(
                self._pp_rank_chunk_name(self.strategy.pp_size - 1), chunk=True
            )
        
        breakdown_result = {}
        breakdown_result["fwd_compute_time"] = gbs_compute_cost_in_first_stage["fwd_compute_time"]
        breakdown_result["recompute_time"] = gbs_compute_cost_in_first_stage["recompute_time"]
        breakdown_result["bwd_compute_time"] = gbs_compute_cost_in_first_stage["bwd_compute_time"]
        breakdown_result["optim_time"] = gbs_compute_cost_in_first_stage["optim_time"][
            "optim_exposed_time"
        ]
        breakdown_result["intra_exposed_time"] = gbs_comm_in_first_stage["intra_comm_time"][
            "intra_exposed_time"
        ]
        breakdown_result["inter_exposed_time"] = gbs_comm_in_first_stage["inter_comm_time"][
            "inter_exposed_time"
        ]
        breakdown_result["dp_exposed_time"] = gbs_comm_in_first_stage["dp_comm_time"][
            "dp_comm_exposed_time"
        ]

        if self.strategy.pp_size > 1:
            breakdown_result_last_stage = {}
            breakdown_result_last_stage["fwd_compute_time"] = gbs_compute_result_in_last_stage["fwd_compute_time"]
            breakdown_result_last_stage["recompute_time"] = gbs_compute_result_in_last_stage["recompute_time"]
            breakdown_result_last_stage["bwd_compute_time"] = gbs_compute_result_in_last_stage["bwd_compute_time"]
            breakdown_result_last_stage["optim_time"] = gbs_compute_result_in_last_stage["optim_time"][
                "optim_exposed_time"
            ]
            breakdown_result_last_stage["intra_exposed_time"] = gbs_comm_result_in_last_stage["intra_comm_time"][
                "intra_exposed_time"
            ]
            breakdown_result_last_stage["inter_exposed_time"] = gbs_comm_result_in_last_stage["inter_comm_time"][
                "inter_exposed_time"
            ]
            breakdown_result_last_stage["dp_exposed_time"] = gbs_comm_result_in_last_stage["dp_comm_time"][
                "dp_comm_exposed_time"
            ]
            
            if self.strategy.pp_size > 2 and MIDDLE_CHUNK in self.model_chunk_dict:
                chunk_time_middle_stage = self._compute_single_batch_fwd_bwd_time(MIDDLE_CHUNK, chunk=True)
            else:
                chunk_time_middle_stage = 0
            
            all_result["breakdown_result_last_stage"] = breakdown_result_last_stage

        # 4.compute first level
        model_flops = gbs_compute_cost_in_first_stage["model_flops"]

        # ------------------------- SUMMRY -------------------------
        pp_size = self.strategy.pp_size
        if self._vp_size() > 1 and self.pp_rank_vpp_chunk_names:
            dense_param_numel = sum(
                self._model_info_for_stage_accounting(
                    self._pp_rank_chunk_name(pp_rank),
                    pp_rank=pp_rank,
                ).weight_numel
                for pp_rank in range(self.strategy.pp_size)
            )
            moe_param_numel = sum(
                self._model_info_for_stage_accounting(
                    self._pp_rank_chunk_name(pp_rank),
                    pp_rank=pp_rank,
                ).moe_weight_numel
                for pp_rank in range(self.strategy.pp_size)
            )
        else:
            dense_param_numel = sum(
                self.model_chunk_dict[chunk_name]._model_info.weight_numel
                * len(self.chunk_stage_ranks.get(chunk_name, [chunk_name]))
                for chunk_name in self.model_chunk_dict
            )
            moe_param_numel = sum(
                self.model_chunk_dict[chunk_name]._model_info.moe_weight_numel
                * len(self.chunk_stage_ranks.get(chunk_name, [chunk_name]))
                for chunk_name in self.model_chunk_dict
            )
        
        single_iter_time_no_dp_opim = self._compute_pp_total_time() # (mbc * chunk_time + bubble_time) 

        # Straggler modeling is applied at machine granularity: GPUs within one
        # node are assumed stable, while node-to-node runtime may fluctuate.
        # The effective sample count is capped by the number of nodes and the
        # active dense-/expert-DP replica counts.
        increase_ratio = self._straggler_increase_ratio()
        pp_time_without_straggler = single_iter_time_no_dp_opim
        pp_time_with_straggler = increase_ratio * pp_time_without_straggler
        dp_results = [
            (
                self._compute_dp_time(chunk_name, pp_rank=pp_rank),
                self._compute_optim_time(chunk_name, pp_rank=pp_rank),
            )
            for pp_rank, chunk_name in self._iter_pp_rank_chunks()
        ]
        dp_optim_times = [dp_optim_exposed_time(*r) for r in dp_results]
        if uses_layer_wise_sharding(self.strategy):
            # Every stage joins the world grad-norm all-reduce after its grad
            # sync, then steps and gathers its parameters independently.
            dp_optim_times = [
                max(dp["grad_sync_time"] for dp, _ in dp_results)
                + max(optim["optim_exposed_time"] + dp["param_sync_time"] for dp, optim in dp_results)
            ] * len(dp_results)
        duration_times = stage_duration_times(
            pp_time_with_straggler,
            dp_optim_times,
        )

        final_duration_time_per_iter = max(duration_times)
        all_tokens_per_iter = self.strategy.seq_len * self.strategy.global_batch_size
        throughput_result = throughput_metrics(
            all_tokens_per_iter=all_tokens_per_iter,
            duration_time_per_iter=final_duration_time_per_iter,
            world_size=self.strategy.world_size,
            theory_flops_per_token=self.model_config.flops_per_token(
                context_seq_len=self.strategy.seq_len,
                with_attn=True,
            ),
            accelerator_tflops=self.system.accelerator.op["default"].tflops,
        )
        
        mbc = self.strategy.micro_batch_num
        all_result["comm_details"] = gbs_comm_in_first_stage
        all_result["compute_details"] = gbs_compute_cost_in_first_stage
        all_result["breakdown_result"] = breakdown_result
        all_result["all_tokens_per_iter"] = all_tokens_per_iter
        all_result['straggle_ratio'] = increase_ratio

        if self._uses_legacy_stage_result_keys():
            all_result['all_chunk_times'] = chunk_time_summary(
                key=FIRST_CHUNK,
                chunk_time=chunk_time,
                duration_time=duration_times[0],
                dp_optim_time=dp_optim_times[0],
                pp_time_without_straggler=pp_time_without_straggler,
                pp_time_with_straggler=pp_time_with_straggler,
                micro_batch_num=mbc,
                straggle_ratio=increase_ratio,
            )
            all_result['all_chunk_times'].update(
                chunk_time_summary(
                    key=MIDDLE_CHUNK,
                    chunk_time=chunk_time_middle_stage,
                    duration_time=duration_times[1],
                    dp_optim_time=dp_optim_times[1],
                    pp_time_without_straggler=pp_time_without_straggler,
                    pp_time_with_straggler=pp_time_with_straggler,
                    micro_batch_num=mbc,
                    straggle_ratio=increase_ratio,
                )
                if pp_size > 2 else {}
            )
            all_result['all_chunk_times'].update(
                chunk_time_summary(
                    key=self._pp_rank_chunk_name(pp_size - 1),
                    chunk_time=chunk_time_lstage,
                    duration_time=duration_times[-1],
                    dp_optim_time=dp_optim_times[-1],
                    pp_time_without_straggler=pp_time_without_straggler,
                    pp_time_with_straggler=pp_time_with_straggler,
                    micro_batch_num=mbc,
                    straggle_ratio=increase_ratio,
                )
                if pp_size > 1 else {}
            )
        else:
            all_result['all_chunk_times'] = {}
            for pp_rank, chunk_name in self._iter_pp_rank_chunks():
                stage_key = self._vpp_stage_result_key(pp_rank)
                stage_chunk_time = self._compute_single_batch_fwd_bwd_time(chunk_name, chunk=True)
                all_result['all_chunk_times'].update(
                    chunk_time_summary(
                        key=stage_key,
                        chunk_time=stage_chunk_time,
                        duration_time=duration_times[pp_rank],
                        dp_optim_time=dp_optim_times[pp_rank],
                        pp_time_without_straggler=pp_time_without_straggler,
                        pp_time_with_straggler=pp_time_with_straggler,
                        micro_batch_num=mbc,
                        straggle_ratio=increase_ratio,
                    )
                )
        if self._has_offload_timing_enabled_chunks():
            all_result["offload_timing"] = self.analysis_offload_timing(
                include_details=False
            )

        all_result.update({
            key: value
            for key, value in throughput_result.items()
            if key != "theory_flops"
        })
        all_result.update(
            parameter_numel_summary(
                dense_param_numel=dense_param_numel,
                moe_param_numel=moe_param_numel,
                model_type=self.model_config.model_type,
                topk=self.model_config.topk,
                expert_num=self.model_config.expert_num,
            )
        )
        all_result['flops_info'] = {
            'theory_flops': throughput_result["theory_flops"],
            # 'theory_flops_per_token': theory_flops_per_token,
            'model_flops': model_flops,
        }
        
        # convert to format
        skipped_counts = {}
        if self.strategy.offload_deepep_no_overlap:
            skipped_counts = {name: summary["runtime_skipped_groups"]
                              for name, summary in all_result.get("offload_timing", {}).get(
                                  "per_microbatch_by_chunk", {}).items()}
        convert_final_result_to_human_format(all_result)
        # "runtime" in this legacy count key must not turn it into milliseconds.
        for name, count in skipped_counts.items():
            all_result["offload_timing"]["per_microbatch_by_chunk"][name][
                "runtime_skipped_groups"] = count
        return all_result

    def analysis_cost(self):
        validate_pp_schedule_support(self.strategy, self._vp_size())
        previous_cache = getattr(self, "_offload_timing_cache", None)
        self._offload_timing_cache = {}
        try:
            result = self._analysis_single_iter_cost_impl()
        finally:
            self._offload_timing_cache = previous_cache
        return Result(result)

    def get_module_overlap_schedule_records(self, model_name=None):
        if model_name is not None:
            model_obj = self.model_chunk_dict.get(model_name)
            if model_obj is None:
                model_obj = self.vpp_chunk_dict.get(model_name)
            if model_obj is None:
                raise KeyError(f"Unknown model chunk: {model_name}")
            return model_obj.get_overlap_schedule_records()

        records = {}
        for chunk_name, model_obj in self.model_chunk_dict.items():
            chunk_records = model_obj.get_overlap_schedule_records()
            if chunk_records:
                records[chunk_name] = chunk_records
        for chunk_name, model_obj in self.vpp_chunk_dict.items():
            chunk_records = model_obj.get_overlap_schedule_records()
            if chunk_records:
                records[chunk_name] = chunk_records
        return records

    def export_module_overlap_schedule_records(self, output_json_path, model_name=None):
        output_dir = os.path.dirname(str(output_json_path))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        payload = {
            "model_name": model_name,
            "records": self.get_module_overlap_schedule_records(model_name=model_name),
        }
        with open(output_json_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        return output_json_path

    def analysis_gemm_costs(self):
        def merge_gemm_costs(gemm_costs1, gemm_costs2):
            for key in gemm_costs1:
                gemm_costs1[key].extend(gemm_costs2[key])
            return gemm_costs1

        first_chunk = self._pp_rank_chunk_name(0)
        gemm_costs = collect_all_gemm_cost_info(self.model_chunk_dict[first_chunk])
        for pp_rank, chunk_name in self._iter_pp_rank_chunks():
            if pp_rank == 0:
                continue
            stage_gemm_costs = collect_all_gemm_cost_info(self.model_chunk_dict[chunk_name])
            gemm_costs = merge_gemm_costs(gemm_costs, stage_gemm_costs)
        return gemm_costs
    
    def analysis_op_info(self):
        """
        """
        op_infos = {}
        for key in self.model_chunk_dict:
            op_infos[key] = collect_all_gemm_cost_info(self.model_chunk_dict[key])
        return op_infos

    def analysis_tensor_modeling_coverage(self):
        chunks = {}
        total = 0
        activation = 0
        compute = 0
        full = 0
        records = []
        missing = []
        chunk_items = list(self.model_chunk_dict.items()) + list(
            self.vpp_chunk_dict.items()
        )
        for chunk_name, model_obj in chunk_items:
            if not hasattr(model_obj, "get_tensor_modeling_coverage_summary"):
                chunk_summary = {
                    "available": False,
                    "total": 0,
                    "activation": 0,
                    "compute": 0,
                    "full": 0,
                    "records": [],
                    "missing": [],
                }
                chunks[chunk_name] = chunk_summary
                continue

            chunk_summary = deepcopy(model_obj.get_tensor_modeling_coverage_summary())
            chunk_summary["available"] = True
            chunks[chunk_name] = chunk_summary

            total += chunk_summary["total"]
            activation += chunk_summary["activation"]
            compute += chunk_summary["compute"]
            full += chunk_summary["full"]
            for record in chunk_summary.get("records", []):
                item = deepcopy(record)
                item["chunk"] = chunk_name
                records.append(item)
            for record in chunk_summary["missing"]:
                item = deepcopy(record)
                item["chunk"] = chunk_name
                missing.append(item)

        return Result(
            {
                "chunks": chunks,
                "total": total,
                "activation": activation,
                "compute": compute,
                "full": full,
                "records": records,
                "missing": missing,
            }
        )

    def analysis_tensor_modeling_late_stage_status(self):
        """Expose migration-only tensor-modeling parity status for debugging."""
        records = [
            deepcopy(record)
            for record in self.strategy.tensor_modeling_late_stage_status()
        ]
        active = [record for record in records if record["active"]]
        default_flip_blockers = [
            record
            for record in active
            if record["default_flip_blocker"]
        ]
        strict_coverage_blockers = [
            record
            for record in active
            if not record["strict_coverage_supported"]
        ]
        return Result(
            {
                "records": records,
                "active": active,
                "default_flip_blockers": default_flip_blockers,
                "strict_coverage_blockers": strict_coverage_blockers,
                "default_flip_ready": len(default_flip_blockers) == 0,
                "strict_coverage_ready": len(strict_coverage_blockers) == 0,
            }
        )
    
    def _run(self):
        if self._chunk_profile_cache_enabled() and len(self._prepared_chunk_names) == len(self.model_chunk_dict):
            return
        # Fake first stage input

        input_tensor_first_stage = TensorSize(
            shape=(
                self.strategy.micro_batch_size,
                self.strategy.seq_len // self.strategy.cp_size,
            )
        )
        seq_len_hidden = (
            self.strategy.seq_len // self.strategy.tp_size
            if self.strategy.enable_sequence_parallel
            else self.strategy.seq_len
        )
        input_tensor_hidden_stage = TensorSize(
            shape=(
                self.strategy.micro_batch_size,
                seq_len_hidden // self.strategy.cp_size,
                self.model_config.hidden_size,
            )
        )

        def _hidden_input_for_model(model_obj):
            factor = max(1, int(getattr(model_obj, "input_sequence_factor", 1)))
            if factor == 1:
                return input_tensor_hidden_stage
            return input_tensor_hidden_stage.new_with_dim(
                1,
                input_tensor_hidden_stage.size(1) * factor,
            )

        for chunk_name in self._ordered_model_chunk_names():
            model_chunk = self.model_chunk_dict[chunk_name]
            target_point = []
            if chunk_name == FIRST_CHUNK:
                target_point = self.debug_points
            elif chunk_name == LAST_CHUNK:
                target_point = self.debug_points_last_stage
            input_tensor = (
                input_tensor_first_stage
                if model_chunk.preprocess
                else _hidden_input_for_model(model_chunk)
            )
            context_attr = None
            if chunk_name == FIRST_CHUNK:
                context_attr = "path_debug_context"
            elif chunk_name == LAST_CHUNK:
                context_attr = "path_debug_context_last_stage"
            self._run_model_forward_for_profile(
                model_chunk,
                input_tensor,
                target_point=target_point,
                context_attr=context_attr,
            )
            self.pp_state_peak_point[chunk_name] = compute_model_activations(model_chunk)

        # Run interleaving virtual chunks to materialize cost_info for timing analysis.
        if self._vp_size() > 1 and self.vpp_chunk_dict:
            input_tensor_first_stage_vpp = TensorSize(
                shape=(
                    self.strategy.micro_batch_size,
                    self.strategy.seq_len // self.strategy.cp_size,
                )
            )
            seq_len_hidden = (
                self.strategy.seq_len // self.strategy.tp_size
                if self.strategy.enable_sequence_parallel
                else self.strategy.seq_len
            )
            input_tensor_hidden_stage_vpp = TensorSize(
                shape=(
                    self.strategy.micro_batch_size,
                    seq_len_hidden // self.strategy.cp_size,
                    self.model_config.hidden_size,
                )
            )

            def _hidden_input_for_vpp_model(model_obj):
                factor = max(1, int(getattr(model_obj, "input_sequence_factor", 1)))
                if factor == 1:
                    return input_tensor_hidden_stage_vpp
                return input_tensor_hidden_stage_vpp.new_with_dim(
                    1,
                    input_tensor_hidden_stage_vpp.size(1) * factor,
                )

            vpp_names = []
            for pp_rank in range(self.strategy.pp_size):
                for chunk_name in self.pp_rank_vpp_chunk_names.get(pp_rank, []):
                    if chunk_name not in vpp_names:
                        vpp_names.append(chunk_name)
            for chunk_name in vpp_names:
                vpp_chunk = self.vpp_chunk_dict[chunk_name]
                if vpp_chunk.preprocess:
                    self._run_model_forward_for_profile(
                        vpp_chunk,
                        input_tensor_first_stage_vpp,
                    )
                else:
                    self._run_model_forward_for_profile(
                        vpp_chunk,
                        _hidden_input_for_vpp_model(vpp_chunk),
                    )
                self.pp_state_peak_point[chunk_name] = compute_model_activations(vpp_chunk)

    def get_pp_stage_peak_mem(self, mem_result, peak_mem_key, toG:bool = False):
        valid_peak_keys = [
            "peak_mem",
            "peak_mem_with_reserved",
            "cumulative_peak_mem",
            "cumulative_peak_mem_with_reserved",
        ]
        assert peak_mem_key in valid_peak_keys, (
            f"peak_mem_key should be in {valid_peak_keys} but got {peak_mem_key}"
        )
        if isinstance(mem_result, Result):
            mem_result = mem_result.data
        pp_size = self.strategy.pp_size
        if "peak_mem" in mem_result:
            peak_mem =  HumanReadableSize.from_string(
                mem_result.get(peak_mem_key),
                base=1024,
                units=HumanReadableSize.BYTE_UNITS,
                target_unit="B",
            ).get_value()
            return dict(
                first_stage = peak_mem/ 1024 / 1024 / 1024 if toG else peak_mem, 
            )

        peak_mem_list = {}
        for stage_key, stage_result in mem_result.items():
            if not isinstance(stage_result, dict) or peak_mem_key not in stage_result:
                continue
            peak_mem_list[stage_key] = HumanReadableSize.from_string(
                stage_result.get(peak_mem_key),
                base=1024,
                units=HumanReadableSize.BYTE_UNITS,
                target_unit="B",
            ).get_value()
        if toG:
            for key in peak_mem_list:
                peak_mem_list[key] = peak_mem_list[key] / 1024**3
        return peak_mem_list
    
    def search_max_micro_batch_size(self, micro_batch_num = None):
        """
        Fixes `micro_batch_count` and searches for the largest possible `micro_batch_size` under the current parallel strategy.
        """
        left = 1
        right = 2**16
        accelerator_mem_bytes = self.system.accelerator.mem_gbs * 1024**3
        origin_micro_batch_size = self.strategy.micro_batch_size
        origin_micro_batch_num = self.strategy.micro_batch_num

        self.strategy.micro_batch_num = self.strategy.pp_size * 16 if micro_batch_num is None else micro_batch_num # TODO(sherry): batch_num is not the same as pp_size, change 1000 to 16
        while left < right:
            micro_batch_size = left + ((right - left) >> 1)
            self.strategy.micro_batch_size = micro_batch_size
            # run
            self.run_estimate()
            # mem analysis
            mem_result = self.analysis_mem()
            peak_cached_mem_bytes = max(self.get_pp_stage_peak_mem(mem_result, "peak_mem", False).values())
            
            if peak_cached_mem_bytes > accelerator_mem_bytes:
                right = micro_batch_size
            else:
                left = micro_batch_size + 1
        max_micro_batch_size = left - 1
        print(f"cur micro_batch_size: {micro_batch_size}, micro_batch_num: {self.strategy.micro_batch_num}")
        print(f"Peak cached memory: {peak_cached_mem_bytes/1024**3: .2f} GB")
        self.strategy.micro_batch_size = origin_micro_batch_size
        self.strategy.micro_batch_num = origin_micro_batch_num
        return max_micro_batch_size, peak_cached_mem_bytes

    def search_max_micro_batch_size_fixed_gbs(self, pp_size, dp_size, global_batch_size, memory_utils = 1.0, gmi_error=6, use_reserved_memory=True, save_all=True, verbose: bool = True):
        """
        Fixes `global_batch_size` and searches for the maximum possible `micro_batch_size` under the current parallel strategy.

        Args:
            gmi_error (int): Per-rank memory margin in GiB reserved for NCCL
                buffers, allocator/runtime overhead, and other components that
                are not modeled explicitly.
            verbose (bool): Whether to print search-progress logs such as vocab
                padding information while evaluating candidates.
        """
        gmi_error = gmi_error * 1024**3
        PEAK_KEY = "peak_mem_with_reserved" if use_reserved_memory else "peak_mem"
        all_search_micro_batch_size, all_search_micro_batch_num, all_peak_cached_mem_list, all_cost_list = [], [], [], []
        accelerator_mem_bytes = self.system.accelerator.mem_gbs * 1024**3 * memory_utils
        origin_micro_batch_size = self.strategy.micro_batch_size
        origin_micro_batch_num = self.strategy.micro_batch_num
        origin_search_verbose = getattr(self, "_search_verbose", True)
        self._search_verbose = verbose

        try:
            for micro_batch_size in range(global_batch_size-1, 0, -1):
                micro_batch_num  = global_batch_size // (micro_batch_size * dp_size)
                if global_batch_size %  (micro_batch_size * dp_size) != 0:
                    continue

                if global_batch_size % micro_batch_size != 0 or micro_batch_num < pp_size:
                    continue

                self.strategy.micro_batch_num = micro_batch_num
                self.strategy.micro_batch_size = micro_batch_size

                # run
                rm_tmp()
                self.run_estimate()
                # mem analysis
                mem_result = self.analysis_mem()
                peak_cached_mem_bytes = max(self.get_pp_stage_peak_mem(mem_result, PEAK_KEY, False).values())
                if peak_cached_mem_bytes + gmi_error <= accelerator_mem_bytes:
                    search_micro_batch_size = micro_batch_size
                    search_micro_batch_num = micro_batch_num
                    cost_result = self.analysis_cost()
                    peak_mem_list = self.get_pp_stage_peak_mem(self.analysis_mem(), PEAK_KEY, toG=True)

                    if save_all:
                        all_search_micro_batch_size.append(search_micro_batch_size)
                        all_search_micro_batch_num.append(search_micro_batch_num)
                        all_peak_cached_mem_list.append(peak_mem_list)
                        all_cost_list.append(cost_result)
                    else:
                        return [search_micro_batch_size], [search_micro_batch_num], [peak_mem_list], [cost_result]

            return all_search_micro_batch_size, all_search_micro_batch_num, all_peak_cached_mem_list, all_cost_list
        finally:
            self.strategy.micro_batch_size = origin_micro_batch_size
            self.strategy.micro_batch_num = origin_micro_batch_num
            self._search_verbose = origin_search_verbose


    def log_available_strategy(self, mfu, peak_mem):
        if getattr(self, "_search_verbose", True):
            print(f"Find result  parallelism={self.strategy.parallelism}, pp_num_layers={self.get_pp_num_layers()}, recompute={self.strategy.recompute_status},mfu={mfu} gbs={self.strategy.global_batch_size} peak_cached_mem_bytes={peak_mem}GB", flush=True)

    def get_pp_num_layers(self):
        num_layers_per_pp = math.ceil(self.model_config.layer_num/self.strategy.pp_size)
        pp_num_layers = f'[{num_layers_per_pp}]x{self.strategy.pp_size-1} + [{self.strategy.num_layers_in_last_pipeline_stage}]' if self.strategy.pp_size > 1 else [self.model_config.layer_num]
        return pp_num_layers

    def dump_paralism_and_recompute_perf(self, mem_result, cost_result):
        # from pprint import pprint
        # pprint(mem_result.data)
        dtype = 'fp8' if self.strategy.fp8 else 'bf16'
        perf = {
            'model_name': self.model_config.model_name,
            'param_num': cost_result.data['param_numel_info']['all'],
            'system': self.system.sys_name,
            'parallelism': f'{dtype}.dense{self.model_config.dense_layers}.{self.strategy.parallelism}',
            'recompute_status': self.strategy.recompute_status,
            'mfu': cost_result.data["mfu_6nd_with_attn"],
            'TFLOPS': cost_result.data['throughput per GPU (TFLOP/s/GPU)'],
            'TGS_per_gpu' : cost_result.data['throughput_per_accelerator'],
            'iter_time':  cost_result.data["duration_time_per_iter"],
            'straggle_ratio':  cost_result.data['straggle_ratio'],
            'activations_ratio': cost_result.data['param_numel_info']['activations_ratio'],
            'peak_mem':  mem_result.data["peak_mem"] if "peak_mem" in mem_result.data else {s:v['peak_mem'] for s,v in mem_result.data.items()},
            'peak_mem_with_reserved':  mem_result.data["peak_mem_with_reserved"] if "peak_mem_with_reserved" in mem_result.data else {s:v['peak_mem_with_reserved'] for s,v in mem_result.data.items()}
        }
        return perf
    
    def dump_paralism_and_recompute_bw_perf(self, mem_result, cost_result):
        perf = self.dump_paralism_and_recompute_perf(mem_result, cost_result)
        perf['comm_bw_info'] = str(deepcopy(self.system.real_comm_bw))
        # perf['estimate_details'] = {
        #                 'mem_result': str(mem_result),
        #                 'compute_result': str(cost_result),
        #                 'model_arch':str(self.model_chunk_dict),
        #                 'strategy_config': str(self.strategy),
        #                 'system_config': str(self.system),
        #                 'model_config': str(self.model_config)
        #             }
        return perf
    
    def search_best_selective_recompute(self, use_reserved_memory, gmi_error, best_mfu=None, all_search_result = None, save_path = None):
        raise NotImplementedError(
            "legacy selective recompute search is no longer supported; "
            "evaluate megatron_recompute strategies explicitly"
        )

    def search_best_recompute_layer_num(self, 
                                        layer_num, 
                                        use_reserved_memory: bool, 
                                        gmi_error:int,
                                        best_mfu,
                                        all_search_result:dict,
                                        save_path = None):
        """
         Searches for the number of full recompute layers of the highest MFU that can be placed in memory under the current micro_batch_size, micro_batch_count, and parallel policies. 

        Args:
            layer_num (int): layer number
            use_reserved_memory (bool): whether to use reserved memory
            gmi_error (int): Per-rank memory margin in GiB reserved for runtime
                and communication overhead not modeled explicitly.
            best_mfu (float): best mfu
            all_search_result (dict): all search result
        Returns:
            dict: search result
        """
        accelerator_mem_gbytes = self.system.accelerator.mem_gbs  - gmi_error # gmi has 6 GB error
        PEAK_MEM_KEY = "peak_mem_with_reserved" if use_reserved_memory else "peak_mem"
        best_strategy = dict()
        left, right = 0, math.ceil(layer_num/self.strategy.pp_size)
        # right = min(right, layer_num-1)
        ori_recompute_layer_num = self.strategy.recompute_layer_num 

        while left <= right:
            recompute_layer_num = (left + right) // 2  

            max_recompute_layer_num = math.ceil(layer_num / self.strategy.pp_size)
            assert recompute_layer_num <= max_recompute_layer_num, f'recompute_layer_num: {recompute_layer_num}, max_recompute_layer_num={max_recompute_layer_num}, layer_num: {layer_num}, pp_size: {self.strategy.pp_size}'
            self.strategy.recompute_layer_num = recompute_layer_num

            rm_tmp()
            self.run_estimate()
            mem_result = self.analysis_mem()
            cost_result = self.analysis_cost()
            peak_mem_list = self.get_pp_stage_peak_mem(mem_result, PEAK_MEM_KEY, toG=True)
            peak_cached_mem_gbytes = max(peak_mem_list.values())
            if peak_cached_mem_gbytes > accelerator_mem_gbytes:
                left = recompute_layer_num + 1
            else:
                right = recompute_layer_num - 1
                # Save best search results
                if cost_result.data['mfu'] >= best_mfu:
                    best_mfu = cost_result.data['mfu']
                    best_strategy = self.dump_paralism_and_recompute_bw_perf(mem_result, cost_result)
                    self.log_available_strategy(cost_result.data['mfu'], peak_cached_mem_gbytes)
                    if save_path is not None:
                        self._dump_memory_and_cost(mem_result, cost_result, save_path)

                if all_search_result is not None:
                    perf = self.dump_paralism_and_recompute_bw_perf(mem_result, cost_result)
                    merge_dict(perf, all_search_result)

        self.strategy.recompute_layer_num = ori_recompute_layer_num # recompute_layer_num

        return best_strategy
    
    def search_best_strategy_no_recompute(self, gmi_error, use_reserved_memory, best_mfu, all_search_result, save_path = None):
        self.strategy.recompute_granularity = None
        self.strategy.recompute_layer_num = 0
        accelerator_mem_gbytes = self.system.accelerator.mem_gbs  - gmi_error
          # gmi has 6 GB error
        PEAK_MEM_KEY = "peak_mem_with_reserved" if use_reserved_memory else "peak_mem"
        best_strategy = dict()
        self.run_estimate()
        mem_result = self.analysis_mem()
        cost_result = self.analysis_cost()
        peak_mem_list = self.get_pp_stage_peak_mem(mem_result, PEAK_MEM_KEY, toG=True)
        peak_cached_mem_gbytes = max(peak_mem_list.values())
        if peak_cached_mem_gbytes <= accelerator_mem_gbytes:
            cur_strategy = self.dump_paralism_and_recompute_bw_perf(mem_result, cost_result)
            merge_dict(cur_strategy, all_search_result)

            if cost_result.data['mfu'] >  best_mfu:
                best_mfu = cost_result.data['mfu']
                best_strategy = cur_strategy
                self.log_available_strategy(cost_result.data['mfu'], peak_cached_mem_gbytes)
                if save_path is not None:
                    self._dump_memory_and_cost(mem_result, cost_result, save_path)

        return best_strategy

    def search_best_parallel_strategy(self,
                                                 world_size:int,  
                                                 gmi_error:int,
                                                 micro_batch_size:int,
                                                 global_batch_size:int, 
                                                 all_search_result:dict,
                                                 tp_search_list:List = None,
                                                 ep_search_list:List = None,
                                                 pp_search_list:List = None,
                                                 use_etp:bool = False,
                                                 recompute_search_type:str = None,
                                                 use_reserved_memory: bool = True,
                                                 dump_path:str=None,
                                                 verbose: bool = True):
        if self.strategy.megatron_recompute:
            raise NotImplementedError(
                "search does not support megatron_recompute yet; "
                "please evaluate megatron_recompute strategies explicitly"
            )
        """
        Searches for the optimal combination of parallel strategies (tp/ep/pp) and full recompute layer configuration that maximizes performance under fixed global batch size constraints.

        Args:
            world_size (int): world size
            gmi_error (int): Per-rank memory margin in GiB reserved for NCCL
                buffers, allocator/runtime overhead, and other components that
                are not modeled explicitly.
            micro_batch_size (int):  fixed micro batch size
            global_batch_size (int): fixed global batch size
            all_search_result (dict): all search result of this model, include (tp, ep, pp, recompute_layer_num) combination.
        Returns:
            best_strategy (dict): the best strategy of this model, include (tp, ep, pp, full_recompute_layer_num) combination.
        """
        
        # 256张卡 world_size
        # tp: 1 2 4 8
        # ep: 1 2 4 8
        # 且 layer num整除
        if recompute_search_type is None:
            recompute_search_type = ["no_recompute"]
        if not isinstance(recompute_search_type, list):
            recompute_search_type = [recompute_search_type]

        for mode in recompute_search_type:
            if mode != "no_recompute":
                raise NotImplementedError(
                    f"recompute search mode {mode!r} is no longer supported; "
                    "evaluate megatron_recompute strategies explicitly"
                )

        layer_num = self.model_config.layer_num
        if tp_search_list is None:
            tp_search_list = [1, 2, 4, 8]  if self.model_config.model_type == "dense" else [1]
        if  ep_search_list is None:
            ep_search_list = [1, 2, 4, 8] if self.model_config.model_type == "moe" else [1]
        if pp_search_list is None:
            pp_search_list = list(range(1, layer_num+1))    
            
        if self.model_config.expert_num == 1:
            ep_search_list = [1]
        else:
            tp_search_list = [1]

        origin_search_verbose = getattr(self, "_search_verbose", True)
        self._search_verbose = verbose
        global_best_strategy = {}
        best_strategy_cost_path = (
            f"{dump_path}/best_strategy_costs" if dump_path is not None else None
        )

        def build_valid_candidate_strategy(
            world_size, tp_size, ep_size, etp_size, pp_size, num_layers_in_last_pipeline_stage
        ):
            candidate_strategy = deepcopy(self.strategy)
            candidate_strategy.world_size = world_size
            candidate_strategy.tp_size = tp_size
            candidate_strategy.ep_size = ep_size
            candidate_strategy.pp_size = pp_size
            candidate_strategy.etp_size = etp_size
            candidate_strategy.num_layers_in_first_pipeline_stage = None
            candidate_strategy.num_layers_in_last_pipeline_stage = (
                num_layers_in_last_pipeline_stage
            )

            candidate_strategy.enable_recompute = False
            candidate_strategy.recompute_granularity = None
            candidate_strategy.recompute_layer_num = 0
            candidate_strategy.recompute_method = None
            if world_size % candidate_strategy.shard_size:
                return None
            batch_divisor = candidate_strategy.dp_size * micro_batch_size
            if batch_divisor <= 0 or global_batch_size % batch_divisor:
                return None
            candidate_strategy.micro_batch_size = micro_batch_size
            candidate_strategy.micro_batch_num = global_batch_size // batch_divisor
            origin_strategy = self.strategy
            try:
                candidate_strategy.sanity_check()
                self.strategy = candidate_strategy
                self._cross_sanity_check()
                return candidate_strategy
            except (AssertionError, ValueError, NotImplementedError) as exc:
                if verbose:
                    print(
                        "skip invalid strategy by sanity_check:",
                        {
                            "world_size": world_size,
                            "tp_size": tp_size,
                            "cp_size": candidate_strategy.cp_size,
                            "ep_size": ep_size,
                            "etp_size": etp_size,
                            "pp_size": pp_size,
                            "reason": str(exc),
                        },
                    )
                return None
            finally:
                self.strategy = origin_strategy

        def check_pp_valid(layer_num, pp_size):
            if pp_size > 1:
                num_layers_per_pp = math.ceil(layer_num/pp_size)
                is_pp_valid = num_layers_per_pp > 0
                num_layers_in_last_pipeline_stage = layer_num - (num_layers_per_pp * (pp_size - 1))
                is_pp_valid = is_pp_valid and num_layers_in_last_pipeline_stage > 0
            else:
                num_layers_in_last_pipeline_stage = None
                is_pp_valid = True
            return is_pp_valid, num_layers_in_last_pipeline_stage
        
        
        if verbose:
            print(f"Start search strategy for world_size={world_size}, model_type={self.model_config.model_type}, model_name={self.model_config.model_name}, system={self.system.sys_name}")
            print(f"- tp_search_list={tp_search_list}, ep_search_list={ep_search_list}, pp_search_list={pp_search_list}")
            print(f"- layer_num={layer_num}")
            print(
                "- moe_pad_expert_input_to_capacity="
                f"{self.model_config.moe_pad_expert_input_to_capacity} "
                "(compat only; routed-token shapes use balanced capacity)"
            )
            print(f"- capacity={self.model_config.capacity}")
        
        global_best_mfu = -1
        try:
            for tp_size in tp_search_list:
                for ep_size in ep_search_list:
                    for pp_size in pp_search_list:
                        etp_size = tp_size if use_etp else 1
                        is_pp_valid, num_layers_in_last_pipeline_stage = check_pp_valid(layer_num=layer_num,
                                                    pp_size=pp_size)

                        candidate_strategy = None
                        if is_pp_valid:
                            candidate_strategy = build_valid_candidate_strategy(
                                world_size=world_size,
                                tp_size=tp_size,
                                ep_size=ep_size,
                                etp_size=etp_size,
                                pp_size=pp_size,
                                num_layers_in_last_pipeline_stage=num_layers_in_last_pipeline_stage,
                            )

                        if candidate_strategy is not None:
                            self.strategy = candidate_strategy


                            search_micro_batch_num = global_batch_size // (self.strategy.dp_size * micro_batch_size)

                            if global_batch_size % (self.strategy.dp_size * micro_batch_size) != 0:
                                continue
                            self.strategy.micro_batch_num = search_micro_batch_num
                            self.strategy.micro_batch_size = micro_batch_size

                            if micro_batch_size != 0 and search_micro_batch_num != 0:
                                for recompute_type in recompute_search_type:
                                    if recompute_type == 'no_recompute':
                                        self.strategy.recompute_granularity = None
                                        self.strategy.recompute_layer_num = 0
                                        ori_variance_status = self.strategy.recompute_variance
                                        self.strategy.recompute_variance = False
                                        search_best_strategy = self.search_best_strategy_no_recompute(gmi_error=gmi_error,
                                                                                                        use_reserved_memory=use_reserved_memory,
                                                                                                        best_mfu=global_best_mfu,
                                                                                                        all_search_result=all_search_result)
                                        self.strategy.recompute_variance = ori_variance_status

                                    if search_best_strategy and 'mfu' in search_best_strategy:
                                        global_best_strategy = search_best_strategy
                                        global_best_mfu = search_best_strategy['mfu']
                                    if verbose:
                                        print(f"miss efficiency:")
                                        pprint(self.system.miss_efficiency)
                                    self.system.reset_record_info()

            if dump_path is not None and len(global_best_strategy) > 0:
                model_name = self.model_config.model_name
                system_name = self.system.sys_name
                os.makedirs(dump_path, exist_ok=True)

                if 'peak_mem' in global_best_strategy and isinstance(global_best_strategy['peak_mem'], dict):
                    global_best_strategy['peak_mem'] = str(global_best_strategy['peak_mem']) # serialize dict to string to avoid csv dump error
                best_strategy_df = pd.DataFrame(global_best_strategy, index=[0])
                best_strategy_df.to_csv(f"{dump_path}/{model_name}_{system_name}_seqlen{self.strategy.seq_len}_worldsize{self.strategy.world_size}_gbs{self.strategy.global_batch_size}_best_strategy.csv")
                if verbose:
                    print(best_strategy_df)

                if all_search_result is not None:
                    all_search_result_df = pd.DataFrame(all_search_result)
                    all_search_result_df = all_search_result_df.sort_values(by ='mfu',  ascending=False)
                    all_search_result_df.to_csv(f"{dump_path}/{model_name}_{system_name}_seqlen{self.strategy.seq_len}_worldsize{self.strategy.world_size}_gbs{self.strategy.global_batch_size}_all_search_strategies.csv")

            return global_best_strategy
        finally:
            self._search_verbose = origin_search_verbose
    
    def _dump_memory_and_cost(self, mem_result:dict, compute_result:dict, save_path:str):
        print(f"Saving analysis results to {save_path}")
        os.makedirs(save_path, exist_ok=True)
        base_info = {}
        base_info["arch"] = str(self.model_chunk_dict)
        base_info["all_param"] = self.model_config.param_numel
        base_info["act_param"] = self.model_config.activated_param_numel
        with open(f"{save_path}/model_arch", "w") as f:
            f.write(base_info["arch"])
        with open(f"{save_path}/base_info.json", "w") as f:
            f.write(json.dumps(base_info, indent=2, sort_keys=False, ensure_ascii=False))

        with open(f"{save_path}/mem_result.json", "w") as f:
            f.write(str(mem_result))

        with open(f"{save_path}/compute_result.json", "w") as f:
            f.write(str(compute_result))
        
        # with open(f"{save_path}/strategy_config.json", "w") as f:
        #     f.write(str(self.strategy))

        with open(f"{save_path}/system_config.json", "w") as f:
            f.write(str(self.system))
        
        with open(f"{save_path}/net_info.json", "w") as f:
            json.dump(self.system.real_comm_bw, f, indent=4)
            
        with open(f"{save_path}/model_config.json", "w") as f:
            f.write(str(self.model_config))

    def analysis(self, save_path=None, console_log = True):
        """Analyze the performance of the model. Return a dictionary containing the results."""
        mem_result = self.analysis_mem()
        compute_result = self.analysis_cost()
        
        if SIMU_CHECK:
            save_path = TMP_PATH
        if save_path is not None:
            print(f"Saving analysis results to {save_path}")
            os.makedirs(save_path, exist_ok=True)
            base_info = {}
            base_info["arch"] = str(self.model_chunk_dict)
            base_info["all_param"] = self.model_config.param_numel
            base_info["act_param"] = self.model_config.activated_param_numel
            with open(f"{save_path}/model_arch", "w") as f:
                f.write(base_info["arch"])
            with open(f"{save_path}/base_info.json", "w") as f:
                f.write(json.dumps(base_info, indent=2, sort_keys=False, ensure_ascii=False))

            with open(f"{save_path}/mem_result.json", "w") as f:
                f.write(str(mem_result))

            with open(f"{save_path}/compute_result.json", "w") as f:
                f.write(str(compute_result))
            
            with open(f"{save_path}/strategy_config.json", "w") as f:
                f.write(str(self.strategy))
                
            with open(f"{save_path}/net_info.json", "w") as f:
                json.dump(self.system.real_comm_bw, f, indent=4)
            
            with open(f"{save_path}/system_config.json", "w") as f:
                f.write(str(self.system))

            with open(f"{save_path}/model_config.json", "w") as f:
                f.write(str(self.model_config))
            
        # print mfu/tflops/peak_mem
        peak_mem = mem_result.data["peak_mem"] if 'peak_mem' in mem_result.data else (({s:r['peak_mem'] for s, r in mem_result.data.items()}))
        peak_mem_with_reserved = mem_result.data["peak_mem_with_reserved"] if 'peak_mem_with_reserved' in mem_result.data else (({s:r['peak_mem_with_reserved'] for s, r in mem_result.data.items()}))
        if console_log:
            tp = self.strategy.tp_size
            ep = self.strategy.ep_size
            pp = self.strategy.pp_size
            act_info = f", act={compute_result.data['param_numel_info']['activations']}" if self.model_config.model_type == 'moe' else ''
            print(f"-------------SIMUMAX SUMMARY  \033[33m{self.model_config.model_name}({compute_result.data['param_numel_info']['all']}{act_info}) TP={tp},EP={ep},PP={pp}\033[0m -------------")
            print(f'- parallelism = layer{self.model_config.layer_num}.dense{self.model_config.dense_layers}.{self.strategy.parallelism}')
            print(f'- recompute = {self.strategy.recompute_status}')
            print(f"- \033[31mdtype = {'fp8' if self.strategy.fp8 else 'bf16'}, grad_reduce = {'bf16' if self.strategy.grad_reduce_in_bf16 else 'fp32'}\033[0m")
            print(f"- system = {self.system.sys_name}")
            print(f"- model_type = {self.model_config.model_type}")
            print(f"· \033[32mmfu = {compute_result.data['mfu_6nd_with_attn']:.2f}\033[0m")
            print(f"· \033[32mTFLOPS = {compute_result.data['throughput per GPU (TFLOP/s/GPU)']:.2f}T (tflops={compute_result.data['flops_info']['theory_flops']}, duration={compute_result.data['duration_time_per_iter']})\033[0m")
            print(f"· \033[32mTFLOPS_PER_TOKEN = {compute_result.data['throughput per GPU per token (TFLOP/s/GPU/token)']:.2f}T, duration={compute_result.data['duration_time_per_iter']})\033[0m")
            print(f"· \033[31mpeak_alloc_mem = {peak_mem}\033[0m")
            print(f"- peak_alloc_mem_with_reserved = {peak_mem_with_reserved}")
            print(f"- TGS_per_gpu = {compute_result.data['throughput_per_accelerator']}")
            print(f'- net = {self.strategy.net} ')
            print(f"------------------------------------------")

            
        # capture graph
        if ENABLE_SIMU_GRAPH:
            self.capture(save_path)
            visualize_with_graphviz(os.path.join(save_path, 'model_graph.json'), output_path=os.path.join(save_path, 'computational_graph'))
        return {
            'model': self.model_config.model_name,
            'model_type': self.model_config.model_type,
            'params': compute_result.data['param_numel_info']['all'],
            'system': self.system.sys_name,
            'peak_mem': peak_mem,
            'peak_mem_with_reserved': peak_mem_with_reserved,
            'duration_time_per_iter': compute_result.data['duration_time_per_iter'],
            'TFLOPS': compute_result.data['throughput per GPU (TFLOP/s/GPU)'],
            'TGS_per_gpu': compute_result.data['throughput_per_accelerator'],
            'mfu': compute_result.data['mfu_6nd_with_attn'],
            'parallelism': self.strategy.parallelism,
            'recompute': self.strategy.recompute_status,
            'dtype': f"{'fp8' if self.strategy.fp8 else 'bf16'},grad_reduce in {'bf16' if self.strategy.grad_reduce_in_bf16 else 'fp32'}",
            'net': self.strategy.net,
        }
        
    
    def simulate(
        self,
        save_path,
        merge_lanes=True,
        *,
        trace=False,
        trace_detail=True,
        memory_snapshot=False,
        memory_viz_snapshot=False,
        raw_log=False,
        offload_schedule_summary=False,
        offload_memory_summary=False,
        zbh1=False,
        tensor_stats=False,
    ):
        """Simulate scheduling and write final timing/memory results.

        Expensive diagnostic artifacts are opt-in. Set ``trace=True`` for a
        Chrome trace, ``trace_detail=False`` for a cheaper performance-only
        trace, ``memory_snapshot=True`` or ``memory_viz_snapshot=True`` for
        detailed memory timelines, and ``raw_log=True`` for the simulator log.
        The final ``simu_timing_summary.json`` and
        ``simu_memory_result.json`` remain enabled by default where the
        strategy supports simulator memory tracking.

        ``tensor_stats=True`` models an observation iteration, including hidden
        hooks and optimizer snapshots. Collector timing is not calibrated.
        Use ``merge_lanes=False`` for physical-rank ownership; merged results
        describe representative ranks, not a global worst-owner bound.
        Merged observation replays also export ``tensor_stats_owner_projection.json``:
        this separates training and optimizer phases and projects all owners
        under the balanced-token assumption, without claiming physical replay.
        """
        validate_pp_schedule_support(self.strategy, self._vp_size())
        run_simulation(
            self,
            save_path,
            merge_lanes=merge_lanes,
            trace=trace,
            trace_detail=trace_detail,
            memory_snapshot=memory_snapshot,
            memory_viz_snapshot=memory_viz_snapshot,
            raw_log=raw_log,
            offload_schedule_summary=offload_schedule_summary,
            offload_memory_summary=offload_memory_summary,
            zbh1=zbh1,
            tensor_stats=tensor_stats,
        )
 
