"""Perf-side memory analysis helpers for LLM stages and VPP chunks."""

from __future__ import annotations

from simumax.core import optimizer_state
from simumax.core.config import validate_pp_schedule_support
from simumax.core.model_struct import ModuleMemoryInfo, Result
from simumax.core.perf_pipeline_layout import FIRST_CHUNK, MIDDLE_CHUNK
from simumax.core.simu_tensor_stats import eager_parameter_bytes, hidden_result_bytes, metric_buffer_bytes
from simumax.core.tensor_stats_memory import adam_owner_numels, reducer_workspaces, tensor_stats_workspace_bytes
from simumax.core.transformer.language_model import PeakPoint, compute_model_activations
from simumax.core.utils import convert_final_result_to_human_format


class PerfMemoryAnalysisMixin:
    """Memory result assembly for physical and virtual pipeline chunks."""

    def _record_tensor_stats_memory(
        self, result, model_info, strategy, optimizer_workspace, chunk_model_infos=None,
        *, models=(), hidden_peak=(0, None, 0), hidden_peak_phase="forward_hidden_hook",
    ):
        infos = chunk_model_infos or [model_info]
        model = getattr(self, 'model_config', None)
        metric = metric_buffer_bytes(model) if model is not None else 0
        result['metric_buffer_bytes'] = metric
        result['qk_observation_bytes'] = 0
        common = reducer_workspaces(model_info, strategy, self.system.accelerator.multiprocessor_count)
        shards = adam_owner_numels(model_info, strategy, infos)
        packing = results = 0
        if metric and strategy.tensor_stats_mode == 'eager':
            packing, results = eager_parameter_bytes(len(model_info.optimizer_params))
            results += hidden_result_bytes(models)
        result['stats_result_bytes'] = results
        by_phase = {}
        maximum, owner_memory = optimizer_state.stage_owner_memory(infos, strategy)
        for dense, expert in shards:
            workspace, current = tensor_stats_workspace_bytes(
                model_info, strategy, optimizer_workspace_bytes=optimizer_workspace,
                multiprocessor_count=self.system.accelerator.multiprocessor_count,
                chunk_model_infos=infos, owner_rank=dense, expert_owner=expert, owner_numels=shards, common=common,
            )
            static = result['model_mem'] + (owner_memory.get((dense, expert), maximum) - maximum)
            phases = current.get('phase_workspace_bytes') or {'other': workspace}
            for phase, size in phases.items():
                peak = static + metric + (max(size, packing) if phase == 'before_forward' else size + results)
                if phase not in by_phase or peak > by_phase[phase][0]:
                    by_phase[phase] = (peak, dense, expert, current)
        _, dense, expert, detail = max(by_phase.values(), key=lambda item: item[0])
        detail.update(dense_owner=dense, expert_owner=expert)
        result['tensor_stats_workspace'] = detail
        result['tensor_stats_phase_owners'] = {phase: pair[1:3] for phase, pair in by_phase.items()}
        hidden_peak_mem, hidden_path, hidden_workspace = hidden_peak
        candidates = {phase: row[0] for phase, row in by_phase.items()}
        candidates['ordinary_training'] = result['peak_mem'] + metric + results
        if hidden_path is not None:
            candidates[hidden_peak_phase] = result["model_mem"] + hidden_peak_mem + metric + results
            detail["hidden_hook_phase"] = hidden_peak_phase
            detail["forward_hidden_hook_path"] = hidden_path
            detail["forward_hidden_hook_workspace_bytes"] = hidden_workspace
            detail["forward_hidden_hook_live_activations_bytes"] = hidden_peak_mem - hidden_workspace
        phase = max(candidates, key=candidates.get)
        result["tensor_stats_observation_peak_phase"] = phase
        result["tensor_stats_observation_peak_mem"] = candidates[phase]
        result["tensor_stats_phase_peak_mem"] = candidates
        result["peak_mem_with_tensor_stats"] = max(
            result["cumulative_peak_mem"], result["tensor_stats_observation_peak_mem"]
        )

    def _analysis_mem_impl(
        self,
        micro_batch_num,
        model_name=FIRST_CHUNK,
        pp_rank=0,
    ):
        result = {}
        model_info = self.model_chunk_dict[model_name].get_model_info()
        stage_strategy = self._strategy_for_model_name(model_name)

        #-------------------------- 0. set base info --------------------------
        result["micro_batch_num"] = self.strategy.micro_batch_num
        result["micro_batch_size"] = self.strategy.micro_batch_size
        result["cached_micro_batch_num"] = micro_batch_num -1
        result['parallel_config'] = {
            'parallelism': self.strategy.parallelism,
            'fp8': self.strategy.fp8,
            'recompute_status':{
                'layer_num': self.model_config.layer_num,
                'actual_layer_num': self.model_chunk_dict[model_name].layer_num,
                'recompute_layer': self._strategy_for_model_name(model_name).recompute_layer_num,
                'recompute_recompute_granularity': self._strategy_for_model_name(
                    model_name
                ).recompute_granularity,
                'stage_recompute_status': self._strategy_for_model_name(
                    model_name
                ).recompute_status,
            }
        }

        #-------------------------- 1. compute model mem --------------------------
        result["model_mem"], result["model_mem_detail"] = (
            optimizer_state.stage_persistent_memory([model_info], stage_strategy)
        )
        # result["with_recompute"] = self.strategy.enable_recompute

        #-------------------------- 2. compute peak activation in 1F1B--------------------------
        cur_act_info:PeakPoint = self.pp_state_peak_point[model_name]
        result["fwd_activation_cache_per_micro_batch"] = f"{cur_act_info.activation_mem_cache/1024/1024/1024:.4f} GB"
        result["peak_activation_mem_in_1F1B"] = cur_act_info.peak_mem
        model_mem = result["model_mem"]

        optimizer_workspace, optimizer_workspace_detail = (
            optimizer_state.legacy_param_allgather_workspace_bytes(
                stage_strategy,
                dense_weight_bytes=model_info.dense_weight_bytes,
                moe_weight_bytes=model_info.moe_weight_bytes,
                optimizer_params=model_info.optimizer_params,
            )
        )
        activation_transient = (
            (micro_batch_num - 1) * cur_act_info.activation_mem_cache
            + result["peak_activation_mem_in_1F1B"]
        )
        activation_transient += self._deferred_fc1_memory_bound(
            result, [self.model_chunk_dict[model_name]], stage_strategy, pp_rank
        )
        if optimizer_workspace_detail is not None:
            result["optimizer_workspace"] = optimizer_workspace_detail

        #-------------------------- 3. compute total peak peak mem --------------------------
        # result["fwd_peak_allocated_mem"] = cur_act_info.fwd_peak_mem
        # result["bwd_peak_allocated_mem"] = max(cur_act_info.bwd_peak_mem, cur_act_info.recomp_fwd_peak_mem, cur_act_info.recomp_bwd_peak_mem)
        result["peak_mem"] = model_mem + max(
            activation_transient, optimizer_workspace
        )
        result["peak_mem_with_reserved"] = result["peak_mem"]/self.strategy.mem_factor
        checkpoint_workspace, checkpoint_workspace_detail = (
            optimizer_state.fully_reshardable_load_workspace_bytes(
                model_info, stage_strategy
            )
        )
        result["cumulative_peak_mem"] = max(
            result["peak_mem"], model_mem + checkpoint_workspace
        )
        result["cumulative_peak_mem_with_reserved"] = (
            result["cumulative_peak_mem"] / self.strategy.mem_factor
        )
        hidden_peak = (
            (micro_batch_num - 1) * cur_act_info.activation_mem_cache + cur_act_info.tensor_stats_fwd_peak_mem,
            cur_act_info.tensor_stats_fwd_peak_path, cur_act_info.tensor_stats_fwd_workspace,
        )
        hidden_peak_phase = "forward_hidden_hook"
        if cur_act_info.tensor_stats_recompute_peak_mem > cur_act_info.tensor_stats_fwd_peak_mem:
            hidden_peak = (
                (micro_batch_num - 1) * cur_act_info.activation_mem_cache + cur_act_info.tensor_stats_recompute_peak_mem,
                cur_act_info.tensor_stats_recompute_peak_path, cur_act_info.tensor_stats_recompute_workspace,
            )
            hidden_peak_phase = "recompute_hidden_hook"
        self._record_tensor_stats_memory(
            result, model_info, stage_strategy, optimizer_workspace, hidden_peak=hidden_peak,
            models=[self.model_chunk_dict[model_name]],
            hidden_peak_phase=hidden_peak_phase,
        )
        if checkpoint_workspace_detail is not None:
            result["checkpoint_load_workspace"] = checkpoint_workspace_detail
        if getattr(cur_act_info, "offload_cache_released_bytes", 0):
            result["offload_memory"] = {
                "gpu_cache_released_bytes": cur_act_info.offload_cache_released_bytes,
                "gpu_cache_restored_bytes": cur_act_info.offload_cache_restored_bytes,
                "gpu_cache_saved_bytes_peak": cur_act_info.offload_cache_saved_bytes_peak,
                "semantics": (
                    "perf declaration-level static activation-cache release "
                    "estimate at group_commit.forward and restore at "
                    "backward/recompute consumer; runtime-dependent "
                    "skip/cancel residency is simulator-only"
                ),
            }

        result["memory_reserved_ratio"] = str(self.strategy.mem_factor)
        if optimizer_workspace > activation_transient:
            result["peak_path"] = (
                "LayerWiseDistributedOptimizer.allgather_params, "
                "stage=[optimizer_param_sync]"
            )
        else:
            result["peak_path"] = f"{cur_act_info.peak_path}, stage=[{cur_act_info.peak_stage}]"
        if model_mem + checkpoint_workspace > result["peak_mem"]:
            result["cumulative_peak_path"] = (
                "fully_reshardable checkpoint load, stage=[checkpoint_load]"
            )
        else:
            result["cumulative_peak_path"] = result["peak_path"]
        # Convert to human format
        convert_final_result_to_human_format(result)
        return result

    def _stage_key_for_pp_rank(self, pp_rank: int):
        return self._chunk_stage_key(self._pp_rank_chunk_name(pp_rank))

    def _vpp_stage_result_key(self, pp_rank: int):
        if self.strategy.pp_size <= 1 or pp_rank == 0:
            return "first_stage"
        if pp_rank == self.strategy.pp_size - 1:
            return "last_stage"
        return f"pp_stage_{pp_rank}"

    def _get_vpp_stage_chunk_names(self, pp_rank: int):
        stage_key = self._stage_key_for_pp_rank(pp_rank)
        return stage_key, list(self.pp_rank_vpp_chunk_names.get(pp_rank, []))

    def _get_peak_point_for_model(self, model_name: str):
        peak_point = self.pp_state_peak_point.get(model_name)
        if peak_point is not None:
            return peak_point
        model_obj = self.model_chunk_dict.get(model_name)
        if model_obj is None:
            model_obj = self.vpp_chunk_dict.get(model_name)
        if model_obj is None:
            raise KeyError(f"Unknown model chunk: {model_name}")
        peak_point = compute_model_activations(model_obj)
        self.pp_state_peak_point[model_name] = peak_point
        return peak_point

    def _non_vpp_memory_micro_batch_num_for_pp_rank(self, pp_rank: int) -> int:
        # A short iteration can finish warmup before the pipeline fills.
        # Saved activations cannot outnumber the microbatches in that iteration.
        return max(1, min(self.strategy.micro_batch_num, self.strategy.pp_size - pp_rank))

    def _non_vpp_memory_micro_batch_num_for_shared_middle_result(
        self, model_name: str
    ) -> int:
        """Return the worst mapped-rank residency for a collapsed stage result.

        Legacy output exposes one ``middle_stage`` summary for all homogeneous
        middle PP ranks.  That summary intentionally uses the earliest mapped
        rank, which has the largest warmup activation residency.  Per-rank
        output must instead call ``_non_vpp_memory_micro_batch_num_for_pp_rank``
        directly; chunk/profile sharing must not share schedule state.
        """
        ranks = self.chunk_stage_ranks.get(model_name)
        if not ranks:
            return 1
        return self._non_vpp_memory_micro_batch_num_for_pp_rank(min(ranks))

    def _sum_model_mem_for_chunks(self, chunk_names):
        infos = [self.vpp_chunk_dict[name].get_model_info() for name in chunk_names]
        strategy = self._strategy_for_model_name(chunk_names[0])
        _, detail = optimizer_state.stage_persistent_memory(infos, strategy)
        combined = ModuleMemoryInfo()
        for info in infos:
            combined += info
        return detail["dense"], detail["moe"], detail["te_dummy_wgrad"], combined

    def _build_sync_vpp_local_phase_sequence(self, pp_rank: int):
        # Async and blocking VPP have the same local F/B order. Send Work waits
        # affect timestamps, not the number of live saved activation groups.
        vp_size = self._vp_size()
        pp_size = self.strategy.pp_size
        stage_key, chunk_names = self._get_vpp_stage_chunk_names(pp_rank)
        if vp_size <= 1 or not chunk_names:
            return stage_key, []

        if self.strategy.wgrad_delay_enabled():
            from simumax.core.zbh1_schedule import zbh1_order

            return stage_key, [dict(
                phase='fwd' if action.kind == 'F' else 'bwd',
                microbatch=action.microbatch, chunk_idx=action.chunk,
                model_name=chunk_names[action.chunk],
            ) for action in zbh1_order(
                pp_size, pp_rank, self.strategy.micro_batch_num, vp_size,
                self.strategy.microbatch_group_size_per_vp_stage,
                self.strategy.zbh1_warmup_rank_multiplier)
                if action.kind != 'W']

        total_virtual_microbatches = self.strategy.micro_batch_num * vp_size
        group_size_per_vp_stage = getattr(
            self.strategy, "microbatch_group_size_per_vp_stage", None
        )
        if group_size_per_vp_stage is None:
            group_size_per_vp_stage = pp_size

        num_warmup_microbatches = (pp_size - pp_rank - 1) * 2 + (
            vp_size - 1
        ) * group_size_per_vp_stage
        num_warmup_microbatches = min(num_warmup_microbatches, total_virtual_microbatches)
        num_microbatches_remaining = total_virtual_microbatches - num_warmup_microbatches

        schedule_table = []
        for min_mb in range(0, self.strategy.micro_batch_num, group_size_per_vp_stage):
            max_mb = min(self.strategy.micro_batch_num, min_mb + group_size_per_vp_stage)
            for chunk_idx in range(vp_size):
                for real_mb in range(min_mb, max_mb):
                    schedule_table.append((real_mb, chunk_idx))

        def _fwd_ref(virtual_k: int):
            real_mb, chunk_idx = schedule_table[virtual_k]
            return {
                "phase": "fwd",
                "microbatch": real_mb,
                "chunk_idx": chunk_idx,
                "model_name": chunk_names[chunk_idx],
            }

        def _bwd_ref(virtual_k: int):
            real_mb, fwd_chunk_idx = schedule_table[virtual_k]
            chunk_idx = vp_size - 1 - fwd_chunk_idx
            return {
                "phase": "bwd",
                "microbatch": real_mb,
                "chunk_idx": chunk_idx,
                "model_name": chunk_names[chunk_idx],
            }

        sequence = []
        for virtual_k in range(num_warmup_microbatches):
            sequence.append(_fwd_ref(virtual_k))
        for k in range(num_microbatches_remaining):
            sequence.append(_fwd_ref(k + num_warmup_microbatches))
            sequence.append(_bwd_ref(k))
        for virtual_k in range(num_microbatches_remaining, total_virtual_microbatches):
            sequence.append(_bwd_ref(virtual_k))
        return stage_key, sequence

    def _build_vpp_chunk_memory_profile(self, model_name: str):
        peak_point: PeakPoint = self._get_peak_point_for_model(model_name)
        cache_bytes = peak_point.activation_mem_cache
        backward_window_peak = max(
            peak_point.bwd_peak_mem,
            peak_point.recomp_fwd_peak_mem,
            peak_point.recomp_bwd_peak_mem,
        )
        if backward_window_peak == peak_point.recomp_fwd_peak_mem:
            bwd_peak_path = peak_point.recomp_fwd_peak_path
            bwd_peak_stage = "recompute_forward"
        elif backward_window_peak == peak_point.recomp_bwd_peak_mem:
            bwd_peak_path = peak_point.recomp_bwd_peak_path
            bwd_peak_stage = "recompute_backward"
        else:
            bwd_peak_path = peak_point.bwd_peak_path
            bwd_peak_stage = "backward"
        return {
            "peak_point": peak_point,
            "cache_size_bytes": cache_bytes,
            "fwd_allocated_delta": cache_bytes,
            "bwd_allocated_delta": -cache_bytes,
            "fwd_peak_in_chunk": peak_point.fwd_peak_mem,
            "bwd_peak_in_chunk": max(0.0, backward_window_peak - cache_bytes),
            "fwd_peak_path": peak_point.fwd_peak_path,
            "fwd_peak_stage": "forward",
            "bwd_peak_path": bwd_peak_path,
            "bwd_peak_stage": bwd_peak_stage,
        }

    def _format_vpp_cache_per_microbatch(self, cache_bytes_by_chunk):
        if not cache_bytes_by_chunk:
            return "0.0000 GB"
        values_gb = sorted({cache_bytes / 1024**3 for cache_bytes in cache_bytes_by_chunk.values()})
        if len(values_gb) == 1:
            return f"{values_gb[0]:.4f} GB"
        return f"{values_gb[0]:.4f} ~ {values_gb[-1]:.4f} GB"

    def _analysis_sync_vpp_stage_mem_impl(self, pp_rank: int):
        stage_key, chunk_names = self._get_vpp_stage_chunk_names(pp_rank)
        if not chunk_names:
            return {}

        # Parameter synchronization owns all virtual chunks on this physical
        # stage, so its Expert DistOpt setting must agree across those chunks.
        stage_strategy = self._strategy_for_model_name(chunk_names[0])
        for name in chunk_names[1:]:
            chunk_strategy = self._strategy_for_model_name(name)
            if chunk_strategy.expert_dist_opt != stage_strategy.expert_dist_opt:
                raise ValueError(
                    "expert_dist_opt must agree across VPP chunks on PP stage "
                    f"{pp_rank}; use a physical-stage override"
                )

        result = {}
        (
            dense_model_mem,
            moe_model_mem,
            te_dummy_wgrad_model_mem,
            rank_model_info,
        ) = self._sum_model_mem_for_chunks(chunk_names)
        result["micro_batch_num"] = self.strategy.micro_batch_num
        result["micro_batch_size"] = self.strategy.micro_batch_size
        result["parallel_config"] = {
            "parallelism": self.strategy.parallelism,
            "fp8": self.strategy.fp8,
            "recompute_status": {
                "layer_num": self.model_config.layer_num,
                "actual_layer_num": sum(self.vpp_chunk_dict[name].layer_num for name in chunk_names),
                "chunk_recompute_status": {
                    name: self._strategy_for_model_name(name).recompute_status
                    for name in chunk_names
                },
            },
        }
        result["memory_schedule"] = "sync_vpp_schedule"
        result["stage_type"] = stage_key
        result["stage_rank"] = pp_rank
        result["model_mem"] = (
            dense_model_mem["all_mem"]
            + moe_model_mem["all_mem"]
            + te_dummy_wgrad_model_mem["all_mem"]
        )
        result["model_mem_detail"] = dict(
            dense=dense_model_mem,
            moe=moe_model_mem,
            te_dummy_wgrad=te_dummy_wgrad_model_mem,
        )

        optimizer_workspace, optimizer_workspace_detail = (
            optimizer_state.legacy_param_allgather_workspace_bytes(
                stage_strategy,
                dense_weight_bytes=dense_model_mem["detail"]["weight_bytes"],
                moe_weight_bytes=moe_model_mem["detail"]["weight_bytes"],
                optimizer_params=rank_model_info.optimizer_params,
            )
        )
        if optimizer_workspace_detail is not None:
            result["optimizer_workspace"] = optimizer_workspace_detail

        stage_sequence = self._build_sync_vpp_local_phase_sequence(pp_rank)[1]
        chunk_profiles = {
            name: self._build_vpp_chunk_memory_profile(name) for name in chunk_names
        }
        result["fwd_activation_cache_per_micro_batch"] = self._format_vpp_cache_per_microbatch(
            {name: profile["cache_size_bytes"] for name, profile in chunk_profiles.items()}
        )

        live_cache_bytes = 0.0
        live_cache_entries = 0
        max_live_cache_entries = 0
        peak_activation_mem = 0.0
        hidden_peak = (0, None, 0)
        hidden_peak_phase = "forward_hidden_hook"
        peak_path = ""
        peak_stage = ""
        for item in stage_sequence:
            profile = chunk_profiles[item["model_name"]]
            if item["phase"] == "fwd":
                point = profile["peak_point"]
                hook_peak = live_cache_bytes + point.tensor_stats_fwd_peak_mem
                if point.tensor_stats_fwd_peak_path is not None and hook_peak > hidden_peak[0]:
                    hidden_peak = (
                        hook_peak, point.tensor_stats_fwd_peak_path, point.tensor_stats_fwd_workspace,
                    )
                    hidden_peak_phase = "forward_hidden_hook"
                peak_in_chunk = profile["fwd_peak_in_chunk"]
                phase_peak_path = profile["fwd_peak_path"]
                phase_peak_stage = profile["fwd_peak_stage"]
                allocated_delta = profile["fwd_allocated_delta"]
                if allocated_delta > 0:
                    live_cache_entries += 1
            else:
                point = profile["peak_point"]
                hook_peak = live_cache_bytes - profile["cache_size_bytes"] + point.tensor_stats_recompute_peak_mem
                if point.tensor_stats_recompute_peak_path is not None and hook_peak > hidden_peak[0]:
                    hidden_peak = (hook_peak, point.tensor_stats_recompute_peak_path,
                                   point.tensor_stats_recompute_workspace)
                    hidden_peak_phase = "recompute_hidden_hook"
                peak_in_chunk = profile["bwd_peak_in_chunk"]
                phase_peak_path = profile["bwd_peak_path"]
                phase_peak_stage = profile["bwd_peak_stage"]
                allocated_delta = profile["bwd_allocated_delta"]
                if allocated_delta < 0 and profile["cache_size_bytes"] > 0:
                    live_cache_entries -= 1

            phase_peak_mem = live_cache_bytes + peak_in_chunk
            if phase_peak_mem >= peak_activation_mem:
                peak_activation_mem = phase_peak_mem
                peak_path = (
                    f"{item['model_name']}[mb{item['microbatch']},chunk{item['chunk_idx']}]: "
                    f"{phase_peak_path}"
                )
                peak_stage = phase_peak_stage

            live_cache_bytes += allocated_delta
            max_live_cache_entries = max(max_live_cache_entries, live_cache_entries)

        assert abs(live_cache_bytes) < 1e-6, (
            f"sync VPP memory aggregation should end with zero live cache, got {live_cache_bytes}"
        )
        assert live_cache_entries == 0, (
            f"sync VPP memory aggregation should end with zero live cache entries, got {live_cache_entries}"
        )

        result["cached_micro_batch_num"] = max_live_cache_entries
        peak_activation_mem += self._deferred_fc1_memory_bound(
            result, [self._model_obj_for_chunk_name(name) for name in chunk_names],
            stage_strategy, pp_rank,
        )
        if self.strategy.pp_defer_output_deallocation:
            from simumax.core.utils import get_pp_p2p_comm_size

            # At the next post there can briefly be two sources: the new
            # output and the previous Work's source. The simulator tracks
            # their exact coexistence with compute/offload lifetimes.
            outputs = [get_pp_p2p_comm_size(
                self.strategy, self.model_config.hidden_size,
                self.dtype_to_element_size[self.strategy.dtype],
            ) * self._model_obj_for_chunk_name(name).output_sequence_factor
                for chunk, name in enumerate(chunk_names)
                if chunk * self.strategy.pp_size + pp_rank
                < self._vp_size() * self.strategy.pp_size - 1]
            bound = 2 * max(outputs, default=0)
            peak_activation_mem += bound
            result['pp_deferred_output'] = dict(
                retained_bytes_upper_bound=bound,
                basis='Two adjacent forward-send sources; conservative F/B peak bound. Simulator tracks matching send Work and exact release.',
            )
        result["peak_activation_mem_in_1F1B"] = peak_activation_mem
        result["peak_mem"] = result["model_mem"] + max(
            peak_activation_mem, optimizer_workspace
        )
        result["peak_mem_with_reserved"] = result["peak_mem"] / self.strategy.mem_factor
        checkpoint_workspace, checkpoint_workspace_detail = (
            optimizer_state.fully_reshardable_load_workspace_bytes(
                rank_model_info, stage_strategy
            )
        )
        result["cumulative_peak_mem"] = max(
            result["peak_mem"], result["model_mem"] + checkpoint_workspace
        )
        result["cumulative_peak_mem_with_reserved"] = (
            result["cumulative_peak_mem"] / self.strategy.mem_factor
        )
        self._record_tensor_stats_memory(
            result, rank_model_info, stage_strategy, optimizer_workspace,
            [self.vpp_chunk_dict[name].get_model_info() for name in chunk_names],
            hidden_peak=hidden_peak, models=[self.vpp_chunk_dict[name] for name in chunk_names],
            hidden_peak_phase=hidden_peak_phase,
        )
        if checkpoint_workspace_detail is not None:
            result["checkpoint_load_workspace"] = checkpoint_workspace_detail
        total_offload_released = sum(
            getattr(profile["peak_point"], "offload_cache_released_bytes", 0)
            for profile in chunk_profiles.values()
        )
        if total_offload_released:
            result["offload_memory"] = {
                "gpu_cache_released_bytes": total_offload_released,
                "gpu_cache_restored_bytes": sum(
                    getattr(profile["peak_point"], "offload_cache_restored_bytes", 0)
                    for profile in chunk_profiles.values()
                ),
                "gpu_cache_saved_bytes_peak": sum(
                    getattr(profile["peak_point"], "offload_cache_saved_bytes_peak", 0)
                    for profile in chunk_profiles.values()
                ),
                "semantics": (
                    "sync-VPP chunk-local declaration-level static offload "
                    "memory estimate; runtime-dependent skip/cancel residency "
                    "is simulator-only"
                ),
            }
        result["memory_reserved_ratio"] = str(self.strategy.mem_factor)
        if optimizer_workspace > peak_activation_mem:
            result["peak_path"] = (
                "LayerWiseDistributedOptimizer.allgather_params, "
                "stage=[optimizer_param_sync]"
            )
        else:
            result["peak_path"] = f"{peak_path}, stage=[{peak_stage}]"
        if result["model_mem"] + checkpoint_workspace > result["peak_mem"]:
            result["cumulative_peak_path"] = (
                "fully_reshardable checkpoint load, stage=[checkpoint_load]"
            )
        else:
            result["cumulative_peak_path"] = result["peak_path"]
        convert_final_result_to_human_format(result)
        return result

    @staticmethod
    def _deferred_fc1_memory_bound(result, models, strategy, pp_rank):
        local_bound = 0
        if strategy.pp_overlap_wgrad:
            from simumax.core.pp_wgrad import retained_pp_operand_bound
            local_bound = retained_pp_operand_bound(models, strategy)
            result['pp_overlap_wgrad'] = {
                'retained_bytes_upper_bound': local_bound,
                'basis': 'One B/chunk of non-H1 X+dY, including restored offloaded X; conservatively added to F/B peak',
            }
        if not strategy.wgrad_delay_enabled():
            return local_bound
        from simumax.core.gemm_backward import retained_memory_bound

        bound = retained_memory_bound(models, strategy, pp_rank)
        result["deferred_fc1_wgrad"] = {
            "retained_bytes_upper_bound": bound,
            "basis": "ZB-H1 pending dY + non-offloaded X; allow current/prefetched/bootstrap X for FC1 offload. Added conservatively to F/B peak; simulator handles exact skips and copy lifetimes",
        }
        return bound + local_bound

    def analysis_mem(self):
        """Based the simulation result, analyze the memory usage"""
        vp_size = self._vp_size()
        validate_pp_schedule_support(self.strategy, vp_size)
        if (
            vp_size > 1
            and self.pp_rank_vpp_chunk_names.get(0)
        ):
            if self.strategy.pp_size == 1:
                return Result(self._analysis_sync_vpp_stage_mem_impl(0))
            result = {}
            for pp_rank in range(self.strategy.pp_size):
                result[self._vpp_stage_result_key(pp_rank)] = self._analysis_sync_vpp_stage_mem_impl(pp_rank)
            return Result(result)

        if self.strategy.wgrad_delay_enabled():
            return Result({self._vpp_stage_result_key(rank): self._analysis_mem_impl(
                micro_batch_num=self._non_vpp_memory_micro_batch_num_for_pp_rank(rank),
                model_name=self._pp_rank_chunk_name(rank), pp_rank=rank,
            ) for rank in range(self.strategy.pp_size)})
        if self.strategy.pp_size == 1:
            result = self._analysis_mem_impl(
                micro_batch_num=1, model_name=self._pp_rank_chunk_name(0)
            )
        elif self.strategy.pp_size == 2:
            # add more condition here to ensure the correctness the order of pp stage in result
            result = {"first_stage": {}, "last_stage": {}}
            result["first_stage"] = self._analysis_mem_impl(
                micro_batch_num=self._non_vpp_memory_micro_batch_num_for_pp_rank(0),
                model_name=self._pp_rank_chunk_name(0),
            ) # The 0th stage, here should be the corresponding 1F1B, the ac of stage1 needs to hold pp_size mbs (micro batch size)
            result["last_stage"] = self._analysis_mem_impl(
                micro_batch_num=self._non_vpp_memory_micro_batch_num_for_pp_rank(1),
                model_name=self._pp_rank_chunk_name(1),
            )
        elif (
            self.strategy.pp_size > 2
            and self.strategy.tensor_stats_mode != "fused"
            and not self.strategy.tensor_stats_hidden_states
            and self._uses_legacy_stage_result_keys()
        ):
            result = {"first_stage": {}, "middle_stage": {}, "last_stage": {}}
            result["first_stage"] = self._analysis_mem_impl(
                micro_batch_num=self._non_vpp_memory_micro_batch_num_for_pp_rank(0),
                model_name=self._pp_rank_chunk_name(0),
            )
            result["middle_stage"] = self._analysis_mem_impl(
                micro_batch_num=self._non_vpp_memory_micro_batch_num_for_shared_middle_result(
                    MIDDLE_CHUNK
                ),
                model_name=MIDDLE_CHUNK,
            )
            result["last_stage"] = self._analysis_mem_impl(
                micro_batch_num=self._non_vpp_memory_micro_batch_num_for_pp_rank(
                    self.strategy.pp_size - 1
                ),
                model_name=self._pp_rank_chunk_name(self.strategy.pp_size - 1),
            )
        elif self.strategy.pp_size > 2:
            result = {}
            for pp_rank, chunk_name in self._iter_pp_rank_chunks():
                result[self._vpp_stage_result_key(pp_rank)] = self._analysis_mem_impl(
                    micro_batch_num=self._non_vpp_memory_micro_batch_num_for_pp_rank(
                        pp_rank
                    ),
                    model_name=chunk_name,
                )
        return Result(result)
