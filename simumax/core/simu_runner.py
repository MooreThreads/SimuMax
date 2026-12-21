"""Simulator replay orchestration helpers."""

from __future__ import annotations

import os
import time
import pickle
import json
from types import SimpleNamespace

from simumax.core.generate_tracing import process_log_lines
from simumax.core.offload_schedule_summary import export_offload_schedule_summary
from simumax.core.simu_artifacts import (
    export_simu_memory_artifacts,
    should_enable_simu_memory_timeline,
)
from simumax.core.simu_backends import BarrierBackend
from simumax.core.simu_context import SimuContext, SimuSystem, SimuThread
from simumax.core.simu_memory import SimuMemoryTracker
from simumax.core.model_struct import ModuleMemoryInfo
from simumax.core.config import validate_pp_schedule_support
from simumax.core import optimizer_state
from simumax.core.runtime_jobs import MemoryTrackedJob
from simumax.core.transformer.pipeline_schedule import OptimizerSimulator, PpSchedule
from simumax.core.utils import get_pp_stage_representative_rank, get_rank_group


def worst_owner_replay_memory(perf_model, replay):
    """Project a merged-lane replay onto coherent worst-owner memory.

    ``merge_lanes=True`` replays one representative rank per pipeline stage.
    That is sufficient for dynamic activation timing, but Muon/LayerWise
    persistent state is rank-local and can be larger on another DP/EDP owner.
    Replace only the iteration-constant persistent allocation while retaining
    the replayed dynamic peak.  The result is a capacity diagnostic for the
    physical owner that would have the largest max allocation.
    """
    strategy = perf_model.strategy
    rank_by_owner = {}
    for rank in range(strategy.world_size):
        pp = get_rank_group(rank, strategy)["pp_rank"]
        owners = optimizer_state.optimizer_owner_ranks(rank, strategy)
        rank_by_owner.setdefault((pp, *owners), rank)

    stages = []
    for pp in range(strategy.pp_size):
        names = perf_model.pp_rank_vpp_chunk_names.get(pp)
        models = (
            [perf_model.vpp_chunk_dict[name] for name in names]
            if names else [perf_model.model_chunk_dict[perf_model.pp_stage_chunk_names[pp]]]
        )
        infos = [model.get_model_info() for model in models]
        local = models[0].strategy
        representative = get_pp_stage_representative_rank(pp, strategy)
        dp, edp = optimizer_state.optimizer_owner_ranks(representative, local)
        static, _ = optimizer_state.stage_persistent_memory(
            infos, local, dp_cp_rank=dp, edp_rank=edp
        )
        key = f"rank{representative}"
        if key not in replay["static_allocated_bytes_by_rank"]:
            raise KeyError(f"merged replay is missing {key} static memory")
        if static != replay["static_allocated_bytes_by_rank"][key]:
            raise ValueError(
                f"merged replay static memory mismatch for {key}: "
                f"model={static}, replay={replay['static_allocated_bytes_by_rank'][key]}"
            )
        worst_static, detail = optimizer_state.stage_persistent_memory(infos, local)
        state = detail.get("optimizer_state", {})
        dp, edp = state.get("selected_dp_cp_rank", dp), state.get(
            "selected_edp_rank", edp
        )
        dynamic = replay["peak_allocated_bytes_by_rank"][key] - static
        stages.append({
            "pp_stage": pp,
            "projected_rank": rank_by_owner[(pp, dp, edp)],
            "dp_cp_rank": dp,
            "edp_rank": edp,
            "representative_rank": representative,
            "dynamic_peak_bytes": dynamic,
            "worst_static_bytes": worst_static,
            "peak_bytes": dynamic + worst_static,
            "static_detail": detail,
        })
    return {
        "basis": "representative replay dynamic peak + coherent worst-owner static",
        "merge_lanes": True,
        "worst": max(stages, key=lambda row: row["peak_bytes"]),
        "stages": stages,
    }


def summarize_iteration_timing(perf_model, rank_pipeline_ends, entries, iteration_time, ratio):
    """Report exposed intervals around the modeled optimizer-entry sync."""
    pipeline_end = max(rank_pipeline_ends.values())
    summary = {
        "enable_straggler_model": perf_model.strategy.enable_straggler_model,
        "straggler_ratio": ratio,
        "pipeline_end_ms": pipeline_end,
        "iteration_time_ms": iteration_time,
        # Compatibility field: includes gradient finalization before the sync.
        "optimizer_tail_ms": iteration_time - pipeline_end,
    }
    sync_entries = [
        entry for entry in entries
        if str(entry.gid[1] if isinstance(entry.gid, tuple) else entry.gid).startswith(
            "all_reducedefault_group-"
        )
    ]
    synchronization = None
    if sync_entries:
        if {entry.rank for entry in sync_entries} != set(rank_pipeline_ends):
            raise RuntimeError("Optimizer-entry sync does not cover all replay ranks")
        if any(entry.end_t is None for entry in sync_entries):
            raise RuntimeError("Optimizer-entry synchronization did not complete")
        sync_end = max(entry.end_t for entry in sync_entries)
        common = sync_end - min(entry.end_t for entry in sync_entries) <= 1e-7
        gid = sync_entries[0].gid
        synchronization = {
            "gid": str(gid[1] if isinstance(gid, tuple) else gid),
            "common_completion": common,
            "end_ms": sync_end,
            "service_ms": sync_end - max(entry.issue_t for entry in sync_entries),
            "participants": [
                {"rank": entry.rank,
                 "pipeline_end_ms": rank_pipeline_ends[entry.rank],
                 "gradient_finalize_ms": entry.issue_t - rank_pipeline_ends[entry.rank],
                 "sync_post_ms": entry.issue_t, "sync_end_ms": entry.end_t}
                for entry in sorted(sync_entries, key=lambda entry: entry.rank)
            ],
        }
        summary.update(
            pipeline_and_grad_finalize_end_ms=sync_end,
            gradient_finalize_exposed_ms=sync_end - pipeline_end,
            post_sync_optimizer_tail_ms=iteration_time - sync_end,
            optimizer_entry_sync=synchronization,
        )
    if not perf_model.strategy.enable_straggler_model:
        summary["straggler_on_reference"] = perf_model._straggler_timing_reference(
            pipeline_end, iteration_time, synchronization=synchronization
        )
    return summary


def run_simulation(
    perf_model,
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
    """Run simulator replay for a configured PerfLLM-like object."""
    if not isinstance(tensor_stats, bool):
        raise TypeError("tensor_stats must be a boolean")
    validate_pp_schedule_support(perf_model.strategy, perf_model._vp_size())
    model_base = perf_model.model_chunk_dict["first_stage_chunk"]
    simu = SimuSystem()
    t0 = time.time()
    os.makedirs(save_path, exist_ok=True)
    export_schedule = bool(
        offload_schedule_summary
        or getattr(perf_model.strategy, "export_offload_schedule_summary", False)
    )
    if not isinstance(trace_detail, bool):
        raise TypeError("trace_detail must be a boolean")
    memory_timeline_enabled = should_enable_simu_memory_timeline(
        perf_model.strategy, perf_model._vp_size()
    )
    if tensor_stats and not memory_timeline_enabled:
        raise ValueError("Tensor Stats requires a supported simulator memory timeline")
    optional_outputs = {
        "log.log": raw_log,
        "tracing_logs.json.gz": trace,
        "simu_memory_result.json": memory_timeline_enabled,
        "tensor_stats_owner_projection.json": tensor_stats and merge_lanes,
        "simu_memory_snapshot.json": memory_snapshot,
        "simu_memory_viz_snapshot.pickle": memory_viz_snapshot,
        "offload_schedule_summary.json": export_schedule,
        "offload_memory_summary.json": offload_memory_summary,
        "offload_iteration_state.json": offload_memory_summary,
        "zbh1_schedule.json": zbh1,
        "zbh1_execution.json": zbh1,
    }
    for filename, enabled in optional_outputs.items():
        path = os.path.join(save_path, filename)
        if not enabled and os.path.exists(path):
            os.remove(path)
    worst_owner_path = os.path.join(save_path, "worst_owner_memory.json")
    if os.path.exists(worst_owner_path):
        os.remove(worst_owner_path)
    log_path = os.path.join(save_path, "log.log")
    # Perfetto accepts gzip-compressed Chrome JSON directly.  Write the final
    # artifact in one pass so simulation does not retain a duplicate
    # uncompressed trace on disk.
    output_json_path = os.path.join(save_path, "tracing_logs.json.gz")
    if os.path.exists(log_path):
        os.remove(log_path)
    need_log_collection = bool(trace or raw_log or export_schedule)
    need_trace_events = bool(trace or export_schedule)
    ctx = SimuContext(
        BarrierBackend(),
        merge_lanes=merge_lanes,
        log_path=log_path,
        buffer_logs=need_log_collection,
        record_logs=need_log_collection,
        straggler_ratio=perf_model._straggler_increase_ratio(),
    )
    if memory_timeline_enabled:
        ctx.memory_tracker = SimuMemoryTracker(
            record_events=trace,
            record_snapshots=bool(memory_snapshot or memory_viz_snapshot),
            record_tokens=bool(memory_snapshot or memory_viz_snapshot)
        )
        if perf_model.strategy.fine_grained_activation_offloading:
            ctx.memory_tracker.retain_until_d2h = set(perf_model.strategy.offload_modules or ()) & {
                'expert_fc1', 'moe_act',
            }

    if merge_lanes:
        simu_ranks = perf_model.strategy.pp_size
    else:
        simu_ranks = perf_model.strategy.world_size

    offload_schedule_records = []
    workspace_jobs = []
    optimizer_jobs = []
    zbh1_plans = {}
    for rank_i in range(simu_ranks):
        rank = (
            get_pp_stage_representative_rank(rank_i, perf_model.strategy)
            if merge_lanes
            else rank_i
        )
        thread = SimuThread(rank=rank)

        args = SimpleNamespace(
            thread_state=thread.thread_state, rank=rank, microbatch=0
        )
        args.thread_state.export_offload_schedule_summary = export_schedule
        rank_info = get_rank_group(rank, model_base.strategy)
        pp_rank = rank_info["pp_rank"]
        if hasattr(perf_model, "_pp_rank_chunk_name"):
            model_name = perf_model._pp_rank_chunk_name(pp_rank)
        elif pp_rank == 0:
            model_name = "first_stage_chunk"
        elif pp_rank < model_base.strategy.pp_size - 1:
            model_name = "middle_stage_chunk"
        else:
            model_name = "last_stage_chunk"
        model_base = perf_model.model_chunk_dict[model_name]
        stage_key = (
            perf_model._chunk_stage_key(model_name)
            if hasattr(perf_model, "_chunk_stage_key")
            else model_name
        )

        vp_size = perf_model._vp_size()
        rank_vpp_chunks = getattr(perf_model, "pp_rank_vpp_chunk_names", {}).get(
            pp_rank, []
        )
        if vp_size > 1 and rank_vpp_chunks:
            stage_models = [perf_model.vpp_chunk_dict[name] for name in rank_vpp_chunks]
        else:
            stage_models = [model_base]

        stage_strategy = stage_models[0].strategy
        if any(model.strategy.expert_dist_opt != stage_strategy.expert_dist_opt
               for model in stage_models[1:]):
            raise ValueError(
                "expert_dist_opt must agree across VPP chunks on PP stage "
                f"{pp_rank}; use a physical-stage override"
            )
        pp_simu = PpSchedule(perf_model.strategy, perf_model.system, stage_models)
        from simumax.core.simu_tensor_stats import configure_hidden_hooks
        configure_hidden_hooks(stage_models, tensor_stats)
        if ctx.memory_tracker is not None:
            infos = [model.get_model_info() for model in stage_models]
            strategy = stage_models[0].strategy
            dense_owner, expert_owner = optimizer_state.optimizer_owner_ranks(
                rank, strategy
            )
            owner = {"dp_cp_rank": dense_owner, "edp_rank": expert_owner}
            stage_static_bytes, detail = optimizer_state.stage_persistent_memory(
                infos,
                strategy,
                dp_cp_rank=owner["dp_cp_rank"],
                edp_rank=owner["edp_rank"],
            )
            ctx.memory_tracker.init_rank(rank, stage_static_bytes)
            combined = ModuleMemoryInfo()
            for info in infos:
                combined += info
            (
                load_workspace,
                load_detail,
            ) = optimizer_state.fully_reshardable_load_workspace_bytes(
                combined,
                strategy,
                dp_cp_rank=owner["dp_cp_rank"],
                edp_rank=owner["edp_rank"],
            )
            ctx.memory_tracker.rank_memory_metadata[f"rank{rank}"] = dict(
                global_rank=rank,
                dp_cp_rank=owner["dp_cp_rank"],
                edp_rank=owner["edp_rank"],
                merge_lanes=merge_lanes,
                scope="representative_rank_only" if merge_lanes else "physical_rank",
                model_mem_detail=detail,
                checkpoint_load_peak_bytes=stage_static_bytes + load_workspace,
                checkpoint_load_workspace=load_detail,
            )

        thread.job = pp_simu.prefill_batch(args, com_buff=None)
        if zbh1 and hasattr(pp_simu, 'zbh1_actions'):
            from dataclasses import asdict
            from simumax.core.gemm_backward import deferred_wgrad_specs

            zbh1_plans[f'rank{rank}'] = dict(
                pp_deallocate_pipeline_outputs=perf_model.strategy.pp_deallocate_pipeline_outputs,
                pp_rank=pp_rank, actions=[asdict(action) for action in pp_simu.zbh1_actions],
                fc1_specs_by_chunk=[deferred_wgrad_specs(model) for model in stage_models])
        if export_schedule:
            offload_schedule_records.extend(
                getattr(thread.thread_state, "overlap_schedule_records", []) or []
            )

        op_block = OptimizerSimulator(perf_model, model_name, global_rank=rank)
        op_block.prefill(args, com_buff=None)
        optimizer_job = op_block.prefill_fwd()
        optimizer_job.straggler_exempt = True
        optimizer_job.retained_gradient_profile = pp_simu.optimizer_refs
        if pp_simu.optimizer_refs and ctx.memory_tracker is not None:
            ctx.memory_tracker.rank_memory_metadata[f'rank{rank}']['pipeline_optimizer_ref_bytes'] = (
                pp_simu.optimizer_refs.cache_size_bytes
            )
        optimizer_jobs.append(optimizer_job)
        combined = ModuleMemoryInfo()
        for model in stage_models:
            combined += model.get_model_info()
        sync_workspace, workspace_detail = optimizer_state.legacy_param_allgather_workspace_bytes(
            stage_models[0].strategy,
            dense_weight_bytes=combined.dense_weight_bytes,
            moe_weight_bytes=combined.moe_weight_bytes,
            optimizer_params=combined.optimizer_params,
        )
        # Attach to the actual sequential communication jobs, after backward.
        # Precomputed layout writes persistent buffers and has zero extra workspace.
        for index, job in enumerate(optimizer_job.que):
            name = getattr(job, "specific_name", "")
            if name not in (
                "optimizer_param_sync_dense",
                "optimizer_param_sync_expert",
            ):
                continue
            group = name.removeprefix("optimizer_param_sync_")
            workspace = (
                workspace_detail[group + "_workspace_bytes"] if workspace_detail else 0
            )
            path = (
                "LayerWiseDistributedOptimizer.allgather_params"
                if workspace_detail
                else "Optimizer.param_sync"
            )
            tracked_job = MemoryTrackedJob(job, workspace, path + "." + group)
            optimizer_job.que[index] = tracked_job
            workspace_jobs.append(tracked_job)
        if ctx.memory_tracker is not None:
            ctx.memory_tracker.rank_memory_metadata[f"rank{rank}"][
                "optimizer_workspace"
            ] = workspace_detail
        if tensor_stats:
            from simumax.core.tensor_stats_memory import tensor_stats_workspace_bytes
            from simumax.core.simu_tensor_stats import attach_iteration_jobs
            dense_owner, expert_owner = optimizer_state.optimizer_owner_ranks(rank, stage_strategy)
            _, stats_detail = tensor_stats_workspace_bytes(
                combined, stage_strategy, multiprocessor_count=perf_model.system.accelerator.multiprocessor_count,
                chunk_model_infos=[model.get_model_info() for model in stage_models], owner_rank=dense_owner,
                expert_owner=expert_owner, optimizer_workspace_bytes=sync_workspace,
            )
            if stats_detail.get('path') != 'none':
                if stage_strategy.tensor_stats_mode == 'eager':
                    stats_detail['eager_result_count'] = len(combined.optimizer_params)
                attach_iteration_jobs(thread.job, optimizer_job, stats_detail)
            if ctx.memory_tracker is not None:
                ctx.memory_tracker.rank_memory_metadata[f"rank{rank}"]['tensor_stats'] = dict(
                    enabled=True, observation_iteration=True, timing_calibrated=False,
                    optimizer_resolution='aggregate entry/sync/exit; Muon workspace is stage upper bound',
                    detail=stats_detail)
        thread.job.append(optimizer_job)

        simu.threads.append(thread)

    if zbh1 and zbh1_plans:
        with open(os.path.join(save_path, 'zbh1_schedule.json'), 'w', encoding='utf-8') as f:
            json.dump(zbh1_plans, f, indent=2)
    from simumax.core.simu_tensor_stats import metric_buffer_bytes
    metric_bytes = metric_buffer_bytes(perf_model.model_config) if tensor_stats else 0
    if metric_bytes and ctx.memory_tracker is not None:
        from simumax.core.simu_memory import OpMemoryProfile
        tracker = ctx.memory_tracker
        profile = OpMemoryProfile(op_name='observation.buffers', cache_size_bytes=metric_bytes,
                                  cache_token_key_override='observation.buffers')
        for thread in simu.threads:
            tracker.rank_memory_metadata[f'rank{thread.rank}']['qk_observation_bytes'] = 0
            tracker.rank_memory_metadata[f'rank{thread.rank}']['metric_buffer_bytes'] = metric_bytes
            tracker._allocate_cached_token(thread.rank, 0, profile, 'before_forward', metric_bytes)
    iteration_time = simu.simu(ctx)
    if tensor_stats and ctx.memory_tracker is not None:
        for thread in simu.threads:
            results = ctx.memory_tracker.stats_results.get(thread.rank, {})
            ctx.memory_tracker.rank_memory_metadata[f'rank{thread.rank}']['stats_result_bytes'] = sum(
                result.cache_size_bytes for result in results.values())
            ctx.memory_tracker.release_stats_results(thread.rank, iteration_time)
    if metric_bytes and ctx.memory_tracker is not None:
        for thread in simu.threads:
            tracker._free_cached_token(thread.rank, iteration_time, profile, 'after_optimizer')
    if zbh1 and zbh1_plans:
        with open(os.path.join(save_path, 'zbh1_execution.json'), 'w', encoding='utf-8') as f:
            json.dump(ctx.zbh1_execution, f, indent=2)
    timing_summary = summarize_iteration_timing(
        perf_model,
        {thread.rank: job.st for thread, job in zip(simu.threads, optimizer_jobs)},
        ctx.comm_entries.values(), iteration_time, ctx.straggler_ratio,
    )
    if perf_model.strategy.wgrad_delay_enabled():
        timing_summary["deferred_fc1_wgrad"] = ctx.deferred_wgrads.summary()
    if perf_model.strategy.pp_overlap_wgrad:
        timing_summary["pp_overlap_wgrad"] = ctx.pp_overlap_wgrads.summary()
    with open(
        os.path.join(save_path, "simu_timing_summary.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(timing_summary, f, indent=4)
    if ctx.memory_tracker is not None and any(
        not job.finished for job in workspace_jobs
    ):
        raise RuntimeError("simulation finished with unreleased optimizer workspace")
    offload_iteration = ctx.finish_offload_iteration()
    if offload_memory_summary and perf_model.strategy.fine_grained_activation_offloading:
        with open(
            os.path.join(save_path, "offload_iteration_state.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(offload_iteration, f, indent=4)

    print("replay wall time", time.time() - t0)

    memory_events = (
        ctx.memory_tracker.events
        if getattr(ctx, "memory_tracker", None) is not None
        else None
    )
    tracing_events = None
    if raw_log:
        with open(log_path, "w", encoding="utf-8") as raw_file:
            raw_file.writelines(f"{line}\n" for line in (ctx.log_lines or []))
    if need_trace_events:
        tracing_events = process_log_lines(
            ctx.log_lines or [],
            output_json_path if trace else None,
            extra_events=memory_events,
            write_output=trace,
            include_detail=trace_detail,
        )
    if export_schedule:
        # Summary accounting uses detailed compute/scope classification even
        # when the separately requested viewer trace is basic.
        if not trace_detail:
            tracing_events = process_log_lines(
                ctx.log_lines or [], write_output=False, include_detail=True
            )
        export_offload_schedule_summary(
            tracing_events or [],
            os.path.join(save_path, "offload_schedule_summary.json"),
            schedule_records=offload_schedule_records,
        )
    if offload_memory_summary and getattr(ctx, "offload_memory_events", None):
        with open(
            os.path.join(save_path, "offload_memory_summary.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(ctx.offload_memory_summary(), f, indent=4)
    if ctx.memory_tracker is not None:
        export_simu_memory_artifacts(
            save_path,
            ctx.memory_tracker,
            pickle_module=pickle,
            memory_snapshot=memory_snapshot,
            memory_viz_snapshot=memory_viz_snapshot,
        )
        if merge_lanes and not tensor_stats:
            replay = ctx.memory_tracker.summary()
            worst_owner = worst_owner_replay_memory(perf_model, replay)
            with open(
                worst_owner_path,
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(worst_owner, f, indent=4)
        elif merge_lanes and tensor_stats:
            from simumax.core.simu_tensor_stats_projection import project_tensor_stats_owners
            projection = project_tensor_stats_owners(perf_model, ctx.memory_tracker.summary())
            with open(os.path.join(save_path, 'tensor_stats_owner_projection.json'),
                      'w', encoding='utf-8') as f:
                json.dump(projection, f, indent=2)
    print("wall time", time.time() - t0)
