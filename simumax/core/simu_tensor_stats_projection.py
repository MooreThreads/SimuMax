"""Owner-coherent projection of balanced, representative Tensor Stats replay.

Training dynamics are shared only under the simulator's balanced-token model.
Optimizer snapshots are recalculated per owner, never shifted from rank zero.
This is not an observation of physical per-rank routing or allocation.
"""
from types import SimpleNamespace

from simumax.core import optimizer_state
from simumax.core.model_struct import ModuleMemoryInfo
from simumax.core.simu_memory import OpMemoryProfile, SimuMemoryTracker
from simumax.core.simu_tensor_stats import attach_iteration_jobs
from simumax.core.tensor_stats_memory import adam_owner_numels, reducer_workspaces, tensor_stats_workspace_bytes
from simumax.core.utils import get_pp_stage_representative_rank, get_rank_group


class _SyncMemoryEvent:
    def __init__(self, group, workspace):
        self.group = group
        self.workspace = workspace

    def step(self, times, ctx):
        self.peak = ctx.memory_tracker.cached_bytes[0] + self.workspace
        profile = OpMemoryProfile(op_name='optimizer_sync_' + self.group,
                                  fwd_peak_mem_no_cache=self.workspace)
        ctx.memory_tracker.phase_start(0, 0, profile, 'optimizer_param_sync')
        ctx.memory_tracker.phase_end(0, 0, profile, 'optimizer_param_sync')


def _optimizer_dynamic_peak(detail, sync):
    """Reuse the same observation jobs as the full simulator replay."""
    tracker = SimuMemoryTracker(record_events=False)
    tracker.init_rank(0, 0)
    ctx = SimpleNamespace(current_rank=0, memory_tracker=tracker)
    events = [_SyncMemoryEvent(group, sync[group + '_workspace_bytes'])
              for group in ('dense', 'expert') if (sync or {}).get(group + '_workspace_bytes')]
    optimizer = SimpleNamespace(que=list(events))
    if detail['path'] != 'none':
        attach_iteration_jobs([], optimizer, detail)
    for job in optimizer.que:
        job.step(dict(comp=0, comm=0), ctx)
    if tracker.cached_bytes[0]:
        raise RuntimeError('Tensor Stats projection left a snapshot allocated')
    return tracker.peak_bytes[0], {event.group: event.peak for event in events}


def project_tensor_stats_owners(perf, replay):
    """Project every physical owner with coherent static and optimizer memory.

    Requires an already completed merged-lane observation-iteration replay.
    Training and optimizer peaks must be separated by the tracker. This
    deliberately excludes checkpoint loading and reports iteration max alloc.
    """
    strategy = perf.strategy
    ranks_by_pp = {}
    for rank in range(strategy.world_size):
        pp = get_rank_group(rank, strategy)['pp_rank']
        ranks_by_pp.setdefault(pp, []).append(rank)
    stages = []
    rows = []
    for pp, ranks in ranks_by_pp.items():
        names = perf.pp_rank_vpp_chunk_names.get(pp)
        models = ([perf.vpp_chunk_dict[name] for name in names] if names
                  else [perf.model_chunk_dict[perf.pp_stage_chunk_names[pp]]])
        local = models[0].strategy
        infos = [model.get_model_info() for model in models]
        combined = ModuleMemoryInfo()
        for info in infos:
            combined += info
        rep = f'rank{get_pp_stage_representative_rank(pp, strategy)}'
        metadata = replay['rank_memory_detail'][rep]
        if not metadata.get('merge_lanes') or not metadata.get('tensor_stats', {}).get('enabled'):
            raise ValueError('projection requires merged-lane Tensor Stats replay')
        if replay['iteration_end_allocated_bytes_by_rank'][rep] != replay['static_allocated_bytes_by_rank'][rep]:
            raise ValueError('projection requires no live cache at iteration end')
        dynamic = (replay['training_peak_allocated_bytes_by_rank'][rep]
                   - replay['static_allocated_bytes_by_rank'][rep])
        sync_workspace, sync = optimizer_state.legacy_param_allgather_workspace_bytes(local,
            dense_weight_bytes=combined.dense_weight_bytes, moe_weight_bytes=combined.moe_weight_bytes,
            optimizer_params=combined.optimizer_params)
        common = reducer_workspaces(combined, local, perf.system.accelerator.multiprocessor_count)
        shards = adam_owner_numels(combined, local, infos)
        maximum, owner_memory = optimizer_state.stage_owner_memory(infos, local)
        loads = {}
        default_load, _ = optimizer_state.fully_reshardable_load_workspace_bytes(
            combined, local, owner_workspaces=loads)
        owner_cache = {}
        stage_rows = []
        for rank in ranks:
            dense, expert = optimizer_state.optimizer_owner_ranks(rank, local)
            key = dense, expert
            if key not in owner_cache:
                static = owner_memory.get(key, maximum)
                _, detail = tensor_stats_workspace_bytes(combined, local,
                    multiprocessor_count=perf.system.accelerator.multiprocessor_count,
                    chunk_model_infos=infos, owner_rank=dense, expert_owner=expert,
                    optimizer_workspace_bytes=sync_workspace, owner_numels=shards, common=common)
                optimizer_dynamic, sync_peaks = _optimizer_dynamic_peak(detail, sync)
                load_workspace = loads.get(key, default_load)
                retained = sum(metadata.get(field, 0) for field in (
                    'qk_observation_bytes', 'metric_buffer_bytes', 'stats_result_bytes', 'pipeline_optimizer_ref_bytes'))
                optimizer_dynamic += retained
                owner_cache[key] = dict(static_bytes=static,
                    optimizer_sync_peak_bytes={group: static + retained + peak
                                               for group, peak in sync_peaks.items()},
                    training_peak_bytes=static+dynamic,
                    optimizer_peak_bytes=static+optimizer_dynamic,
                    adam_snapshot_bytes=detail.get('adam_snapshot_bytes', 0),
                    checkpoint_load_peak_bytes=static+load_workspace,
                    cumulative_peak_bytes=static+max(dynamic, optimizer_dynamic, load_workspace),
                    peak_bytes=static+max(dynamic, optimizer_dynamic))
            row = dict(rank=rank, pp=pp, dense_owner=dense, expert_owner=expert,
                       **owner_cache[key])
            rows.append(row)
            stage_rows.append(row)
        stages.append(max(stage_rows, key=lambda row: row['peak_bytes']))
    return dict(scope='all physical owners projected from balanced representative dynamics',
                measured=False, routing_imbalance_modeled=False,
                timing_calibrated=False, ranks=rows, stages=stages,
                worst=max(stages, key=lambda row: row['peak_bytes']),
                cumulative_scope='iteration plus modeled checkpoint load; not all startup allocations',
                cumulative_worst=max(rows, key=lambda row: row['cumulative_peak_bytes']))
