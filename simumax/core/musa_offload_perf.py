"""Bounded steady-state MUSA replay; not a full PP/VPP time prediction."""
from copy import deepcopy
from types import SimpleNamespace
import re
import json

from simumax.core.megatron_runtime import MegatronOffloadRuntimeLayout
from simumax.core.simu_backends import BarrierBackend
from simumax.core.simu_context import SimuContext, SimuSystem, SimuThread
from simumax.core.utils import get_pp_stage_representative_rank


_MAX_WARMUP = 2
_STEADY_CYCLES = 4


def _sample(model, *, pp_rank, count, warmup, copies):
    model = deepcopy(model)
    # This replay estimates copy exposure only. PP's coarse W scheduler owns
    # deferral; keep the control and copy samples on the same complete B path.
    for module in MegatronOffloadRuntimeLayout.iter_module_tree(model):
        module.strategy.disable_wgrad_delay()
        module.strategy.pp_overlap_wgrad = False
    model.strategy.enable_offload_timing_modeling = copies
    rank = get_pp_stage_representative_rank(pp_rank, model.strategy)
    thread = SimuThread(rank=rank)
    models = []
    # Each sample owns its configs and analytical data. Once forward analysis
    # has completed, prefill reads these summaries and builds fresh jobs.
    # Keep module/runtime records, simulator layers and saved-tensor ownership
    # independent per microbatch; only share read-only data within this sample.
    shared = {id(model.strategy): model.strategy, id(model.system): model.system}
    if hasattr(model, "model_config"):
        shared[id(model.model_config)] = model.model_config
    for module in MegatronOffloadRuntimeLayout.iter_module_tree(model):
        if not getattr(module, "_info_ready", False):
            continue
        for attr in ("path_debug_context", "_act_info", "_act_info_with_recomp",
                     "_model_info", "_compute_info", "_cost_info",
                     "input_info", "output_info_"):
            value = getattr(module, attr, None)
            if value is not None:
                shared[id(value)] = value
    for mb in range(count):
        clone = deepcopy(model, dict(shared))
        clone.prefill(SimpleNamespace(rank=rank, microbatch=mb,
                                      thread_state=thread.thread_state))
        models.append(clone)
    # Keep a small queue ahead of backward, rather than F^M/B^M. PP rendezvous
    # stays in perf's existing bubble model; local collectives keep their costs.
    thread.job = [m.prefill_fwd() for m in models[:warmup]]
    for mb in range(count - warmup):
        thread.job.extend([models[warmup + mb].prefill_fwd(), models[mb].prefill_bwd()])
    thread.job.extend(m.prefill_bwd() for m in models[count - warmup:])
    ctx = SimuContext(BarrierBackend(), merge_lanes=True, buffer_logs=True)
    simu = SimuSystem()
    simu.threads.append(thread)
    simu.simu(ctx)
    scope = re.escape(model.call_stk.strip('-'))
    phase_re = re.compile(rf'rank{rank}-microbatch(\d+)-{scope} (fwd|bwd) cost ([\d.e+-]+)')
    phases, costs, explicit_waits = {}, {}, [0.0, 0.0]
    for line in ctx.log_lines:
        match = phase_re.match(line)
        if match:
            mb, phase, cost = match.groups()
            phases[(int(mb), phase)] = float(cost)
        if 'gid deepep_wait_copies ' in line:
            explicit_waits[0] += float(re.search(r' cost ([\d.e+-]+)', line)[1])
        if ' meta ' in line:
            meta = json.loads(line.split(' meta ', 1)[1])
            explicit_waits[1] += meta.get('wait_ms', 0)
            for direction in ('fwd_d2h', 'bwd_h2d'):
                if f'.{direction} ' in line:
                    costs[(meta['group_key'], direction)] = float(
                        re.search(r' cost ([\d.e+-]+)', line)[1])
    states = list(ctx.offload_group_state.values())
    ctx.finish_offload_iteration()
    return dict(duration=thread.t['comp'], phases=phases, states=states,
                costs=costs, explicit_waits=explicit_waits)


def replay_local_offload_timing(model, *, pp_rank=0):
    """Fit steady slope and one boundary intercept using at most six MBs.

    Copy-active and zero-copy replays share the same module/communication jobs.
    Their elapsed-time difference includes dependency stalls not visible as an
    explicit consumer wait, without adding transfer durations a second time.
    """
    mbc = model.strategy.micro_batch_num
    warmup = min(_MAX_WARMUP, model.strategy.pp_size - pp_rank - 1, max(0, mbc - 1))
    count = min(mbc, warmup + _STEADY_CYCLES)
    active = _sample(model, pp_rank=pp_rank, count=count, warmup=warmup, copies=True)
    baseline = _sample(model, pp_rank=pp_rank, count=count, warmup=warmup, copies=False)
    cycles = count - warmup
    interior = list(range(1, cycles - 1))
    # Very short iterations are replayed in full; no slope extrapolation.
    def steady_delta(phase):
        if not interior:
            return 0.0
        offset = warmup if phase == 'fwd' else 0
        return sum(active['phases'][(i + offset, phase)]
                   - baseline['phases'][(i + offset, phase)] for i in interior) / len(interior)
    fwd_delta, bwd_delta = steady_delta('fwd'), steady_delta('bwd')
    steady = fwd_delta + bwd_delta
    window_delta = active['duration'] - baseline['duration']
    boundary = window_delta - count * steady
    total_delta = max(0.0, window_delta + (mbc - count) * steady)
    # Charge the finite boundary correction once. Split the resulting delta
    # across phases in the same proportion as the measured positive delays.
    if mbc <= count:
        fwd_delta = sum(v - baseline['phases'][key]
                        for key, v in active['phases'].items() if key[1] == 'fwd')
        bwd_delta = window_delta - fwd_delta
    positive = max(0.0, fwd_delta) + max(0.0, bwd_delta)
    fwd_extra = ((total_delta / mbc) * max(0.0, fwd_delta) / positive
                 if positive else 0.0)
    bwd_extra = total_delta / mbc - fwd_extra
    states = active['states']
    transferred = [s for s in states if s['d2h_end_t'] is not None]
    # Interior forward MBs have neither the first nor the last retained groups.
    middle_mbs = set(range(1, count - 1))
    def is_middle(state):
        return int(re.search(r'microbatch(\d+)', state['group_key'])[1]) in middle_mbs
    def project(items, value):
        total = sum(value(s) for s in items)
        slope = (sum(value(s) for s in items if is_middle(s)) / len(middle_mbs)
                 if middle_mbs else 0.0)
        return (total + (mbc - count) * slope) / mbc
    groups = project(transferred, lambda s: 1)
    skipped = project([s for s in states if s['d2h_end_t'] is None], lambda s: 1)
    d2h = project(transferred, lambda s: active['costs'][(s['group_key'], 'fwd_d2h')])
    h2d = project(transferred, lambda s: active['costs'][(s['group_key'], 'bwd_h2d')])
    copy_wait, consumer_wait = active['explicit_waits']
    return {
        'enabled': bool(states), 'groups': groups, 'runtime_skipped_groups': skipped,
        'offloaded_bytes': project(transferred, lambda s: s['offload_bytes']),
        'd2h_duration_ms': d2h, 'h2d_duration_ms': h2d, 'serial_copy_ms': d2h + h2d,
        'exposed_wait_ms': total_delta / mbc,
        'fwd_exposed_wait_ms': fwd_extra, 'bwd_exposed_wait_ms': bwd_extra,
        'consumer_h2d_exposed_wait_ms': consumer_wait / count,
        'deepep_copy_exposed_wait_ms': copy_wait / count,
        'steady_extra_per_microbatch_ms': steady, 'boundary_extra_ms': boundary,
        'sample_microbatches': count, 'steady_sample_cycles': len(interior),
        'offload_deepep_no_overlap': True, 'groups_detail': [],
        'semantics': 'Shared runtime bounded steady-state 1F1B replay with zero-copy control; '
                     'one warmup/drain intercept per iteration. Explicit waits are sample diagnostics, '
                     'not additional timing terms. Excludes full PP/VPP rendezvous and discovery precision.',
    }
