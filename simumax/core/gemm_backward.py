"""Split GEMM backward and identity-preserving ZB-H1 FC1 W execution."""

from collections import defaultdict
from dataclasses import dataclass, replace
import re

from simumax.core.runtime_jobs import FwdQue
from simumax.core.simu_memory import OpMemoryProfile
from simumax.core.simu_models import AtomModel


def supported_split_gemm(module):
    from simumax.core.linear_base import LinearBase

    return (isinstance(module, LinearBase) and module.is_leaf_module
            and module.runtime_leaf_atom_name == "Linear")


def supported_pp_wgrad(module):
    from simumax.core.transformer.embedding_runtime import Embedding
    from simumax.core.transformer.norm_runtime import LayerNorm
    from simumax.core.transformer.moe_router_runtime import Router

    return (module.is_leaf_module and
            (supported_split_gemm(module) or isinstance(module, (Embedding, LayerNorm, Router))))


def wgrad_delay_selected(module):
    _, names = module.strategy.resolved_wgrad_delay()
    return (supported_split_gemm(module)
            and getattr(module, "wgrad_delay_module_name", None) in names)


def split_backward_enabled(module):
    return ((supported_split_gemm(module) and (
                module.strategy.split_gemm_backward or wgrad_delay_selected(module)
                or module.strategy.overlap_moe_expert_parallel_comm))
            or (module.strategy.pp_overlap_wgrad and supported_pp_wgrad(module)))


def gemm_operand_bytes(module):
    from simumax.core.transformer.embedding_runtime import Embedding

    if isinstance(module, Embedding):
        ids = module.input_info.tensors[0]
        return int(ids.numel() * ids.element_size()), int(module.micro_output_grad_size * module.element_size)
    if type(module).__name__ == 'Router':
        return (int(module.micro_input_tensor.numel() * module.element_size),
                int(module.local_logits_size * module.probs_element_size))
    return (int(module.micro_hidden_state_size * getattr(module, 'a_element_size', module.element_size)),
            int(module.micro_output_grad_size * module.element_size))


def candidate_wgrad_specs(model):
    """Pure descriptors for tagged GEMMs, also carried by chunk profiles.

    Keep candidates separate from selection so diagnostics can inspect shapes
    in the no-delay control. Runtime and perf consume deferred_wgrad_specs().
    """
    cached = getattr(model, "wgrad_candidate_specs", None)
    if cached is not None:
        return cached
    from simumax.core import module_tree
    from simumax.core.megatron_runtime import MegatronOffloadRuntimeLayout, offload_saved_tensor_info

    offloads = {}
    for group in MegatronOffloadRuntimeLayout.declared_groups(model, enabled_group_names=['expert_fc1']):
        info = offload_saved_tensor_info(group)
        profile = group.source_cache_module.build_simu_mem_profile(phase='bwd')
        if info['enabled'] and profile.cache_alloc_phase == 'fwd' and profile.cache_size_bytes > 0:
            offloads[id(group.source_cache_module)] = info['bytes']

    result = []

    def visit(module):
        name = getattr(module, "wgrad_delay_module_name", None)
        if supported_split_gemm(module) or (module.strategy.pp_overlap_wgrad and supported_pp_wgrad(module)):
            input_bytes, dy_bytes = gemm_operand_bytes(module)
            result.append(dict(
                module_name=name,
                duration_ms=module.get_cost_info().bwd_grad_w_time,
                input_bytes=input_bytes,
                dy_bytes=dy_bytes,
                offload_input_bytes=int(offloads.get(id(module), 0)),
                h2d_ms=(module.system.compute_offload_transfer_time(offloads[id(module)], direction='h2d')
                        if id(module) in offloads and module.strategy.enable_offload_timing_modeling else 0.0),
            ))
            return
        for child in module_tree.module_children(module):
            visit(child)

    visit(model)
    return result


def deferred_wgrad_specs(model, strategy=None):
    _, names = (strategy or model.strategy).resolved_wgrad_delay()
    return [spec for spec in candidate_wgrad_specs(model) if spec['module_name'] in names]


def fc1_wgrad_specs(model):
    """Compatibility helper for the FC1 shape/lifetime diagnostic reports."""
    return [spec for spec in candidate_wgrad_specs(model) if spec['module_name'] == 'expert_fc1']


def pp_wgrad_specs(model, strategy=None):
    strategy = strategy or model.strategy
    _, delayed = strategy.resolved_wgrad_delay()
    return [spec for spec in candidate_wgrad_specs(model) if spec['module_name'] not in delayed]


def retained_memory_bound(models, strategy, pp_rank):
    if not strategy.wgrad_delay_enabled():
        return 0
    from simumax.core.zbh1_schedule import pending_operand_peak, zbh1_order

    order = zbh1_order(strategy.pp_size, pp_rank, strategy.micro_batch_num,
                       len(models), strategy.microbatch_group_size_per_vp_stage,
                       strategy.zbh1_warmup_rank_multiplier)
    specs = [deferred_wgrad_specs(model, strategy) for model in models]
    # Only dY accumulates when X is offloaded. Account conservatively for
    # current + one prefetched X, and the retained bootstrap X. Skipped D2H
    # fallbacks are handled exactly by simulate(), not this static estimate.
    resident_specs = [[dict(spec, input_bytes=(0 if spec.get('offload_input_bytes')
                                              else spec['input_bytes'])) for spec in chunk]
                      for chunk in specs]
    copies = [spec['input_bytes'] for chunk in specs for spec in chunk if spec.get('offload_input_bytes')]
    return pending_operand_peak(order, resident_specs) + (3 * max(copies) if copies else 0)


def wgrad_group_identity(call_stk):
    mb = re.search(r'(?:^|-)microbatch(\d+)(?:-|$)', call_stk)
    chunk = re.search(r'(?:^|-)chunk(\d+)(?:-|$)', call_stk)
    if mb is None:
        raise RuntimeError(f'FC1 W has no microbatch identity: {call_stk}')
    return int(mb[1]), int(chunk[1]) if chunk else 0


@dataclass
class GemmBackwardOperands:
    """Execution-owned X/dY readiness, independent of the memory timeline."""
    rank: int | None = None
    token: str | None = None
    forward_ready: float | None = None
    dgrad_ready: float | None = None
    consumed: bool = False
    deferred: bool = False
    offload_group_key: str | None = None
    recompute_required: bool = False
    recompute_ready: float | None = None


class RecomputeGemmAtom(AtomModel):
    """Publish the recreated X from the actual recompute execution."""
    def __init__(self, module, atom):
        super().__init__(atom.fwd_cost, atom.bwd_cost, 'Linear', atom.recompute_cost, atom.stream)
        self.module, self.call_stk = module, atom.call_stk
        self.forward_op = 'recompute_fwd'

    def _step(self, t, ctx):
        from simumax.core.simu_memory import SimuMemoryTracker

        token = SimuMemoryTracker.cache_token_key(self.module.build_simu_mem_profile(phase='bwd'))
        operands = ctx.require_gemm_operands(ctx.current_rank, token)
        if operands.consumed:
            raise RuntimeError(f'GEMM recompute after W consumption: {self.call_stk}')
        super()._step(t, ctx)
        operands.recompute_ready = t[self.time_stream()]
        return True


class SplitGemmAtom(AtomModel):
    def __init__(self, module, atom):
        super().__init__(atom.fwd_cost, atom.bwd_cost, "Linear",
                         atom.recompute_cost, atom.stream)
        self.module = module
        self.dgrad_cost = module.get_cost_info().bwd_grad_act_time
        self.wgrad_cost = module.get_cost_info().bwd_grad_w_time
        self.deferred = wgrad_delay_selected(module)
        self.pp_overlap = module.strategy.pp_overlap_wgrad and not self.deferred
        self.done = False
        self.operands = GemmBackwardOperands(deferred=self.deferred)
        self.wgrad_offload_key = None

    def _step(self, t, ctx):
        from simumax.core.simu_memory import SimuMemoryTracker

        profile = self.module.build_simu_mem_profile(phase='bwd')
        token = SimuMemoryTracker.cache_token_key(profile)
        key = ctx.current_rank, token
        if key in ctx.gemm_backward_operands:
            raise RuntimeError(f'duplicate GEMM forward producer: {self.call_stk}')
        super()._step(t, ctx)
        self.operands.rank = ctx.current_rank
        self.operands.token = token
        self.operands.forward_ready = t[self.time_stream()]
        self.operands.recompute_required = (profile.cache_alloc_phase == 'recompute_fwd'
                                            and profile.cache_size_bytes > 0)
        ctx.gemm_backward_operands[key] = self.operands
        return True

    def prefill_recompute_fwd(self, recompute_cost_override=None):
        return RecomputeGemmAtom(self.module, super().prefill_recompute_fwd(recompute_cost_override))

    def bwd(self, t, ctx):
        if self.done:
            return True, None
        scheduler = ctx.deferred_wgrads
        profile = self.module.build_simu_mem_profile(phase="bwd")
        from simumax.core.simu_memory import SimuMemoryTracker

        self.operands = ctx.require_gemm_operands(ctx.current_rank, SimuMemoryTracker.cache_token_key(profile))
        if (self.operands.rank != ctx.current_rank
                or self.operands.token != SimuMemoryTracker.cache_token_key(profile)):
            raise RuntimeError(f'GEMM backward has no matching forward producer: {self.call_stk}')
        if self.operands.dgrad_ready is not None:
            raise RuntimeError(f'duplicate GEMM dgrad producer: {self.call_stk}')
        t[self.stream] = max(t[self.stream], self.operands.forward_ready)
        # X is already saved (or restored by activation-offload). dY becomes
        # long-lived at D completion; dX is transient and may leave the stage.
        input_bytes, dy_bytes = gemm_operand_bytes(self.module)
        dy = OpMemoryProfile(
            op_name=profile.op_name + ".wgrad_dy",
            cache_size_bytes=dy_bytes, cache_alloc_phase="dgrad",
            cache_release_phase="wgrad", cache_token_scope=profile.cache_token_scope,
        )
        tracker = ctx.memory_tracker
        start = t[self.stream]
        if tracker is not None and self.dgrad_cost > 0:
            tracker.phase_start(ctx.current_rank, start, profile, "dgrad")
        t[self.stream] += ctx.scale_duration(self.dgrad_cost)
        self.operands.dgrad_ready = t[self.stream]
        if tracker is not None:
            tracker.phase_end(ctx.current_rank, t[self.stream], dy, "dgrad")
        ctx.emit_log(f"{self.call_stk}-dgrad bwd cost {t[self.stream]-start:.6f} "
                     f"st {start:.6f} ed {t[self.stream]:.6f}")
        # No second X/dY allocation in W. Additional GEMM/FP8 workspace remains
        # transient; persistent main_grad is part of static optimizer memory.
        workspace = max(0, profile.bwd_peak_mem_no_cache - input_bytes - dy_bytes)
        wprofile = replace(profile, bwd_peak_mem_no_cache=workspace)
        # Some linears borrow X from an earlier cache owner (norm/activation/
        # permutation). That owner can finish B before this local W slot.
        # Materialize a conservative keep-alive allowance when this leaf's
        # own cache does not cover X; never silently free the borrowed input.
        ep_tasks = getattr(ctx, "ep_overlap_wgrad_tasks", None)
        if self.pp_overlap or ep_tasks is not None:
            borrowed = (input_bytes if self.module.activation_input_already_saved()
                        else max(0, input_bytes - profile.cache_size_bytes))
            if borrowed:
                hold = OpMemoryProfile(
                    op_name=profile.op_name + '.wgrad_borrowed_x',
                    cache_size_bytes=borrowed, cache_alloc_phase='dgrad',
                    cache_release_phase='wgrad', cache_token_scope=profile.cache_token_scope)
                if tracker is not None:
                    tracker.phase_end(ctx.current_rank, t[self.stream], hold, 'dgrad')
                wprofile = replace(wprofile, extra_cache_tokens=[*wprofile.extra_cache_tokens, dict(
                    op_name=hold.op_name, size_bytes=borrowed, alloc_phase='dgrad',
                    release_phase='wgrad', token_scope=hold.cache_token_scope)])
        task = WgradTask(self.call_stk, ctx.scale_duration(self.wgrad_cost),
                         wprofile, dy, t[self.stream], input_bytes + dy_bytes,
                         self.operands, self.wgrad_offload_key)
        if ep_tasks is not None:
            ep_tasks.append(task)
        elif self.deferred:
            scheduler.enqueue(ctx.current_rank, wgrad_group_identity(self.call_stk), task)
        elif self.pp_overlap:
            ctx.pp_overlap_wgrads.enqueue(ctx.current_rank, wgrad_group_identity(self.call_stk), task)
        else:
            task.run(t, ctx, ctx.current_rank)
        self.done = True
        return True, None


class WgradTask:
    def __init__(self, call_stk, duration, profile, dy, ready, retained_bytes,
                 operands, offload_key=None):
        self.call_stk, self.duration = call_stk, duration
        self.profile, self.dy = profile, dy
        self.ready, self.retained_bytes = ready, retained_bytes
        self.operands, self.offload_key = operands, offload_key

    def run(self, t, ctx, rank):
        from simumax.core.simu_memory import SimuMemoryTracker

        if self.operands.consumed:
            raise RuntimeError(f'duplicate W operand consumption: {self.call_stk}')
        if (self.operands.rank != rank or self.operands.forward_ready is None
                or self.operands.dgrad_ready is None
                or self.operands.token != SimuMemoryTracker.cache_token_key(self.profile)):
            raise RuntimeError(f'W has no matching X/dY producer: {self.call_stk}')
        if ctx.require_gemm_operands(rank, self.operands.token) is not self.operands:
            raise RuntimeError(f'W operand identity mismatch: {self.call_stk}')
        if self.operands.recompute_required and self.operands.recompute_ready is None:
            raise RuntimeError(f'W X has no matching recompute producer: {self.call_stk}')
        if (self.offload_key is not None and self.operands.offload_group_key is not None
                and self.offload_key != self.operands.offload_group_key):
            raise RuntimeError(f'W offload producer identity mismatch: {self.call_stk}')
        start = max(t["comp"], self.ready, self.operands.dgrad_ready,
                    self.operands.forward_ready, self.operands.recompute_ready or 0.0)
        start = ctx.prepare_fc1_wgrad_input(rank, self.profile, start, t,
                                           expected_group_key=(self.offload_key
                                                               or self.operands.offload_group_key))
        end = start + self.duration
        tracker = ctx.memory_tracker
        if tracker is not None:
            tracker.phase_start(rank, start, self.profile, "wgrad")
            tracker.phase_end(rank, end, self.profile, "wgrad")
            tracker.phase_end(rank, end, self.dy, "wgrad")
        t["comp"] = end
        self.operands.consumed = True
        ctx.emit_log(f"{self.call_stk}-wgrad bwd cost {self.duration:.6f} "
                     f"st {start:.6f} ed {end:.6f}")


class DeferredWgradScheduler:
    def __init__(self):
        self.groups = defaultdict(dict)
        self.finished = defaultdict(set)
        self.stats = defaultdict(lambda: dict(
            enqueued=0, completed=0, pending=0, max_pending=0,
            max_pending_groups=0, completed_groups=0,
            retained_bytes=0, peak_retained_bytes=0,
            total_wgrad_ms=0.0, scheduled_wgrad_ms=0.0, drain_wgrad_ms=0.0,
        ))

    def enqueue(self, rank, identity, task):
        if identity in self.finished[rank]:
            raise RuntimeError(f'FC1 W enqueued after its scheduled slot: {rank}, {identity}')
        tasks = self.groups[rank].setdefault(identity, [])
        if any(previous.operands.token == task.operands.token for previous in tasks):
            raise RuntimeError(f'duplicate FC1 W task: {rank}, {task.call_stk}')
        tasks.append(task)
        stat = self.stats[rank]
        stat["enqueued"] += 1
        stat["pending"] += 1
        stat["max_pending"] = max(stat["max_pending"], stat["pending"])
        stat["max_pending_groups"] = max(stat["max_pending_groups"], len(self.groups[rank]))
        stat["retained_bytes"] += task.retained_bytes
        stat["peak_retained_bytes"] = max(stat["peak_retained_bytes"], stat["retained_bytes"])

    def _run_task(self, rank, task, t, ctx, reason):
        task.run(t, ctx, rank)
        stat = self.stats[rank]
        stat["completed"] += 1
        stat["pending"] -= 1
        stat["retained_bytes"] -= task.retained_bytes
        stat["total_wgrad_ms"] += task.duration
        stat[reason + "_wgrad_ms"] += task.duration

    def run_group(self, rank, identity, expected_tasks, t, ctx, drain=False):
        if identity in self.finished[rank]:
            raise RuntimeError(f'duplicate FC1 W slot: {rank}, {identity}')
        tasks = self.groups[rank].pop(identity, [])
        if len(tasks) != expected_tasks:
            raise RuntimeError(f'FC1 W slot {rank}, {identity}: '
                               f'expected {expected_tasks} tasks, got {len(tasks)}')
        for task in tasks:
            self._run_task(rank, task, t, ctx, 'drain' if drain else 'scheduled')
        self.finished[rank].add(identity)
        self.stats[rank]['completed_groups'] += 1

    def summary(self):
        if any(self.groups.values()):
            raise RuntimeError("iteration finished with pending FC1 wgrad")
        return {f"rank{rank}": dict(stat) for rank, stat in self.stats.items()}


class ScheduledWgradGroup(FwdQue):
    def __init__(self, action, expected_tasks):
        super().__init__()
        self.identity = action.microbatch, action.chunk
        self.action = action
        self.expected_tasks = expected_tasks
        self.drain = action.drain
        self._perf_kind = 'W'
        self._perf_mb, self._perf_chunk_idx = self.identity

    def step(self, t, ctx):
        if (ctx.current_rank, *self.identity) not in ctx.zbh1_backward_done:
            raise RuntimeError(f'FC1 W before complete B: {self.identity}')
        start = t['comp']
        ctx.deferred_wgrads.run_group(ctx.current_rank, self.identity, self.expected_tasks,
                                      t, ctx, self.drain)
        ctx.record_zbh1_action(self.action, start, t['comp'])
        return True, None
