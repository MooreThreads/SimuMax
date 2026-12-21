"""Combined 1F1B EP replay, following Megatron Core 0.19 layer scheduling.

Use the original lowered jobs, including checkpoint replay and offload hooks.
Only EP transfers are posted without a compute join; their consumer joins the
same rendezvous entry. Compute always uses the single original comp stream.
"""
from itertools import zip_longest
import json
import re

from simumax.core.runtime_jobs import BwdStk, FwdQue, RecomputeBlockJob


class _Call:
    def __init__(self, job, backward=False):
        self.job, self.backward = job, backward
        self.call_stk = getattr(job, 'call_stk', '')

    def step(self, t, ctx):
        return self.job.bwd(t, ctx) if self.backward else self.job.step(t, ctx)


class _Scope:
    """Preserve original container memory boundaries and replay overhead."""
    def __init__(self, job, backward, end=False, begin=None):
        self.job, self.backward, self.end, self.begin = job, backward, end, begin
        self.call_stk = job.call_stk
        self.start = None

    def step(self, t, ctx):
        job = self.job
        stream = job.stream
        phase = 'bwd' if self.backward else job.phase
        tracker = getattr(ctx, 'memory_tracker', None)
        if not self.end:
            self.start = t[stream]
            if tracker is not None and job.mem_profile is not None:
                tracker.phase_start(ctx.current_rank, self.start, job.mem_profile, phase)
        else:
            if not self.backward or job.add_trace_cost:
                t[stream] += ctx.scale_duration(0.002)
            if tracker is not None and job.mem_profile is not None:
                tracker.phase_end(ctx.current_rank, t[stream], job.mem_profile, phase)
            if not self.backward or job.emit_trace:
                start = self.begin.start
                ctx.emit_log(f'{self.call_stk} {phase} cost {t[stream]-start:.6f} '
                             f'st {start:.6f} ed {t[stream]:.6f}')
        return True, None


def _flatten(job, backward=False):
    # Exact types: custom runtime jobs may implement their own ordering.
    if type(job) is FwdQue or type(job) is BwdStk:
        begin = _Scope(job, backward)
        yield begin
        children = reversed(job.stk) if backward else job.que
        for child in children:
            yield from _flatten(child, backward)
        yield _Scope(job, backward, end=True, begin=begin)
    elif isinstance(job, RecomputeBlockJob):
        yield from _flatten(job.discard_output_bwd, True)
        if job._has_recompute:
            yield from _flatten(job.recompute_fwd)
        yield from _flatten(job.post_recompute_bwd, True)
        yield from _flatten(job.bwd_stk, True)
    else:
        yield _Call(job, backward)


class _Transfer:
    def __init__(self, call):
        self.call = call
        self.eid = None
        self.logged = False

    def post(self, t, ctx):
        op = self.call.job
        cost = op.bwd_cost if self.call.backward else op.fwd_cost
        if cost == 0 or op.group_size <= 1:
            return True, None
        if self.eid is None:
            phase = 'bwd' if self.call.backward else op.forward_op
            self.eid = ctx.issue_comm_entry(
                rank=op.global_rank, gid=(phase, op.id), cost=cost,
                issue_t=t['comp'], stream='ep_comm', mode='ep_overlap',
                backend_kind='local' if ctx.merge_lanes else 'barrier',
                expected=op.group_size, log_call_stk=op.call_stk, log_id=op.id)
            ctx.pump_comm_queue()
        return True, None

    def wait(self, t, ctx):
        if self.eid is None:
            return True, None
        ctx.pump_comm_queue()
        if not ctx.entry_done(self.eid):
            return False, ('comm_entry', self.eid)
        entry = ctx.get_entry(self.eid)
        t['comp'] = max(t['comp'], entry.end_t)
        t['ep_comm'] = max(t.get('ep_comm', 0), entry.end_t)
        if not self.logged:
            op = self.call.job
            phase = 'bwd' if self.call.backward else op.forward_op
            metadata = json.dumps(dict(stream='ep_comm', overlap_family='ep',
                                       producer_ready_ms=entry.issue_t))
            ctx.emit_log(f'{op.call_stk} gid {op.id} {phase} '
                         f'cost {entry.end_t-entry.launch_t:.6f} '
                         f'st {entry.launch_t:.6f} ed {entry.end_t:.6f} '
                         f'post {entry.issue_t:.6f} meta {metadata}')
            self.logged = True
        return True, None


class _Node:
    def __init__(self, calls=(), dependency=None, transfer=None, defer_wgrad=False):
        self.calls = list(calls)
        self.cursor = 0
        self.dependency, self.transfer = dependency, transfer
        self.defer_wgrad = defer_wgrad
        self.tasks = []

    def step(self, t, ctx):
        if self.dependency is not None:
            ok, blocked = self.dependency.wait(t, ctx)
            if not ok:
                return ok, blocked
        previous = getattr(ctx, 'ep_overlap_wgrad_tasks', None)
        ctx.ep_overlap_wgrad_tasks = self.tasks if self.defer_wgrad else None
        try:
            while self.cursor < len(self.calls):
                ok, blocked = self.calls[self.cursor].step(t, ctx)
                if not ok:
                    if blocked and blocked[0] == 'yield_done':
                        self.cursor += 1
                    return ok, blocked
                self.cursor += 1
        finally:
            ctx.ep_overlap_wgrad_tasks = previous
        return self.transfer.post(t, ctx) if self.transfer else (True, None)

    def flush(self, t, ctx):
        for task in self.tasks:
            task.run(t, ctx, ctx.current_rank)
        self.tasks.clear()
        return True, None


class _Flush:
    def __init__(self, node):
        self.node = node

    def step(self, t, ctx):
        return self.node.flush(t, ctx)


def _layer_nodes(calls, backward):
    indices = [i for i, call in enumerate(calls)
               if isinstance(call, _Call) and call.backward == backward
               and getattr(call.job, 'ep_overlap_transfer', False)
               and getattr(call.job, 'forward_op', 'fwd') != 'recompute_fwd']
    if not indices:
        nodes = [_Node() for _ in range(5)]
        # Dense layers have no A2A nodes, but still separate attention from
        # MLP just like the upstream NoopScheduleNode path. The residual is
        # the existing runtime boundary between these two computations.
        boundaries = [i for i, call in enumerate(calls) if isinstance(call, _Call)
                      and call.call_stk.endswith('-AttentionResidualAdd')]
        if len(boundaries) == 1:
            atom_index = boundaries[0]
            parent = calls[atom_index].call_stk.rsplit('-', 1)[0]
            begins = [i for i in range(atom_index) if isinstance(calls[i], _Scope)
                      and not calls[i].end and calls[i].call_stk == parent]
            if begins:
                begin = begins[-1]
                end = next(i for i in range(atom_index+1, len(calls))
                           if isinstance(calls[i], _Scope) and calls[i].begin is calls[begin])
                split = begin if backward else end+1
            else:
                split = atom_index + (0 if backward else 1)
            nodes[2 if backward else 0] = _Node(calls[:split], defer_wgrad=backward)
            nodes[4 if backward else 2] = _Node(calls[split:], defer_wgrad=backward)
            return nodes
        nodes[4 if backward else 0] = _Node(calls, defer_wgrad=backward)
        return nodes
    if len(indices) != 2:
        raise ValueError(
            f'EP overlap expects two transfers per transformer layer, found {len(indices)}; '
            'disable overlap_moe_expert_parallel_comm for this layout')
    first, second = indices
    a, b = _Transfer(calls[first]), _Transfer(calls[second])
    return [
        _Node(calls[:first]),
        _Node(transfer=a),
        _Node(calls[first+1:second], dependency=a, defer_wgrad=backward),
        _Node(transfer=b),
        _Node(calls[second+1:], dependency=b, defer_wgrad=backward),
    ]


def _layers(job, backward):
    calls = list(_flatten(job, backward))
    def layer_key(call):
        match = re.search(r'^(.*-TransformerLayer\d+)(?:-|$)', call.call_stk)
        return match[1] if match else None
    positions = [i for i, call in enumerate(calls) if layer_key(call)]
    if not positions:
        return _Node(calls), [], _Node()
    first, last = positions[0], positions[-1]
    groups = []
    key = None
    for call in calls[first:last+1]:
        current = layer_key(call)
        if current is not None and current != key:
            groups.append([])
            key = current
        if groups:
            groups[-1].append(call)
    return (_Node(calls[:first]), [_layer_nodes(group, backward) for group in groups],
            _Node(calls[last+1:]))


class Combined1F1B(FwdQue):
    """One independent F/B chunk pair, with layer-level EP launch ordering."""
    def __init__(self, forward, backward):
        self.forward_job, self.backward_job = forward, backward
        fpre, flayers, fpost = _layers(forward, False)
        bpre, blayers, bpost = _layers(backward, True)
        steps = [fpre, bpre]
        for f, b in zip_longest(flayers, blayers):
            f = f or [_Node() for _ in range(5)]
            b = b or [_Node() for _ in range(5)]
            # Core 0.19 TransformerLayerSchedulePlan.run:
            # B combine, F pre, B MLP dx, F dispatch, B MLP dw,
            # B dispatch, F MLP, F combine, B pre dx, F post, B pre dw.
            steps.extend([b[0], b[1], f[0], b[2], f[1], _Flush(b[2]),
                          b[3], f[2], f[3], b[4], f[4], _Flush(b[4])])
        steps.extend([fpost, bpost])
        self.forward_epilogue = fpost
        super().__init__(que=steps)

    def step(self, t, ctx):
        self._start_retained_refs(t, ctx)
        # This scheduler wrapper is not a modeled module/kernel. Original
        # module scope costs are preserved by _Scope; add no extra cost here.
        while self._cursor < len(self.que):
            ok, blocked = self.que[self._cursor].step(t, ctx)
            if not ok:
                if blocked and blocked[0] == 'yield_done':
                    self._cursor += 1
                return ok, blocked
            self._cursor += 1
        self._release_retained_refs(t, ctx)
        return True, None

    def runtime_leaves(self, backward=None):
        for job, direction in ((self.forward_job, False), (self.backward_job, True)):
            if backward is not None and direction != backward:
                continue
            for call in _flatten(job, direction):
                if isinstance(call, _Call) and (backward is None or call.backward == backward):
                    yield call.job

    def append_forward_epilogue(self, job):
        self.forward_epilogue.calls.append(_Call(job))


def combined_1f1b(forward, backward):
    if getattr(forward, '_perf_kind', None) == 'F':
        from simumax.core.ep_overlap_perf import CoarseCombined1F1B
        return CoarseCombined1F1B(forward, backward)
    return Combined1F1B(forward, backward)
