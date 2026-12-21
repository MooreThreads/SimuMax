"""One-backward W tails, independent of the cross-microbatch H1 queue."""

from simumax.core.gemm_backward import SplitGemmAtom, pp_wgrad_specs, wgrad_group_identity
from simumax.core.runtime_jobs import BwdStk, FwdQue, RecomputeBlockJob


class PpWgradGroup(FwdQue):
    _perf_kind = 'P'

    def __init__(self, identity, expected_tasks, duration=0.0):
        super().__init__()
        self.identity, self.expected_tasks = identity, expected_tasks
        self._perf_mb, self._perf_chunk_idx = identity
        self.duration = duration

    def step(self, t, ctx):
        ctx.pp_overlap_wgrads.run_group(ctx.current_rank, self.identity,
                                       self.expected_tasks, t, ctx)
        return True, None


def backward_leaves(job):
    if isinstance(job, BwdStk):
        for child in reversed(job.stk):
            yield from backward_leaves(child)
    elif isinstance(job, RecomputeBlockJob):
        yield from backward_leaves(job.discard_output_bwd)
        yield from backward_leaves(job.post_recompute_bwd)
        yield from backward_leaves(job.bwd_stk)
    else:
        yield job


def insert_pp_wgrad_tails(jobs):
    """Post B's communication before W; join receives before next compute.

    Preserve send Work joins, including previous-send joins. Flush one local
    group before any next F/B/H1-W or consumer wait, so ordinary W never piles
    up across microbatches. Blocking flush bundles split only at their existing
    post/join boundary; they still join before the next F/B.
    """
    result, pending = [], None

    def flush():
        nonlocal pending
        if pending is not None:
            result.append(pending)
            pending = None

    for job in jobs:
        is_backward = isinstance(job, BwdStk) or getattr(job, '_perf_kind', None) == 'B'
        if is_backward:
            flush()
            if hasattr(job, '_perf_pp_wgrad_ms'):
                pending = PpWgradGroup((job._perf_mb, job._perf_chunk_idx), 0,
                                       job._perf_pp_wgrad_ms)
            else:
                atoms = [leaf for leaf in backward_leaves(job)
                         if isinstance(leaf, SplitGemmAtom) and leaf.pp_overlap]
                if atoms:
                    identity = wgrad_group_identity(atoms[0].call_stk)
                    assert all(wgrad_group_identity(atom.call_stk) == identity for atom in atoms)
                    pending = PpWgradGroup(identity, len(atoms))
            result.append(job)
        elif pending is not None and getattr(job, 'pp_blocking_join', False):
            posts, waits = [], []
            for leaf in job.que:
                (waits if type(leaf).__name__.startswith('async_wait') else posts).append(leaf)
            result.append(FwdQue(que=posts))
            flush()
            result.append(FwdQue(que=waits))
        elif (isinstance(job, FwdQue) and job.que and all(
                type(leaf).__name__.startswith(('async_send', 'async_recv', 'async_wait_send'))
                for leaf in job.que)):
            result.append(job)
        else:
            flush()
            result.append(job)
    flush()
    return result


def retained_pp_operand_bound(models, strategy):
    # At most one chunk's non-H1 W operands. Include restored offloaded X:
    # ordinary offload reloads still occur at the original B consumer.
    return max((sum(spec['input_bytes'] + spec['dy_bytes']
                    for spec in pp_wgrad_specs(model, strategy)) for model in models), default=0)
