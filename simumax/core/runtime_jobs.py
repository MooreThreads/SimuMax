"""Small helpers for simulator jobs attached by runtime lowerings."""

from __future__ import annotations

from simumax.core.runtime import canonical_stream_name
from simumax.core.simu_memory import OpMemoryProfile


class FwdQue:
    def __init__(
        self,
        call_stk="",
        que=None,
        mem_profile: OpMemoryProfile = None,
        phase: str = "fwd",
        batch_blocking_comm: bool = False,
        stream: str = "comp",
    ):
        self.que = que if que else []
        self._cursor = 0
        self.call_stk = call_stk
        self.st = None
        self.mem_profile = mem_profile
        self.retained_gradient_profile = None
        self.phase = phase
        self._mem_started = False
        self._mem_finished = False
        self.batch_blocking_comm = batch_blocking_comm
        self.stream = canonical_stream_name(stream)

    def _start_retained_refs(self, t, ctx):
        if self.st is None:
            self.st = t[self.stream]
            retained = self.retained_gradient_profile
            if retained is not None and getattr(ctx, 'memory_tracker', None) is not None:
                ctx.memory_tracker.phase_end(ctx.current_rank, self.st, retained, retained.cache_alloc_phase)

    def _release_retained_refs(self, t, ctx):
        retained = self.retained_gradient_profile
        if retained is not None and getattr(ctx, 'memory_tracker', None) is not None:
            ctx.memory_tracker.phase_end(ctx.current_rank, t[self.stream], retained, retained.cache_release_phase)
            self.retained_gradient_profile = None

    def step(self, t, ctx):
        self._start_retained_refs(t, ctx)
        if (
            self.mem_profile is not None
            and not self._mem_started
            and getattr(ctx, "memory_tracker", None) is not None
        ):
            ctx.memory_tracker.phase_start(
                rank=ctx.current_rank,
                ts=self.st,
                profile=self.mem_profile,
                phase=self.phase,
            )
            self._mem_started = True

        ok, blk = self._step(t, ctx)
        if ok:
            if hasattr(self, '_zbh1_action'):
                ctx.record_zbh1_action(self._zbh1_action, self.st, t[self.stream])
            if (
                self.mem_profile is not None
                and not self._mem_finished
                and getattr(ctx, "memory_tracker", None) is not None
            ):
                ctx.memory_tracker.phase_end(
                    rank=ctx.current_rank,
                    ts=t[self.stream],
                    profile=self.mem_profile,
                    phase=self.phase,
                )
                self._mem_finished = True
            self._release_retained_refs(t, ctx)
            info = f"{self.call_stk} {self.phase} cost {t[self.stream]-self.st:.6f} st {self.st:.6f} ed {t[self.stream]:.6f}"
            ctx.emit_log(info)
            return True, None
        return False, blk

    def _step(self, t, ctx):
        if self.batch_blocking_comm:
            batch_submit_t = max(t["comp"], t["comm"])
            blocked_key = None
            remaining = []
            for op in self.que[self._cursor :]:
                if hasattr(op, "_prime_batch_submit"):
                    op._prime_batch_submit(self.phase, batch_submit_t)
                ok, blk = op.step(t, ctx)
                if ok:
                    continue
                if isinstance(blk, tuple) and blk:
                    if blk[0] == "yield_done":
                        continue
                    if blk[0] in ("yield_done", "yield_keep"):
                        self.que = [op] + list(
                            self.que[self._cursor + len(remaining) + 1 :]
                        )
                        self._cursor = 0
                        return False, blk
                remaining.append(op)
                if blocked_key is None:
                    blocked_key = blk
            self.que = remaining
            self._cursor = 0
            if self.que:
                return False, blocked_key
            t[self.stream] += ctx.scale_duration(2e-3)
            return True, None

        while self._cursor < len(self.que):
            ok, blk = self.que[self._cursor].step(t, ctx)
            if not ok:
                if isinstance(blk, tuple) and blk:
                    if blk[0] == "yield_done":
                        self._cursor += 1
                    if blk[0] in ("yield_done", "yield_keep"):
                        return False, blk
                return False, blk
            self._cursor += 1

        t[self.stream] += ctx.scale_duration(2e-3)
        return True, None

    def append(self, x):
        self.que.append(x)

    def apply_runtime_stream(self, stream):
        self.stream = canonical_stream_name(stream)
        for job in self.que:
            apply_runtime_stream = getattr(job, "apply_runtime_stream", None)
            if apply_runtime_stream is not None:
                apply_runtime_stream(self.stream)
        return self

    def __bool__(self):
        return self._cursor < len(self.que)


class BwdStk:
    def __init__(
        self,
        call_stk="",
        stk=None,
        mem_profile: OpMemoryProfile = None,
        add_trace_cost: bool = True,
        emit_trace: bool = True,
        stream: str = "comp",
    ):
        self.stk = stk if stk else []
        self.call_stk = call_stk
        self.st_bwd = None
        self.pipeline_refs = None
        self.mem_profile = mem_profile
        self.add_trace_cost = add_trace_cost
        self.emit_trace = emit_trace
        self._mem_started = False
        self._mem_finished = False
        self.stream = canonical_stream_name(stream)

    def bwd(self, t, ctx):
        if self.st_bwd is None:
            self.st_bwd = t[self.stream]
            if self.pipeline_refs and getattr(ctx, 'memory_tracker', None) is not None:
                ctx.memory_tracker.phase_end(ctx.current_rank, self.st_bwd, self.pipeline_refs, 'fwd')
        if (
            self.mem_profile is not None
            and not self._mem_started
            and getattr(ctx, "memory_tracker", None) is not None
        ):
            ctx.memory_tracker.phase_start(
                rank=ctx.current_rank,
                ts=self.st_bwd,
                profile=self.mem_profile,
                phase="bwd",
            )
            self._mem_started = True

        ok, blk = self._bwd(t, ctx)
        if ok:
            if self.pipeline_refs and getattr(ctx, 'memory_tracker', None) is not None:
                ctx.memory_tracker.phase_end(ctx.current_rank, t[self.stream], self.pipeline_refs, 'bwd')
                self.pipeline_refs = None
            if hasattr(self, '_zbh1_action'):
                ctx.record_zbh1_action(self._zbh1_action, self.st_bwd, t[self.stream])
            if (
                self.mem_profile is not None
                and not self._mem_finished
                and getattr(ctx, "memory_tracker", None) is not None
            ):
                ctx.memory_tracker.phase_end(
                    rank=ctx.current_rank,
                    ts=t[self.stream],
                    profile=self.mem_profile,
                    phase="bwd",
                )
                self._mem_finished = True
            if self.emit_trace:
                info = f"{self.call_stk} bwd cost {t[self.stream]-self.st_bwd:.6f} st {self.st_bwd:.6f} ed {t[self.stream]:.6f}"
                ctx.emit_log(info)
            return True, None
        return False, blk

    def _bwd(self, t, ctx):
        while self.stk:
            ok, blk = self.stk[-1].bwd(t, ctx)
            if not ok:
                if isinstance(blk, tuple) and blk:
                    if blk[0] == "yield_done":
                        self.stk.pop(-1)
                    if blk[0] in ("yield_done", "yield_keep"):
                        return False, blk
                return False, blk
            self.stk.pop(-1)

        if self.add_trace_cost:
            t[self.stream] += ctx.scale_duration(2e-3)
        return True, None

    def append(self, x):
        self.stk.append(x)

    def apply_runtime_stream(self, stream):
        self.stream = canonical_stream_name(stream)
        for job in self.stk:
            apply_runtime_stream = getattr(job, "apply_runtime_stream", None)
            if apply_runtime_stream is not None:
                apply_runtime_stream(self.stream)
        return self

    def __bool__(self):
        return bool(self.stk)


class RecomputeBlockJob:
    """Replay a checkpointed forward block before running its backward."""

    def __init__(
        self,
        call_stk="",
        fwd_jobs=None,
        bwd_jobs=None,
        post_recompute_bwd_jobs=None,
        discard_output_bwd_jobs=None,
    ):
        self.call_stk = call_stk
        self._has_recompute = bool(fwd_jobs)
        self.discard_output_bwd = BwdStk(
            call_stk=f"{call_stk}-discard_output_bwd",
            stk=discard_output_bwd_jobs if discard_output_bwd_jobs else [],
        )
        self.recompute_fwd = FwdQue(
            call_stk=f"{call_stk}-recompute_block",
            que=fwd_jobs if fwd_jobs else [],
            phase="recompute_fwd",
        )
        self.post_recompute_bwd = BwdStk(
            call_stk=f"{call_stk}-post_recompute_bwd",
            stk=post_recompute_bwd_jobs if post_recompute_bwd_jobs else [],
            add_trace_cost=False,
            emit_trace=False,
        )
        self.bwd_stk = BwdStk(
            call_stk=f"{call_stk}-checkpoint_bwd",
            stk=bwd_jobs if bwd_jobs else [],
        )
        self._discard_output_done = False
        self._recompute_done = False
        self._post_recompute_done = False

    def bwd(self, t, ctx):
        if self.discard_output_bwd and not self._discard_output_done:
            ok, blk = self.discard_output_bwd.bwd(t, ctx)
            if not ok:
                return False, blk
            self._discard_output_done = True
        elif not self.discard_output_bwd:
            self._discard_output_done = True

        if self._has_recompute and not self._recompute_done:
            ok, blk = self.recompute_fwd.step(t, ctx)
            if not ok:
                return False, blk
            self._recompute_done = True
        elif not self._has_recompute:
            self._recompute_done = True

        if self.post_recompute_bwd and not self._post_recompute_done:
            ok, blk = self.post_recompute_bwd.bwd(t, ctx)
            if not ok:
                return False, blk
            self._post_recompute_done = True
        elif not self.post_recompute_bwd:
            self._post_recompute_done = True
        return self.bwd_stk.bwd(t, ctx)


def append_runtime_job(module, attr_name: str, job):
    """Attach ``job`` to a module hook list once and return the job."""

    if module is None:
        return job
    jobs = list(getattr(module, attr_name, []) or [])
    if job not in jobs:
        jobs.append(job)
    setattr(module, attr_name, jobs)
    return job


def prefill_runtime_job(job, method_name: str):
    """Convert a runtime-attached object to the requested simulator job."""

    method = getattr(job, method_name, None)
    if method is None:
        return job
    return method()


def prefill_runtime_marker(marker, args, call_stk, com_buff=None):
    """Prefill a marker in-place and return it for insertion into a job list."""

    marker.prefill(args, call_stk, com_buff)
    return marker


class MemoryTrackedJob:
    """Attach a workspace lifetime to a job without changing its timing."""

    def __init__(self, job, workspace_bytes, op_name):
        self.job = job
        self.profile = OpMemoryProfile(op_name=op_name,
                                       fwd_peak_mem_no_cache=int(workspace_bytes))
        self.started = False
        self.finished = False

    def step(self, t, ctx):
        tracker = getattr(ctx, "memory_tracker", None)
        if tracker is not None and not self.started:
            tracker.phase_start(ctx.current_rank, max(t["comp"], t["comm"]),
                                self.profile, "optimizer_param_sync")
            self.started = True
        ok, blocked = self.job.step(t, ctx)
        if tracker is not None and ok and not self.finished:
            tracker.phase_end(ctx.current_rank, max(t["comp"], t["comm"]),
                              self.profile, "optimizer_param_sync")
            self.finished = True
        return ok, blocked
