"""Coarse async PP replay: compute plus four independent endpoint FIFOs.

The source schedule is shared with simulate(); this replay does not construct
transformer jobs or invoke the simulator. Network contention is intentionally
omitted. P2P completion follows the existing local-progress rendezvous policy.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from types import SimpleNamespace

from simumax.core.overlap_engine import Arrival, complete_p2p
from simumax.core.runtime_jobs import BwdStk, FwdQue
from simumax.core.runtime_perf import PerfScheduleStageModel
from simumax.core.simu_context import State_Thread
from simumax.core.transformer.pipeline_schedule import PpSchedule
from simumax.core.utils import get_pp_stage_representative_rank


@dataclass
class AsyncPpOp:
    kind: str
    duration: float = 0.0
    gid: str | None = None
    stream: str = "comp"
    label: str = ""
    mb: int | None = None
    chunk_idx: int | None = None
    wgrads: tuple = ()
    wgrad_h2d: tuple = ()
    copy_deepep_mutex: bool = False
    wgrad_idx: int | None = None
    pp_wgrad_ms: float = 0.0


@dataclass(frozen=True)
class WgradInput:
    mb: int
    chunk_idx: int
    wgrad_idx: int
    h2d: float

    @property
    def identity(self):
        return self.mb, self.chunk_idx, self.wgrad_idx


def build_async_pp_queues(*, strategy, system, hidden_size, stage_specs):
    """Lower stage specs [(name, phase, input factor, output factor)] per rank."""
    queues = []
    for pp_rank, specs in enumerate(stage_specs):
        models = []
        for chunk_idx, (name, phase, input_factor, output_factor) in enumerate(specs):
            model = PerfScheduleStageModel(
                strategy=strategy, system=system, hidden_size=hidden_size,
                phase=phase, model_name=name, chunk_idx=chunk_idx, vp_size=len(specs),
            )
            model.input_sequence_factor = input_factor
            model.output_sequence_factor = output_factor
            models.append(model)
        args = SimpleNamespace(
            thread_state=State_Thread(),
            rank=get_pp_stage_representative_rank(pp_rank, strategy), microbatch=0,
        )
        jobs = PpSchedule(strategy, system, models).prefill_batch(args)
        ops = []
        for job in jobs:
            if getattr(job, '_pp_output_action', None):
                # Zero-time storage lifetime marker; transport joins remain
                # explicit ops and are shared with full simulation.
                continue
            if getattr(job, "_perf_kind", None) == "FB":
                ops.append(AsyncPpOp("FB", job.duration, label=job._perf_label,
                                    mb=job._perf_mb, chunk_idx=job._perf_chunk_idx))
            elif getattr(job, "_perf_kind", None) in ("F", "B"):
                forward = job._perf_kind == "F"
                leaves = job.que if forward else job.stk
                attr = "fwd_cost" if forward else "bwd_cost"
                ops.append(AsyncPpOp(
                    job._perf_kind, sum(getattr(leaf, attr, 0.0) for leaf in leaves),
                    label=job._perf_label, mb=job._perf_mb,
                    chunk_idx=job._perf_chunk_idx,
                    wgrads=tuple(getattr(job, "_perf_wgrads", ())),
                    wgrad_h2d=tuple(getattr(job, '_perf_wgrad_h2d', ())),
                    copy_deepep_mutex=strategy.offload_deepep_no_overlap,
                    pp_wgrad_ms=getattr(job, '_perf_pp_wgrad_ms', 0.0),
                ))
            elif getattr(job, '_perf_kind', None) == 'P':
                ops.append(AsyncPpOp('P', job.duration, label='pp_wgrad',
                                    mb=job._perf_mb, chunk_idx=job._perf_chunk_idx))
            elif getattr(job, '_perf_kind', None) == 'W':
                ops.append(AsyncPpOp('W', label='fc1_wgrad',
                                     mb=job._perf_mb, chunk_idx=job._perf_chunk_idx))
            elif isinstance(job, (FwdQue, BwdStk)):
                leaves = job.que if isinstance(job, FwdQue) else reversed(job.stk)
                blocking_waits = []
                for leaf in leaves:
                    label = type(leaf).__name__
                    if label.startswith("async_wait_send"):
                        kind = "wait_send"
                    elif label.startswith("async_wait_recv"):
                        kind = "wait"
                    elif label.startswith(("async_send", "send")):
                        kind = "send"
                    elif label.startswith(("async_recv", "recv")):
                        kind = "recv"
                    else:
                        raise RuntimeError(f"unsupported async PP leaf: {label}")
                    ops.append(AsyncPpOp(
                        kind, leaf.fwd_cost, leaf.id, leaf.stream, label,
                    ))
                    if not label.startswith("async_"):
                        blocking_waits.append(AsyncPpOp(
                            "wait_send" if kind == "send" else "wait",
                            leaf.fwd_cost, leaf.id, leaf.stream, label,
                        ))
                ops.extend(blocking_waits)
            else:
                raise RuntimeError(f"unsupported async PP job: {type(job).__name__}")
        queues.append(ops)
    return queues


def run_async_pp_queues(job_queues, *, defer_wgrad=False):
    """Replay producer posts, endpoint FIFO dependencies, and consumer waits.

    A wait may post its own receive (initial warmup/cooldown). A post never
    advances the compute clock. Every transfer must have two matching endpoints
    and complete before the iteration can finish, including outstanding sends.
    """
    queues = [deque(ops) for ops in job_queues]
    clocks = [0.0] * len(queues)
    schedules = [[] for _ in queues]
    lanes = defaultdict(deque)
    tails = defaultdict(float)
    endpoints = {}
    ready = {}
    pending_w = [{} for _ in queues]
    copy_tail = [0.0] * len(queues)
    w_inputs, w_input_index = [], [0] * len(queues)
    input_ready = {}
    forward_done = [{} for _ in queues]
    for rank, queue in enumerate(queues):
        groups = {(op.mb, op.chunk_idx): op for op in queue if op.kind == 'B'}
        inputs = []
        for op in queue:
            if op.kind != 'W':
                continue
            group = groups.get((op.mb, op.chunk_idx))
            if group is None:
                raise RuntimeError(f'W has no matching B: rank{rank}, {op.mb}, {op.chunk_idx}')
            copies = group.wgrad_h2d or (0.0,) * len(group.wgrads)
            if len(copies) != len(group.wgrads):
                raise RuntimeError('W input count does not match GEMM count')
            inputs.extend(WgradInput(op.mb, op.chunk_idx, index, cost)
                          for index, cost in enumerate(copies))
        w_inputs.append(inputs)

    def input_gid(rank, item):
        return (f'fc1-input/rank{rank}/microbatch{item.mb}/'
                f'chunk{item.chunk_idx}/wgrad{item.wgrad_idx}')

    def launch_reload(rank, item, issue_t, label):
        key = (rank, *item.identity)
        if key in input_ready:
            return True
        producer_t = forward_done[rank].get((item.mb, item.chunk_idx))
        if producer_t is None or producer_t > issue_t:
            return False
        # Coarse producer boundary: the entire matching F must be complete.
        # Per-tensor D2H/commit timing remains in the local offload calibration.
        start = max(issue_t, copy_tail[rank], producer_t)
        end = start + item.h2d
        input_ready[key] = end
        if item.h2d:
            copy_tail[rank] = end
            record(rank, AsyncPpOp('H2D', item.h2d, gid=input_gid(rank, item),
                                  stream='offload_h2d', label=label, mb=item.mb,
                                  chunk_idx=item.chunk_idx, wgrad_idx=item.wgrad_idx),
                   start, end, issue_t, producer_t)
        return True

    def run_w(rank, op):
        group = pending_w[rank].pop((op.mb, op.chunk_idx), None)
        if group is None:
            raise RuntimeError(f'W before complete B: rank{rank}, {op.mb}, {op.chunk_idx}')
        weights, source = group
        for ordinal, duration in enumerate(weights):
            index = w_input_index[rank]
            item = w_inputs[rank][index]
            if item.identity != (op.mb, op.chunk_idx, ordinal):
                raise RuntimeError('W input identity does not match its consumer')
            producer_t = forward_done[rank].get((item.mb, item.chunk_idx))
            if producer_t is None or producer_t > clocks[rank]:
                raise RuntimeError(f'W before its producer forward: rank{rank}, {item.identity}')
            key = (rank, *item.identity)
            # Only the bootstrap X is guaranteed resident. A missed lookahead
            # must reload at its own W consumer and expose the matching wait.
            if index == 0:
                input_ready[key] = clocks[rank]
            elif not launch_reload(rank, item, clocks[rank], 'fc1_wgrad_reload'):
                raise RuntimeError(f'W input unavailable: rank{rank}, {item.identity}')
            clocks[rank] = max(clocks[rank], input_ready[key])
            start = clocks[rank]
            if index + 1 < len(w_inputs[rank]):
                launch_reload(rank, w_inputs[rank][index + 1], start, 'fc1_next_w_prefetch')
            clocks[rank] += duration
            record(rank, AsyncPpOp("W", duration, gid=input_gid(rank, item),
                                  label=source.label + "_fc1_wgrad", mb=source.mb,
                                  chunk_idx=source.chunk_idx, wgrad_idx=ordinal), start, clocks[rank])
            w_input_index[rank] += 1

    def record(rank, op, start, end, post=None, producer_ready_ms=None):
        row = dict(
            kind=op.kind, mb=op.mb, chunk_idx=op.chunk_idx, gid=op.gid,
            label=op.label, stream=op.stream, start=start, end=end,
            duration=end-start, post=post,
        )
        if op.wgrad_idx is not None:
            row['wgrad_idx'] = op.wgrad_idx
        if producer_ready_ms is not None:
            row['producer_ready_ms'] = producer_ready_ms
        schedules[rank].append(row)

    def post(rank, op, kind=None):
        kind = kind or op.kind
        key = (op.gid, kind)
        if key in endpoints:
            raise RuntimeError(f"duplicate async PP {kind}: {op.gid}")
        entry = (rank, op, clocks[rank])
        endpoints[key] = entry
        lanes[rank, op.stream].append((key, entry))

    def pump():
        progressed = False
        again = True
        while again:
            again = False
            for lane, queue in list(lanes.items()):
                if not queue:
                    continue
                (gid, kind), (rank, op, post_t) = queue[0]
                peer_key = (gid, "recv" if kind == "send" else "send")
                peer = endpoints.get(peer_key)
                if peer is None:
                    continue
                peer_rank, peer_op, peer_post = peer
                peer_lane = (peer_rank, peer_op.stream)
                if peer_rank == rank:
                    raise RuntimeError(f"async PP self rendezvous: {gid}")
                if not lanes[peer_lane] or lanes[peer_lane][0][0] != peer_key:
                    continue
                # Preserve the simulator's local-progress P2P policy. Each
                # endpoint occupies its own lane until common completion.
                start = max(post_t, tails[lane])
                peer_start = max(peer_post, tails[peer_lane])
                end = complete_p2p(
                    Arrival(rank=rank, stream=op.stream, issue_t=post_t,
                            ready_t=start, duration_ms=op.duration, op_id=gid),
                    Arrival(rank=peer_rank, stream=peer_op.stream, issue_t=peer_post,
                            ready_t=peer_start, duration_ms=peer_op.duration, op_id=gid),
                )
                record(rank, op, start, end, post_t)
                record(peer_rank, peer_op, peer_start, end, peer_post)
                ready[gid] = end
                tails[lane] = tails[peer_lane] = end
                queue.popleft()
                lanes[peer_lane].popleft()
                progressed = again = True
        return progressed

    while any(queues):
        progressed = False
        for rank, queue in enumerate(queues):
            while queue:
                op = queue[0]
                if op.kind in ("F", "B", "FB"):
                    # Coarse conservative fence: full F/B stands in for its
                    # DeepEP entry. Copy overlaps W, never this DeepEP domain.
                    if defer_wgrad and op.copy_deepep_mutex:
                        clocks[rank] = max(clocks[rank], copy_tail[rank])
                    weights = op.wgrads if defer_wgrad else ()
                    # Chunk-level approximation: all FC1 D completions occur at
                    # B's end. Runtime keeps their actual layer positions.
                    start = clocks[rank]
                    duration = op.duration - sum(weights) - op.pp_wgrad_ms
                    if duration < -1e-7:
                        raise RuntimeError('W costs exceed B cost')
                    clocks[rank] += max(0.0, duration)
                    record(rank, op, start, clocks[rank])
                    if op.kind == 'F':
                        forward_done[rank][op.mb, op.chunk_idx] = clocks[rank]
                    if op.kind == 'B' and defer_wgrad:
                        pending_w[rank][op.mb, op.chunk_idx] = (weights, op)
                elif op.kind == 'W':
                    run_w(rank, op)
                elif op.kind == 'P':
                    start = clocks[rank]
                    clocks[rank] += op.duration
                    record(rank, op, start, clocks[rank])
                elif op.kind in ("send", "recv"):
                    post(rank, op)
                    pump()
                elif op.kind in ("wait", "wait_send"):
                    if op.kind == "wait" and (op.gid, "recv") not in endpoints:
                        recv = AsyncPpOp("recv", op.duration, op.gid, op.stream,
                                         op.label.replace("async_wait_recv", "async_recv"))
                        post(rank, recv)
                        pump()
                    if op.gid not in ready:
                        break
                    clocks[rank] = max(clocks[rank], ready[op.gid])
                else:
                    raise RuntimeError(f"unknown async PP operation: {op.kind}")
                queue.popleft()
                progressed = True
        progressed = pump() or progressed
        if not progressed:
            raise RuntimeError("async PP scheduler deadlock: " + repr([
                (rank, q[0].kind, q[0].gid) for rank, q in enumerate(queues) if q
            ]))
    pump()
    if any(lanes.values()):
        raise RuntimeError("async PP iteration ended with unmatched transfers")
    if any(pending_w):
        raise RuntimeError('ZB-H1 iteration ended with unfinished W groups')
    for rank, rows in enumerate(schedules):
        rows.sort(key=lambda row: (row["start"], row["end"], row["label"]))
        clocks[rank] = max([clocks[rank]] + [row["end"] for row in rows])
    return max(clocks, default=0.0), schedules
