"""Perf-side approximations for forward-runtime semantics.

The simulator can replay stream and event records directly.  Perf intentionally
keeps a coarser model, so the small helpers here document the supported
runtime effects that perf approximates instead of duplicating a full stream
scheduler.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Iterable, Mapping, Any

import simumax.core.distributed as distributed
from simumax.core import module_forward_call
from simumax.core.module_base import MetaModule
from simumax.core.optimizer_state import (
    validate_expert_dist_opt_owners,
    muon_step_time,
    precomputed_layout_memory_for_chunks,
    uses_layer_wise_sharding,
)
from simumax.core.runtime_jobs import BwdStk, FwdQue
from simumax.core.simu_context import State_Thread
from simumax.core.transformer.pipeline_schedule import PpSchedule
from simumax.core.utils import get_pp_stage_representative_rank


class PerfScheduleStageModel(MetaModule):
    """Forward-runtime stage used by perf's coarse PP schedule replay."""

    def __init__(
        self,
        *,
        strategy,
        system,
        hidden_size,
        phase,
        model_name,
        chunk_idx,
        vp_size,
    ):
        super().__init__(strategy, system, specific_name=model_name)
        self.model_config = SimpleNamespace(hidden_size=hidden_size)
        self.input_sequence_factor = 1
        self.output_sequence_factor = 1
        self.phase = phase
        self.chunk_idx = chunk_idx
        self.vp_size = vp_size
        self.enable_forward_runtime(
            input_info=module_forward_call.empty_input_output_info()
        )
        self.configure_runtime_leaf_atom(
            name="perf_stage",
            fwd_cost=self.phase["fwd_compute"],
            bwd_cost=self.phase["bwd_compute"],
            fwd_cost_attr=None,
            bwd_cost_attr=None,
        )

    def _runtime_prefill_call_stk(self, args, call_stk):
        self._real_mb = args.microbatch
        self._mb_virtual = getattr(args, "virtual_microbatch", args.microbatch)
        return super()._runtime_prefill_call_stk(args, call_stk)

    def forward(self):
        self._record_default_runtime_leaf_atom()
        return module_forward_call.empty_input_output_info()

    def prefill_fwd(self):
        q = super().prefill_fwd()
        q._perf_ep_ms = self.phase.get("ep_fwd_ms", 0.0)
        q._perf_kind = "F"
        q._perf_label = self.call_stk.lstrip("-")
        q._perf_mb = self._real_mb
        q._perf_chunk_idx = self.chunk_idx
        return q

    def prefill_bwd(self):
        q = super().prefill_bwd()
        q._perf_ep_ms = self.phase.get("ep_bwd_ms", 0.0)
        q._perf_wgrads = self.phase.get("deferred_fc1_wgrad_times", ())
        q._perf_wgrad_h2d = self.phase.get('deferred_fc1_h2d_times', ())
        if self.strategy.pp_overlap_wgrad:
            q._perf_pp_wgrad_ms = self.phase.get('pp_wgrad_ms', 0.0)
        q._perf_kind = "B"
        q._perf_label = self.call_stk.lstrip("-")
        q._perf_mb = self._real_mb
        q._perf_chunk_idx = self.chunk_idx
        return q


class PerfScheduleOp:
    __slots__ = (
        "kind",
        "mb",
        "gid",
        "dur",
        "peer",
        "label",
        "chunk_idx",
        "virtual_idx",
        "bundle_ops",
        "posted",
        "remaining",
        "start_t",
        "max_end",
        "ready_t",
        "done",
        "wait_gid",
    )

    def __init__(
        self,
        kind,
        mb,
        gid,
        dur,
        label,
        chunk_idx=None,
        virtual_idx=None,
        bundle_ops=None,
        peer=None,
    ):
        self.kind = kind
        self.mb = mb
        self.gid = gid
        self.dur = dur
        self.peer = peer
        self.label = label
        self.chunk_idx = chunk_idx
        self.virtual_idx = virtual_idx
        self.bundle_ops = bundle_ops or []
        self.posted = False
        self.remaining = len(self.bundle_ops)
        self.start_t = None
        self.max_end = 0.0
        self.ready_t = None
        self.done = False
        self.wait_gid = None


def _perf_schedule_comm_bundle(leaves, cost_attr):
    bundle_ops = []
    for leaf in leaves:
        label = leaf.__class__.__name__
        kind = "send" if label.startswith("send") else "recv"
        bundle_ops.append(
            PerfScheduleOp(kind, None, leaf.id, getattr(leaf, cost_attr, 0.0), label)
        )
    return bundle_ops


def _append_perf_schedule_job_op(job_queue, job):
    if isinstance(job, FwdQue):
        if getattr(job, "_perf_kind", None) == "F":
            dur = sum(getattr(leaf, "fwd_cost", 0.0) for leaf in job.que)
            job_queue.append(
                PerfScheduleOp(
                    "F",
                    job._perf_mb,
                    None,
                    dur,
                    job._perf_label,
                    chunk_idx=job._perf_chunk_idx,
                )
            )
            return
        bundle_ops = _perf_schedule_comm_bundle(job.que, "fwd_cost")
        if bundle_ops:
            job_queue.append(
                PerfScheduleOp(
                    "comm",
                    None,
                    None,
                    0.0,
                    "comm",
                    bundle_ops=bundle_ops,
                )
            )
        return

    if isinstance(job, BwdStk):
        if getattr(job, "_perf_kind", None) == "B":
            dur = sum(getattr(leaf, "bwd_cost", 0.0) for leaf in job.stk)
            job_queue.append(
                PerfScheduleOp(
                    "B",
                    job._perf_mb,
                    None,
                    dur,
                    job._perf_label,
                    chunk_idx=job._perf_chunk_idx,
                )
            )
            return
        bundle_ops = _perf_schedule_comm_bundle(reversed(job.stk), "bwd_cost")
        if bundle_ops:
            job_queue.append(
                PerfScheduleOp(
                    "comm",
                    None,
                    None,
                    0.0,
                    "comm",
                    bundle_ops=bundle_ops,
                )
            )


def build_interleaved_pp_schedule_job_queues(
    *,
    strategy,
    system,
    hidden_size,
    vp_size,
    pp_rank_vpp_chunk_names,
    get_vpp_chunk_phase_inputs,
):
    from copy import copy

    # This is the conventional-VPP baseline used by perf's delta estimate.
    strategy = copy(strategy)
    strategy.disable_wgrad_delay()
    strategy.pp_overlap_wgrad = False
    job_queues = [[] for _ in range(strategy.pp_size)]
    for pp_rank in range(strategy.pp_size):
        stage_models = []
        for chunk_idx, model_name in enumerate(
            pp_rank_vpp_chunk_names.get(pp_rank, [])
        ):
            _, phase = get_vpp_chunk_phase_inputs(pp_rank, chunk_idx)
            stage_models.append(
                PerfScheduleStageModel(
                    strategy=strategy,
                    system=system,
                    hidden_size=hidden_size,
                    phase=phase,
                    model_name=f"{model_name}_model",
                    chunk_idx=chunk_idx,
                    vp_size=vp_size,
                )
            )
        sched = PpSchedule(strategy, system, stage_models)
        rank = get_pp_stage_representative_rank(pp_rank, strategy)
        args = SimpleNamespace(thread_state=State_Thread(), rank=rank, microbatch=0)
        jobs = sched.prefill_batch(args, com_buff=None)
        for job in jobs:
            _append_perf_schedule_job_op(job_queues[pp_rank], job)
    return job_queues


def run_interleaved_pp_schedule_job_queues(job_queues):
    pp_size = len(job_queues)
    schedules = [[] for _ in range(pp_size)]
    local_t = [0.0] * pp_size

    def _record(rank, op, start, end):
        schedules[rank].append(
            {
                "kind": op.kind,
                "mb": op.mb,
                "start": start,
                "duration": end - start,
                "end": end,
                "label": op.label,
                "chunk_idx": op.chunk_idx,
                "virtual_idx": op.virtual_idx,
                "gid": op.gid,
            }
        )

    heap = []
    ver = [0] * pp_size
    waiting = {}

    def _push(rank):
        ver[rank] += 1
        heapq.heappush(heap, (local_t[rank], rank, ver[rank]))

    for rank in range(pp_size):
        _push(rank)

    while any(job_queues) or waiting:
        if not heap:
            raise RuntimeError(
                "interleaved sync scheduler deadlock: "
                f"{[q[0].label if q else None for q in job_queues]}"
            )
        _, rank, token = heapq.heappop(heap)
        if token != ver[rank]:
            continue
        if not job_queues[rank]:
            continue
        op = job_queues[rank][0]
        if op.kind in ("F", "B"):
            start = local_t[rank]
            end = start + op.dur
            _record(rank, op, start, end)
            local_t[rank] = end
            job_queues[rank].pop(0)
            _push(rank)
            continue

        if op.kind != "comm":
            raise RuntimeError(
                f"unknown op kind in perf interleaved scheduler: {op.kind}"
            )

        op.posted = True
        if op.start_t is None:
            op.start_t = local_t[rank]
        submit_t = local_t[rank]
        local_cursor = submit_t
        op.max_end = max(op.max_end, submit_t)
        op.wait_gid = None

        for sub_op in op.bundle_ops:
            if sub_op.done:
                continue
            if sub_op.ready_t is None:
                # A blocking batched p2p call issues all non-None ops
                # together, so every sub-op in the bundle shares the same
                # local submission timestamp.
                sub_op.ready_t = submit_t

            waiter = waiting.get(sub_op.gid)
            if waiter is None:
                waiting[sub_op.gid] = (rank, op, sub_op)
                if op.wait_gid is None:
                    op.wait_gid = sub_op.gid
                continue

            peer_rank, peer_step, peer_sub_op = waiter
            if peer_rank == rank:
                if peer_step is not op or peer_sub_op is not sub_op:
                    raise RuntimeError(f"duplicate waiting rank for gid {sub_op.gid}")
                if op.wait_gid is None:
                    op.wait_gid = sub_op.gid
                continue
            if peer_sub_op.kind == sub_op.kind:
                raise RuntimeError(
                    f"same-kind rendezvous for gid {sub_op.gid}: "
                    f"{peer_sub_op.kind}"
                )
            waiting.pop(sub_op.gid, None)

            end = max(sub_op.ready_t, peer_sub_op.ready_t) + max(
                sub_op.dur,
                peer_sub_op.dur,
            )
            _record(rank, sub_op, sub_op.ready_t, end)
            _record(peer_rank, peer_sub_op, peer_sub_op.ready_t, end)
            sub_op.done = True
            peer_sub_op.done = True
            local_cursor = max(local_cursor, end)
            op.max_end = max(op.max_end, end)
            local_t[peer_rank] = max(local_t[peer_rank], end)
            peer_step.max_end = max(peer_step.max_end, end)

            if (
                peer_step.wait_gid == sub_op.gid
                and job_queues[peer_rank]
                and job_queues[peer_rank][0] is peer_step
            ):
                _push(peer_rank)

        local_t[rank] = max(local_t[rank], local_cursor)

        op.remaining = sum(0 if sub_op.done else 1 for sub_op in op.bundle_ops)

        if op.remaining == 0:
            local_t[rank] = max(local_t[rank], op.max_end)
            job_queues[rank].pop(0)
            _push(rank)

    max_time = max(local_t) if local_t else 0.0
    return max_time, schedules


def calculate_simple_1f1b_bubble_schedule(pp, mbc, forward_times, backward_times):
    schedules = [[] for _ in range(pp)]
    fwd_ready = [[0] for _ in range(pp)]
    bwd_ready = [[0] for _ in range(pp)]

    for step in range(mbc):
        for rank in range(pp):
            warmup_step = pp - 1 - rank
            current_time = schedules[rank][-1]["end"] if schedules[rank] else 0
            prev_fwd = fwd_ready[rank - 1][-1] if rank > 0 else 0
            start_time = max(current_time, prev_fwd)
            duration = forward_times[rank]
            schedules[rank].append(
                {
                    "kind": "F",
                    "mb": len(fwd_ready[rank]),
                    "start": start_time,
                    "duration": duration,
                    "end": start_time + duration,
                    "label": "fwd_compute",
                }
            )
            fwd_ready[rank].append(start_time + duration)

            if step < warmup_step:
                continue

            current_time = schedules[rank][-1]["end"]
            next_bwd = bwd_ready[rank + 1][-1] if rank < pp - 1 else 0
            start_time = max(current_time, next_bwd)
            duration = backward_times[rank]
            schedules[rank].append(
                {
                    "kind": "B",
                    "mb": len(bwd_ready[rank]),
                    "start": start_time,
                    "duration": duration,
                    "end": start_time + duration,
                    "label": "bwd_compute",
                }
            )
            bwd_ready[rank].append(start_time + duration)

    for step in range(pp - 1, -1, -1):
        for rank in range(step):
            current_time = schedules[rank][-1]["end"]
            next_bwd = bwd_ready[rank + 1][-1] if rank < pp - 1 else 0
            start_time = max(current_time, next_bwd)
            duration = backward_times[rank]
            schedules[rank].append(
                {
                    "kind": "B",
                    "mb": len(bwd_ready[rank]),
                    "start": start_time,
                    "duration": duration,
                    "end": start_time + duration,
                    "label": "bwd_compute",
                }
            )
            bwd_ready[rank].append(start_time + duration)

    max_time = max(s[-1]["end"] for s in schedules)
    return max_time, schedules


def _append_ordered_1f1b_comm(rank, send_ops, recv_ops, out):
    ordered = send_ops + recv_ops if (rank % 2) else recv_ops + send_ops
    out.extend(ordered)


def build_1f1b_phase_op_queues(pp, mbc, stage_phases):
    op_queues = [[] for _ in range(pp)]
    for rank in range(pp):
        spec = stage_phases[rank]
        num_warmup = min(pp - rank - 1, mbc)
        num_remaining = mbc - num_warmup
        fwd_idx = 0
        bwd_idx = 0

        def _append_recv_prev_forward(idx):
            if rank > 0 and spec["fwd_recv"] > 0:
                gid = ("fwd", idx, rank - 1, rank)
                op_queues[rank].append(
                    PerfScheduleOp(
                        "recv",
                        idx,
                        gid,
                        spec["fwd_recv"],
                        "recv_prev",
                        peer=rank - 1,
                    )
                )

        def _append_send_next_forward(idx, out=None):
            if rank < pp - 1 and spec["fwd_send"] > 0:
                gid = ("fwd", idx, rank, rank + 1)
                target = op_queues[rank] if out is None else out
                target.append(
                    PerfScheduleOp(
                        "send",
                        idx,
                        gid,
                        spec["fwd_send"],
                        "send_next",
                        peer=rank + 1,
                    )
                )

        def _append_recv_next_backward(idx):
            if rank < pp - 1 and spec["bwd_recv"] > 0:
                gid = ("bwd", idx, rank + 1, rank)
                op_queues[rank].append(
                    PerfScheduleOp(
                        "recv",
                        idx,
                        gid,
                        spec["bwd_recv"],
                        "recv_next",
                        peer=rank + 1,
                    )
                )

        def _append_send_prev_backward(idx, out=None):
            if rank > 0 and spec["bwd_send"] > 0:
                gid = ("bwd", idx, rank, rank - 1)
                target = op_queues[rank] if out is None else out
                target.append(
                    PerfScheduleOp(
                        "send",
                        idx,
                        gid,
                        spec["bwd_send"],
                        "send_prev",
                        peer=rank - 1,
                    )
                )

        for _ in range(num_warmup):
            if rank != 0:
                _append_recv_prev_forward(fwd_idx)
            op_queues[rank].append(
                PerfScheduleOp(
                    "F",
                    fwd_idx,
                    None,
                    spec["fwd_compute"],
                    "fwd_compute",
                )
            )
            if rank != pp - 1:
                _append_send_next_forward(fwd_idx)
            fwd_idx += 1

        for i in range(num_remaining):
            last_iteration = i == (num_remaining - 1)
            if rank != 0 and i == 0:
                _append_recv_prev_forward(fwd_idx)
            op_queues[rank].append(
                PerfScheduleOp(
                    "F",
                    fwd_idx,
                    None,
                    spec["fwd_compute"],
                    "fwd_compute",
                )
            )
            if rank != pp - 1:
                send_ops, recv_ops = [], []
                _append_send_next_forward(fwd_idx, send_ops)
                gid = ("bwd", bwd_idx, rank + 1, rank)
                if spec["bwd_recv"] > 0:
                    recv_ops.append(
                        PerfScheduleOp(
                            "recv",
                            bwd_idx,
                            gid,
                            spec["bwd_recv"],
                            "recv_next",
                            peer=rank + 1,
                        )
                    )
                _append_ordered_1f1b_comm(rank, send_ops, recv_ops, op_queues[rank])
            fwd_idx += 1

            op_queues[rank].append(
                PerfScheduleOp(
                    "B",
                    bwd_idx,
                    None,
                    spec["bwd_compute"],
                    "bwd_compute",
                )
            )

            if last_iteration:
                if rank != 0:
                    _append_send_prev_backward(bwd_idx)
                bwd_idx += 1
            else:
                if rank != 0:
                    send_ops, recv_ops = [], []
                    _append_send_prev_backward(bwd_idx, send_ops)
                    gid = ("fwd", fwd_idx, rank - 1, rank)
                    if spec["fwd_recv"] > 0:
                        recv_ops.append(
                            PerfScheduleOp(
                                "recv",
                                fwd_idx,
                                gid,
                                spec["fwd_recv"],
                                "recv_prev",
                                peer=rank - 1,
                            )
                        )
                    _append_ordered_1f1b_comm(
                        rank,
                        send_ops,
                        recv_ops,
                        op_queues[rank],
                    )
                bwd_idx += 1

        for _ in range(num_warmup):
            if rank != pp - 1:
                _append_recv_next_backward(bwd_idx)
            op_queues[rank].append(
                PerfScheduleOp(
                    "B",
                    bwd_idx,
                    None,
                    spec["bwd_compute"],
                    "bwd_compute",
                )
            )
            if rank != 0:
                _append_send_prev_backward(bwd_idx)
            bwd_idx += 1
    return op_queues


def _record_1f1b_phase_op(schedules, rank, op, start, end):
    schedules[rank].append(
        {
            "kind": op.kind,
            "mb": op.mb,
            "start": start,
            "duration": end - start,
            "end": end,
            "label": op.label,
            "chunk_idx": op.chunk_idx,
            "virtual_idx": op.virtual_idx,
            "gid": op.gid,
        }
    )


def run_1f1b_phase_op_queues(op_queues):
    pp = len(op_queues)
    schedules = [[] for _ in range(pp)]
    local_t = [0.0] * pp

    while any(op_queues):
        progressed = False

        for rank in range(pp):
            if not op_queues[rank]:
                continue
            op = op_queues[rank][0]
            if op.kind not in ("F", "B"):
                continue
            start = local_t[rank]
            end = start + op.dur
            _record_1f1b_phase_op(schedules, rank, op, start, end)
            local_t[rank] = end
            op_queues[rank].pop(0)
            progressed = True

        matched = set()
        for rank in range(pp):
            if rank in matched or not op_queues[rank]:
                continue
            op = op_queues[rank][0]
            if op.kind not in ("send", "recv"):
                continue
            peer = op.peer
            if peer is None or peer in matched or not op_queues[peer]:
                continue
            peer_op = op_queues[peer][0]
            if peer_op.kind not in ("send", "recv"):
                continue
            if op.gid != peer_op.gid or op.kind == peer_op.kind:
                continue
            start_rank = local_t[rank]
            start_peer = local_t[peer]
            end = max(start_rank, start_peer) + max(op.dur, peer_op.dur)
            _record_1f1b_phase_op(schedules, rank, op, start_rank, end)
            _record_1f1b_phase_op(schedules, peer, peer_op, start_peer, end)
            local_t[rank] = end
            local_t[peer] = end
            op_queues[rank].pop(0)
            op_queues[peer].pop(0)
            matched.add(rank)
            matched.add(peer)
            progressed = True

        if not progressed:
            raise RuntimeError(
                "1F1B phase scheduler deadlock: "
                f"{[q[0].label if q else None for q in op_queues]}"
            )

    max_time = max(local_t) if local_t else 0.0
    return max_time, schedules


def calculate_1f1b_bubble_schedule(
    pp,
    mbc,
    forward_times,
    backward_times,
    *,
    stage_phases=None,
):
    if stage_phases is None:
        return calculate_simple_1f1b_bubble_schedule(
            pp,
            mbc,
            forward_times,
            backward_times,
        )
    return run_1f1b_phase_op_queues(
        build_1f1b_phase_op_queues(pp, mbc, stage_phases)
    )


@dataclass(frozen=True)
class ForwardRuntimeStreamSummary:
    streams: tuple[str, ...] = ()
    wait_streams: tuple[str, ...] = ()
    signal_streams: tuple[str, ...] = ()
    wait_records: tuple[dict[str, str | None], ...] = ()
    signal_records: tuple[dict[str, str | None], ...] = ()

    def to_dict(self):
        return {
            "streams": list(self.streams),
            "wait_streams": list(self.wait_streams),
            "signal_streams": list(self.signal_streams),
            "wait_records": [dict(record) for record in self.wait_records],
            "signal_records": [dict(record) for record in self.signal_records],
        }


def normalize_stream_domains(domains):
    if not domains:
        return ()
    if isinstance(domains, str):
        return (domains,)
    return tuple(str(domain) for domain in domains if domain)


def _append_unique(domains, value):
    seen = set(domains)
    for domain in normalize_stream_domains(value):
        if domain in seen:
            continue
        seen.add(domain)
        domains.append(domain)


def _ordered_unique_stream_domains(groups, key):
    domains = []
    for group in groups:
        _append_unique(domains, group.get(key))
    return tuple(domains)


def memory_access_time(system, mem_bytes, *, op_name="default"):
    return system.compute_mem_access_time(op_name, mem_bytes)


def optimizer_memory_times(system, model_info, strategy, chunk_model_infos=None):
    result = {"optim_time": 0, "optim_exposed_time": 0}
    state_weight_bytes = model_info.all_state_bytes

    zero_grad_buffer_time = memory_access_time(system, model_info.all_grad_bytes)
    l2_norm_before_reduce_time = memory_access_time(system, model_info.all_grad_bytes)
    mul_before_reduce_time = (
        memory_access_time(system, 2 * model_info.all_grad_bytes)
        if strategy.dp_size * strategy.cp_size > 1
        else 0
    )

    grads_chunk_after_reduce_time = (
        state_weight_bytes / 6
        if strategy.grad_reduce_in_bf16
        else state_weight_bytes / 3
    )
    weight_bytes = state_weight_bytes / 3
    l2_norm_after_reduce_time = memory_access_time(
        system,
        grads_chunk_after_reduce_time,
    )
    grads_clip_after_reduce_time = memory_access_time(
        system,
        2 * grads_chunk_after_reduce_time,
    )
    adam_time = memory_access_time(
        system,
        grads_chunk_after_reduce_time + 3 * state_weight_bytes,
    )
    copy_main_params_to_model_params_time = memory_access_time(
        system,
        weight_bytes + 0.5 * weight_bytes,
    )

    result["zero_grad_buffer_time"] = zero_grad_buffer_time
    result["l2_norm_before_reduce_time"] = l2_norm_before_reduce_time
    result["mul_before_reduce_time"] = mul_before_reduce_time
    result["l2_norm_after_reduce_time"] = l2_norm_after_reduce_time
    result["grads_clip_after_reduce_time"] = grads_clip_after_reduce_time
    result["copy_main_params_to_model_params_time"] = (
        copy_main_params_to_model_params_time
    )
    if getattr(strategy, "optimizer", "adam") == "muon":
        # Charges the Muon and the Adam-fallback params on their owners, so
        # the averaged adam_time is not added again.
        result["muon_step_time"], muon_detail = muon_step_time(
            system, model_info, strategy, chunk_model_infos=chunk_model_infos
        )
    else:
        result["adam_time"] = adam_time
        muon_detail = None
    optim_time = sum(result.values())
    result["optim_time"] = optim_time
    result["optim_exposed_time"] = optim_time
    if muon_detail is not None:
        result["muon_step_detail"] = muon_detail
    return result


def dp_collective_times(
    system,
    strategy,
    *,
    model_type,
    rs_comm_size,
    gather_comm_size,
    net,
    group_size,
    group_name,
    use_megatron=True,
    grad_op=None,
):
    """Gradient reduction plus post-step parameter sync of one DP group.

    ``grad_op`` set selects the LayerWise (Muon) path: DDP runs ``grad_op``
    over the whole grad buffer, and the parameters are gathered once after
    the step (``allgather_params`` on the legacy layout, the DDP buffer
    all-gather on the precomputed one).
    """
    result = {"dp_comm_time": 0, "dp_comm_exposed_time": 0}
    if grad_op is None:
        grad_op = "reduce_scatter" if strategy.zero_state >= 1 else "all_reduce"
        bucket_size = max(40000000, 1000000 * group_size) * 4
        num_reduce_bucket = (rs_comm_size - 1) // bucket_size + 1
        # Megatron's dense and expert DistributedOptimizers each sync every
        # bucket group of a MoE model.
        num_gather = (2 if model_type == "moe" and use_megatron else 1) * int(
            rs_comm_size > 0 and gather_comm_size > 0
        )
        num_gather_bucket = num_gather * ((gather_comm_size - 1) // bucket_size + 1)
        reduce_size = gather_size = bucket_size
        gather = strategy.zero_state >= 1
    else:
        # One collective over the whole buffer, none when the stage has no
        # parameters of this group (Megatron builds no bucket group for it).
        num_reduce_bucket = num_gather_bucket = num_gather = int(rs_comm_size > 0)
        reduce_size, gather_size = rs_comm_size, gather_comm_size
        gather = True

    def op_time(op_name, size):
        return distributed.collective_net_op_time(
            system,
            op_name,
            size,
            comm_num=group_size,
            net=net,
            comm_stage=group_name,
            strategy=strategy,
        )

    grad_sync_time = (
        num_reduce_bucket * op_time(grad_op, reduce_size) if num_reduce_bucket else 0
    )
    param_sync_time = (
        num_gather_bucket * op_time("all_gather", gather_size)
        if gather and num_gather_bucket
        else 0
    )
    dp_comm_time = grad_sync_time + param_sync_time
    result["grad_reduce_op"] = grad_op
    result["grad_sync_time"] = grad_sync_time
    if getattr(strategy, "local_op_grad_drop", False):
        result["local_op_grad_drop_norm_time"] = memory_access_time(
            system, rs_comm_size, op_name="local_op_grad_drop_norm"
        )
    result["param_sync_time"] = param_sync_time
    result["dp_comm_rs_size"] = rs_comm_size if group_size > 1 else 0
    result["dp_comm_ag_size"] = gather_comm_size if group_size > 1 else 0
    # Report-only: all-gathers per bucket group (already in param_sync_time).
    result["dp_comm_num_gather"] = num_gather
    result["dp_comm_time"] = dp_comm_time
    result["dp_comm_exposed_time"] = dp_comm_time
    if gather:
        result["details"] = {
            f"{grad_op}_time": grad_sync_time,
            "all_gather_time": param_sync_time,
        }
    return result


def dp_times(
    system,
    strategy,
    model_info,
    *,
    model_type,
    dtype_size,
    main_grad_element_size,
    use_megatron=True,
    embedding_grad_bytes=0,
    embedding_group_size=2,
    chunk_model_infos=None,
):
    """DP gradient and parameter sync of one pipeline stage.

    ``embedding_grad_bytes`` is the word-embedding gradient this stage
    all-reduces over the ``embedding_group_size`` stages of Megatron's
    embedding group (``_allreduce_embedding_grads``: the first stage plus
    every MTP stage or tied output layer keeping a copy of its embedding).
    ``chunk_model_infos`` are the stage's DDP model chunks (one per VPP
    chunk); the precomputed LayerWise layout and its padding are per chunk.
    """
    def grad_bytes_to_param_bytes(grad_bytes):
        grad_numel = grad_bytes / main_grad_element_size
        return grad_numel * dtype_size

    layer_wise = uses_layer_wise_sharding(strategy)
    legacy = layer_wise and not strategy.use_layer_wise_param_layout
    # The precomputed layout reduce-scatters and gathers its padded buffers.
    layout = precomputed_layout_memory_for_chunks(chunk_model_infos or [model_info], strategy)
    dense_grad_bytes = model_info.dense_grad_bytes
    moe_grad_bytes = model_info.moe_grad_bytes
    if layout is not None:
        dense_grad_bytes += layout["dense_grad_padding_bytes"]
        moe_grad_bytes += layout["expert_grad_padding_bytes"]
    adam_groups = []
    if getattr(strategy, 'adam_param_distopt', False):
        adam_groups = [g for g in layout['groups'] if g['raw_numel']]
        dense_grad_bytes -= sum(g['padded_numel'] for g in adam_groups) * main_grad_element_size
    if legacy:
        dense_op = "all_reduce"
        moe_op = "all_reduce"
        if getattr(strategy, "expert_dist_opt", False):
            validate_expert_dist_opt_owners(chunk_model_infos or [model_info], strategy)
            moe_op = "reduce_scatter"
    else:
        dense_op = moe_op = "reduce_scatter" if layer_wise else None
    dense_dp_result = dp_collective_times(
        system,
        strategy,
        model_type=model_type,
        rs_comm_size=dense_grad_bytes,
        gather_comm_size=grad_bytes_to_param_bytes(dense_grad_bytes),
        net=strategy.dp_net,
        group_size=strategy.dp_size * strategy.cp_size,
        group_name="dp_cp",
        use_megatron=use_megatron,
        grad_op=dense_op,
    )
    moe_dp_result = dp_collective_times(
        system,
        strategy,
        model_type=model_type,
        rs_comm_size=moe_grad_bytes,
        gather_comm_size=grad_bytes_to_param_bytes(moe_grad_bytes),
        net=strategy.edp_net,
        group_size=strategy.edp_size,
        group_name="edp",
        use_megatron=use_megatron,
        grad_op=moe_op,
    )
    adam_results = [
        dict(chunk_index=group['chunk_index'], **dp_collective_times(
            system, strategy, model_type=model_type,
            rs_comm_size=group['padded_numel'] * main_grad_element_size,
            gather_comm_size=group['padded_numel'] * dtype_size,
            net=strategy.dp_net, group_size=strategy.dp_size * strategy.cp_size,
            group_name='dp_cp', use_megatron=use_megatron, grad_op='reduce_scatter',
        )) for group in adam_groups
    ]
    embedding_time = (
        distributed.collective_net_op_time(
            system,
            "all_reduce",
            embedding_grad_bytes,
            comm_num=embedding_group_size,
            net=strategy.pp_net,
            comm_stage="embedding",
            strategy=strategy,
        )
        if embedding_grad_bytes
        else 0
    )
    groups = (dense_dp_result, moe_dp_result, *adam_results)
    grad_sync_time = embedding_time + sum(
        r["grad_sync_time"] + r.get("local_op_grad_drop_norm_time", 0.0) for r in groups
    )
    param_sync_time = sum(r["param_sync_time"] for r in groups)
    result = {
        "dp_comm_exposed_time": grad_sync_time + param_sync_time,
        "grad_sync_time": grad_sync_time,
        "param_sync_time": param_sync_time,
        "embedding_grad_all_reduce_time": embedding_time,
        "dense": dense_dp_result,
        "moe": moe_dp_result,
    }
    if getattr(strategy, 'adam_param_distopt', False):
        result['adam'] = adam_results
    return result


def single_batch_phase_inputs(
    cost_info,
    *,
    pp_size,
    is_first_stage,
    is_last_stage,
    input_p2p_time,
    output_p2p_time,
    offload_exposed_wait_ms=0.0,
    offload_fwd_exposed_wait_ms=0.0,
):
    if pp_size <= 1:
        fwd_recv = fwd_send = bwd_recv = bwd_send = 0.0
    elif is_first_stage:
        fwd_recv, fwd_send = 0.0, output_p2p_time
        bwd_recv, bwd_send = output_p2p_time, 0.0
    elif is_last_stage:
        fwd_recv, fwd_send = input_p2p_time, 0.0
        bwd_recv, bwd_send = 0.0, input_p2p_time
    else:
        fwd_recv = input_p2p_time
        fwd_send = output_p2p_time
        bwd_recv = output_p2p_time
        bwd_send = input_p2p_time

    bwd_compute = (
        cost_info.bwd_compute_time
        + cost_info.bwd_net_time
        + cost_info.recompute_compute_time
        + cost_info.recompute_net_time
        + offload_exposed_wait_ms
    )

    return {
        "fwd_recv": fwd_recv,
        "fwd_compute": (cost_info.fwd_compute_time + cost_info.fwd_net_time
                        + offload_fwd_exposed_wait_ms),
        "fwd_send": fwd_send,
        "bwd_recv": bwd_recv,
        "bwd_compute": bwd_compute,
        "bwd_send": bwd_send,
    }


def phase_forward_time(phase):
    return phase["fwd_recv"] + phase["fwd_compute"] + phase["fwd_send"]


def phase_backward_time(phase):
    return phase["bwd_recv"] + phase["bwd_compute"] + phase["bwd_send"]


def phase_fwd_bwd_time(phase, *, collapse=False):
    fwd_time = phase_forward_time(phase)
    bwd_time = phase_backward_time(phase)
    if collapse:
        return fwd_time + bwd_time
    return fwd_time, bwd_time


def pp_1f1b_total_time(pp_size, micro_batch_num, stage_phases):
    max_time, _ = calculate_1f1b_bubble_schedule(
        pp_size,
        micro_batch_num,
        [phase_forward_time(phase) for phase in stage_phases],
        [phase_backward_time(phase) for phase in stage_phases],
        stage_phases=stage_phases,
    )
    return max_time


def dp_optim_exposed_time(dp_result, optim_result):
    return dp_result["dp_comm_exposed_time"] + optim_result["optim_exposed_time"]


def stage_duration_times(pp_time_with_straggler, dp_optim_times):
    return [pp_time_with_straggler + time for time in dp_optim_times]


def chunk_time_summary(
    *,
    key,
    chunk_time,
    duration_time,
    dp_optim_time,
    pp_time_without_straggler,
    pp_time_with_straggler,
    micro_batch_num,
    straggle_ratio,
):
    return {
        key: {
            "duration_time(chunk_timexmbc+dp_optim+bubble)": duration_time,
            "chunk_time(fwd+bwd)": chunk_time,
            "dp_and_optim_time": dp_optim_time,
            "bubble_time": pp_time_without_straggler
            - micro_batch_num * chunk_time,
            "straggler_time": pp_time_with_straggler
            * (straggle_ratio - 1)
            / straggle_ratio,
        }
    }


def throughput_metrics(
    *,
    all_tokens_per_iter,
    duration_time_per_iter,
    world_size,
    theory_flops_per_token,
    accelerator_tflops,
):
    duration_s = duration_time_per_iter / 1000
    theory_flops = theory_flops_per_token * all_tokens_per_iter // world_size
    throughput_per_accelerator = (
        all_tokens_per_iter / duration_s / world_size
    )
    tflops = theory_flops / duration_s / 1e12
    tflops_per_token = theory_flops_per_token / duration_s / 1e12
    mfu = tflops / accelerator_tflops
    return {
        "duration_time_per_iter": duration_time_per_iter,
        "throughput_per_accelerator": throughput_per_accelerator,
        "throughput per GPU (TFLOP/s/GPU)": tflops,
        "throughput per GPU per token (TFLOP/s/GPU/token)": tflops_per_token,
        "mfu_6nd_with_attn": mfu,
        "mfu": mfu,
        "theory_flops": theory_flops,
    }


def _format_billion_numel(numel):
    return f"{numel / 1e9:.2f}B"


def parameter_numel_summary(
    *,
    dense_param_numel,
    moe_param_numel,
    model_type,
    topk=None,
    expert_num=None,
):
    all_param_numel = dense_param_numel + moe_param_numel
    param_numel_info = {
        "dense": _format_billion_numel(dense_param_numel),
        "moe": _format_billion_numel(moe_param_numel),
        "all": _format_billion_numel(all_param_numel),
    }

    if model_type == "moe":
        activations_param_numel = dense_param_numel + moe_param_numel * (
            topk / expert_num
        )
        activations_ratio = activations_param_numel / all_param_numel
        param_numel_info.update(
            {
                "activations": _format_billion_numel(activations_param_numel),
                "activations_ratio": f"{activations_ratio * 100:.2f}%",
            }
        )
    else:
        param_numel_info.update(
            {
                "activations": param_numel_info["all"],
                "activations_ratio": f"{100:.2f}%",
            }
        )

    return {
        "moe_param_numel": _format_billion_numel(moe_param_numel),
        "param_numel_info": param_numel_info,
    }


def summarize_forward_runtime_streams(records) -> ForwardRuntimeStreamSummary:
    streams = []
    wait_streams = []
    signal_streams = []
    wait_records = []
    signal_records = []

    for record in records or ():
        stream = getattr(record, "stream", None)
        kind = getattr(record, "kind", None)
        name = getattr(record, "name", None)
        _append_unique(streams, stream)
        if kind in ("wait_stream", "wait_event"):
            wait_stream = getattr(record, "wait_stream", None)
            _append_unique(wait_streams, wait_stream)
            wait_records.append(
                {
                    "kind": kind,
                    "name": name,
                    "stream": stream,
                    "wait_stream": wait_stream,
                }
            )
        elif kind == "event_record":
            signal_stream = getattr(record, "signal_stream", None)
            _append_unique(signal_streams, signal_stream)
            signal_records.append(
                {
                    "kind": kind,
                    "name": name,
                    "stream": stream,
                    "signal_stream": signal_stream,
                }
            )

    return ForwardRuntimeStreamSummary(
        streams=tuple(streams),
        wait_streams=tuple(wait_streams),
        signal_streams=tuple(signal_streams),
        wait_records=tuple(wait_records),
        signal_records=tuple(signal_records),
    )
