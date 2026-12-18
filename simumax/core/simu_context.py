"""Simulator rank/thread context and event-loop scheduling."""

from collections import defaultdict, deque
from functools import lru_cache
import heapq
import json
import re

from simumax.core.config import kNetOp
from simumax.core.runtime_jobs import FwdQue
from simumax.core.simu_backends import (
    AsyncP2PState,
    CommEntry,
    P2PBackend,
    TensorCommRecord,
)

class State_Thread:
    def __init__(self):
        self.comm_order = 0
        self.overlap_schedule_records = []

class SimuThread:
    def __init__(self, rank=None):
        self.rank = rank  # Exposed so SimuSystem can manage per-rank scheduling.
        self.job = []
        self.t = defaultdict(float, {"comp": 0.0, "comm": 0.0, "off": 0.0})
        self.thread_state = State_Thread()

    def _sync_time(self):
        # Optional lane merge for legacy behavior.
        m = max(self.t.values()) if self.t else 0.0
        for lane in list(self.t.keys()):
            self.t[lane] = m

    def step(self, ctx):
        ctx.current_rank = self.rank
        progressed = False
        while self.job:
            # The optimizer queue includes DP grad/parameter synchronization;
            # perf excludes this tail from pipeline straggler inflation.
            ctx.duration_scale = (
                1.0 if getattr(self.job[0], "straggler_exempt", False)
                else ctx.straggler_ratio
            )
            if isinstance(self.job[0], FwdQue):
                ok, blk = self.job[0].step(self.t, ctx)  # Returns (ok, block_key).
                if not ok:
                    if ctx.sync_lanes:
                        self._sync_time()
                    return "BLOCKED", blk
            else:
                ok, blk = self.job[0].bwd(self.t, ctx)
                if not ok:
                    if ctx.sync_lanes:
                        self._sync_time()
                    return "BLOCKED", blk

            progressed = True

            if not self.job[0]:
                self.job.pop(0)

            if ctx.sync_lanes:
                self._sync_time()

        return ("DONE", None) if not progressed else ("PROGRESSED", None)



class SimuSystem:
    def __init__(self):
        self.threads = []  # thread must have .rank and .step()

    def simu(self, ctx):
        # ctx.backend: BarrierBackend
        # ctx.threads_by_rank: dict[int, thread]
        threads_by_rank = {th.rank: th for th in self.threads}
        ctx.threads_by_rank = threads_by_rank
        ctx.prepare_deepep_offload_schedule(self.threads)

        ver = {r: 0 for r in threads_by_rank}
        blocked = set()
        heap = []
        blocked_on = {}
        def cur_time(r):
            th = threads_by_rank[r]
            if ctx.sync_lanes:
                return max(th.t.values()) if th.t else 0.0
            # Overlap mode: schedule rank as soon as one lane can make progress.
            active = [
                t for lane, t in th.t.items()
                if lane != "off" and not str(lane).startswith("offload_")
            ]
            return min(active) if active else 0.0

        def push(r):
            ver[r] += 1
            heapq.heappush(heap, (cur_time(r), r, ver[r]))

        for r in threads_by_rank:
            push(r)

        done = set()
        while len(done) < len(threads_by_rank):
            if not heap:
                print("DEADLOCK: heap empty")
                print("done", len(done), "blocked", len(blocked), "total", len(threads_by_rank))
                # Print ranks that have not finished yet.
                alive = [r for r in threads_by_rank if r not in done]
                print("alive ranks:", alive[:50], "..." if len(alive) > 50 else "")
                print("blocked_on sample:", list(blocked_on.items())[:20])
                blocked_gids = [key[1] for key in blocked_on.values() if isinstance(key, tuple) and len(key) > 1 and key[0] == "async_wait"]
                if blocked_gids:
                    async_meta = {}
                    for gid in blocked_gids[:12]:
                        state = ctx.get_async_state(gid)
                        async_meta[gid] = {
                            "send": state.send_meta,
                            "recv": state.recv_meta,
                            "send_rank": state.send_rank,
                            "recv_rank": state.recv_rank,
                            "send_post": state.send_post_t,
                            "recv_post": state.recv_post_t,
                        }
                    print("blocked async meta:", async_meta)
                if hasattr(ctx, "rank_comm_queue"):
                    queue_state = {}
                    for rr, q in ctx.rank_comm_queue.items():
                        if q:
                            queue_state[rr] = list(q)[:6]
                    print("rank_comm_queue sample:", dict(list(queue_state.items())[:20]))
                if hasattr(ctx, "comm_entries"):
                    sample_entries = {}
                    for rr, q in getattr(ctx, "rank_comm_queue", {}).items():
                        if q:
                            eid = q[0]
                            sample_entries[rr] = ctx.comm_entries.get(eid)
                    print("head comm entries:", sample_entries)
                if hasattr(ctx, "pending_async_posts"):
                    print("pending_async_posts:", ctx.pending_async_posts[:20])
                if hasattr(ctx, "async_states"):
                    async_state_sample = {}
                    for i, (gid, state) in enumerate(ctx.async_states.items()):
                        async_state_sample[gid] = {
                            "ready_t": state.ready_t,
                            "send_rank": state.send_rank,
                            "recv_rank": state.recv_rank,
                            "send_post_t": state.send_post_t,
                            "recv_post_t": state.recv_post_t,
                            "send_eid": state.send_eid,
                            "recv_eid": state.recv_eid,
                            "pair_logged": state.pair_logged,
                        }
                        if i >= 19:
                            break
                    print("async_states sample:", async_state_sample)
                # Print unfinished gids still tracked by the barrier backend.
                print("pending barriers:", len(ctx.backend.st))
                # Print a few concrete gids with expected/arrived counts.
                for i, (gid, s) in enumerate(ctx.backend.st.items()):
                    # if i >= 10: break
                    print(gid, "arrived", s["arrived"], "expected", s["expected"], "waiters_sample", s["waiters"][:8])
                raise RuntimeError("deadlock")

            t, r, v = heapq.heappop(heap)
            if v != ver[r]:
                continue
            if r in blocked or r in done:
                continue

            status, key = threads_by_rank[r].step(ctx)  # run-until-block
            ctx.pump_comm_queue()
            if status == "BLOCKED":
                blocked_on[r] = key

            # Handle completions triggered by this step via pending_completions.
            while ctx.pending_completions:
                gid, waiters, end_t, stream = ctx.pending_completions.pop()
                for w in waiters:
                    th = threads_by_rank[w]
                    # Blocking collectives are synchronous at rank level:
                    # once completed, both compute and comm lanes should observe end_t.
                    th.t["comm"] = max(th.t["comm"], end_t)
                    th.t["comp"] = max(th.t["comp"], end_t)
                    if stream not in ("comm", "comp"):
                        th.t[stream] = max(th.t[stream], end_t)

                    # Only unblock ranks that are actually waiting on this gid.
                    if blocked_on.get(w) == ("barrier", gid):
                        del blocked_on[w]
                        push(w)
            while ctx.pending_comm_entry_completions:
                eid = ctx.pending_comm_entry_completions.pop()
                to_unblock = [w for w, wait_key in list(blocked_on.items()) if wait_key == ("comm_entry", eid)]
                for w in to_unblock:
                    del blocked_on[w]
                    push(w)
            ctx.flush_async_pair_logs()
            while ctx.pending_async_posts:
                gid = ctx.pop_async_post_unblock()
                to_unblock = [w for w, key in list(blocked_on.items()) if key in (("async_recv", gid), ("async_wait", gid))]
                for w in to_unblock:
                    del blocked_on[w]
                    push(w)

            if status == "DONE":
                done.add(r)
                continue
            if status == "BLOCKED":
                if isinstance(key, tuple) and key and key[0] in ("yield", "yield_done", "yield_keep"):
                    blocked_on.pop(r, None)
                    push(r)
                    continue
                continue

            # PROGRESSED
            push(r)



        # Iteration end is the latest completed lane across all ranks.
        end_t = 0.0
        for th in threads_by_rank.values():
            if th.t:
                end_t = max(end_t, max(th.t.values()))
        print(f'end in {end_t}')
        return end_t

class SimuContext:
    def __init__(
        self,
        backend,
        merge_lanes=True,
        log_path='./tmp/log.log',
        sync_lanes=False,
        buffer_logs=True,
        straggler_ratio=1.0,
        *,
        record_logs=True,
    ):
        self.backend = backend
        self.p2p_backend = P2PBackend()
        self.pending_completions = []  # list[(waiters, end_t, stream)]
        self.pending_comm_entry_completions = []  # list[eid]
        self.pending_async_finalizations = []  # list[gid], LIFO for compatibility
        self.pending_async_posts = []  # list[gid], LIFO for compatibility
        self.pending_async_slot_releases = []  # legacy, unused in single-stream async p2p
        self.async_states = {}  # gid -> AsyncP2PState
        self.host_issue_seq = 0
        self.comm_entry_seq = 0
        self.comm_entries = {}  # eid -> entry dict
        self.tensor_comm_records = []
        self.tensor_comm_records_by_eid = {}
        self.rank_comm_queue = {}  # rank -> deque[eid]
        self.rank_comm_tail = {}  # rank -> end_t of last completed comm entry
        self.offload_groups_by_rank = defaultdict(list)
        self.offload_group_state = {}
        self.wgrad_offload_order = {}
        self.wgrad_offload_keys = set()
        self.wgrad_offload_by_token = {}
        # F and B use separate module clones in VPP. Operand identity belongs
        # to the execution context, not to either clone or memory tracking.
        self.gemm_backward_operands = {}
        self.offload_backward_order = defaultdict(list)
        self.offload_standard_backward_order = {}
        self._offload_standard_group_names = {}
        self._offload_standard_first_chunks = {}
        self._offload_standard_started_chunks = set()
        self._deepep_groups_by_layer = defaultdict(dict)
        self.offload_completed_chunks = set()
        self.offload_h2d_tail = defaultdict(float)
        self.pending_module_offload_d2h_by_rank = defaultdict(list)
        self.offload_memory_events = []
        self.threads_by_rank = None
        self.merge_lanes = merge_lanes
        self.sync_lanes = sync_lanes
        self.log_path = log_path
        self.buffer_logs = buffer_logs
        self.record_logs = record_logs
        self.log_lines = [] if buffer_logs else None
        self.current_rank = None
        self.memory_tracker = None
        self.straggler_ratio = straggler_ratio
        self.duration_scale = straggler_ratio
        from simumax.core.gemm_backward import DeferredWgradScheduler

        self.deferred_wgrads = DeferredWgradScheduler()
        self.pp_overlap_wgrads = DeferredWgradScheduler()
        self.zbh1_execution = defaultdict(list)
        self.zbh1_backward_done = set()

    def record_zbh1_action(self, action, start, end):
        rank = self.current_rank
        identity = rank, action.microbatch, action.chunk
        if action.kind == 'B':
            if identity in self.zbh1_backward_done:
                raise RuntimeError(f'duplicate ZB-H1 backward: {identity}')
            self.zbh1_backward_done.add(identity)
        if action.kind == 'W' and identity not in self.zbh1_backward_done:
            raise RuntimeError(f'ZB-H1 W before backward completion: {identity}')
        self.zbh1_execution[f'rank{rank}'].append(dict(
            kind=action.kind, microbatch=action.microbatch, chunk=action.chunk,
            drain=action.drain, start_ms=start, end_ms=end))

    def scale_duration(self, duration_ms):
        """Scale work once at issue time; dependency waits follow actual lanes."""
        return duration_ms * self.duration_scale

    def emit_log(self, line):
        if not self.record_logs:
            return
        if self.buffer_logs:
            self.log_lines.append(line)
            return
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def emit_logs(self, lines):
        if not self.record_logs:
            return
        if not lines:
            return
        if self.buffer_logs:
            self.log_lines.extend(lines)
            return
        with open(self.log_path, "a") as f:
            for line in lines:
                f.write(line + "\n")

    @staticmethod
    def comm_lane_key(rank, stream):
        return (rank, stream)

    def get_async_state(self, gid):
        state = self.async_states.get(gid)
        if state is None:
            state = AsyncP2PState(gid=gid)
            self.async_states[gid] = state
        return state

    @staticmethod
    def p2p_channel(op_id):
        if "-backward-" in op_id:
            return "backward"
        return "forward"

    def register_async_send(
        self,
        *,
        gid,
        rank,
        post_t,
        cost,
        order,
        call_stk,
        log_id,
    ):
        state = self.get_async_state(gid)
        state.cost = cost
        state.send_rank = rank
        state.send_post_t = post_t
        state.send_post_order = order
        state.send_meta = {"call_stk": call_stk, "id": log_id}

    def register_async_recv(
        self,
        *,
        gid,
        rank,
        post_t,
        cost,
        order,
        call_stk,
        log_id,
    ):
        state = self.get_async_state(gid)
        state.cost = cost
        state.recv_rank = rank
        state.recv_post_t = post_t
        state.recv_post_order = order
        state.recv_meta = {"call_stk": call_stk, "id": log_id}

    def post_async_send_entry(
        self,
        *,
        gid,
        rank,
        post_t,
        cost,
        stream,
        mode,
        call_stk,
        log_id,
    ):
        order = self.next_issue_seq()
        self.register_async_send(
            gid=gid,
            rank=rank,
            post_t=post_t,
            cost=cost,
            order=order,
            call_stk=call_stk,
            log_id=log_id,
        )
        eid = self.issue_comm_entry(
            rank=rank,
            gid=gid,
            cost=cost,
            issue_t=post_t,
            stream=stream,
            mode=mode,
            backend_kind="p2p",
            expected=2,
            log_call_stk=call_stk,
            log_id=log_id,
            meta={"post_order": order, "post_ts": post_t},
        )
        self.attach_async_send_eid(gid, eid)
        self.pump_comm_queue()
        return eid

    def post_async_recv_entry(
        self,
        *,
        gid,
        rank,
        post_t,
        cost,
        stream,
        mode,
        call_stk,
        log_id,
    ):
        order = self.next_issue_seq()
        self.register_async_recv(
            gid=gid,
            rank=rank,
            post_t=post_t,
            cost=cost,
            order=order,
            call_stk=call_stk,
            log_id=log_id,
        )
        eid = self.issue_comm_entry(
            rank=rank,
            gid=gid,
            cost=cost,
            issue_t=post_t,
            stream=stream,
            mode=mode,
            backend_kind="p2p",
            expected=2,
            log_call_stk=call_stk,
            log_id=log_id,
            meta={"post_order": order, "post_ts": post_t},
        )
        self.attach_async_recv_eid(gid, eid)
        self.pump_comm_queue()
        return eid

    def attach_async_send_eid(self, gid, eid):
        state = self.get_async_state(gid)
        state.send_eid = eid
        if state.send_meta is not None:
            state.send_meta["eid"] = eid

    def attach_async_recv_eid(self, gid, eid):
        state = self.get_async_state(gid)
        state.recv_eid = eid
        if state.recv_meta is not None:
            state.recv_meta["eid"] = eid

    def get_async_send_eid(self, gid):
        state = self.get_async_state(gid)
        if state.send_eid is not None:
            return state.send_eid
        return state.send_meta.get("eid")

    def get_async_recv_eid(self, gid):
        state = self.get_async_state(gid)
        if state.recv_eid is not None:
            return state.recv_eid
        return state.recv_meta.get("eid")

    def has_async_posted_send(self, gid):
        return self.get_async_state(gid).send_post_t is not None

    def has_async_posted_recv(self, gid):
        return self.get_async_state(gid).recv_post_t is not None

    def set_async_ready_t(self, gid, ready_t):
        state = self.get_async_state(gid)
        state.ready_t = ready_t

    def get_async_ready_t(self, gid):
        return self.get_async_state(gid).ready_t

    def queue_async_post_unblock(self, gid):
        state = self.get_async_state(gid)
        if state.post_unblock_enqueued:
            return
        self.pending_async_posts.append(gid)
        state.post_unblock_enqueued = True

    def pop_async_post_unblock(self):
        gid = self.pending_async_posts.pop()
        self.get_async_state(gid).post_unblock_enqueued = False
        return gid

    def queue_async_finalize(self, gid):
        state = self.get_async_state(gid)
        if state.finalize_enqueued:
            return
        self.pending_async_finalizations.append(gid)
        state.finalize_enqueued = True

    def pop_async_finalize(self):
        gid = self.pending_async_finalizations.pop()
        self.get_async_state(gid).finalize_enqueued = False
        return gid

    def flush_async_pair_logs(self):
        while self.pending_async_finalizations:
            gid = self.pop_async_finalize()
            self.emit_async_pair_logs(gid)

    def next_issue_seq(self):
        seq = self.host_issue_seq
        self.host_issue_seq += 1
        return seq

    def next_comm_entry_seq(self):
        seq = self.comm_entry_seq
        self.comm_entry_seq += 1
        return seq

    @staticmethod
    def _infer_comm_primitive(gid, log_id, meta):
        if meta and meta.get("comm_op"):
            return meta["comm_op"]
        candidates = []
        if log_id is not None:
            candidates.append(str(log_id))
        if gid:
            candidates.append(str(gid[-1]))
        for candidate in candidates:
            for op_name in kNetOp:
                if candidate.startswith(op_name):
                    return op_name
        return "comm"

    @staticmethod
    def _comm_phase(gid, meta):
        if meta and meta.get("phase"):
            return meta["phase"]
        if gid:
            return str(gid[0])
        return None

    def _record_tensor_comm_entry(self, entry):
        meta = dict(entry.meta or {})
        record = TensorCommRecord(
            eid=entry.eid,
            rank=entry.rank,
            gid=entry.gid,
            primitive=self._infer_comm_primitive(entry.gid, entry.log_id, meta),
            group_size=meta.get("group_size", entry.expected),
            tensor_shape=tuple(meta.get("tensor_shape", ())),
            tensor_dtype=meta.get("tensor_dtype"),
            phase=self._comm_phase(entry.gid, meta),
            stream=entry.stream,
            mode=entry.mode,
            backend_kind=entry.backend_kind,
            net=meta.get("net"),
            issue_t=entry.issue_t,
            schedule_id=meta.get("schedule_id") or meta.get("module_overlap_event"),
            log_id=entry.log_id,
            meta=meta,
        )
        self.tensor_comm_records.append(record)
        self.tensor_comm_records_by_eid[entry.eid] = record
        return record

    def tensor_comm_record_summary(self):
        summary = {}
        for record in self.tensor_comm_records:
            item = summary.setdefault(
                record.primitive,
                {
                    "count": 0,
                    "group_sizes": set(),
                    "modes": set(),
                    "backend_kinds": set(),
                },
            )
            item["count"] += 1
            if record.group_size is not None:
                item["group_sizes"].add(record.group_size)
            item["modes"].add(record.mode)
            item["backend_kinds"].add(record.backend_kind)
        return {
            primitive: {
                "count": item["count"],
                "group_sizes": sorted(item["group_sizes"]),
                "modes": sorted(item["modes"]),
                "backend_kinds": sorted(item["backend_kinds"]),
            }
            for primitive, item in summary.items()
        }

    def issue_comm_entry(
        self,
        *,
        rank,
        gid,
        cost,
        issue_t,
        stream,
        mode,
        backend_kind,
        expected=None,
        log_call_stk=None,
        log_id=None,
        meta=None,
    ):
        eid = self.next_comm_entry_seq()
        entry = {
            "eid": eid,
            "rank": rank,
            "gid": gid,
            "cost": self.scale_duration(cost),
            "issue_t": issue_t,
            "stream": stream,
            "mode": mode,
            "backend_kind": backend_kind,
            "expected": expected,
            "log_call_stk": log_call_stk,
            "log_id": log_id,
            "meta": meta or {},
        }
        self.comm_entries[eid] = CommEntry(**entry)
        self._record_tensor_comm_entry(self.comm_entries[eid])
        lane_key = self.comm_lane_key(rank, stream)
        self.rank_comm_queue.setdefault(lane_key, deque()).append(eid)
        return eid

    def get_entry(self, eid):
        return self.comm_entries.get(eid)

    def entry_done(self, eid):
        entry = self.comm_entries.get(eid)
        return bool(entry) and entry.status == "done"

    def get_entry_end(self, eid):
        entry = self.comm_entries.get(eid)
        return None if entry is None else entry.end_t

    def get_rank_comm_tail(self, rank, stream):
        return self.rank_comm_tail.get(self.comm_lane_key(rank, stream), 0.0)

    def register_module_offload_group(
        self,
        *,
        rank,
        group_key,
        d2h_end_t,
        h2d_cost,
        h2d_call_stk,
        h2d_log_id,
        release_request_t=None,
        phase="bwd",
        metadata=None,
        source_cache_token_key=None,
        source_cache_size_bytes=None,
    ):
        # Store the scaled reload cost now, including for deferred/prefetched
        # copies. The context may be stepping another phase at launch time.
        h2d_cost = self.scale_duration(h2d_cost)
        key = (rank, group_key)
        operands = self.gemm_backward_operands.get((rank, source_cache_token_key))
        if operands is not None and operands.deferred:
            if operands.consumed:
                raise RuntimeError(f'FC1 offload producer registered after consumption: {rank}, {group_key}')
            if operands.offload_group_key not in (None, group_key):
                raise RuntimeError(f'FC1 input has conflicting offload producers: {rank}, {source_cache_token_key}')
            operands.offload_group_key = group_key
        if key in self.offload_group_state:
            state = self.offload_group_state[key]
            old_d2h_end_t = state.get("d2h_end_t")
            if d2h_end_t is not None:
                state["d2h_end_t"] = max(old_d2h_end_t or 0.0, d2h_end_t)
                state["h2d_cost"] = h2d_cost
                state["h2d_call_stk"] = h2d_call_stk
                state["h2d_log_id"] = h2d_log_id
                state["phase"] = phase
                state["metadata"] = metadata or {}
                state["source_cache_token_key"] = source_cache_token_key
                state["source_cache_size_bytes"] = source_cache_size_bytes
                state.setdefault("fwd_ready_t", release_request_t)
                if old_d2h_end_t is None and int((metadata or {}).get("offload_bytes") or 0) > 0:
                    self._append_offload_release_event(
                        rank=rank,
                        group_key=group_key,
                        release_request_t=release_request_t,
                        offload_bytes=int((metadata or {}).get("offload_bytes") or 0),
                        source_cache_size_bytes=source_cache_size_bytes,
                    )
            return
        metadata = metadata or {}
        offload_bytes = int(metadata.get("offload_bytes") or 0)
        release_request_t = d2h_end_t if release_request_t is None else release_request_t
        self.offload_groups_by_rank[rank].append(group_key)
        self.offload_group_state[key] = {
            "rank": rank,
            "group_key": group_key,
            "d2h_end_t": d2h_end_t,
            "release_request_t": release_request_t,
            "fwd_ready_t": release_request_t,
            "offload_bytes": offload_bytes,
            "h2d_cost": h2d_cost,
            "h2d_call_stk": h2d_call_stk,
            "h2d_log_id": h2d_log_id,
            "phase": phase,
            "metadata": metadata,
            "source_cache_token_key": source_cache_token_key,
            "source_cache_size_bytes": source_cache_size_bytes,
            "reload_start_t": None,
            "reload_end_t": None,
            "reload_logged": False,
            "consumed": False,
            "offload_skipped": False,
            "skip_reason": None,
        }
        if d2h_end_t is not None and offload_bytes > 0:
            self._append_offload_release_event(
                rank=rank,
                group_key=group_key,
                release_request_t=release_request_t,
                offload_bytes=offload_bytes,
                source_cache_size_bytes=source_cache_size_bytes,
            )

    def _append_offload_release_event(
        self,
        *,
        rank,
        group_key,
        release_request_t,
        offload_bytes,
        source_cache_size_bytes,
    ):
        self.offload_memory_events.append(
            {
                "rank": f"rank{rank}",
                "group_key": group_key,
                "action": "release_request",
                "time_ms": float(release_request_t),
                "bytes": int(offload_bytes),
                "gpu_cache_bytes": int(source_cache_size_bytes or 0),
                "semantics": "group_commit_forward_reported_cache_release",
            }
        )

    @staticmethod
    def _check_time_dependency(*, dependency_name, dependency_t, event_name, event_t, group_key):
        if dependency_t is None:
            return
        if event_t + 1e-9 < dependency_t:
            raise RuntimeError(
                f"invalid offload schedule for {group_key}: {event_name} starts at "
                f"{event_t:.6f} ms before {dependency_name} is ready at "
                f"{dependency_t:.6f} ms"
            )

    def _module_offload_trace_meta(self, state, *, trigger_name=None, wait_deps=None):
        metadata = dict(state.get("metadata") or {})
        trace_meta = {
            "d2h_event": metadata.get("d2h_event"),
            "group_key": state.get("group_key"),
            "group_name": metadata.get("group_name"),
            "offload_bytes": metadata.get("offload_bytes"),
            "fc1_wgrad_consumer": self.is_wgrad_offload_group(state.get('rank'), state.get('group_key')),
        }
        if metadata.get("last_same_name_in_chunk") is not None:
            trace_meta["last_same_name_in_chunk"] = bool(
                metadata.get("last_same_name_in_chunk")
            )
        if state.get("offload_skipped"):
            trace_meta["offload_skipped"] = True
            trace_meta["skip_reason"] = state.get("skip_reason")
        if metadata.get("offload_wait_streams"):
            trace_meta["offload_wait_streams"] = list(metadata.get("offload_wait_streams") or ())
        if metadata.get("offload_signal_streams"):
            trace_meta["offload_signal_streams"] = list(metadata.get("offload_signal_streams") or ())
        if wait_deps is not None:
            trace_meta["wait_deps"] = wait_deps
        return trace_meta

    def _launch_module_offload_reload(self, rank, group_key, issue_t, trigger_name=None):
        """Launch/observe H2D for a Megatron saved-tensor hook unpack.

        This models the moment a backward consumer needs an offloaded tensor.
        It is called both by explicit ``tensor_pop`` markers and by bulk
        prefetch.  The start time must be after the matching D2H has completed;
        callers that need the tensor immediately advance ``t["comp"]`` to the
        returned ready time.
        """
        key = (rank, group_key)
        state = self.offload_group_state.get(key)
        if state is None:
            return None
        if self.is_wgrad_offload_group(rank, group_key) and trigger_name not in (
            "fc1_wgrad_prefetch", "fc1_wgrad_consumer",
        ):
            return None
        if self.is_wgrad_offload_group(rank, group_key):
            operands = self.require_gemm_operands(rank, state.get('source_cache_token_key'))
            if operands.consumed or state.get('consumed'):
                raise RuntimeError(f'FC1 H2D after input consumption: {rank}, {group_key}')
            if trigger_name == 'fc1_wgrad_prefetch' and operands.forward_ready > issue_t:
                return None
            if state.get('d2h_end_t') is not None:
                self._check_time_dependency(
                    dependency_name='FC1 forward producer', dependency_t=operands.forward_ready,
                    event_name='D2H completion', event_t=state['d2h_end_t'], group_key=group_key)
            if state.get('reload_end_t') is not None:
                if state.get('reload_start_t') is None or state.get('d2h_end_t') is None:
                    raise RuntimeError(f'FC1 reload has no matching D2H: {rank}, {group_key}')
                self._check_time_dependency(
                    dependency_name='offload D2H', dependency_t=state['d2h_end_t'],
                    event_name='H2D', event_t=state['reload_start_t'], group_key=group_key)
                self._check_time_dependency(
                    dependency_name='H2D start', dependency_t=state['reload_start_t'],
                    event_name='H2D completion', event_t=state['reload_end_t'], group_key=group_key)
        if state["reload_end_t"] is not None:
            return state["reload_end_t"]
        if state["d2h_end_t"] is None:
            return None

        is_tensor_pop = trigger_name == "tensor_pop"
        h2d_tail = self.offload_h2d_tail[rank]
        metadata = state.get("metadata") or {}
        wait_streams = tuple(metadata.get("offload_wait_streams") or ())
        signal_streams = tuple(metadata.get("offload_signal_streams") or ())
        wait_stream_tails = {
            wait_stream: self.get_rank_comm_tail(rank, wait_stream)
            for wait_stream in wait_streams
        }
        wait_stream_tail = max(wait_stream_tails.values(), default=0.0)
        start_t = max(
            issue_t,
            h2d_tail,
            state["d2h_end_t"],
            wait_stream_tail,
        )
        self._check_time_dependency(
            dependency_name="offload D2H",
            dependency_t=state["d2h_end_t"],
            event_name="H2D",
            event_t=start_t,
            group_key=group_key,
        )
        end_t = start_t + state["h2d_cost"]
        state["reload_start_t"] = start_t
        state["reload_end_t"] = end_t
        if getattr(self, "memory_tracker", None) is not None:
            self.memory_tracker.restore_offloaded_token(
                rank,
                start_t,
                group_key=group_key,
            )
        if state.get("offload_bytes", 0) > 0:
            self.offload_memory_events.append(
                {
                    "rank": f"rank{rank}",
                    "group_key": group_key,
                    "action": "restore",
                    "time_ms": float(start_t),
                    "end_time_ms": float(end_t),
                    "bytes": int(state["offload_bytes"]),
                    "gpu_cache_bytes": int(state.get("source_cache_size_bytes") or 0),
                    "reload_mode": "tensor_pop" if is_tensor_pop else "bulk_reload",
                }
            )
        self.offload_h2d_tail[rank] = end_t
        for signal_stream in signal_streams:
            self.rank_comm_tail[self.comm_lane_key(rank, signal_stream)] = end_t

        if not state["reload_logged"] and end_t > start_t:
            wait_deps = [
                {"name": "reload_trigger", "time_ms": issue_t},
                {"name": "offload_event", "time_ms": state["d2h_end_t"]},
            ]
            wait_deps.append({"name": "offload_h2d_tail", "time_ms": h2d_tail})
            for wait_stream in wait_streams:
                wait_deps.append(
                    {
                        "name": f"{wait_stream}_tail",
                        "time_ms": wait_stream_tails[wait_stream],
                    }
                )
            metadata = self._module_offload_trace_meta(
                state,
                wait_deps=wait_deps,
            )
            metadata["reload_mode"] = "tensor_pop" if is_tensor_pop else "bulk_reload"
            metadata["reload_trigger"] = trigger_name
            info = (
                f"{state['h2d_call_stk']} gid {state['h2d_log_id']} "
                f"{state['phase']} cost {end_t-start_t:.6f} "
                f"st {start_t:.6f} ed {end_t:.6f}"
                f" meta {json.dumps(metadata, sort_keys=True)}"
            )
            self.emit_log(info)
            state["reload_logged"] = True
        return end_t

    def _log_module_offload_reload_trigger(self, state, trigger_name, issue_t, call_stk=None):
        if self.is_wgrad_offload_group(state['rank'], state['group_key']) and trigger_name not in (
            'fc1_wgrad_prefetch', 'fc1_wgrad_consumer',
        ):
            return
        metadata = self._module_offload_trace_meta(state, trigger_name=trigger_name)
        trigger_call_stk = call_stk or state["h2d_call_stk"]
        info = (
            f"{trigger_call_stk}-{trigger_name} gid {trigger_name} "
            f"{state['phase']} cost 0.000000 st {issue_t:.6f} ed {issue_t:.6f}"
            f" meta {json.dumps(metadata, sort_keys=True)}"
        )
        self.emit_log(info)

    def log_module_offload_skip_marker(
        self,
        *,
        rank,
        group_key,
        call_stk,
        issue_t,
        reason,
    ):
        state = self.offload_group_state.get((rank, group_key))
        metadata = self._module_offload_trace_meta(
            state or {"group_key": group_key, "metadata": {}},
            trigger_name="offload_skipped",
            wait_deps=[{"name": "group_commit_forward", "time_ms": issue_t}],
        )
        metadata["offload_skipped"] = True
        metadata["skip_reason"] = reason
        info = (
            f"{call_stk}-offload_skipped gid offload_skipped "
            f"fwd cost 0.000000 st {issue_t:.6f} ed {issue_t:.6f}"
            f" meta {json.dumps(metadata, sort_keys=True)}"
        )
        self.emit_log(info)

    def log_module_offload_wait_marker(
        self,
        *,
        rank,
        group_key,
        call_stk,
        marker_name,
        log_id,
        phase,
        start_t,
        ready_t,
        prefetched=True,
    ):
        state = self.offload_group_state.get((rank, group_key))
        wait_ms = max(0.0, ready_t - start_t)
        metadata = self._module_offload_trace_meta(
            state or {"group_key": group_key, "metadata": {}},
            wait_deps=[
                {"name": "commit_backward", "time_ms": start_t},
                {"name": "h2d_ready", "time_ms": ready_t},
            ],
        )
        metadata["wait_ms"] = wait_ms
        metadata["prefetched"] = bool(prefetched)
        info = (
            f"{call_stk}-{marker_name} gid {log_id} "
            f"{phase} cost 0.000000 st {start_t:.6f} ed {start_t:.6f}"
            f" meta {json.dumps(metadata, sort_keys=True)}"
        )
        self.emit_log(info)

    def wait_module_offload_prefetch(self, *, rank, group_key, issue_t):
        if self.is_wgrad_offload_group(rank, group_key):
            return None
        state = self.offload_group_state.get((rank, group_key))
        if state is not None and state.get("offload_skipped"):
            self.offload_group_state[(rank, group_key)]["consumed"] = True
            return issue_t
        if state is None or state.get("reload_end_t") is None:
            return None
        self.offload_group_state[(rank, group_key)]["consumed"] = True
        return state["reload_end_t"]

    def enqueue_pending_module_offload_d2h(
        self,
        *,
        rank,
        marker,
    ):
        """Queue a Megatron offload group whose D2H waits for a later anchor."""
        self.pending_module_offload_d2h_by_rank[rank].append(
            {
                "group_name": marker.group_name,
                "group_key": marker._offload_group_key(),
                "marker": marker,
            }
        )

    def trigger_pending_module_offload_d2h(
        self,
        *,
        t,
        rank,
        group_name,
        issue_t,
        anchor_name,
        deferred=None,
    ):
        """Launch the oldest pending D2H for ``group_name`` at a forward anchor."""
        pending = self.pending_module_offload_d2h_by_rank.get(rank)
        if not pending:
            return None
        for idx, item in enumerate(pending):
            if item["group_name"] != group_name:
                continue
            if (deferred is not None and bool(getattr(
                    item["marker"], "defer_d2h_to_attention", False)) != deferred):
                continue
            item = pending.pop(idx)
            return item["marker"].launch_pending_d2h(
                t=t,
                ctx=self,
                issue_t=issue_t,
                anchor_name=anchor_name,
            )
        return None

    def cancel_pending_module_offload_d2h_for_group(self, *, rank, group_key):
        pending = self.pending_module_offload_d2h_by_rank.get(rank)
        if not pending:
            return False
        for idx, item in enumerate(pending):
            if item["group_key"] != group_key:
                continue
            state = self.offload_group_state.get((rank, group_key))
            if state is not None and state.get('d2h_end_t') is not None:
                raise RuntimeError(f'cannot cancel an already launched D2H: {rank}, {group_key}')
            pending.pop(idx)
            if state is not None:
                state["offload_cancelled"] = True
                state["consumed"] = True
            return True
        return False

    def log_module_offload_cancel_marker(
        self,
        *,
        rank,
        group_key,
        call_stk,
        trigger_name,
        issue_t,
    ):
        state = self.offload_group_state.get((rank, group_key))
        metadata = self._module_offload_trace_meta(
            state or {"group_key": group_key, "metadata": {}},
            trigger_name=trigger_name,
            wait_deps=[{"name": trigger_name, "time_ms": issue_t}],
        )
        metadata["offload_cancelled"] = True
        info = (
            f"{call_stk}-offload_cancelled gid offload_cancelled "
            f"bwd cost 0.000000 st {issue_t:.6f} ed {issue_t:.6f}"
            f" meta {json.dumps(metadata, sort_keys=True)}"
        )
        self.emit_log(info)

    def _bulk_reload_next_module_offload_group(
        self,
        *,
        rank,
        current_group_key,
        issue_t,
    ):
        """Reuse Megatron bulk-reload ordering from the current backward point."""
        has_current_chunk_reload = self._bulk_reload_previous_module_offload_group(
            rank,
            current_group_key,
            issue_t,
        )
        if has_current_chunk_reload:
            return True
        return self._pre_reload_next_backward_chunk_last_group(
            rank,
            current_group_key,
            issue_t,
        )

    def prepare_deepep_offload_schedule(self, threads):
        """Read the actual PP/VPP job order before replay mutates the queues."""
        from simumax.core.runtime_jobs import BwdStk, FwdQue, RecomputeBlockJob
        from simumax.core.simu_models import (
            ModuleOffloadGroupCommitModel, ModuleOffloadTensorPopModel,
            OffloadChunkCompleteModel,
        )
        from simumax.core.gemm_backward import SplitGemmAtom, ScheduledWgradGroup, wgrad_group_identity
        from simumax.core.simu_memory import SimuMemoryTracker

        self.wgrad_offload_order = {}
        self.wgrad_offload_keys = set()
        self.wgrad_offload_by_token = {}

        def leaves(job):
            if hasattr(job, "runtime_leaves"):
                yield from job.runtime_leaves()
            elif isinstance(job, FwdQue):
                for child in job.que:
                    yield from leaves(child)
            elif isinstance(job, BwdStk):
                for child in reversed(job.stk):
                    yield from leaves(child)
            elif isinstance(job, RecomputeBlockJob):
                yield from leaves(job.discard_output_bwd)
                yield from leaves(job.post_recompute_bwd)
                yield from leaves(job.bwd_stk)
            else:
                yield job

        for thread in threads:
            # Build the consumer order from the same explicit H1 W slots used
            # by replay. Within a slot the FC1 leaves retain backward order.
            markers = {}
            slots, atoms = [], {}
            for job in thread.job:
                if isinstance(job, ScheduledWgradGroup):
                    slots.append(job.identity)
                for leaf in leaves(job):
                    if isinstance(leaf, ModuleOffloadGroupCommitModel) and leaf.group_name == 'expert_fc1':
                        if leaf.source_cache_token_key:
                            markers[leaf.source_cache_token_key] = leaf._offload_group_key()
                    if isinstance(job, BwdStk) and isinstance(leaf, SplitGemmAtom) and leaf.deferred:
                        profile = leaf.module.build_simu_mem_profile(phase='bwd')
                        token = SimuMemoryTracker.cache_token_key(profile)
                        atoms.setdefault(wgrad_group_identity(leaf.call_stk), []).append((token, leaf))
            for entries in atoms.values():
                for token, leaf in entries:
                    leaf.wgrad_offload_key = markers.get(token)
            ordered = [markers[token] for slot in slots for token, _ in atoms.get(slot, [])
                       if token in markers]
            if len(ordered) != len(set(ordered)):
                raise RuntimeError(f'duplicate FC1 offload W consumer: rank{thread.rank}')
            self.wgrad_offload_order[thread.rank] = ordered
            self.wgrad_offload_keys.update((thread.rank, key) for key in ordered)
            self.wgrad_offload_by_token.update(
                ((thread.rank, token), key) for token, key in markers.items()
                if (thread.rank, key) in self.wgrad_offload_keys)
            standard_order = []
            standard_names = {}
            order = self.offload_backward_order[thread.rank]
            order.clear()
            # DeepEP group commits are forward-only markers in the replay job,
            # while their consumer order is exposed by backward DeepEP
            # boundaries.  Recover that order from the same BwdStk traversal
            # used by the runtime instead of retaining forward layer order.
            backward_layers = []
            for job in thread.job:
                if not isinstance(job, BwdStk) and not hasattr(job, "runtime_leaves"):
                    continue
                backward_leaves = (job.runtime_leaves(backward=True)
                                   if hasattr(job, "runtime_leaves") else leaves(job))
                for leaf in backward_leaves:
                    if isinstance(leaf, (ModuleOffloadGroupCommitModel, ModuleOffloadTensorPopModel)):
                        if not getattr(leaf, "offload_deepep_no_overlap", False):
                            key = leaf._offload_group_key()
                            standard_names[key] = leaf.group_name
                            if key not in standard_order:
                                standard_order.append(key)
                    if getattr(leaf, "position", None) != "before":
                        continue
                    if not hasattr(leaf, "call_stk") or not hasattr(leaf, "deepep_kind"):
                        continue
                    layer_key = self._deepep_layer_key(leaf.call_stk)
                    if layer_key is not None and layer_key not in backward_layers:
                        backward_layers.append(layer_key)
            self.offload_standard_backward_order[thread.rank] = standard_order
            forward_groups = []
            for job in thread.job:
                forward_leaves = (job.runtime_leaves(backward=False)
                                  if hasattr(job, "runtime_leaves") else leaves(job))
                all_groups = [leaf for leaf in forward_leaves
                              if isinstance(leaf, ModuleOffloadGroupCommitModel)]
                groups = [leaf for leaf in leaves(job)
                          if isinstance(leaf, ModuleOffloadGroupCommitModel)
                          and leaf.offload_deepep_no_overlap]
                if isinstance(job, FwdQue):
                    chunks = {self._offload_group_backward_chunk_key(g._offload_group_key())
                              for g in all_groups}
                    for chunk in chunks:
                        complete = OffloadChunkCompleteModel(thread.rank, chunk)
                        if hasattr(job, "append_forward_epilogue"):
                            job.append_forward_epilogue(complete)
                        else:
                            job.append(complete)
                    # The MUSA no-overlap runtime registers expert_fc1 at its
                    # forward group commit, but its backward consumer is the
                    # DeepEP dispatch completion.  That commit marker lives in
                    # the forward queue, so collecting only BwdStk entries
                    # drops expert_fc1 from the prefetch order and leaves its
                    # H2D to the later tensor_pop fallback (often SiLU bwd).
                forward_groups.extend(groups)
            # A group can be represented by more than one forward marker
            # (e.g. recompute). Keep the first occurrence for its layer and
            # append in the actual backward layer sequence.
            groups_by_layer = defaultdict(list)
            seen_group_keys = set()
            for group in forward_groups:
                key = group._offload_group_key()
                if key not in seen_group_keys:
                    groups_by_layer[self._deepep_layer_key(key)].append((key, group))
                    seen_group_keys.add(key)
            deepep_keys = {group._offload_group_key() for group in forward_groups}
            self.offload_standard_backward_order[thread.rank] = [
                key for key in standard_order if key not in deepep_keys
                and not self.is_wgrad_offload_group(thread.rank, key)
            ]
            self._offload_standard_group_names[thread.rank] = standard_names
            first_chunks = {}
            for key in self.offload_standard_backward_order[thread.rank]:
                first_chunks.setdefault(
                    standard_names[key], self._offload_group_backward_chunk_key(key)
                )
            self._offload_standard_first_chunks[thread.rank] = first_chunks
            for layer_key in backward_layers:
                for key, _ in groups_by_layer.pop(layer_key, []):
                    if key not in order:
                        order.append(key)
            # Preserve groups for unusual jobs without a DeepEP boundary.
            for groups in groups_by_layer.values():
                for key, _ in groups:
                    if key not in order:
                        order.append(key)

    @staticmethod
    @lru_cache(maxsize=262144)
    def _deepep_layer_key(call_stk):
        import re

        from simumax.core.offload_identity import offload_layer_scope

        text = str(call_stk)
        layer = offload_layer_scope(text)
        mb = re.search(r"microbatch(\d+)", text)
        chunk = re.search(r"chunk(\d+)", text)
        return (f"microbatch{mb.group(1)}" if mb else None,
                f"chunk{chunk.group(1)}" if chunk else None, layer) if layer else None

    def prefetch_deepep_groups(self, *, rank, kind, call_stk, issue_t):
        order = self.offload_backward_order[rank]
        layer_key = self._deepep_layer_key(call_stk)
        if layer_key is None:
            current = []
        else:
            groups_by_layer = getattr(self, "_deepep_groups_by_layer", None)
            if groups_by_layer is None:
                groups_by_layer = self._deepep_groups_by_layer = defaultdict(dict)
            current = groups_by_layer[rank].get(layer_key)
            if current is None:
                current = [
                    key for key in order if self._deepep_layer_key(key) == layer_key
                ]
                groups_by_layer[rank][layer_key] = current
        # Backward dispatch bootstrap restores all captured groups of this layer,
        # cancelling pending D2H rather than launching it in backward.
        if kind == "dispatch":
            # Megatron reverses the chunk's reload list here: the last
            # forward group (moe_act) is restored before expert_fc1.
            for key in reversed(current):
                if self.is_wgrad_offload_group(rank, key):
                    continue
                state = self.offload_group_state.get((rank, key))
                if state is None or state.get("consumed") or state.get("offload_skipped"):
                    continue
                if self.cancel_pending_module_offload_d2h_for_group(rank=rank, group_key=key):
                    self.log_module_offload_cancel_marker(rank=rank, group_key=key,
                        call_stk=call_stk, trigger_name="backward_dispatch_bootstrap", issue_t=issue_t)
                else:
                    if state.get("reload_end_t") is None:
                        self._log_module_offload_reload_trigger(state, "backward_dispatch_bootstrap", issue_t)
                    self._launch_module_offload_reload(rank, key, issue_t,
                        trigger_name="backward_dispatch_bootstrap")
        name = "expert_fc1" if kind == "dispatch" else "moe_act"
        active_chunk = self._offload_group_backward_chunk_key(current[0]) if current else None
        for key in order:
            if self.is_wgrad_offload_group(rank, key):
                continue
            state = self.offload_group_state.get((rank, key))
            chunk = self._offload_group_backward_chunk_key(key)
            # Even a future chunk with no registered groups is an ordering barrier.
            if chunk != active_chunk and (rank, chunk) not in self.offload_completed_chunks:
                return
            if (state is None or state.get("consumed") or state.get("offload_skipped")
                    or state.get("offload_cancelled") or state.get("reload_end_t") is not None
                    or state.get("d2h_end_t") is None):
                continue
            if (state.get("metadata") or {}).get("group_name") == name:
                self._log_module_offload_reload_trigger(state, f"backward_deepep_{kind}_prefetch", issue_t)
                self._launch_module_offload_reload(rank, key, issue_t,
                    trigger_name=f"backward_deepep_{kind}_prefetch")
                return

    @staticmethod
    @lru_cache(maxsize=262144)
    def _offload_group_token(group_key, marker):
        pos = str(group_key).find(marker)
        if pos < 0:
            return None
        end = pos + len(marker)
        while end < len(group_key) and group_key[end].isdigit():
            end += 1
        return group_key[pos:end]

    @classmethod
    def _offload_group_microbatch(cls, group_key):
        return cls._offload_group_token(group_key, "microbatch")

    @classmethod
    def _offload_group_backward_chunk_key(cls, group_key):
        microbatch = cls._offload_group_microbatch(group_key)
        chunk = cls._offload_group_token(group_key, "chunk")
        if chunk is None:
            return microbatch
        return (microbatch, chunk)

    @classmethod
    def _offload_group_chunk_index(cls, group_key):
        chunk = cls._offload_group_token(group_key, "chunk")
        if chunk is None:
            return None
        try:
            return int(str(chunk).replace("chunk", ""))
        except ValueError:
            return None

    def _bulk_reload_previous_module_offload_group(self, rank, current_group_key, issue_t):
        groups = self.offload_groups_by_rank.get(rank, [])
        try:
            current_idx = len(groups) - 1 - groups[::-1].index(current_group_key)
        except ValueError:
            return False
        current_chunk_key = self._offload_group_backward_chunk_key(current_group_key)
        for idx in range(current_idx - 1, -1, -1):
            candidate_key = groups[idx]
            if self.is_wgrad_offload_group(rank, candidate_key):
                continue
            if self._offload_group_backward_chunk_key(candidate_key) != current_chunk_key:
                continue
            state = self.offload_group_state.get((rank, candidate_key))
            if state is None or state.get("consumed"):
                continue
            if state.get("offload_skipped"):
                continue
            if state.get("d2h_end_t") is None:
                continue
            if state.get("reload_end_t") is not None:
                continue
            self._log_module_offload_reload_trigger(
                state,
                "bulk_reload_group",
                issue_t,
            )
            ready_t = self._launch_module_offload_reload(
                rank,
                candidate_key,
                issue_t,
                trigger_name="bulk_reload_group",
            )
            if ready_t is not None:
                return True
        return False

    def _pre_reload_next_backward_chunk_last_group(self, rank, current_group_key, issue_t):
        """Model Megatron bulk_reload()->front_backward_chunk()->pre_reload_last_layer."""
        groups = self.offload_groups_by_rank.get(rank, [])
        try:
            current_idx = len(groups) - 1 - groups[::-1].index(current_group_key)
        except ValueError:
            return None
        current_chunk_key = self._offload_group_backward_chunk_key(current_group_key)
        current_chunk_idx = self._offload_group_chunk_index(current_group_key)

        # Standard prefetch follows the actual backward queue, not the FWD
        # registration order or counts of groups registered in each VP chunk.
        order = getattr(self, "offload_standard_backward_order", {}).get(rank)
        if order and current_group_key in order:
            target_chunk = None
            for key in order[order.index(current_group_key) + 1:]:
                chunk = self._offload_group_backward_chunk_key(key)
                if chunk == current_chunk_key:
                    continue
                if target_chunk is None:
                    target_chunk = chunk
                elif chunk != target_chunk:
                    return None
                state = self.offload_group_state.get((rank, key))
                if (rank, chunk) not in self.offload_completed_chunks:
                    return None
                if state is None:
                    return None
                if (state.get("consumed") or state.get("offload_skipped")
                        or state.get("offload_cancelled") or state.get("reload_end_t") is not None):
                    continue
                if state.get("d2h_end_t") is None:
                    return None
                self._log_module_offload_reload_trigger(state, "pre_reload_last_layer", issue_t)
                return self._launch_module_offload_reload(
                    rank, key, issue_t,
                    trigger_name="pre_reload_last_layer",
                )
            return None

        def _candidate_ready_for_pre_reload(candidate_key):
            if self.is_wgrad_offload_group(rank, candidate_key):
                return False
            state = self.offload_group_state.get((rank, candidate_key))
            if state is None or state.get("consumed"):
                return False
            if state.get("offload_skipped"):
                return False
            if state.get("d2h_end_t") is None:
                return False
            if state.get("reload_end_t") is not None:
                return False
            return True

        def _last_group_in_next_chunk(candidate_iter):
            target_chunk_key = None
            target_group_key = None
            for candidate_key in candidate_iter:
                if self.is_wgrad_offload_group(rank, candidate_key):
                    continue
                state = self.offload_group_state.get((rank, candidate_key))
                if state is None or state.get("consumed"):
                    continue
                if state.get("offload_skipped"):
                    continue
                candidate_chunk_key = self._offload_group_backward_chunk_key(candidate_key)
                if target_chunk_key is None:
                    if candidate_chunk_key == current_chunk_key:
                        continue
                    target_chunk_key = candidate_chunk_key
                    if _candidate_ready_for_pre_reload(candidate_key):
                        target_group_key = candidate_key
                    continue
                if candidate_chunk_key != target_chunk_key:
                    break
                if _candidate_ready_for_pre_reload(candidate_key):
                    target_group_key = candidate_key
            return target_group_key

        target_group_key = _last_group_in_next_chunk(groups[current_idx + 1:])

        if target_group_key is None and current_chunk_idx is not None and current_chunk_idx > 0:
            # VPP backward consumes chunks in reverse virtual-chunk order.  The
            # forward/offload registration order is chunk0, chunk1, ...; after
            # finishing the last registered group of chunkN, Megatron's
            # backward queue wraps to chunkN-1 only once chunkN has caught up
            # with that lower chunk.  This mirrors the chunk-handler flush
            # behavior without materializing a separate queue.
            target_chunk_idx = current_chunk_idx - 1
            current_chunk_registered = sum(
                1
                for group_key in groups
                if self._offload_group_chunk_index(group_key) == current_chunk_idx
            )
            target_chunk_registered = sum(
                1
                for group_key in groups
                if self._offload_group_chunk_index(group_key) == target_chunk_idx
            )
            if current_chunk_registered >= target_chunk_registered:
                target_chunk_key = None
                for candidate_key in groups:
                    if self._offload_group_chunk_index(candidate_key) != target_chunk_idx:
                        continue
                    state = self.offload_group_state.get((rank, candidate_key))
                    if state is None or state.get("consumed"):
                        continue
                    if state.get("offload_skipped"):
                        continue
                    candidate_chunk_key = self._offload_group_backward_chunk_key(candidate_key)
                    if target_chunk_key is None:
                        target_chunk_key = candidate_chunk_key
                        if _candidate_ready_for_pre_reload(candidate_key):
                            target_group_key = candidate_key
                        continue
                    if candidate_chunk_key != target_chunk_key:
                        break
                    if _candidate_ready_for_pre_reload(candidate_key):
                        target_group_key = candidate_key
        if target_group_key is None:
            return None
        state = self.offload_group_state.get((rank, target_group_key))
        if (
            state is None
            or state.get("reload_end_t") is not None
            or state.get("d2h_end_t") is None
            or state.get("offload_skipped")
        ):
            return None
        self._log_module_offload_reload_trigger(
            state,
            "pre_reload_last_layer",
            issue_t,
        )
        return self._launch_module_offload_reload(
            rank,
            target_group_key,
            issue_t,
            trigger_name="pre_reload_last_layer",
        )

    def ensure_module_offload_reload(
        self,
        *,
        rank,
        group_key,
        issue_t,
        trigger_call_stk=None,
        t=None,
        trigger_name="tensor_pop",
    ):
        """Ensure the current offloaded tensor is available before reuse.

        This corresponds to the saved-tensor hook unpack/tensor-pop path in
        Megatron activation offload.  If D2H was deferred but the consumer
        arrives before the anchor, the offload is cancelled and the tensor is
        treated as still resident on GPU.
        """
        state = self.offload_group_state.get((rank, group_key))
        if self.is_wgrad_offload_group(rank, group_key) and trigger_name != 'fc1_wgrad_consumer':
            return None
        if state is not None and state.get("offload_skipped"):
            self.offload_group_state[(rank, group_key)]["consumed"] = True
            return issue_t
        if state is not None and state.get("d2h_end_t") is None and t is not None:
            if self.cancel_pending_module_offload_d2h_for_group(
                rank=rank,
                group_key=group_key,
            ):
                self.log_module_offload_cancel_marker(
                    rank=rank,
                    group_key=group_key,
                    call_stk=trigger_call_stk or state["h2d_call_stk"],
                    trigger_name=trigger_name,
                    issue_t=issue_t,
                )
                return issue_t
        if state is not None and state.get("reload_end_t") is None:
            self._log_module_offload_reload_trigger(
                state,
                trigger_name,
                issue_t,
                call_stk=trigger_call_stk,
            )
        ready_t = self._launch_module_offload_reload(
            rank,
            group_key,
            issue_t,
            trigger_name=trigger_name,
        )
        if ready_t is None:
            return None
        self.offload_group_state[(rank, group_key)]["consumed"] = True
        return ready_t

    def is_wgrad_offload_group(self, rank, group_key):
        return (rank, group_key) in getattr(self, 'wgrad_offload_keys', ())

    def require_gemm_operands(self, rank, token):
        operands = self.gemm_backward_operands.get((rank, token))
        if operands is None or operands.forward_ready is None:
            raise RuntimeError(f'GEMM has no matching forward producer: rank{rank}, {token}')
        return operands

    def prepare_fc1_wgrad_input(self, rank, profile, issue_t, t, expected_group_key=None):
        """Consume this X, then prefetch exactly the next X in W order.

        A missing/future producer is never manufactured: its consumer falls
        back to reload-and-wait. Skipped D2H groups simply remain GPU resident.
        """
        from simumax.core.simu_memory import SimuMemoryTracker

        token = SimuMemoryTracker.cache_token_key(profile)
        key = getattr(self, 'wgrad_offload_by_token', {}).get((rank, token))
        if expected_group_key is not None and key != expected_group_key:
            raise RuntimeError(f'FC1 W input mapping missing or mismatched: {rank}, {token}')
        if key is None:
            return issue_t
        state = self.offload_group_state.get((rank, key))
        if (state is None or state.get('source_cache_token_key') != token
                or state.get('fwd_ready_t') is None):
            raise RuntimeError(f'FC1 W has no matching forward producer: {rank}, {key}')
        if state.get('consumed'):
            raise RuntimeError(f'duplicate FC1 W input consumption: {rank}, {key}')
        operands = self.require_gemm_operands(rank, token)
        issue_t = max(issue_t, state['fwd_ready_t'], operands.forward_ready)
        ready = self.ensure_module_offload_reload(
            rank=rank, group_key=key, issue_t=issue_t, t=t,
            trigger_name='fc1_wgrad_consumer')
        if ready is None:
            raise RuntimeError(f'FC1 W input unavailable: {rank}, {key}')
        start = max(issue_t, ready)
        self.log_module_offload_wait_marker(
            rank=rank, group_key=key, call_stk=profile.cache_token_scope,
            marker_name='fc1_wgrad_wait', log_id='expert_fc1.fc1_wgrad_wait',
            phase='bwd', start_t=issue_t, ready_t=start,
            prefetched=not state.get('offload_skipped'))
        order = self.wgrad_offload_order[rank]
        index = order.index(key) + 1
        if index < len(order):
            next_key = order[index]
            next_state = self.offload_group_state.get((rank, next_key))
            if (next_state is not None and not next_state.get('offload_skipped')
                    and next_state.get('fwd_ready_t') is not None
                    and next_state['fwd_ready_t'] <= start
                    and next_state.get('d2h_end_t') is not None):
                if next_state.get('reload_end_t') is None:
                    self._log_module_offload_reload_trigger(next_state, 'fc1_wgrad_prefetch', start)
                self._launch_module_offload_reload(rank, next_key, start,
                                                   trigger_name='fc1_wgrad_prefetch')
        return start

    def _front_backward_module_offload_group_key(self, rank, group_name=None):
        order = self.offload_standard_backward_order.get(rank)
        if order is not None:
            # The queue is known before FWD. In VPP its first chunk may not
            # have registered any tensors yet; FWD registration is not a
            # substitute for Megatron's cached backward queue.
            names = self._offload_standard_group_names[rank]
            for key in order:
                chunk = self._offload_group_backward_chunk_key(key)
                if (rank, chunk) in self._offload_standard_started_chunks:
                    continue
                if group_name is None or names[key] == group_name:
                    return key
            return None
        # Standalone marker probes have no prepared PP schedule.
        for group_key in self.offload_groups_by_rank.get(rank, []):
            state = self.offload_group_state.get((rank, group_key))
            if state is None or state.get("consumed"):
                continue
            metadata = state.get("metadata") or {}
            if group_name is not None and metadata.get("group_name") != group_name:
                continue
            return group_key
        return None

    def start_standard_offload_backward(self, *, rank, group_key):
        """Model pop_backward_chunk at the first group-commit backward hook."""
        self._offload_standard_started_chunks.add(
            (rank, self._offload_group_backward_chunk_key(group_key))
        )

    def should_launch_module_offload_d2h(self, *, rank, group_key):
        if self.is_wgrad_offload_group(rank, group_key):
            # Bootstrap W without a copy stall. Subsequent FC1 tensors are
            # governed by W order, rather than the old B chunk frontier.
            if self.wgrad_offload_order[rank][0] == group_key:
                return False, 'first_fc1_wgrad_input'
            return True, None
        state = self.offload_group_state.get((rank, group_key))
        if state is None:
            return True, None
        metadata = state.get("metadata") or {}
        if not metadata.get("last_same_name_in_chunk"):
            return True, None
        group_name = metadata.get("group_name")
        if metadata.get("offload_deepep_no_overlap"):
            front = next((key for key in self.offload_backward_order[rank]
                          if not (self.offload_group_state.get((rank, key)) or {}).get("consumed")), None)
            if (front is not None and self._offload_group_backward_chunk_key(front)
                    == self._offload_group_backward_chunk_key(group_key)):
                return False, "front_backward_chunk_last_same_name_group"
            return True, None
        # post_warmup_callback permanently retains the last occurrence of
        # each name in its first backward chunk. Runtime lookahead below is
        # a separate rule and can also retain later F/B boundary chunks.
        first_chunk = self._offload_standard_first_chunks.get(rank, {}).get(group_name)
        if (first_chunk is not None
                and first_chunk == self._offload_group_backward_chunk_key(group_key)):
            return False, "front_backward_chunk_last_same_name_group"
        front_group_key = self._front_backward_module_offload_group_key(
            rank,
            group_name=group_name,
        )
        if (
            front_group_key is not None
            and self._offload_group_backward_chunk_key(front_group_key)
            == self._offload_group_backward_chunk_key(group_key)
        ):
            return False, "front_backward_chunk_last_same_name_group"
        return True, None

    def mark_module_offload_skipped(self, *, rank, group_key, reason):
        state = self.offload_group_state.get((rank, group_key))
        if state is None:
            return
        if state.get('d2h_end_t') is not None or state.get('reload_start_t') is not None:
            raise RuntimeError(f'cannot retain an input after offload has launched: {rank}, {group_key}')
        state["offload_skipped"] = True
        state["skip_reason"] = reason
        state["d2h_end_t"] = None
        state["reload_start_t"] = None
        state["reload_end_t"] = None

    def finish_offload_iteration(self):
        """Validate and retire iteration-local scheduling state.

        Trace and memory event history stays available for artifact export.
        Queue entries and event timestamps must not survive into a new replay.
        """
        pending = sum(len(items) for items in self.pending_module_offload_d2h_by_rank.values())
        unconsumed = [key for key, state in self.offload_group_state.items()
                      if not state.get("consumed")]
        if pending or unconsumed:
            raise RuntimeError(
                f"offload iteration incomplete: pending D2H={pending}, "
                f"unconsumed groups={unconsumed}"
            )
        unfinished_operands = [key for key, value in self.gemm_backward_operands.items()
                               if not value.consumed]
        if unfinished_operands:
            raise RuntimeError(f'iteration finished with unconsumed GEMM operands: {unfinished_operands}')
        summary = {"completed_groups": len(self.offload_group_state),
                   "pending_d2h": pending, "unconsumed_groups": len(unconsumed)}
        if self.memory_tracker is not None:
            self.memory_tracker.finish_offload_iteration()
        self.offload_completed_chunks.clear()
        self.offload_backward_order.clear()
        self.offload_standard_backward_order.clear()
        self._offload_standard_group_names.clear()
        self._offload_standard_first_chunks.clear()
        self._offload_standard_started_chunks.clear()
        self._deepep_groups_by_layer.clear()
        self.offload_group_state.clear()
        self.offload_groups_by_rank.clear()
        self.offload_h2d_tail.clear()
        self.wgrad_offload_order.clear()
        self.wgrad_offload_keys.clear()
        self.wgrad_offload_by_token.clear()
        self.gemm_backward_operands.clear()
        self.pending_module_offload_d2h_by_rank.clear()
        for key in list(self.rank_comm_tail):
            if key[1] == "deepep" or key[1].startswith(("offload_", "event:offload")):
                del self.rank_comm_tail[key]
        return summary

    def offload_memory_summary(self):
        by_rank = defaultdict(
            lambda: {
                "gpu_cache_released_bytes": 0,
                "gpu_cache_restored_bytes": 0,
                "gpu_cache_saved_bytes_peak": 0,
                "cpu_pinned_bytes_peak": 0,
                "groups": 0,
            }
        )
        live_cpu = defaultdict(int)
        live_gpu_cache_saved = defaultdict(int)
        groups_by_rank = defaultdict(set)
        timeline = []
        for idx, event in enumerate(self.offload_memory_events):
            if event["action"] == "release_request":
                timeline.append((event["time_ms"], 0, idx, event))
            elif event["action"] == "restore":
                timeline.append((event["time_ms"], 1, idx, event))
                timeline.append((event.get("end_time_ms", event["time_ms"]), 2, idx, event))
        for event_t, event_order, _, event in sorted(timeline):
            rank = event["rank"]
            groups_by_rank[rank].add(event["group_key"])
            transfer_size = int(event["bytes"])
            gpu_cache_size = int(event.get("gpu_cache_bytes", transfer_size))
            if event["action"] == "release_request":
                by_rank[rank]["gpu_cache_released_bytes"] += gpu_cache_size
                live_gpu_cache_saved[rank] += gpu_cache_size
                by_rank[rank]["gpu_cache_saved_bytes_peak"] = max(
                    by_rank[rank]["gpu_cache_saved_bytes_peak"],
                    live_gpu_cache_saved[rank],
                )
                live_cpu[rank] += transfer_size
                by_rank[rank]["cpu_pinned_bytes_peak"] = max(
                    by_rank[rank]["cpu_pinned_bytes_peak"],
                    live_cpu[rank],
                )
            elif event["action"] == "restore" and event_order == 1:
                by_rank[rank]["gpu_cache_restored_bytes"] += gpu_cache_size
                live_gpu_cache_saved[rank] = max(0, live_gpu_cache_saved[rank] - gpu_cache_size)
            elif event["action"] == "restore" and event_order == 2:
                live_cpu[rank] = max(0, live_cpu[rank] - transfer_size)
        for rank, groups in groups_by_rank.items():
            by_rank[rank]["groups"] = len(groups)
        return {
            "schema": "simumax_offload_memory_summary_v1",
            "semantics": {
                "gpu_cache_release": "group_commit.forward reports activation-cache release request",
                "gpu_cache_restore": "H2D start reports activation-cache restore pressure",
                "gpu_cache_saved_peak": "maximum outstanding released-not-restored GPU activation-cache bytes",
                "cpu_pinned_peak": "host-side offload transfer-buffer budget/debug estimate",
                "event_bytes": "bytes is transferred tensor size; gpu_cache_bytes is the modeled long-lived GPU cache size",
                "allocator_reusable_time": "not modeled",
            },
            "by_rank": {rank: dict(values) for rank, values in sorted(by_rank.items())},
            "events": list(self.offload_memory_events),
        }

    def _complete_comm_entry(self, eid, launch_t, end_t):
        entry = self.comm_entries[eid]
        rank = entry.rank
        lane_key = self.comm_lane_key(rank, entry.stream)
        queue = self.rank_comm_queue.setdefault(lane_key, deque())
        if not queue or queue[0] != eid:
            raise RuntimeError(
                f"comm queue out of order on lane {lane_key}: expected head {eid}, got {queue[0] if queue else None}"
            )
        if launch_t + 1e-9 < self.get_rank_comm_tail(rank, entry.stream):
            raise RuntimeError(
                f"comm launch regressed on lane {lane_key}: launch_t={launch_t}, "
                f"tail={self.get_rank_comm_tail(rank, entry.stream)}, gid={entry.gid}"
            )
        entry.status = "done"
        entry.launch_t = launch_t
        entry.end_t = end_t
        record = self.tensor_comm_records_by_eid.get(eid)
        if record is not None:
            record.launch_t = launch_t
            record.end_t = end_t
        queue.popleft()
        self.rank_comm_tail[lane_key] = end_t
        if self.threads_by_rank is not None and rank in self.threads_by_rank:
            self.threads_by_rank[rank].t[entry.stream] = max(self.threads_by_rank[rank].t[entry.stream], end_t)
        self.pending_comm_entry_completions.append(eid)
        self._maybe_finalize_async_ready(entry.gid)
        self._queue_async_finalize(entry.gid)
    def _maybe_finalize_async_ready(self, gid):
        state = self.get_async_state(gid)
        if state.ready_t is not None:
            return state.ready_t
        send_eid = self.get_async_send_eid(gid)
        recv_eid = self.get_async_recv_eid(gid)
        if send_eid is None or recv_eid is None:
            return None
        if not self.entry_done(send_eid) or not self.entry_done(recv_eid):
            return None
        send_entry = self.get_entry(send_eid)
        recv_entry = self.get_entry(recv_eid)
        if not send_entry or not recv_entry:
            return None
        if send_entry.end_t is None or recv_entry.end_t is None:
            return None
        ready_t = max(send_entry.end_t, recv_entry.end_t)
        self.set_async_ready_t(gid, ready_t)
        self.queue_async_post_unblock(gid)
        return ready_t

    def _queue_async_finalize(self, gid):
        state = self.get_async_state(gid)
        if state.pair_logged:
            return
        if self._maybe_finalize_async_ready(gid) is None:
            return
        self.queue_async_finalize(gid)

    def _pump_local_entry(self, eid):
        entry = self.comm_entries[eid]
        rank = entry.rank
        launch_t = max(entry.issue_t, self.get_rank_comm_tail(rank, entry.stream))
        end_t = launch_t + entry.cost
        self._complete_comm_entry(eid, launch_t, end_t)

    def _pump_rendezvous_entry(self, eid):
        entry = self.comm_entries[eid]
        rank = entry.rank
        if entry.status == "done":
            return
        if entry.status == "waiting":
            # This rank has already arrived at the rendezvous. Re-arriving the
            # same queued head would double-count the participant and can make
            # a p2p/collective appear to complete locally before its peer(s)
            # actually arrive.
            return
        ready_t = max(entry.issue_t, self.get_rank_comm_tail(rank, entry.stream))
        entry.ready_t = ready_t
        if entry.backend_kind == "p2p":
            done, waiters, end_t = self.p2p_backend.arrive(entry.gid, rank, ready_t, entry.cost)
        else:
            done, waiters, end_t = self.backend.arrive(
                entry.gid, rank, ready_t, entry.expected, entry.cost
            )
        entry.status = "waiting"
        if not done:
            return
        for waiter_rank in waiters:
            # Find the matching head on any lane for this waiting gid.
            queue = None
            waiter_eid = None
            waiter_entry = None
            for lane_key, candidate_queue in self.rank_comm_queue.items():
                if lane_key[0] != waiter_rank or not candidate_queue:
                    continue
                candidate_eid = candidate_queue[0]
                candidate_entry = self.comm_entries[candidate_eid]
                if candidate_entry.gid == entry.gid:
                    queue = candidate_queue
                    waiter_eid = candidate_eid
                    waiter_entry = candidate_entry
                    break
            if queue is None:
                raise RuntimeError(f"comm completion without queued head on rank {waiter_rank} for {entry.gid}")
            if waiter_entry.gid != entry.gid:
                raise RuntimeError(
                    f"comm completion gid mismatch on rank {waiter_rank}: head={waiter_entry.gid} done={entry.gid}"
                )
            waiter_ready_t = waiter_entry.ready_t
            if waiter_ready_t is None:
                waiter_ready_t = max(
                    waiter_entry.issue_t,
                    self.get_rank_comm_tail(waiter_rank, waiter_entry.stream),
                )
                waiter_entry.ready_t = waiter_ready_t
            launch_t = max(waiter_ready_t, end_t - waiter_entry.cost)
            self._complete_comm_entry(waiter_eid, launch_t, end_t)
        return

    def pump_comm_queue(self):
        progressed = True
        while progressed:
            progressed = False
            for lane_key in sorted(self.rank_comm_queue):
                queue = self.rank_comm_queue.get(lane_key)
                if not queue:
                    continue
                eid = queue[0]
                entry = self.comm_entries[eid]
                before_status = entry.status
                if entry.backend_kind == "local":
                    self._pump_local_entry(eid)
                else:
                    self._pump_rendezvous_entry(eid)
                if self.entry_done(eid) or self.comm_entries[eid].status != before_status:
                    progressed = True

    def ensure_async_ready(self, gid):
        state = self.get_async_state(gid)
        ready_t = self._maybe_finalize_async_ready(gid)
        if ready_t is None:
            self.pump_comm_queue()
            ready_t = self._maybe_finalize_async_ready(gid)
        return ready_t

    def emit_async_pair_logs(self, gid):
        state = self.get_async_state(gid)
        if state.pair_logged:
            return state.ready_t
        ready_t = state.ready_t
        if ready_t is None:
            return None
        send_eid = self.get_async_send_eid(gid)
        recv_eid = self.get_async_recv_eid(gid)
        send_entry = self.get_entry(send_eid)
        recv_entry = self.get_entry(recv_eid)
        if not send_entry or not recv_entry:
            return None
        if send_entry.end_t is None or recv_entry.end_t is None:
            return None
        send_meta = state.send_meta
        recv_meta = state.recv_meta
        if send_meta is not None and recv_meta is not None:
            send_post = state.send_post_t if state.send_post_t is not None else send_entry.launch_t
            recv_post = state.recv_post_t if state.recv_post_t is not None else recv_entry.launch_t
            send_order = state.send_post_order if state.send_post_order is not None else -1
            recv_order = state.recv_post_order if state.recv_post_order is not None else -1
            send_line = (
                f"{send_meta['call_stk']} gid {send_meta['id']} {gid[0]} cost {send_entry.end_t-send_entry.launch_t:.6f} "
                f"st {send_entry.launch_t:.6f} ed {send_entry.end_t:.6f} post {send_post:.6f} order {send_order}"
                f" meta {json.dumps({'stream': send_entry.stream})}"
            )
            recv_line = (
                f"{recv_meta['call_stk']} gid {recv_meta['id']} {gid[0]} cost {recv_entry.end_t-recv_entry.launch_t:.6f} "
                f"st {recv_entry.launch_t:.6f} ed {recv_entry.end_t:.6f} post {recv_post:.6f} order {recv_order}"
                f" meta {json.dumps({'stream': recv_entry.stream})}"
            )
            lines = [send_line, recv_line]
            if ready_t > recv_entry.end_t + 1e-9:
                wait_call_stk = recv_meta["call_stk"].replace("-async_recv", "-async_wait_recv")
                lines.append(
                    f"{wait_call_stk} gid {recv_meta['id']} {gid[0]} cost {ready_t-recv_entry.end_t:.6f} "
                    f"st {recv_entry.end_t:.6f} ed {ready_t:.6f} post {recv_post:.6f} order {recv_order}"
                )
            self.emit_logs(lines)
        state.pair_logged = True
        return ready_t

    def finalize_async_p2p(self, gid, stream="comm"):
        ready_t = self.ensure_async_ready(gid)
        if ready_t is None:
            return None
        return self.emit_async_pair_logs(gid)
