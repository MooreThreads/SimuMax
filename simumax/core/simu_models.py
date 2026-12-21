"""Simulator leaf models for compute, communication, streams, and offload."""

from copy import deepcopy
import json

from simumax.core.runtime import canonical_stream_name
from simumax.core.simu_memory import OpMemoryProfile, SimuMemoryTracker

class LeafModel():
    def __init__(self, specific_name=''):
        self.st = None
        self.st_bwd = None
        self.call_stk =f'-{self.__class__.__name__}'
        self.forward_op = "fwd"
        self.stream = "comp"
        if specific_name:
            self.call_stk =f'-{specific_name}'

    def time_stream(self):
        return canonical_stream_name(getattr(self, "stream", "comp"))

    def apply_runtime_stream(self, stream):
        return self

    # def step(self, t, ctx):
    #     # Default behavior is to call _step; subclasses can override it.
    #     out = self._step(t, ctx)
    #     return out if isinstance(out, tuple) else (bool(out), None)

    def step(self, t, ctx):
        # t is dict: {"comp","comm","off"}
        stream = self.time_stream()
        if self.st is None:
            self.st = t[stream]

        out = self._step(t, ctx)
        ok, blk = out if isinstance(out, tuple) else (bool(out), None)
        if ok:
            if t[stream] == self.st:
                return True, None
            info = f"{self.call_stk} {self.forward_op} cost {t[stream]-self.st:.6f} st {self.st:.6f} ed {t[stream]:.6f}"
            ctx.emit_log(info)
            return True, None
        return False, blk

    # def bwd(self, t, ctx):
    #     out = self._bwd(t, ctx)
    #     return out if isinstance(out, tuple) else (bool(out), None)

    def bwd(self, t, ctx):
        stream = self.time_stream()
        if self.st_bwd is None:
            self.st_bwd = t[stream]
        out = self._bwd(t, ctx)
        ok, blk = out if isinstance(out, tuple) else (bool(out), None)
        if ok:
            if t[stream] == self.st_bwd:
                return True, None
            info = f"{self.call_stk} bwd cost {t[stream]-self.st_bwd:.6f} st {self.st_bwd:.6f} ed {t[stream]:.6f}"
            ctx.emit_log(info)
            return True, None
        return False, blk

    def _step(self, t, ctx):
        return True  # Default leaf behavior: no blocking.

    def _bwd(self, t, ctx):
        return True

    def prefill(self, args, call_stk='', com_buff=None):
        self.call_stk = call_stk + self.call_stk

    def prefill_fwd(self):
        return self

    def prefill_recompute_fwd(self, recompute_cost_override=None):
        return self.prefill_fwd()

    def prefill_bwd(self):
        return self



class AtomModel(LeafModel):
    #simplify LeafModel with cost information
    def __init__(self, fwd_cost, bwd_cost, specific_name='', recompute_cost=None, stream="comp"):
        super().__init__(specific_name)
        self.fwd_cost = fwd_cost
        self.bwd_cost = bwd_cost
        self.recompute_cost = fwd_cost if recompute_cost is None else recompute_cost
        self.stream = canonical_stream_name(stream)
        # self.fwd_cost = fwd_cost*(1+random.random()*0.6)
        # self.bwd_cost = bwd_cost*(1+random.random()*0.6)
    def apply_runtime_stream(self, stream):
        self.stream = canonical_stream_name(stream)
        return self

    def _step(self, t, ctx):
        t[self.time_stream()] += ctx.scale_duration(self.fwd_cost)
        return True

    def _bwd(self, t, ctx):
        t[self.time_stream()] += ctx.scale_duration(self.bwd_cost)
        return True

    def prefill_recompute_fwd(self, recompute_cost_override=None):
        recompute_cost = self.recompute_cost if recompute_cost_override is None else recompute_cost_override
        clone = AtomModel(
            fwd_cost=recompute_cost,
            bwd_cost=self.bwd_cost,
            recompute_cost=recompute_cost,
            stream=self.stream,
        )
        clone.call_stk = self.call_stk
        clone.forward_op = "recompute_fwd"
        return clone


class ModuleOverlapScheduleModel(LeafModel):
    """Replay a module-local overlap schedule through simulator lanes.

    Communication events are launched through ``SimuContext.issue_comm_entry``
    so multi-rank collectives still rendezvous in the simulator backend.
    """

    def __init__(
        self,
        fwd_result=None,
        bwd_result=None,
        specific_name='module_overlap',
        global_rank=None,
        group_size=1,
        rendezvous_scope=None,
    ):
        super().__init__(specific_name)
        self.specific_name = specific_name
        self.fwd_result = fwd_result
        self.bwd_result = bwd_result
        self.global_rank = global_rank
        self.group_size = group_size
        self.rendezvous_scope = rendezvous_scope or specific_name or self.__class__.__name__
        self._phase_state = {}

    @staticmethod
    def _lane_for_event(event):
        if event.stream == "compute" or event.kind == "compute":
            return "comp"
        if event.kind == "offload_d2h":
            return "offload_d2h"
        if event.kind == "offload_h2d":
            return "offload_h2d"
        if event.stream == "offload":
            return "off"
        return "comm"

    @staticmethod
    def _safe_name(value):
        return "".join(ch if ch.isalnum() or ch == "_" else "-" for ch in str(value))

    @staticmethod
    def make_offload_group_key(call_stk, rank, group_name, fallback_scope):
        parts = str(call_stk).split("-")
        rank_part = f"rank{rank}" if rank is not None else "rank?"
        microbatch = next((item for item in parts if item.startswith("microbatch")), "microbatch?")
        chunk = next((item for item in parts if item.startswith("chunk")), None)
        from simumax.core.offload_identity import offload_layer_scope

        layer = offload_layer_scope(call_stk)
        key_parts = [rank_part, microbatch]
        if chunk is not None:
            key_parts.append(chunk)
        key_parts.extend([layer or fallback_scope, group_name])
        return "/".join(str(item) for item in key_parts)

    def _event_log_name(self, event):
        if event.kind == "comm":
            collective = event.metadata.get("collective") or event.stream or "comm"
            return self._safe_name(f"{collective}-{event.id}")
        return self._safe_name(event.id)

    def _offload_group_key(self):
        group_name = None
        if self.bwd_result is not None:
            for event in self.bwd_result.event_records:
                group_name = event.metadata.get("group_name")
                if group_name:
                    break
        if group_name is None:
            group_name = self.specific_name
        return self.make_offload_group_key(
            self.call_stk,
            self.global_rank,
            group_name,
            self.rendezvous_scope,
        )

    def _h2d_event(self):
        if self.bwd_result is None:
            return None
        for event in self.bwd_result.event_records:
            if event.kind == "offload_h2d":
                return event
        return None

    def _register_offload_group(self, ctx, d2h_event, d2h_end_t, release_request_t=None):
        h2d_event = self._h2d_event()
        if h2d_event is None:
            return
        ctx.register_module_offload_group(
            rank=self.global_rank,
            group_key=self._offload_group_key(),
            d2h_end_t=d2h_end_t,
            h2d_cost=self._effective_offload_transfer_ms(h2d_event),
            h2d_call_stk=f"{self.call_stk}-{self._event_log_name(h2d_event)}",
            h2d_log_id=h2d_event.id,
            release_request_t=release_request_t,
            phase="bwd",
            metadata={
                "overlap_family": "offload",
                "source_event": h2d_event.id,
                "group_name": h2d_event.metadata.get("group_name"),
                "offload_bytes": h2d_event.metadata.get("offload_bytes"),
                "d2h_event": d2h_event.id,
            },
        )

    @staticmethod
    def _update_lane_time(t, lane, end_t):
        t[lane] = max(t.get(lane, 0.0), end_t)
        if str(lane).startswith("offload_"):
            t["off"] = max(t.get("off", 0.0), end_t)

    def _effective_offload_transfer_ms(self, event):
        strategy = getattr(self, "strategy", None)
        if (
            strategy is not None
            and event.kind in {"offload_d2h", "offload_h2d"}
            and not getattr(strategy, "enable_offload_timing_modeling", False)
        ):
            return 0.0
        return event.duration_ms

    def _state_for(self, result, t, operation):
        state = self._phase_state.get(operation)
        if state is None:
            state = {
                "base_t": max(t.get("comp", 0.0), t.get("comm", 0.0)),
                "index": 0,
                "actual_end": {},
                "pending_comm": {},
                "finalize_order": None,
                "finalize_index": 0,
            }
            self._phase_state[operation] = state
        return state

    def _log_event(self, ctx, event, operation, start_t, end_t, wait_deps=None):
        trace_marker = event.metadata.get("trace_marker") if event.metadata else None
        if end_t <= start_t and trace_marker is None:
            return
        call_stk = f"{self.call_stk}-{self._event_log_name(event)}"
        metadata = dict(event.metadata or {})
        if metadata.get("overlap_family") == "offload":
            group_key = self._offload_group_key()
            if event.kind == "offload_d2h":
                metadata = {
                    "d2h_event": event.id,
                    "group_key": group_key,
                }
                if wait_deps is not None:
                    metadata["wait_deps"] = wait_deps
            else:
                metadata = {}
        info = (
            f"{call_stk} gid {event.id} {operation} cost {end_t-start_t:.6f} "
            f"st {start_t:.6f} ed {end_t:.6f}"
        )
        if metadata:
            info += f" meta {json.dumps(metadata, sort_keys=True)}"
        ctx.emit_log(info)

    def _comm_gid(self, operation, event):
        return ("module_overlap", operation, self.rendezvous_scope, event.id)

    def _comm_backend_kind(self, ctx):
        if self.group_size <= 1:
            return "local"
        if ctx.merge_lanes:
            return "local"
        return "barrier"

    @staticmethod
    def _event_joins_compute(event):
        return bool(event.metadata.get("join_compute", True))

    def _finalize_comm_event(self, state, t, ctx, operation, event_id):
        pending = state["pending_comm"].get(event_id)
        if pending is None:
            return True, None
        event, eid = pending
        ctx.pump_comm_queue()
        if not ctx.entry_done(eid):
            return False, ("comm_entry", eid)

        entry = ctx.get_entry(eid)
        start_t = entry.issue_t if entry.backend_kind == "barrier" else entry.launch_t
        end_t = entry.end_t
        lane = self._lane_for_event(event)
        t[lane] = max(t.get(lane, 0.0), end_t)
        state["actual_end"][event.id] = end_t
        self._log_event(ctx, event, operation, start_t, end_t)
        del state["pending_comm"][event_id]
        return True, None

    def _deps_ready(self, state, t, ctx, operation, event):
        for dep in event.deps:
            if dep in state["actual_end"]:
                continue
            ok, block = self._finalize_comm_event(state, t, ctx, operation, dep)
            if not ok:
                return False, block
            if dep not in state["actual_end"]:
                raise RuntimeError(f"event {event.id} depends on unknown event {dep}")
        return True, None

    def _replay(self, result, t, ctx, operation):
        if result is None:
            return True, None
        if self.global_rank is None:
            raise RuntimeError(f"{self.__class__.__name__}: global_rank is None")

        state = self._state_for(result, t, operation)
        events = result.event_records

        while state["index"] < len(events):
            event = events[state["index"]]
            ok, block = self._deps_ready(state, t, ctx, operation, event)
            if not ok:
                return False, block

            dep_end = max(
                (state["actual_end"][dep] for dep in event.deps),
                default=state["base_t"],
            )
            lane = self._lane_for_event(event)
            event_ready_t = state["base_t"] + ctx.scale_duration(event.start_ms)
            if event.metadata.get("ignore_schedule_ready"):
                event_ready_t = state["base_t"]
            if event.deps and dep_end <= state["base_t"]:
                event_ready_t = state["base_t"]
            lane_tail = t.get(lane, 0.0)
            start_t = max(lane_tail, event_ready_t, dep_end)

            if operation == "bwd" and event.kind == "offload_h2d":
                ready_t = ctx.ensure_module_offload_reload(
                    rank=self.global_rank,
                    group_key=self._offload_group_key(),
                    issue_t=start_t,
                    t=t,
                )
                if ready_t is None:
                    end_t = start_t + ctx.scale_duration(
                        self._effective_offload_transfer_ms(event)
                    )
                    ready_t = end_t
                    self._log_event(ctx, event, operation, start_t, end_t)
                ctx.log_module_offload_wait_marker(
                    rank=self.global_rank,
                    group_key=self._offload_group_key(),
                    call_stk=f"{self.call_stk}-{self._safe_name('.'.join(event.id.split('.')[:-1]))}",
                    marker_name="group_commit_backward",
                    log_id=f"{event.metadata.get('group_name', self.specific_name)}.group_commit_backward",
                    phase=operation,
                    start_t=start_t,
                    ready_t=ready_t,
                )
                self._update_lane_time(t, lane, ready_t)
                state["actual_end"][event.id] = ready_t
                state["index"] += 1
                continue

            if event.kind == "comm":
                t[lane] = max(t.get(lane, 0.0), start_t)
                eid = ctx.issue_comm_entry(
                    rank=self.global_rank,
                    gid=self._comm_gid(operation, event),
                    cost=event.duration_ms,
                    issue_t=start_t,
                    stream=lane,
                    mode="async",
                    backend_kind=self._comm_backend_kind(ctx),
                    expected=self.group_size,
                    log_call_stk=f"{self.call_stk}-{self._event_log_name(event)}",
                    log_id=event.id,
                    meta={
                        "module_overlap_event": event.id,
                        "operation": operation,
                        "comm_op": event.metadata.get("collective"),
                        "phase": operation,
                        "group_size": self.group_size,
                    },
                )
                state["pending_comm"][event.id] = (event, eid)
                ctx.pump_comm_queue()
                state["index"] += 1
                continue

            end_t = start_t + ctx.scale_duration(
                self._effective_offload_transfer_ms(event)
            )
            self._update_lane_time(t, lane, end_t)
            state["actual_end"][event.id] = end_t
            if operation == "fwd" and event.kind == "offload_d2h":
                self._register_offload_group(ctx, event, end_t, release_request_t=start_t)
            wait_deps = None
            if operation == "fwd" and event.kind == "offload_d2h":
                wait_deps = [
                    {
                        "name": "group_commit_forward",
                        "time_ms": dep_end,
                        "deps": list(event.deps),
                    },
                    {"name": "offload_d2h_tail", "time_ms": lane_tail},
                ]
                if event_ready_t > dep_end:
                    wait_deps.append({"name": "schedule_ready", "time_ms": event_ready_t})
            self._log_event(ctx, event, operation, start_t, end_t, wait_deps=wait_deps)
            if (
                operation == "bwd"
                and event.kind == "compute"
                and event.metadata.get("overlap_family") == "offload"
                and not event.metadata.get("skip_bulk_reload")
            ):
                has_current_chunk_reload = ctx._bulk_reload_previous_module_offload_group(
                    self.global_rank,
                    self._offload_group_key(),
                    end_t,
                )
                if not has_current_chunk_reload:
                    ctx._pre_reload_next_backward_chunk_last_group(
                        self.global_rank,
                        self._offload_group_key(),
                        end_t,
                    )
            state["index"] += 1

        if state["finalize_order"] is None:
            state["finalize_order"] = list(state["pending_comm"])
        while state["finalize_index"] < len(state["finalize_order"]):
            event_id = state["finalize_order"][state["finalize_index"]]
            ok, block = self._finalize_comm_event(state, t, ctx, operation, event_id)
            if not ok:
                return False, block
            state["finalize_index"] += 1

        joined_end_times = [
            state["actual_end"][event.id]
            for event in events
            if event.id in state["actual_end"] and self._event_joins_compute(event)
        ]
        phase_end = max(joined_end_times, default=state["base_t"])
        t["comp"] = max(t.get("comp", 0.0), phase_end)
        del self._phase_state[operation]
        return True, None

    def step(self, t, ctx):
        return self._replay(self.fwd_result, t, ctx, self.forward_op)

    def bwd(self, t, ctx):
        return self._replay(self.bwd_result, t, ctx, "bwd")

    def prefill(self, args, call_stk='', com_buff=None):
        self.call_stk = call_stk + self.call_stk

    def prefill_recompute_fwd(self, recompute_cost_override=None):
        clone = ModuleOverlapScheduleModel(
            fwd_result=self.fwd_result,
            bwd_result=self.bwd_result,
            specific_name=self.specific_name,
            global_rank=self.global_rank,
            group_size=self.group_size,
            rendezvous_scope=self.rendezvous_scope,
        )
        clone.call_stk = self.call_stk
        clone.forward_op = "recompute_fwd"
        return clone


class ModuleOffloadGroupStartModel(LeafModel):
    """Marker for Megatron fine-grained offload group_start.

    Forward is an identity/hook marker.  Backward runs after the wrapped body
    has consumed its saved tensors, which is the real bulk_reload opportunity.
    """

    def __init__(
        self,
        group_name,
        global_rank=None,
        rendezvous_scope=None,
        specific_name=None,
    ):
        super().__init__(specific_name or f"{group_name}_offload")
        self.group_name = group_name
        self.global_rank = global_rank
        self.rendezvous_scope = rendezvous_scope or f"offload-{global_rank}"

    def _offload_group_key(self):
        return ModuleOverlapScheduleModel.make_offload_group_key(
            self.call_stk,
            self.global_rank,
            getattr(self, "group_identity", self.group_name),
            self.rendezvous_scope,
        )

    def step(self, t, ctx):
        issue_t = t["comp"]
        if getattr(self, "offload_deepep_no_overlap", False) and self.group_name == "expert_fc1":
            ctx.trigger_pending_module_offload_d2h(
                t=t, rank=self.global_rank, group_name="expert_fc1",
                issue_t=issue_t, anchor_name="expert_entry_after_token_count_sync")
        info = (
            f"{self.call_stk}-group_start_forward gid {self.group_name}.group_start_forward "
            f"fwd cost 0.000000 st {issue_t:.6f} ed {issue_t:.6f}"
        )
        ctx.emit_log(info)
        return True, None

    def bwd(self, t, ctx):
        issue_t = t["comp"]
        info = (
            f"{self.call_stk}-group_start_backward gid {self.group_name}.group_start_backward "
            f"bwd cost 0.000000 st {issue_t:.6f} ed {issue_t:.6f}"
        )
        ctx.emit_log(info)
        state = ctx.offload_group_state.get((self.global_rank, self._offload_group_key()))
        if getattr(self, "offload_deepep_no_overlap", False):
            return True, None
        ctx._bulk_reload_next_module_offload_group(
            rank=self.global_rank,
            current_group_key=self._offload_group_key(),
            issue_t=issue_t,
        )
        return True, None

    def prefill(self, args, call_stk='', com_buff=None):
        self.call_stk = call_stk + self.call_stk

    def prefill_fwd(self):
        return self

    def prefill_bwd(self):
        return self


class ModuleOffloadGroupCommitModel(LeafModel):
    """Marker for Megatron fine-grained activation offload group_commit.

    In Megatron terms this is the point where a saved tensor has been produced
    by the wrapped module and can be offloaded.  The normal path launches D2H
    here. MUSA registers the group here, then launches D2H at expert entry
    or forward combine completion.
    """

    def __init__(
        self,
        group_name,
        offload_bytes,
        d2h_ms,
        h2d_ms,
        global_rank=None,
        rendezvous_scope=None,
        specific_name=None,
        offload_deepep_no_overlap=False,
        offload_wait_streams=None,
        offload_signal_streams=None,
        last_same_name_in_chunk=False,
    ):
        super().__init__(specific_name or f"{group_name}_offload")
        self.group_name = group_name
        self.offload_bytes = int(offload_bytes)
        self.d2h_ms = d2h_ms
        self.h2d_ms = h2d_ms
        self.global_rank = global_rank
        self.rendezvous_scope = rendezvous_scope or f"offload-{global_rank}"
        self.d2h_event_id = f"{group_name}.fwd_d2h"
        self.h2d_event_id = f"{group_name}.bwd_h2d"
        self.source_cache_token_key = None
        self.source_cache_size_bytes = None
        self.offload_deepep_no_overlap = bool(offload_deepep_no_overlap)
        self.offload_wait_streams = tuple(offload_wait_streams or ())
        self.offload_signal_streams = tuple(offload_signal_streams or ())
        self.last_same_name_in_chunk = bool(last_same_name_in_chunk)

    def set_source_cache_profile(self, profile: OpMemoryProfile):
        if (
            profile is None
            or int(profile.cache_size_bytes) <= 0
            or profile.cache_alloc_phase != "fwd"
        ):
            return
        self.source_cache_token_key = SimuMemoryTracker.cache_token_key(profile)
        self.source_cache_size_bytes = int(profile.cache_size_bytes)

    def _offload_group_key(self):
        return ModuleOverlapScheduleModel.make_offload_group_key(
            self.call_stk,
            self.global_rank,
            getattr(self, "group_identity", self.group_name),
            self.rendezvous_scope,
        )

    def _trace_meta(self):
        return {
            "d2h_event": self.d2h_event_id,
            "group_key": self._offload_group_key(),
            "group_name": self.group_name,
            "offload_bytes": self.offload_bytes,
            "last_same_name_in_chunk": self.last_same_name_in_chunk,
        }

    def _release_source_cache(self, ctx, issue_t):
        if getattr(ctx, "memory_tracker", None) is not None:
            if self.source_cache_token_key:
                ctx.memory_tracker.offload_cached_token(
                    self.global_rank,
                    issue_t,
                    token_key=self.source_cache_token_key,
                    group_key=self._offload_group_key(),
                    size_bytes=self.source_cache_size_bytes,
                )

    def _register_d2h_result(self, ctx, *, issue_t, start_t, end_t):
        ctx.register_module_offload_group(
            rank=self.global_rank,
            group_key=self._offload_group_key(),
            d2h_end_t=end_t,
            h2d_cost=self.h2d_ms,
            h2d_call_stk=f"{self.call_stk}-bwd_h2d",
            h2d_log_id=self.h2d_event_id,
            release_request_t=issue_t,
            phase="bwd",
            metadata={
                "d2h_event": self.d2h_event_id,
                "group_name": self.group_name,
                "offload_bytes": self.offload_bytes,
                "offload_deepep_no_overlap": self.offload_deepep_no_overlap,
                "offload_wait_streams": self.offload_wait_streams,
                "offload_signal_streams": self.offload_signal_streams,
                "last_same_name_in_chunk": self.last_same_name_in_chunk,
            },
            source_cache_token_key=self.source_cache_token_key,
            source_cache_size_bytes=self.source_cache_size_bytes,
        )

    def _launch_d2h(
        self,
        *,
        t,
        ctx,
        issue_t,
        wait_dep_name,
        deferred_anchor_name=None,
        release_t=None,
    ):
        d2h_tail = t.get("offload_d2h", 0.0)
        wait_stream_tails = {
            wait_stream: ctx.get_rank_comm_tail(self.global_rank, wait_stream)
            for wait_stream in self.offload_wait_streams
        }
        wait_stream_tail = max(wait_stream_tails.values(), default=0.0)
        start_t = max(d2h_tail, issue_t, wait_stream_tail)
        state = ctx.offload_group_state.get((self.global_rank, self._offload_group_key()))
        fwd_ready_t = state.get("fwd_ready_t") if state is not None else issue_t
        if ctx.is_wgrad_offload_group(self.global_rank, self._offload_group_key()):
            operands = ctx.require_gemm_operands(self.global_rank, self.source_cache_token_key)
            if operands.consumed:
                raise RuntimeError(f'FC1 D2H after input consumption: {self._offload_group_key()}')
            fwd_ready_t = max(fwd_ready_t or 0.0, operands.forward_ready)
        ctx._check_time_dependency(
            dependency_name="offload source module forward",
            dependency_t=fwd_ready_t,
            event_name="D2H",
            event_t=start_t,
            group_key=self._offload_group_key(),
        )
        end_t = start_t + ctx.scale_duration(self.d2h_ms)
        metadata = self._trace_meta()
        metadata["wait_deps"] = [
            {"name": wait_dep_name, "time_ms": issue_t},
            {"name": "offload_d2h_tail", "time_ms": d2h_tail},
        ]
        if deferred_anchor_name is not None:
            metadata["deferred_anchor"] = deferred_anchor_name
            metadata["deferred_group_name"] = self.group_name
        if self.offload_wait_streams:
            metadata["offload_wait_streams"] = list(self.offload_wait_streams)
            metadata["offload_signal_streams"] = list(self.offload_signal_streams)
            for wait_stream in self.offload_wait_streams:
                metadata["wait_deps"].append(
                    {
                        "name": f"{wait_stream}_tail",
                        "time_ms": wait_stream_tails[wait_stream],
                    }
                )
        if self.offload_signal_streams:
            metadata.setdefault("offload_signal_streams", list(self.offload_signal_streams))
        info = (
            f"{self.call_stk}-fwd_d2h "
            f"gid {self.d2h_event_id} fwd cost {end_t-start_t:.6f} "
            f"st {start_t:.6f} ed {end_t:.6f}"
            f" meta {json.dumps(metadata, sort_keys=True)}"
        )
        if end_t > start_t:
            ctx.emit_log(info)
        self._update_lane_time(t, "offload_d2h", end_t)
        ctx.rank_comm_tail[ctx.comm_lane_key(self.global_rank, "offload_d2h")] = end_t
        for signal_stream in self.offload_signal_streams:
            ctx.rank_comm_tail[ctx.comm_lane_key(self.global_rank, signal_stream)] = end_t
            t[signal_stream] = max(t.get(signal_stream, 0.0), end_t)
        release_t = start_t if release_t is None else release_t
        tracker = getattr(ctx, 'memory_tracker', None)
        if (tracker is not None and self.source_cache_token_key
                and self.group_name in tracker.retain_until_d2h and end_t > release_t):
            tracker.d2h_sources[self.global_rank][self._offload_group_key()] = (
                end_t, self.source_cache_size_bytes, self.group_name)
        self._release_source_cache(ctx, release_t)
        self._register_d2h_result(ctx, issue_t=release_t, start_t=start_t, end_t=end_t)
        return end_t

    def launch_pending_d2h(self, *, t, ctx, issue_t, anchor_name):
        """Launch deferred D2H from a forward-scheduled anchor marker."""
        return self._launch_d2h(
            t=t,
            ctx=ctx,
            issue_t=issue_t,
            wait_dep_name=anchor_name,
            deferred_anchor_name=anchor_name,
        )

    def step(self, t, ctx):
        """Forward group_commit: launch D2H or register a deferred D2H group."""
        issue_t = t["comp"]
        if ctx.is_wgrad_offload_group(self.global_rank, self._offload_group_key()):
            operands = ctx.require_gemm_operands(self.global_rank, self.source_cache_token_key)
            ctx._check_time_dependency(
                dependency_name='FC1 forward producer', dependency_t=operands.forward_ready,
                event_name='group_commit', event_t=issue_t, group_key=self._offload_group_key())
        fwd_info = (
            f"{self.call_stk}-group_commit_forward gid {self.group_name}.group_commit_forward "
            f"fwd cost 0.000000 st {issue_t:.6f} ed {issue_t:.6f}"
        )
        ctx.emit_log(fwd_info)
        self._register_d2h_result(ctx, issue_t=issue_t, start_t=None, end_t=None)
        should_launch, skip_reason = ctx.should_launch_module_offload_d2h(
            rank=self.global_rank,
            group_key=self._offload_group_key(),
        )
        if not should_launch:
            ctx.mark_module_offload_skipped(
                rank=self.global_rank,
                group_key=self._offload_group_key(),
                reason=skip_reason,
            )
            ctx.log_module_offload_skip_marker(
                rank=self.global_rank,
                group_key=self._offload_group_key(),
                call_stk=self.call_stk,
                issue_t=issue_t,
                reason=skip_reason,
            )
            return True, None
        # A later D2H anchor changes launch placement, not residency policy.
        # Retained groups must never enter the deferred-transfer queue.
        if self.offload_deepep_no_overlap:
            ctx.enqueue_pending_module_offload_d2h(
                rank=self.global_rank,
                marker=self,
            )
            return True, None
        self._launch_d2h(
            t=t,
            ctx=ctx,
            issue_t=issue_t,
            wait_dep_name="group_commit_forward",
            release_t=issue_t,
        )
        return True, None

    def bwd(self, t, ctx):
        """Backward group_commit: wait for an existing prefetch if one exists."""
        issue_t = t["comp"]
        if not self.offload_deepep_no_overlap and not ctx.is_wgrad_offload_group(
            self.global_rank, self._offload_group_key()
        ):
            ctx.start_standard_offload_backward(
                rank=self.global_rank, group_key=self._offload_group_key()
            )
        if self.offload_deepep_no_overlap:
            ctx.ensure_module_offload_reload(
                rank=self.global_rank, group_key=self._offload_group_key(),
                issue_t=issue_t, t=t, trigger_name="group_commit_backward")
        ready_t = ctx.wait_module_offload_prefetch(
            rank=self.global_rank,
            group_key=self._offload_group_key(),
            issue_t=issue_t,
        )
        state = ctx.offload_group_state.get((self.global_rank, self._offload_group_key()))
        prefetched = ready_t is not None and not (
            state is not None and state.get("offload_skipped")
        )
        if ready_t is None:
            ready_t = issue_t
        ctx.log_module_offload_wait_marker(
            rank=self.global_rank,
            group_key=self._offload_group_key(),
            call_stk=self.call_stk,
            marker_name="group_commit_backward",
            log_id=f"{self.group_name}.group_commit_backward",
            phase="bwd",
            start_t=issue_t,
            ready_t=ready_t,
            prefetched=prefetched,
        )
        if prefetched:
            self._update_lane_time(t, "offload_h2d", ready_t)
            t["comp"] = max(t.get("comp", 0.0), ready_t)
        return True, None

    @staticmethod
    def _update_lane_time(t, lane, end_t):
        t[lane] = max(t.get(lane, 0.0), end_t)
        if str(lane).startswith("offload_"):
            t["off"] = max(t.get("off", 0.0), end_t)

    def prefill(self, args, call_stk='', com_buff=None):
        self.call_stk = call_stk + self.call_stk

    def prefill_fwd(self):
        return self

    def prefill_bwd(self):
        # Keep a no-op backward marker because BwdStk does not filter None.
        # D2H launch is forward-only and lives in step().
        return self


class ModuleOffloadTensorPopModel(LeafModel):
    """Marker for Megatron saved-tensor hook unpack/tensor_pop.

    Backward consumers call this before using an offloaded tensor.  It forces a
    fallback H2D if no earlier bulk prefetch restored the tensor, then optionally
    reuses the original bulk-reload order to prefetch the next offload group.
    """

    def __init__(
        self,
        group_name,
        h2d_ms,
        global_rank=None,
        rendezvous_scope=None,
        specific_name=None,
        trigger_on_step=False,
    ):
        super().__init__(specific_name or f"{group_name}_offload")
        self.group_name = group_name
        self.h2d_ms = h2d_ms
        self.global_rank = global_rank
        self.rendezvous_scope = rendezvous_scope or f"offload-{global_rank}"
        self.trigger_on_step = trigger_on_step

    def _offload_group_key(self):
        return ModuleOverlapScheduleModel.make_offload_group_key(
            self.call_stk,
            self.global_rank,
            getattr(self, "group_identity", self.group_name),
            self.rendezvous_scope,
        )

    def step(self, t, ctx):
        if self.trigger_on_step:
            self._trigger(t, ctx)
        return True, None

    def bwd(self, t, ctx):
        self._trigger(t, ctx)
        return True, None

    def _trigger(self, t, ctx):
        issue_t = t["comp"]
        group_key = self._offload_group_key()
        ready_t = ctx.ensure_module_offload_reload(
            rank=self.global_rank,
            group_key=group_key,
            issue_t=issue_t,
            trigger_call_stk=self.call_stk,
            t=t,
        )
        if ready_t is not None:
            self._update_lane_time(t, "offload_h2d", ready_t)
            t["comp"] = max(t.get("comp", 0.0), ready_t)

    @staticmethod
    def _update_lane_time(t, lane, end_t):
        t[lane] = max(t.get(lane, 0.0), end_t)
        if str(lane).startswith("offload_"):
            t["off"] = max(t.get("off", 0.0), end_t)

    def prefill(self, args, call_stk='', com_buff=None):
        self.call_stk = call_stk + self.call_stk

    def prefill_fwd(self):
        return self

    def prefill_recompute_fwd(self, recompute_cost_override=None):
        clone = ModuleOffloadTensorPopModel(
            group_name=self.group_name,
            h2d_ms=self.h2d_ms,
            global_rank=self.global_rank,
            rendezvous_scope=self.rendezvous_scope,
            specific_name=getattr(self, "specific_name", self.group_name),
            trigger_on_step=True,
        )
        clone.call_stk = self.call_stk
        return clone

    def prefill_bwd(self):
        return self


class DeepEPBoundaryModel(LeafModel):
    """Source hooks around DeepEP; reverse execution swaps dispatch/combine."""
    def __init__(self, deepep_kind, position, global_rank):
        super().__init__(f"deepep_{deepep_kind}_{position}")
        self.deepep_kind, self.position = deepep_kind, position
        self.global_rank = global_rank

    def _wait_copies(self, t, ctx, phase):
        start = t["comp"]
        end = max(start, ctx.get_rank_comm_tail(self.global_rank, "offload_d2h"),
                  ctx.offload_h2d_tail[self.global_rank])
        t["comp"] = end
        ctx.emit_log(f"{self.call_stk}-wait_copies gid deepep_wait_copies {phase} cost {end-start:.6f} st {start:.6f} ed {end:.6f}")

    def step(self, t, ctx):
        if self.position == "before":
            self._wait_copies(t, ctx, "fwd")
        else:
            ctx.rank_comm_tail[ctx.comm_lane_key(self.global_rank, "deepep")] = t["comp"]
            if self.deepep_kind == "combine":
                ctx.trigger_pending_module_offload_d2h(
                    t=t, rank=self.global_rank, group_name="moe_act",
                    issue_t=t["comp"], anchor_name="forward_deepep_combine_completion",
                    deferred=False)
        return True, None

    def bwd(self, t, ctx):
        if self.position == "after":
            self._wait_copies(t, ctx, "bwd")
        else:
            kind = "combine" if self.deepep_kind == "dispatch" else "dispatch"
            ctx.rank_comm_tail[ctx.comm_lane_key(self.global_rank, "deepep")] = t["comp"]
            ctx.prefetch_deepep_groups(rank=self.global_rank, kind=kind,
                                      call_stk=self.call_stk, issue_t=t["comp"])
        return True, None


class AttentionStartOffloadModel(LeafModel):
    """Flush deferred moe_act at original FWD entry, never replay or BWD."""

    def __init__(self, rank):
        super().__init__("attention_start_offload")
        self.global_rank = rank

    def step(self, t, ctx):
        while ctx.trigger_pending_module_offload_d2h(
            t=t, rank=self.global_rank, group_name="moe_act", issue_t=t["comp"],
            anchor_name="forward_self_attention_start", deferred=True,
        ) is not None:
            pass
        return True, None

    def bwd(self, t, ctx):
        return True, None

    def prefill_recompute_fwd(self, recompute_cost_override=None):
        from simumax.core.runtime_jobs import FwdQue

        return FwdQue()


class OffloadChunkCompleteModel(LeafModel):
    def __init__(self, rank, chunk_key):
        super().__init__("offload_forward_complete")
        self.rank, self.chunk_key = rank, chunk_key

    def step(self, t, ctx):
        ctx.offload_completed_chunks.add((self.rank, self.chunk_key))
        return True, None


class StreamWaitModel(LeafModel):
    """Explicit marker for ``stream.wait_stream(wait_stream)``.

    Use it before an op in forward order.  Backward executes the op list in
    reverse, so the bwd side records the op stream into the waited event domain
    after the op's backward completes.
    """

    def __init__(self, stream, wait_stream, global_rank=None, specific_name=None):
        super().__init__(specific_name or f"{stream}_wait_{wait_stream}")
        self.stream = canonical_stream_name(stream)
        self.wait_stream = canonical_stream_name(wait_stream)
        self.global_rank = global_rank

    def _wait(self, t, ctx):
        wait_t = max(
            t.get(self.wait_stream, 0.0),
            ctx.get_rank_comm_tail(self.global_rank, self.wait_stream),
        )
        lane_key = ctx.comm_lane_key(self.global_rank, self.stream)
        ctx.rank_comm_tail[lane_key] = max(ctx.rank_comm_tail.get(lane_key, 0.0), wait_t)
        t[self.stream] = max(t.get(self.stream, 0.0), wait_t)

    def _signal(self, t, ctx):
        signal_t = max(
            t.get(self.stream, 0.0),
            ctx.get_rank_comm_tail(self.global_rank, self.stream),
        )
        lane_key = ctx.comm_lane_key(self.global_rank, self.wait_stream)
        ctx.rank_comm_tail[lane_key] = max(ctx.rank_comm_tail.get(lane_key, 0.0), signal_t)
        t[self.wait_stream] = max(t.get(self.wait_stream, 0.0), signal_t)

    def step(self, t, ctx):
        self._wait(t, ctx)
        return True, None

    def bwd(self, t, ctx):
        self._signal(t, ctx)
        return True, None

    def prefill(self, args, call_stk='', com_buff=None):
        self.call_stk = call_stk + self.call_stk
        if self.global_rank is None:
            self.global_rank = args.rank


class StreamSignalModel(LeafModel):
    """Explicit marker for recording an op stream to an event domain.

    Use it after an op in forward order.  In backward order this marker runs
    before the op's backward and becomes the matching stream wait.
    """

    def __init__(self, stream, signal_stream, global_rank=None, specific_name=None):
        super().__init__(specific_name or f"{stream}_signal_{signal_stream}")
        self.stream = canonical_stream_name(stream)
        self.signal_stream = canonical_stream_name(signal_stream)
        self.global_rank = global_rank

    def _signal(self, t, ctx):
        signal_t = max(
            t.get(self.stream, 0.0),
            ctx.get_rank_comm_tail(self.global_rank, self.stream),
        )
        lane_key = ctx.comm_lane_key(self.global_rank, self.signal_stream)
        ctx.rank_comm_tail[lane_key] = max(ctx.rank_comm_tail.get(lane_key, 0.0), signal_t)
        t[self.signal_stream] = max(t.get(self.signal_stream, 0.0), signal_t)

    def _wait(self, t, ctx):
        wait_t = max(
            t.get(self.signal_stream, 0.0),
            ctx.get_rank_comm_tail(self.global_rank, self.signal_stream),
        )
        lane_key = ctx.comm_lane_key(self.global_rank, self.stream)
        ctx.rank_comm_tail[lane_key] = max(ctx.rank_comm_tail.get(lane_key, 0.0), wait_t)
        t[self.stream] = max(t.get(self.stream, 0.0), wait_t)

    def step(self, t, ctx):
        self._signal(t, ctx)
        return True, None

    def bwd(self, t, ctx):
        self._wait(t, ctx)
        return True, None

    def prefill(self, args, call_stk='', com_buff=None):
        self.call_stk = call_stk + self.call_stk
        if self.global_rank is None:
            self.global_rank = args.rank


class Com(LeafModel):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0,
                 call_stk='', global_rank=None, stream="comm", specific_name=None):
        super().__init__(specific_name or '')
        self.specific_name = specific_name or ''
        self.call_stk = call_stk + f'{self.call_stk}'
        self.id = id
        self.rank = rank
        self.group_size = group_size
        self.fwd_cost = fwd_cost
        self.bwd_cost = bwd_cost
        self.global_rank = global_rank
        self.stream = stream
        self._completed = set()  # store completed gid for this rank/op
        self._fwd_launch_st = None
        self._bwd_launch_st = None
        self._fwd_issue_order = None
        self._bwd_issue_order = None
        self._fwd_entry_eid = None
        self._bwd_entry_eid = None
        self._blocking_start_by_gid = {}
        self._fwd_done_t = None
        self._bwd_done_t = None
        self._batch_submit_by_gid = {}

    def _prime_batch_submit(self, phase, submit_t):
        gid = (phase, self.id)
        self._batch_submit_by_gid.setdefault(gid, submit_t)

    def _event_start_t(self, entry):
        # For rendezvous/barrier-style communications, the profile-visible
        # event should include local waiting before common completion.
        if entry.backend_kind == "barrier" or self.id.startswith("send_recv-"):
            return entry.issue_t
        return entry.launch_t

    def step(self, t, ctx):
        out = self._step(t, ctx)
        ok, blk = out if isinstance(out, tuple) else (bool(out), None)
        if ok:
            done_t = self._fwd_done_t if self._fwd_done_t is not None else t[self.stream]
            if self._fwd_launch_st is None or done_t == self._fwd_launch_st:
                return True, None
            info = (
                f"{self.call_stk} gid {self.id} {self.forward_op} cost {done_t-self._fwd_launch_st:.6f} "
                f"st {self._fwd_launch_st:.6f} ed {done_t:.6f}"
            )
            ctx.emit_log(info)
            self._fwd_launch_st = None
            self._fwd_done_t = None
            return True, None
        return False, blk

    def bwd(self, t, ctx):
        out = self._bwd(t, ctx)
        ok, blk = out if isinstance(out, tuple) else (bool(out), None)
        if ok:
            done_t = self._bwd_done_t if self._bwd_done_t is not None else t[self.stream]
            if self._bwd_launch_st is None or done_t == self._bwd_launch_st:
                return True, None
            info = (
                f"{self.call_stk} gid {self.id} bwd cost {done_t-self._bwd_launch_st:.6f} "
                f"st {self._bwd_launch_st:.6f} ed {done_t:.6f}"
            )
            ctx.emit_log(info)
            self._bwd_launch_st = None
            self._bwd_done_t = None
            return True, None
        return False, blk

    def _step(self, t, ctx):
        if self.global_rank is None:
            raise RuntimeError(f"Com {self.id}: global_rank is None")

        if self.fwd_cost == 0 or self.group_size <= 1:
            return True, None

        gid = (self.forward_op, self.id)
        if gid in self._completed:
            return True, None

        if self._fwd_issue_order is None:
            self._fwd_issue_order = ctx.next_issue_seq()
        if self._fwd_entry_eid is None:
            expected = 2 if self.id.startswith("send_recv-") else self.group_size
            backend_kind = "barrier"
            if self.id.startswith("send_recv-"):
                backend_kind = "p2p"
            elif ctx.merge_lanes and 'default_group' not in self.id:
                backend_kind = "local"
            elif 'default_group' in self.id:
                expected = int(self.id.split('pp_size:')[1])
            self._fwd_entry_eid = ctx.issue_comm_entry(
                rank=self.global_rank,
                gid=gid,
                cost=self.fwd_cost,
                issue_t=t["comp"],
                stream=self.stream,
                mode="sync",
                backend_kind=backend_kind,
                expected=expected,
                log_call_stk=self.call_stk,
                log_id=self.id,
            )
            ctx.pump_comm_queue()
        if not ctx.entry_done(self._fwd_entry_eid):
            return False, ("comm_entry", self._fwd_entry_eid)
        end_t = ctx.get_entry_end(self._fwd_entry_eid)
        entry = ctx.get_entry(self._fwd_entry_eid)
        self._fwd_launch_st = self._event_start_t(entry)
        self._fwd_done_t = end_t
        t[self.stream] = max(t[self.stream], end_t)
        t["comp"] = max(t["comp"], end_t)
        self._completed.add(gid)
        return True, None

    def prefill_recompute_fwd(self, recompute_cost_override=None):
        clone = deepcopy(self)
        clone.forward_op = "recompute_fwd"
        clone._completed = set()
        clone._fwd_launch_st = None
        clone._bwd_launch_st = None
        clone._fwd_issue_order = None
        clone._bwd_issue_order = None
        clone._fwd_entry_eid = None
        clone._bwd_entry_eid = None
        clone._blocking_start_by_gid = {}
        clone._fwd_done_t = None
        clone._bwd_done_t = None
        clone._batch_submit_by_gid = {}
        return clone

    def _bwd(self, t, ctx):
        if self.global_rank is None:
            raise RuntimeError(f"Com {self.id}: global_rank is None")
        if self.bwd_cost == 0 or self.group_size <= 1:
            return True, None
        gid = ("bwd", self.id)
        if gid in self._completed:
            return True, None
        if self._bwd_issue_order is None:
            self._bwd_issue_order = ctx.next_issue_seq()
        if self._bwd_entry_eid is None:
            expected = 2 if self.id.startswith("send_recv-") else self.group_size
            backend_kind = "barrier"
            if self.id.startswith("send_recv-"):
                backend_kind = "p2p"
            elif ctx.merge_lanes and 'default_group' not in self.id:
                backend_kind = "local"
            elif 'default_group' in self.id:
                expected = int(self.id.split('pp_size:')[1])
            self._bwd_entry_eid = ctx.issue_comm_entry(
                rank=self.global_rank,
                gid=gid,
                cost=self.bwd_cost,
                issue_t=t["comp"],
                stream=self.stream,
                mode="sync",
                backend_kind=backend_kind,
                expected=expected,
                log_call_stk=self.call_stk,
                log_id=self.id,
            )
            ctx.pump_comm_queue()
        if not ctx.entry_done(self._bwd_entry_eid):
            return False, ("comm_entry", self._bwd_entry_eid)
        end_t = ctx.get_entry_end(self._bwd_entry_eid)
        entry = ctx.get_entry(self._bwd_entry_eid)
        self._bwd_launch_st = self._event_start_t(entry)
        self._bwd_done_t = end_t
        t[self.stream] = max(t[self.stream], end_t)
        t["comp"] = max(t["comp"], end_t)
        self._completed.add(gid)
        return True, None

    def _blocking_step_impl(self, t, ctx, *, phase):
        if self.global_rank is None:
            raise RuntimeError(f"Com {self.id}: global_rank is None")
        forward_like = phase != "bwd"
        cost = self.fwd_cost if forward_like else self.bwd_cost
        if cost == 0 or self.group_size <= 1:
            return True, None
        gid = (phase, self.id)
        if gid in self._completed:
            return True, None
        m = max(t["comp"], t["comm"])
        t["comp"] = t["comm"] = m
        ready_t = self._batch_submit_by_gid.get(gid, t[self.stream])
        done, waiters, end_t = ctx.backend.arrive(
            gid, self.global_rank, ready_t, 2, ctx.scale_duration(cost)
        )
        if not done:
            self._blocking_start_by_gid.setdefault(gid, ready_t)
            return False, ("barrier", gid)
        # Blocking communication should cover the local call interval from the
        # moment this rank enters the communication until the common completion
        # time. Any rendezvous wait is part of the visible blocking comm span.
        event_start_t = self._blocking_start_by_gid.pop(gid, ready_t)
        done_t = end_t
        if forward_like:
            self._fwd_launch_st = event_start_t
            self._fwd_done_t = done_t
        else:
            self._bwd_launch_st = event_start_t
            self._bwd_done_t = done_t
        # Retried blocking p2p ops may observe a cached completion whose end_t
        # is earlier than the rank's current visible time (for example, when a
        # longer sibling op in the same batch finished later). Never move local
        # time backwards on replay.
        end_t = max(end_t, t["comp"], t["comm"])
        t["comp"] = t["comm"] = end_t
        self._batch_submit_by_gid.pop(gid, None)
        self._completed.add(gid)
        ctx.pending_completions.append((gid, waiters, end_t, self.stream))
        return True, None



class all_gather(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('all_gather'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk, **kwargs)
        # self.call_stk = self.call_stk + '-all_gather'
class all_gather_fwd(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('all_gather'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk, **kwargs)
        # self.call_stk = self.call_stk + '-all_gather'

    def _bwd(self, t, ctx):
        return True

class all_gather_bwd(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('all_gather'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk,**kwargs)
        # self.call_stk = self.call_stk + '-all_gather'

    def _step(self, t, ctx):
        return True

class reduce_scatter(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('reduce_scatter'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk,**kwargs)
        # self.call_stk = self.call_stk + '-reduce_scatter'
class all_reduce(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('all_reduce'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk,**kwargs)
        # self.call_stk = self.call_stk + '-all_reduce'
class all2all(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('all2all'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk,**kwargs)


class all2all_fwd(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('all2all'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk, **kwargs)

    def _bwd(self, t, ctx):
        return True


class all2all_bwd(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('all2all'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk, **kwargs)

    def _step(self, t, ctx):
        return True

class broadcast(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('broadcast'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk, **kwargs)


class barrier(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('barrier'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk, **kwargs)


class reduce(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('reduce'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk, **kwargs)


class gather(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('gather'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk, **kwargs)


class scatter(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        super().__init__('scatter'+id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk, **kwargs)

class send(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        assert (rank==0 and group_size==2)
        super().__init__(id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk,**kwargs)

    def _step(self, t, ctx):
        return self._blocking_step_impl(t, ctx, phase=self.forward_op)

    def _bwd(self, t, ctx):
        return self._blocking_step_impl(t, ctx, phase="bwd")

class recv(Com):
    def __init__(self, id, rank, group_size, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', **kwargs):
        assert (rank==1 and group_size==2)
        super().__init__(id, rank, group_size, com_buff,
                         fwd_cost=fwd_cost, bwd_cost=bwd_cost, call_stk=call_stk,**kwargs)

    def _step(self, t, ctx):
        return self._blocking_step_impl(t, ctx, phase=self.forward_op)

    def _bwd(self, t, ctx):
        return self._blocking_step_impl(t, ctx, phase="bwd")

class recv_prev(recv):
    def __init__(self, id, rank, group_size=2, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', pp_size=1, **kwargs):
        prev_rank = (rank-1)%pp_size
        id = f"send_recv-{prev_rank}-{rank}-{id}"
        local_rank = 1
        super().__init__(id, local_rank, group_size, com_buff, fwd_cost, bwd_cost, call_stk, **kwargs)
        if pp_size<=1:
            self.step = lambda *args:True

class send_next(send):
    def __init__(self, id, rank, group_size=2, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', pp_size=1, **kwargs):
        next_rank = (rank+1)%pp_size
        id = f"send_recv-{rank}-{next_rank}-{id}"
        local_rank = 0
        super().__init__(id, local_rank, group_size, com_buff, fwd_cost, bwd_cost, call_stk, **kwargs)
        if pp_size<=1:
            self.step = lambda *args:True

class recv_next(recv):
    def __init__(self, id, rank, group_size=2, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', pp_size=1, **kwargs):
        next_rank = (rank+1)%pp_size
        id = f"send_recv-{next_rank}-{rank}-{id}"
        local_rank = 1
        super().__init__(id, local_rank, group_size, com_buff, fwd_cost, bwd_cost, call_stk, **kwargs)
        if pp_size<=1:
            self.step = lambda *args:True
class send_prev(send):
    def __init__(self, id, rank, group_size=2, com_buff=None, fwd_cost=0, bwd_cost=0, call_stk='', pp_size=1, **kwargs):
        prev_rank = (rank-1)%pp_size
        id = f"send_recv-{rank}-{prev_rank}-{id}"
        local_rank = 0
        super().__init__(id, local_rank, group_size, com_buff, fwd_cost, bwd_cost, call_stk, **kwargs)
        if pp_size<=1:
            self.step = lambda *args:True


class async_send(LeafModel):
    def __init__(self, id, fwd_cost=0, call_stk='', global_rank=None, stream="comm"):
        super().__init__()
        self.call_stk = call_stk + f'{self.call_stk}'
        self.id = id
        self.fwd_cost = fwd_cost
        self.global_rank = global_rank
        self.stream = stream
        self._completed = set()
        self._entry_by_gid = {}

    def _step(self, t, ctx, phase="fwd"):
        if self.global_rank is None:
            raise RuntimeError(f"async_send {self.id}: global_rank is None")
        gid = (phase, self.id)
        if gid in self._completed:
            return True, None
        start_t = t["comp"]
        eid = ctx.post_async_send_entry(
            gid=gid,
            rank=self.global_rank,
            post_t=start_t,
            cost=self.fwd_cost,
            stream=self.stream,
            mode="async_send",
            call_stk=self.call_stk,
            log_id=f"{phase}:{self.id}",
        )
        self._entry_by_gid[gid] = eid
        self._completed.add(gid)
        return False, ("yield_done", gid)

    def _bwd(self, t, ctx):
        return self._step(t, ctx, phase="bwd")

    def step(self, t, ctx):
        return self._step(t, ctx, phase="fwd")

    def bwd(self, t, ctx):
        return self._bwd(t, ctx)


class async_recv(LeafModel):
    def __init__(self, id, call_stk='', global_rank=None, stream="comm", fwd_cost=0):
        super().__init__()
        self.call_stk = call_stk + f'{self.call_stk}'
        self.id = id
        self.global_rank = global_rank
        self.stream = stream
        self.fwd_cost = fwd_cost
        self._launched = set()
        self._entry_by_gid = {}

    def _step(self, t, ctx, phase="fwd"):
        if self.global_rank is None:
            raise RuntimeError(f"async_recv {self.id}: global_rank is None")
        gid = (phase, self.id)
        if gid in self._launched:
            return True, None
        eid = ctx.post_async_recv_entry(
            gid=gid,
            rank=self.global_rank,
            post_t=t["comp"],
            cost=self.fwd_cost,
            stream=self.stream,
            mode="async_recv",
            call_stk=self.call_stk,
            log_id=f"{phase}:{self.id}",
        )
        self._entry_by_gid[gid] = eid
        self._launched.add(gid)
        return False, ("yield_done", gid)

    def _bwd(self, t, ctx):
        return self._step(t, ctx, phase="bwd")

    def step(self, t, ctx):
        return self._step(t, ctx, phase="fwd")

    def bwd(self, t, ctx):
        return self._bwd(t, ctx)


# Dedicated PP endpoints have independent send/receive FIFOs. The generic
# distributed DSL retains its explicitly selected stream. These lanes model
# transport concurrency, not a claim about physical backend GPU stream counts.
class async_recv_prev(async_recv):
    def __init__(self, id, rank, call_stk='', pp_size=1, **kwargs):
        prev_rank = (rank - 1) % pp_size
        id = f"send_recv-{prev_rank}-{rank}-{id}"
        kwargs.setdefault("stream", "pp_recv_prev")
        super().__init__(id, call_stk=call_stk, **kwargs)
        if pp_size <= 1:
            self.step = lambda *args: True


class async_send_next(async_send):
    def __init__(self, id, rank, fwd_cost=0, call_stk='', pp_size=1, **kwargs):
        next_rank = (rank + 1) % pp_size
        id = f"send_recv-{rank}-{next_rank}-{id}"
        kwargs.setdefault("stream", "pp_send_next")
        super().__init__(id, fwd_cost=fwd_cost, call_stk=call_stk, **kwargs)
        if pp_size <= 1:
            self.step = lambda *args: True


class async_recv_next(async_recv):
    def __init__(self, id, rank, call_stk='', pp_size=1, **kwargs):
        next_rank = (rank + 1) % pp_size
        id = f"send_recv-{next_rank}-{rank}-{id}"
        kwargs.setdefault("stream", "pp_recv_next")
        super().__init__(id, call_stk=call_stk, **kwargs)
        if pp_size <= 1:
            self.step = lambda *args: True


class async_send_prev(async_send):
    def __init__(self, id, rank, fwd_cost=0, call_stk='', pp_size=1, **kwargs):
        prev_rank = (rank - 1) % pp_size
        id = f"send_recv-{rank}-{prev_rank}-{id}"
        kwargs.setdefault("stream", "pp_send_prev")
        super().__init__(id, fwd_cost=fwd_cost, call_stk=call_stk, **kwargs)
        if pp_size <= 1:
            self.step = lambda *args: True

class async_wait_recv(LeafModel):
    def __init__(self, id, call_stk='', global_rank=None, stream="comm", fwd_cost=0):
        super().__init__()
        self.call_stk = call_stk + f'{self.call_stk}'
        self.id = id
        self.global_rank = global_rank
        self.stream = stream
        self.fwd_cost = fwd_cost
        self._completed = set()

    def _step(self, t, ctx, phase="fwd"):
        if self.global_rank is None:
            raise RuntimeError(f"async_wait_recv {self.id}: global_rank is None")
        gid = (phase, self.id)
        if gid in self._completed:
            return True, None
        ready_t = ctx.get_async_ready_t(gid)
        if ready_t is None:
            if not ctx.has_async_posted_send(gid) or not ctx.has_async_posted_recv(gid):
                return False, ("async_wait", gid)
            ready_t = ctx.ensure_async_ready(gid)
            if ready_t is None:
                return False, ("async_wait", gid)
        t["comp"] = max(t["comp"], ready_t)
        self._completed.add(gid)
        return True, None

    def _bwd(self, t, ctx):
        return self._step(t, ctx, phase="bwd")

    def _event_call_stk(self):
        return self.call_stk.replace("async_wait_recv", "async_recv")

    def _emit_async_pair_logs(self, ctx, gid, ready_t, op):
        return

    def step(self, t, ctx):
        gid = ("fwd", self.id)
        if not ctx.has_async_posted_recv(gid):
            eid = ctx.post_async_recv_entry(
                gid=gid,
                rank=self.global_rank,
                post_t=t["comp"],
                cost=self.fwd_cost,
                stream=self.stream,
                mode="async_recv",
                call_stk=self._event_call_stk(),
                log_id=f"fwd:{self.id}",
            )
            return False, ("yield_keep", gid)
        ok, blk = self._step(t, ctx, phase="fwd")
        if ok:
            ready = ctx.get_async_ready_t(gid) or t[self.stream]
            self._emit_async_pair_logs(ctx, gid, ready, "fwd")
            return True, None
        return False, blk

    def bwd(self, t, ctx):
        gid = ("bwd", self.id)
        if not ctx.has_async_posted_recv(gid):
            eid = ctx.post_async_recv_entry(
                gid=gid,
                rank=self.global_rank,
                post_t=t["comp"],
                cost=self.fwd_cost,
                stream=self.stream,
                mode="async_recv",
                call_stk=self._event_call_stk(),
                log_id=f"bwd:{self.id}",
            )
            return False, ("yield_keep", gid)
        ok, blk = self._bwd(t, ctx)
        if ok:
            ready = ctx.get_async_ready_t(gid) or t[self.stream]
            self._emit_async_pair_logs(ctx, gid, ready, "bwd")
            return True, None
        return False, blk


class async_wait_send(async_wait_recv):
    """Join an already posted send Work without posting a receive."""

    def step(self, t, ctx):
        return self._step(t, ctx, phase="fwd")

    def bwd(self, t, ctx):
        return self._step(t, ctx, phase="bwd")


class async_wait_recv_prev(async_wait_recv):
    def __init__(self, id, rank, call_stk='', pp_size=1, **kwargs):
        prev_rank = (rank - 1) % pp_size
        id = f"send_recv-{prev_rank}-{rank}-{id}"
        kwargs.setdefault("stream", "pp_recv_prev")
        super().__init__(id, call_stk=call_stk, **kwargs)
        if pp_size <= 1:
            self.step = lambda *args: True


class async_wait_recv_next(async_wait_recv):
    def __init__(self, id, rank, call_stk='', pp_size=1, **kwargs):
        next_rank = (rank + 1) % pp_size
        id = f"send_recv-{next_rank}-{rank}-{id}"
        kwargs.setdefault("stream", "pp_recv_next")
        super().__init__(id, call_stk=call_stk, **kwargs)
        if pp_size <= 1:
            self.step = lambda *args: True


class sync_send(async_send):
    def _step(self, t, ctx, phase="fwd"):
        if self.global_rank is None:
            raise RuntimeError(f"sync_send {self.id}: global_rank is None")
        gid = (phase, self.id)
        if not ctx.has_async_posted_send(gid):
            eid = ctx.post_async_send_entry(
                gid=gid,
                rank=self.global_rank,
                post_t=t["comp"],
                cost=self.fwd_cost,
                stream=self.stream,
                mode="sync_send",
                call_stk=self.call_stk,
                log_id=f"{phase}:{self.id}",
            )
            self._entry_by_gid[gid] = eid
        ready_t = ctx.ensure_async_ready(gid)
        if ready_t is None:
            return False, ("comm_entry", self._entry_by_gid[gid])
        t["comp"] = max(t["comp"], ready_t)
        self._completed.add(gid)
        return True, None

    def _bwd(self, t, ctx):
        return self._step(t, ctx, phase="bwd")


class sync_send_next(async_send_next):
    def __init__(self, *args, **kwargs):
        kwargs["stream"] = "comm"
        super().__init__(*args, **kwargs)


class sync_send_prev(async_send_prev):
    def __init__(self, *args, **kwargs):
        kwargs["stream"] = "comm"
        super().__init__(*args, **kwargs)


class sync_wait_recv(async_wait_recv):
    def _step(self, t, ctx, phase="fwd"):
        if self.global_rank is None:
            raise RuntimeError(f"sync_wait_recv {self.id}: global_rank is None")
        gid = (phase, self.id)
        if gid in self._completed:
            return True, None
        if not ctx.has_async_posted_recv(gid):
            eid = ctx.post_async_recv_entry(
                gid=gid,
                rank=self.global_rank,
                post_t=t["comp"],
                cost=self.fwd_cost,
                stream=self.stream,
                mode="sync_recv",
                call_stk=self._event_call_stk(),
                log_id=f"{phase}:{self.id}",
            )
        ready_t = ctx.ensure_async_ready(gid)
        if ready_t is None:
            return False, ("comm_entry", ctx.get_async_recv_eid(gid))
        t[self.stream] = max(t[self.stream], ready_t)
        t["comp"] = max(t["comp"], ready_t)
        self._completed.add(gid)
        return True, None

    def step(self, t, ctx):
        return self._step(t, ctx, phase="fwd")

    def bwd(self, t, ctx):
        return self._step(t, ctx, phase="bwd")

    def _event_call_stk(self):
        return self.call_stk.replace("sync_wait_recv", "sync_recv")


class sync_wait_recv_prev(sync_wait_recv):
    def __init__(self, id, rank, call_stk='', pp_size=1, **kwargs):
        kwargs["stream"] = "comm"
        prev_rank = (rank - 1) % pp_size
        id = f"send_recv-{prev_rank}-{rank}-{id}"
        super().__init__(id, call_stk=call_stk, **kwargs)
        if pp_size <= 1:
            self.step = lambda *args: True


class sync_wait_recv_next(sync_wait_recv):
    def __init__(self, id, rank, call_stk='', pp_size=1, **kwargs):
        kwargs["stream"] = "comm"
        next_rank = (rank + 1) % pp_size
        id = f"send_recv-{next_rank}-{rank}-{id}"
        super().__init__(id, call_stk=call_stk, **kwargs)
        if pp_size <= 1:
            self.step = lambda *args: True
