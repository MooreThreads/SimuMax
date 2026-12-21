"""Simulator-side memory timeline helpers."""

from collections import defaultdict
from dataclasses import dataclass, field
import re


@dataclass
class OpMemoryProfile:
    """Runtime memory profile for one logical compute op in simulator replay."""

    op_name: str = ""
    fwd_peak_mem_no_cache: int = 0
    bwd_peak_mem_no_cache: int = 0
    recompute_peak_mem_no_cache: int = 0
    cache_size_bytes: int = 0
    cache_alloc_phase: str | None = None
    cache_release_phase: str | None = "bwd"
    cache_token_scope: str = ""
    cache_token_key_override: str | None = None
    extra_cache_tokens: list[dict] = field(default_factory=list)
    weight_grad_key: str | None = None
    weight_grad_return_bytes: int = 0
    weight_grad_pooled_bytes: int = 0
    weight_grad_release_phase: str = "bwd"
    tensor_stats_pre: list[dict] = field(default_factory=list)
    tensor_stats_post: dict[str, list[dict]] = field(default_factory=dict)

    def phase_peak_no_cache(self, phase: str) -> int:
        if phase in ("dgrad", "wgrad"):
            return int(self.bwd_peak_mem_no_cache)
        if phase in ("fwd", "optimizer_param_sync"):
            return int(self.fwd_peak_mem_no_cache)
        if phase == "recompute_fwd":
            return int(self.recompute_peak_mem_no_cache)
        if phase == "bwd":
            return int(self.bwd_peak_mem_no_cache)
        raise ValueError(f"Unsupported phase: {phase}")

    def phase_allocates_cache(self, phase: str) -> bool:
        return bool(self.cache_size_bytes) and phase == self.cache_alloc_phase

    def phase_releases_cache(self, phase: str) -> bool:
        return bool(self.cache_size_bytes) and phase == self.cache_release_phase


class SimuMemoryTracker:
    """Rank-local allocated-memory tracker for simulator replay."""

    def __init__(self, *, record_events=True, record_snapshots=None, record_tokens=None):
        self.static_bytes = defaultdict(int)
        self.cached_bytes = defaultdict(int)
        self.stats_results = defaultdict(dict)
        self.retain_until_d2h = set()
        self.d2h_sources = defaultdict(dict)
        self.peak_bytes = defaultdict(int)
        self.rank_memory_metadata = {}
        self.events = []
        self.snapshots = []
        self.record_events = record_events
        self.record_snapshots = record_events if record_snapshots is None else record_snapshots
        self.record_tokens = record_events if record_tokens is None else record_tokens
        self._peak_location_by_rank = {}
        self._optimizer_peak_allocated_by_rank = defaultdict(int)
        self._training_peak_allocated_by_rank = defaultdict(int)
        self._cache_token_id = 0
        self._live_cached_tokens = defaultdict(dict)
        self._cached_tokens_by_key = defaultdict(lambda: defaultdict(list))
        self._offloaded_tokens_by_group = {}
        self.cache_token_events = []
        self._weight_grad_pending = defaultdict(int)
        self._weight_grad_retained = {}
        self._weight_grad_pooled_pending = set()

    def _weight_grad_group(self, rank, profile):
        if profile.weight_grad_key is None:
            return None
        microbatch = self._parse_scope_tags(profile.cache_token_scope)["microbatch"]
        return (rank, microbatch, profile.weight_grad_key)

    def _finish_weight_grad_use(self, rank, ts, profile):
        key = self._weight_grad_group(rank, profile)
        if key is None:
            return
        if self._weight_grad_pending[key] <= 0:
            raise RuntimeError(f"backward without forward weight use: {key}")
        self._weight_grad_pending[key] -= 1
        pending = self._weight_grad_pending[key]
        fresh = profile.weight_grad_return_bytes
        pooled = profile.weight_grad_pooled_bytes
        # A cached dummy alias cannot be modified in place by InputBuffer:
        # TE's pool still owns its storage. The next returned gradient needs
        # an independent sum; later arrivals can reuse that sum in place.
        materialize_sum = key in self._weight_grad_pooled_pending and (fresh or pooled)
        retain_fresh = pending and fresh and key not in self._weight_grad_retained
        if materialize_sum or retain_fresh:
            retained = OpMemoryProfile(
                op_name="weight_grad.accumulator",
                cache_size_bytes=fresh or pooled,
                cache_token_scope=profile.cache_token_scope,
                cache_token_key_override=f"weight_grad:{key}",
            )
            self._weight_grad_retained[key] = retained
            self._allocate_cached_token(rank, ts, retained, profile.weight_grad_release_phase,
                                        retained.cache_size_bytes)
            if materialize_sum:
                # Include an incoming fresh gradient, if any, until the
                # out-of-place sum is complete. Pooled input is static memory.
                self._append_counter(
                    rank, ts, self.static_bytes[rank] + self.cached_bytes[rank] + fresh,
                    profile.weight_grad_release_phase, profile.op_name + ".weight_grad_sum",
                    "peak", profile.cache_token_scope,
                )
                self._weight_grad_pooled_pending.discard(key)
        elif pending and pooled and key not in self._weight_grad_retained:
            self._weight_grad_pooled_pending.add(key)
        if not pending:
            retained = self._weight_grad_retained.pop(key, None)
            if retained is not None:
                self._free_cached_token(rank, ts, retained, profile.weight_grad_release_phase)
            self._weight_grad_pooled_pending.discard(key)
            del self._weight_grad_pending[key]

    def _parse_scope_tags(self, scope: str):
        scope = scope or ""
        mb_match = re.search(r"microbatch(\d+)", scope)
        chunk_match = re.search(r"chunk(\d+)", scope)
        return {
            "scope": scope,
            "microbatch": int(mb_match.group(1)) if mb_match else None,
            "chunk": int(chunk_match.group(1)) if chunk_match else None,
        }

    def _make_cache_token_key(self, profile: OpMemoryProfile) -> str:
        return self.cache_token_key(profile)

    @staticmethod
    def cache_token_key(profile: OpMemoryProfile) -> str:
        if profile.cache_token_key_override:
            return profile.cache_token_key_override
        scope = profile.cache_token_scope or profile.op_name
        return f"{scope}|{profile.op_name}"

    def _allocate_cached_token(self, rank, ts, profile: OpMemoryProfile, phase: str, size: int):
        size = int(size)
        if size <= 0:
            return
        token_id = self._cache_token_id
        self._cache_token_id += 1
        scope_tags = self._parse_scope_tags(profile.cache_token_scope or profile.op_name)
        token = {
            "token_id": token_id,
            "rank": f"rank{rank}",
            "token_key": self._make_cache_token_key(profile),
            "token_scope": profile.cache_token_scope or profile.op_name,
            "op_name": profile.op_name,
            "microbatch": scope_tags["microbatch"],
            "chunk": scope_tags["chunk"],
            "alloc_phase": phase,
            "alloc_ts_us": float(ts) * 1e3,
            "free_phase": None,
            "free_ts_us": None,
            "size_bytes": size,
            "state": "gpu_live",
        }
        self._live_cached_tokens[rank][token_id] = token
        self._cached_tokens_by_key[rank][token["token_key"]].append(token_id)
        if self.record_tokens:
            self.cache_token_events.append({"action": "alloc", **token})
        self.cached_bytes[rank] += size

    def _free_cached_token(self, rank, ts, profile: OpMemoryProfile, phase: str):
        if int(profile.cache_size_bytes) <= 0:
            return
        token_key = self._make_cache_token_key(profile)
        token_queue = self._cached_tokens_by_key[rank].get(token_key, [])
        if not token_queue:
            raise RuntimeError(
                f"missing cached token for rank{rank} key={token_key} release={profile.cache_size_bytes}"
            )

        token_id = token_queue.pop(0)
        token = self._live_cached_tokens[rank].pop(token_id)
        if not token_queue:
            self._cached_tokens_by_key[rank].pop(token_key, None)
        expected_size = int(profile.cache_size_bytes)
        if token["size_bytes"] != expected_size:
            raise RuntimeError(
                f"cached token size mismatch for rank{rank} key={token_key}: "
                f"live={token['size_bytes']} release={expected_size}"
            )
        if token.get("state") == "offloaded_cpu":
            raise RuntimeError(
                f"cached token released before restore for rank{rank} key={token_key}"
            )
        if token.get("state") not in (None, "gpu_live", "gpu_restored"):
            raise RuntimeError(
                f"cached token has invalid state for release: "
                f"rank{rank} key={token_key} state={token.get('state')}"
            )

        token["free_phase"] = phase
        token["free_ts_us"] = float(ts) * 1e3
        token["state"] = "freed"
        if self.record_tokens:
            self.cache_token_events.append({"action": "free", **token})
        self.cached_bytes[rank] -= token["size_bytes"]
        if self.cached_bytes[rank] < 0:
            raise RuntimeError(f"cached_bytes underflow for rank{rank}")

    def _find_live_cached_token(self, rank, token_key, expected_size):
        token_queue = self._cached_tokens_by_key[rank].get(token_key, [])
        for token_id in token_queue:
            token = self._live_cached_tokens[rank].get(token_id)
            if token is None:
                continue
            if token.get("state") in ("gpu_live", "gpu_restored"):
                if int(token["size_bytes"]) != int(expected_size):
                    raise RuntimeError(
                        f"offload token size mismatch for rank{rank} key={token_key}: "
                        f"token={token['size_bytes']} offload={expected_size}"
                    )
                return token
        raise RuntimeError(
            f"missing live GPU cache token for offload: rank{rank} key={token_key}"
        )

    def offload_cached_token(self, rank, ts, *, token_key, group_key, size_bytes):
        size = int(size_bytes)
        if size <= 0:
            return
        group_lookup_key = (rank, group_key)
        if group_lookup_key in self._offloaded_tokens_by_group:
            return
        token = self._find_live_cached_token(rank, token_key, size)
        token["state"] = "offloaded_cpu"
        token["offload_group_key"] = group_key
        token["offload_ts_us"] = float(ts) * 1e3
        self._offloaded_tokens_by_group[group_lookup_key] = token["token_id"]
        self.cached_bytes[rank] -= size
        if self.cached_bytes[rank] < 0:
            raise RuntimeError(f"cached_bytes underflow for rank{rank}")
        if self.record_tokens:
            self.cache_token_events.append({"action": "offload_release", **token})
        total = self.static_bytes[rank] + self.cached_bytes[rank]
        self._append_counter(
            rank,
            ts,
            total,
            "offload",
            token["op_name"],
            "offload_release",
            token["token_scope"],
        )

    def finish_offload_iteration(self):
        remaining = [key for key, token_id in self._offloaded_tokens_by_group.items()
                     if token_id in self._live_cached_tokens[key[0]]]
        if remaining:
            raise RuntimeError(f"offload iteration has live cache tokens: {remaining}")
        self._offloaded_tokens_by_group.clear()

    def restore_offloaded_token(self, rank, ts, *, group_key):
        group_lookup_key = (rank, group_key)
        token_id = self._offloaded_tokens_by_group.get(group_lookup_key)
        if token_id is None:
            return
        token = self._live_cached_tokens[rank].get(token_id)
        if token is None:
            raise RuntimeError(
                f"offload group points to freed token: rank{rank} group={group_key}"
            )
        if token.get("state") == "gpu_restored":
            return
        if token.get("state") != "offloaded_cpu":
            raise RuntimeError(
                f"offload restore expected offloaded_cpu token, got "
                f"rank{rank} group={group_key} state={token.get('state')}"
            )
        token["state"] = "gpu_restored"
        token["restore_ts_us"] = float(ts) * 1e3
        self.cached_bytes[rank] += int(token["size_bytes"])
        if self.record_tokens:
            self.cache_token_events.append({"action": "offload_restore", **token})
        total = self.static_bytes[rank] + self.cached_bytes[rank]
        self._append_counter(
            rank,
            ts,
            total,
            "offload",
            token["op_name"],
            "offload_restore",
            token["token_scope"],
        )

    def _append_counter(self, rank, ts, allocated_bytes, phase, op_name, kind, scope=""):
        allocated_bytes = int(allocated_bytes)
        pending = self.d2h_sources.get(rank)
        retained = 0
        if pending:
            for group, (end, size, _) in list(pending.items()):
                if ts >= end:
                    del pending[group]
                else:
                    retained += size
            allocated_bytes += retained
        rank_name = f"rank{rank}"
        is_peak = (
            rank_name not in self._peak_location_by_rank
            or allocated_bytes > self.peak_bytes[rank]
        )
        self.peak_bytes[rank] = max(self.peak_bytes[rank], allocated_bytes)
        if phase in ("optimizer_param_sync", "tensor_stats_optimizer", "optimizer_entry", "optimizer_exit"):
            self._optimizer_peak_allocated_by_rank[rank_name] = max(
                self._optimizer_peak_allocated_by_rank[rank_name], allocated_bytes
            )
        else:
            self._training_peak_allocated_by_rank[rank_name] = max(
                self._training_peak_allocated_by_rank[rank_name], allocated_bytes
            )
        if not (is_peak or self.record_events or self.record_snapshots):
            return
        counters = {
            "allocated_bytes": allocated_bytes,
            "static_bytes": int(self.static_bytes[rank]),
            "cached_bytes": int(self.cached_bytes[rank]),
            "temp_bytes": max(0, allocated_bytes - self.static_bytes[rank] - self.cached_bytes[rank]),
            "cached_token_count": len(self._live_cached_tokens[rank]),
            "phase": phase,
            "op_name": op_name,
            "kind": kind,
        }
        if retained:
            counters['d2h_source_bytes'] = retained
            counters['d2h_groups'] = [item[2] for item in pending.values()]
        if self.record_events:
            self.events.append({
                "name": "mem", "cat": "memory", "ph": "C",
                "ts": float(ts) * 1e3, "pid": rank_name, "args": counters,
            })
        if is_peak or self.record_snapshots:
            sample = {
                "rank": rank_name, "ts_us": float(ts) * 1e3,
                **counters, **self._parse_scope_tags(scope),
            }
            if is_peak:
                self._peak_location_by_rank[rank_name] = sample
            if self.record_snapshots:
                self.snapshots.append(sample)

    def init_rank(self, rank, static_bytes):
        self.static_bytes[rank] = int(static_bytes)
        self.cached_bytes[rank] = 0
        self._append_counter(rank, 0.0, self.static_bytes[rank], "init", "static", "init")

    def phase_start(self, rank, ts, profile: OpMemoryProfile, phase):
        if phase in ("fwd", "recompute_fwd"):
            self._tensor_stats_events(rank, ts, profile, phase, profile.tensor_stats_pre)
        base = self.static_bytes[rank] + self.cached_bytes[rank]
        peak = base + profile.phase_peak_no_cache(phase)
        self._append_counter(rank, ts, base, phase, profile.op_name, "start", profile.cache_token_scope)
        self._append_counter(rank, ts + 1e-9, peak, phase, profile.op_name, "peak", profile.cache_token_scope)

    def phase_end(self, rank, ts, profile: OpMemoryProfile, phase):
        key = self._weight_grad_group(rank, profile)
        if key is not None:
            if phase == "fwd":
                self._weight_grad_pending[key] += 1
            elif phase == profile.weight_grad_release_phase:
                self._finish_weight_grad_use(rank, ts, profile)
        if profile.phase_allocates_cache(phase):
            self._allocate_cached_token(rank, ts, profile, phase, int(profile.cache_size_bytes))
        for token in profile.extra_cache_tokens:
            if phase != token.get("alloc_phase"):
                continue
            extra_profile = OpMemoryProfile(
                op_name=token["op_name"],
                cache_size_bytes=int(token["size_bytes"]),
                cache_alloc_phase=phase,
                cache_release_phase=token.get("release_phase", "bwd"),
                cache_token_scope=token.get("token_scope", profile.cache_token_scope),
                cache_token_key_override=token.get("token_key"),
            )
            self._allocate_cached_token(
                rank,
                ts,
                extra_profile,
                phase,
                int(token["size_bytes"]),
            )
        self._tensor_stats_events(rank, ts, profile, phase, profile.tensor_stats_post.get(phase, []))
        if profile.phase_releases_cache(phase):
            self._free_cached_token(rank, ts, profile, phase)
        for token in profile.extra_cache_tokens:
            if phase != token.get("release_phase", "bwd"):
                continue
            extra_profile = OpMemoryProfile(
                op_name=token["op_name"],
                cache_size_bytes=int(token["size_bytes"]),
                cache_token_scope=token.get("token_scope", profile.cache_token_scope),
                cache_token_key_override=token.get("token_key"),
            )
            self._free_cached_token(rank, ts, extra_profile, phase)
        total = self.static_bytes[rank] + self.cached_bytes[rank]
        self._append_counter(rank, ts, total, phase, profile.op_name, "end", profile.cache_token_scope)

    def release_stats_results(self, rank, ts):
        for result in self.stats_results.pop(rank, {}).values():
            self._free_cached_token(rank, ts, result, 'after_optimizer')

    def _tensor_stats_events(self, rank, ts, profile, phase, hooks):
        # Hook invocations are serial. Workspace is released between probes;
        # retain the schedule's actual live cache, not a static PP multiplier.
        for hook in hooks:
            base = self.static_bytes[rank] + self.cached_bytes[rank]
            name = "tensor_stats." + hook['name'] + ":" + profile.op_name
            self._append_counter(rank, ts, base + hook['temporary_bytes'],
                                 "tensor_stats_" + phase, name, "peak", profile.cache_token_scope)
            size = hook.get('result_bytes', 0)
            if size:
                chunk = self._parse_scope_tags(profile.cache_token_scope or profile.op_name)['chunk']
                key = f'{chunk}:{name}'
                if key not in self.stats_results[rank]:
                    result = OpMemoryProfile(op_name=name, cache_size_bytes=size,
                                             cache_token_key_override='stats.result:' + key)
                    self._allocate_cached_token(rank, ts, result, phase, size)
                    self.stats_results[rank][key] = result
                    base += size
                    self._append_counter(rank, ts, base, 'tensor_stats_' + phase,
                                         name, 'peak', profile.cache_token_scope)
            self._append_counter(rank, ts, base, "tensor_stats_" + phase,
                                 name, "end", profile.cache_token_scope)

    def summary(self):
        peaks = dict(self._peak_location_by_rank)
        optimizer_peaks = {
            f"rank{rank}": self._optimizer_peak_allocated_by_rank.get(
                f"rank{rank}", int(self.static_bytes[rank])
            )
            for rank in self.static_bytes
        }
        return {
            "training_peak_allocated_bytes_by_rank": dict(self._training_peak_allocated_by_rank),
            "rank_memory_detail": self.rank_memory_metadata,
            "cumulative_peak_allocated_bytes_by_rank": {
                f"rank{rank}": max(self.peak_bytes[rank], self.rank_memory_metadata.get(
                    f"rank{rank}", {}).get("checkpoint_load_peak_bytes", 0))
                for rank in self.static_bytes
            },
            "peak_location_by_rank": peaks,
            "optimizer_peak_allocated_bytes_by_rank": optimizer_peaks,
            "iteration_end_allocated_bytes_by_rank": {
                f"rank{rank}": self.static_bytes[rank] + self.cached_bytes[rank]
                for rank in self.static_bytes
            },
            "static_allocated_bytes_by_rank": {
                f"rank{rank}": int(v) for rank, v in sorted(self.static_bytes.items())
            },
            "peak_allocated_bytes_by_rank": {
                f"rank{rank}": int(v) for rank, v in sorted(self.peak_bytes.items())
            },
        }

    def snapshot(self):
        return {
            "schema": "simumax_memory_snapshot_v1",
            "notes": [
                "allocated_bytes includes static + cached + temporary op-local peak bytes",
                "temp_bytes is derived as allocated_bytes - static_bytes - cached_bytes",
                "cached_bytes represents currently live activation cache retained for backward",
                "cache_tokens records first-hand cached activation lifetime tracked by the simulator",
            ],
            "events": self.snapshots,
            "cache_tokens": self.cache_token_events,
        }

    def memory_viz_snapshot(self):
        """Build a minimal torch.cuda.memory._snapshot()-compatible payload."""

        def _rank_to_device(rank_name: str) -> int:
            if isinstance(rank_name, int):
                return rank_name
            if isinstance(rank_name, str) and rank_name.startswith("rank"):
                return int(rank_name[4:])
            return int(rank_name)

        def _frame(op_name: str, phase: str, kind: str, component: str, microbatch=None, chunk=None):
            tags = []
            if microbatch is not None:
                tags.append(f"mb{microbatch}")
            if chunk is not None:
                tags.append(f"chunk{chunk}")
            tag_suffix = f"[{','.join(tags)}]" if tags else ""
            return [
                {
                    "filename": "simumax",
                    "line": 0,
                    "name": f"{component}:{phase}:{kind}:{op_name}{tag_suffix}",
                }
            ]

        def _alloc_from_stack(active_stack, size, component):
            remain = int(size)
            while remain > 0 and active_stack[component]:
                pop_idx = 0 if component == "cached" else -1
                block = active_stack[component][pop_idx]
                if block["size"] <= remain:
                    remain -= block["size"]
                    yield {"freed": active_stack[component].pop(pop_idx), "realloc": None}
                    continue
                freed = {
                    "addr": block["addr"],
                    "size": remain,
                    "frames": block["frames"],
                }
                remainder = {
                    "addr": block["addr"] + remain,
                    "size": block["size"] - remain,
                    "frames": block["frames"],
                }
                active_stack[component][pop_idx] = remainder
                remain = 0
                yield {"freed": freed, "realloc": remainder}
            if remain != 0:
                raise RuntimeError(f"free underflow in memory_viz export for {component}: {remain}")

        def _token_event_ts(event):
            action = event["action"]
            if action == "alloc":
                return event["alloc_ts_us"]
            if action == "offload_release":
                return event["offload_ts_us"]
            if action == "offload_restore":
                return event["restore_ts_us"]
            if action == "free":
                return event["free_ts_us"]
            raise ValueError(f"Unsupported cache token event action: {action}")

        def _token_event_order(event):
            return {
                "alloc": 0,
                "offload_release": 1,
                "offload_restore": 2,
                "free": 3,
            }.get(event["action"], 9)

        max_device = -1
        ranks = sorted({snapshot["rank"] for snapshot in self.snapshots}, key=_rank_to_device)
        snapshots_by_rank = defaultdict(list)
        for event in self.snapshots:
            snapshots_by_rank[event["rank"]].append(event)
        token_events_by_rank = defaultdict(list)
        for event in self.cache_token_events:
            token_events_by_rank[event["rank"]].append(event)
        if ranks:
            max_device = max(_rank_to_device(rank) for rank in ranks)

        snapshot = {
            "device_traces": [[] for _ in range(max_device + 1)],
            "segments": [],
        }

        for rank_name in ranks:
            device = _rank_to_device(rank_name)
            rank_events = list(snapshots_by_rank[rank_name])
            rank_token_events = list(token_events_by_rank[rank_name])
            rank_events.sort(
                key=lambda event: (
                    0 if event["phase"] == "init" and event["kind"] == "init" else 1,
                    event["ts_us"],
                    {"init": 0, "start": 1, "peak": 2, "end": 3}.get(event["kind"], 9),
                )
            )
            rank_token_events.sort(
                key=lambda event: (
                    _token_event_ts(event),
                    _token_event_order(event),
                    event["token_id"],
                )
            )
            dynamic_required = 0
            probe_state = {"static": 0, "cached": 0, "temp": 0}
            for event in rank_events:
                new_state = {
                    "static": int(event["static_bytes"]),
                    "cached": int(event["cached_bytes"]),
                    "temp": int(event["temp_bytes"]),
                }
                for component in ("cached", "temp"):
                    delta = new_state[component] - probe_state[component]
                    if delta > 0:
                        dynamic_required += int(delta)
                    probe_state[component] = new_state[component]
            dynamic_required = max(
                dynamic_required,
                sum(int(event["size_bytes"]) for event in rank_token_events if event["action"] == "alloc"),
            )
            static_size = int(self.static_bytes[device])
            base_addr = (device + 1) << 40
            static_addr = base_addr
            dynamic_next_addr = base_addr + static_size
            active_stack = {"static": [], "cached": [], "temp": []}
            active_cached_tokens = {}
            final_blocks = []
            current = {"static": 0, "cached": 0, "temp": 0}
            emitted_init_snapshot = False
            peak_bytes = int(max(self.peak_bytes[device], dynamic_required + static_size))

            if peak_bytes > 0:
                snapshot["device_traces"][device].append(
                    {
                        "action": "segment_alloc",
                        "addr": base_addr,
                        "size": peak_bytes,
                        "stream": 0,
                        "frames": [],
                    }
                )

            token_idx = 0

            def _drain_token_events(up_to_ts_us, include_equal):
                nonlocal token_idx, dynamic_next_addr
                while token_idx < len(rank_token_events):
                    token_event = rank_token_events[token_idx]
                    token_ts = _token_event_ts(token_event)
                    if token_ts > up_to_ts_us or (token_ts == up_to_ts_us and not include_equal):
                        break
                    if token_event["action"] == "alloc":
                        block = {
                            "addr": dynamic_next_addr,
                            "size": int(token_event["size_bytes"]),
                            "frames": _frame(
                                token_event["op_name"],
                                token_event["alloc_phase"],
                                "alloc",
                                "cached",
                                token_event.get("microbatch"),
                                token_event.get("chunk"),
                            ),
                        }
                        dynamic_next_addr += block["size"]
                        active_cached_tokens[token_event["token_id"]] = block
                        snapshot["device_traces"][device].append(
                            {
                                "action": "alloc",
                                "addr": block["addr"],
                                "size": block["size"],
                                "stream": 0,
                                "frames": block["frames"],
                            }
                        )
                    elif token_event["action"] == "offload_release":
                        block = active_cached_tokens.pop(token_event["token_id"])
                        snapshot["device_traces"][device].append(
                            {
                                "action": "free_requested",
                                "addr": block["addr"],
                                "size": block["size"],
                                "stream": 0,
                                "frames": block["frames"],
                            }
                        )
                        snapshot["device_traces"][device].append(
                            {
                                "action": "free_completed",
                                "addr": block["addr"],
                                "size": block["size"],
                                "stream": 0,
                                "frames": block["frames"],
                            }
                        )
                        final_blocks.append(
                            {
                                "address": block["addr"],
                                "size": block["size"],
                                "requested_size": block["size"],
                                "state": "inactive",
                                "frames": block["frames"],
                            }
                        )
                    elif token_event["action"] == "offload_restore":
                        block = {
                            "addr": dynamic_next_addr,
                            "size": int(token_event["size_bytes"]),
                            "frames": _frame(
                                token_event["op_name"],
                                "offload",
                                "restore",
                                "cached",
                                token_event.get("microbatch"),
                                token_event.get("chunk"),
                            ),
                        }
                        dynamic_next_addr += block["size"]
                        active_cached_tokens[token_event["token_id"]] = block
                        snapshot["device_traces"][device].append(
                            {
                                "action": "alloc",
                                "addr": block["addr"],
                                "size": block["size"],
                                "stream": 0,
                                "frames": block["frames"],
                            }
                        )
                    elif token_event["action"] == "free":
                        block = active_cached_tokens.pop(token_event["token_id"])
                        snapshot["device_traces"][device].append(
                            {
                                "action": "free_requested",
                                "addr": block["addr"],
                                "size": block["size"],
                                "stream": 0,
                                "frames": block["frames"],
                            }
                        )
                        snapshot["device_traces"][device].append(
                            {
                                "action": "free_completed",
                                "addr": block["addr"],
                                "size": block["size"],
                                "stream": 0,
                                "frames": block["frames"],
                            }
                        )
                        final_blocks.append(
                            {
                                "address": block["addr"],
                                "size": block["size"],
                                "requested_size": block["size"],
                                "state": "inactive",
                                "frames": block["frames"],
                            }
                        )
                    else:
                        raise ValueError(
                            f"Unsupported cache token event action: {token_event['action']}"
                        )
                    token_idx += 1

            for event in rank_events:
                _drain_token_events(event["ts_us"], include_equal=False)

                if (
                    not emitted_init_snapshot
                    and not (event["phase"] == "init" and event["kind"] == "init")
                ):
                    snapshot["device_traces"][device].append(
                        {
                            "action": "snapshot",
                            "stream": 0,
                    "frames": _frame("static", "init", "snapshot", "static"),
                }
            )
                    emitted_init_snapshot = True
                new_state = {
                    "static": int(event["static_bytes"]),
                    "cached": int(event["cached_bytes"]),
                    "temp": int(event["temp_bytes"]),
                }
                for component in ("static", "cached", "temp"):
                    prev = current[component]
                    nxt = new_state[component]
                    delta = nxt - prev
                    if component == "cached":
                        current[component] = nxt
                        continue
                    if delta > 0:
                        if component == "static":
                            addr = static_addr + prev
                        else:
                            addr = dynamic_next_addr
                            dynamic_next_addr += int(delta)
                        block = {
                            "addr": addr,
                            "size": int(delta),
                            "frames": _frame(
                                event["op_name"],
                                event["phase"],
                                event["kind"],
                                component,
                                event.get("microbatch"),
                                event.get("chunk"),
                            ),
                        }
                        active_stack[component].append(block.copy())
                        snapshot["device_traces"][device].append(
                            {
                                "action": "alloc",
                                "addr": block["addr"],
                                "size": block["size"],
                                "stream": 0,
                                "frames": block["frames"],
                            }
                        )
                    elif delta < 0:
                        for item in _alloc_from_stack(active_stack, -delta, component):
                            block = item["freed"]
                            if component != "static":
                                snapshot["device_traces"][device].append(
                                    {
                                        "action": "free_requested",
                                        "addr": block["addr"],
                                        "size": block["size"],
                                        "stream": 0,
                                        "frames": block["frames"],
                                    }
                                )
                                snapshot["device_traces"][device].append(
                                    {
                                        "action": "free_completed",
                                        "addr": block["addr"],
                                        "size": block["size"],
                                        "stream": 0,
                                        "frames": block["frames"],
                                    }
                                )
                                if item["realloc"] is not None:
                                    snapshot["device_traces"][device].append(
                                        {
                                            "action": "alloc",
                                            "addr": item["realloc"]["addr"],
                                            "size": item["realloc"]["size"],
                                            "stream": 0,
                                            "frames": item["realloc"]["frames"],
                                        }
                                    )
                            final_blocks.append(
                                {
                                    "address": block["addr"],
                                    "size": block["size"],
                                    "requested_size": block["size"],
                                    "state": "inactive",
                                    "frames": block["frames"],
                                }
                            )
                    current[component] = nxt

                _drain_token_events(event["ts_us"], include_equal=True)

            if not emitted_init_snapshot:
                snapshot["device_traces"][device].append(
                    {
                        "action": "snapshot",
                        "stream": 0,
                        "frames": _frame("static", "init", "snapshot", "static"),
                    }
                )

            active_blocks = []
            for component in ("static", "cached", "temp"):
                blocks = (
                    active_cached_tokens.values()
                    if component == "cached"
                    else active_stack[component]
                )
                for block in blocks:
                    active_blocks.append(
                        {
                            "address": block["addr"],
                            "size": block["size"],
                            "requested_size": block["size"],
                            "state": "active_allocated",
                            "frames": block["frames"],
                        }
                    )

            all_blocks = sorted(final_blocks + active_blocks, key=lambda block: block["address"])
            blocks = []
            cursor = base_addr
            segment_end = base_addr + peak_bytes
            for block in all_blocks:
                if cursor < block["address"]:
                    blocks.append({"size": block["address"] - cursor, "state": "inactive"})
                blocks.append(
                    {
                        "size": block["size"],
                        "requested_size": block.get("requested_size", block["size"]),
                        "frames": block.get("frames", []),
                        "state": block["state"],
                    }
                )
                cursor = block["address"] + block["size"]
            if cursor < segment_end:
                blocks.append({"size": segment_end - cursor, "state": "inactive"})

            snapshot["segments"].append(
                {
                    "device": device,
                    "address": base_addr,
                    "total_size": segment_end - base_addr,
                    "stream": 0,
                    "segment_type": "large",
                    "allocated_size": int(self.static_bytes[device] + self.cached_bytes[device]),
                    "active_size": int(self.static_bytes[device] + self.cached_bytes[device]),
                    "blocks": blocks if blocks else [{"size": max(peak_bytes, 1), "state": "inactive"}],
                }
            )

        return snapshot
