"""Family-agnostic overlap event engine.

This module owns the common IR and semantics: events, streams, dependencies,
tensor lifetimes, timeline rendering, and rendezvous completion policies. It
must not encode TP, CP, EP, or offload-specific schedule construction rules.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


COMPUTE_KIND = "compute"
COMM_KIND = "comm"
WAIT_KIND = "wait"


@dataclass(frozen=True)
class OverlapEvent:
    """One operation in a module-local overlap schedule."""

    id: str
    phase: str = ""
    kind: str = COMPUTE_KIND
    stream: str = "compute"
    duration_ms: float = 0.0
    deps: Tuple[str, ...] = ()
    inputs: Tuple[str, ...] = ()
    outputs: Tuple[str, ...] = ()
    saves_for_bwd: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "deps", tuple(self.deps))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "saves_for_bwd", tuple(self.saves_for_bwd))
        if self.duration_ms < 0:
            raise ValueError(f"event {self.id} has negative duration: {self.duration_ms}")
        if not self.id:
            raise ValueError("overlap event id must be non-empty")
        if not self.stream:
            raise ValueError(f"event {self.id} stream must be non-empty")


@dataclass(frozen=True)
class ScheduledEvent:
    """A scheduled event with concrete start/end timestamps."""

    id: str
    phase: str
    kind: str
    stream: str
    start_ms: float
    end_ms: float
    duration_ms: float
    deps: Tuple[str, ...] = ()
    inputs: Tuple[str, ...] = ()
    outputs: Tuple[str, ...] = ()
    saves_for_bwd: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "phase": self.phase,
            "kind": self.kind,
            "stream": self.stream,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "duration_ms": self.duration_ms,
            "deps": list(self.deps),
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "saves_for_bwd": list(self.saves_for_bwd),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class TensorLifetime:
    """Best-effort local tensor lifetime derived from scheduled events."""

    tensor_id: str
    producer_event: str | None
    first_use_ms: float
    last_use_ms: float
    last_user_event: str | None
    saved_for_bwd: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tensor_id": self.tensor_id,
            "producer_event": self.producer_event,
            "first_use_ms": self.first_use_ms,
            "last_use_ms": self.last_use_ms,
            "last_user_event": self.last_user_event,
            "saved_for_bwd": self.saved_for_bwd,
        }


@dataclass(frozen=True)
class ScheduleResult:
    """Result of scheduling a module-local overlap event graph."""

    makespan_ms: float
    exposed_comm_ms: float
    exposed_wait_ms: float
    stream_records: Dict[str, List[ScheduledEvent]]
    event_records: List[ScheduledEvent]
    tensor_lifetimes: Dict[str, TensorLifetime]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "makespan_ms": self.makespan_ms,
            "exposed_comm_ms": self.exposed_comm_ms,
            "exposed_wait_ms": self.exposed_wait_ms,
            "stream_records": {
                stream: [event.to_dict() for event in events]
                for stream, events in self.stream_records.items()
            },
            "event_records": [event.to_dict() for event in self.event_records],
            "tensor_lifetimes": {
                tensor_id: lifetime.to_dict()
                for tensor_id, lifetime in self.tensor_lifetimes.items()
            },
        }


@dataclass(frozen=True)
class ConsumerWaitSpec:
    """One async operation whose result is consumed by a compute-side event.

    This is the small common shape behind TP comm waits, offload H2D waits, and
    similar overlap cases: an async lane may start once ``trigger_ready_ms`` is
    reached, while the compute consumer reaches the dependency at
    ``consumer_ready_ms``.  Any async tail past the consumer is exposed wait.
    """

    id: str
    async_duration_ms: float
    trigger_ready_ms: float
    consumer_ready_ms: float
    async_stream: str = "async"
    skipped_async: bool = False
    affects_async_tail: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.id:
            raise ValueError("consumer-wait spec id must be non-empty")
        if not self.async_stream:
            raise ValueError(f"consumer-wait spec {self.id} stream must be non-empty")
        for field_name in ("async_duration_ms", "trigger_ready_ms", "consumer_ready_ms"):
            value = getattr(self, field_name)
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative for {self.id}: {value}")


@dataclass(frozen=True)
class ConsumerWaitRecord:
    """Scheduled async operation plus exposed wait at its consumer."""

    id: str
    async_stream: str
    async_start_ms: float | None
    async_end_ms: float | None
    async_duration_ms: float
    trigger_ready_ms: float
    consumer_ready_ms: float
    exposed_wait_ms: float
    hidden_async_ms: float
    skipped_async: bool = False
    affects_async_tail: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "async_stream": self.async_stream,
            "async_start_ms": self.async_start_ms,
            "async_end_ms": self.async_end_ms,
            "async_duration_ms": self.async_duration_ms,
            "trigger_ready_ms": self.trigger_ready_ms,
            "consumer_ready_ms": self.consumer_ready_ms,
            "exposed_wait_ms": self.exposed_wait_ms,
            "hidden_async_ms": self.hidden_async_ms,
            "skipped_async": self.skipped_async,
            "affects_async_tail": self.affects_async_tail,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ConsumerWaitReplayResult:
    """Result of a consumer-wait replay over one or more async streams."""

    exposed_wait_ms: float
    hidden_async_ms: float
    async_duration_ms: float
    records: Tuple[ConsumerWaitRecord, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "exposed_wait_ms": self.exposed_wait_ms,
            "hidden_async_ms": self.hidden_async_ms,
            "async_duration_ms": self.async_duration_ms,
            "records": [record.to_dict() for record in self.records],
        }


@dataclass(frozen=True)
class Arrival:
    """One participant arrival for collective/rendezvous completion policies."""

    rank: int
    stream: str
    issue_t: float
    ready_t: float
    duration_ms: float
    op_id: str

    def __post_init__(self):
        if self.duration_ms < 0:
            raise ValueError(
                f"arrival {self.op_id} on rank {self.rank} has negative duration: {self.duration_ms}"
            )


def complete_simple_collective(arrivals: Sequence[Arrival], duration_ms: float | None = None) -> float:
    """Return completion time for a symmetric collective.

    The collective starts when the latest participant is ready and then runs for
    a common duration. If no duration is provided, all arrivals must carry the
    same duration.
    """

    if not arrivals:
        raise ValueError("collective completion requires at least one arrival")
    if duration_ms is None:
        durations = {arrival.duration_ms for arrival in arrivals}
        if len(durations) != 1:
            raise ValueError(
                "simple collective requires a common duration when duration_ms is omitted"
            )
        duration_ms = durations.pop()
    if duration_ms < 0:
        raise ValueError(f"collective duration must be non-negative: {duration_ms}")
    return max(arrival.ready_t for arrival in arrivals) + duration_ms


def complete_asymmetric_collective(arrivals: Sequence[Arrival]) -> float:
    """Return completion time when participants may have different durations."""

    if not arrivals:
        raise ValueError("collective completion requires at least one arrival")
    return max(arrival.ready_t + arrival.duration_ms for arrival in arrivals)


def complete_p2p(send: Arrival, recv: Arrival) -> float:
    """Return completion time for a two-sided p2p rendezvous."""

    return max(send.ready_t + send.duration_ms, recv.ready_t + recv.duration_ms)


def replay_consumer_waits(specs: Sequence[ConsumerWaitSpec]) -> ConsumerWaitReplayResult:
    """Replay async operations and compute consumer-visible wait.

    The caller supplies specs in logical launch order.  Each async stream is
    serialized independently.  ``skipped_async`` means the operation is modeled
    as ready before the local replay window, which is useful for steady-state
    boundary conditions such as an already-prefetched offload tensor.
    """

    stream_tail: Dict[str, float] = {}
    records: List[ConsumerWaitRecord] = []
    exposed_wait_ms = 0.0
    hidden_async_ms = 0.0
    async_duration_ms = 0.0

    for spec in specs:
        if spec.skipped_async:
            exposed = 0.0
            hidden = spec.async_duration_ms
            record = ConsumerWaitRecord(
                id=spec.id,
                async_stream=spec.async_stream,
                async_start_ms=None,
                async_end_ms=None,
                async_duration_ms=spec.async_duration_ms,
                trigger_ready_ms=spec.trigger_ready_ms,
                consumer_ready_ms=spec.consumer_ready_ms,
                exposed_wait_ms=exposed,
                hidden_async_ms=hidden,
                skipped_async=True,
                affects_async_tail=spec.affects_async_tail,
                metadata=spec.metadata,
            )
        else:
            async_start = max(
                stream_tail.get(spec.async_stream, 0.0),
                spec.trigger_ready_ms,
            )
            async_end = async_start + spec.async_duration_ms
            if spec.affects_async_tail:
                stream_tail[spec.async_stream] = async_end
            exposed = max(0.0, async_end - spec.consumer_ready_ms)
            hidden = max(0.0, spec.async_duration_ms - exposed)
            record = ConsumerWaitRecord(
                id=spec.id,
                async_stream=spec.async_stream,
                async_start_ms=async_start,
                async_end_ms=async_end,
                async_duration_ms=spec.async_duration_ms,
                trigger_ready_ms=spec.trigger_ready_ms,
                consumer_ready_ms=spec.consumer_ready_ms,
                exposed_wait_ms=exposed,
                hidden_async_ms=hidden,
                affects_async_tail=spec.affects_async_tail,
                metadata=spec.metadata,
            )
        exposed_wait_ms += exposed
        hidden_async_ms += hidden
        async_duration_ms += spec.async_duration_ms
        records.append(record)

    return ConsumerWaitReplayResult(
        exposed_wait_ms=exposed_wait_ms,
        hidden_async_ms=hidden_async_ms,
        async_duration_ms=async_duration_ms,
        records=tuple(records),
    )


def replay_event_consumer_waits(
    events: Sequence[OverlapEvent],
    async_kinds: Sequence[str] = (COMM_KIND,),
    async_streams: Sequence[str] | None = None,
    schedule_result: ScheduleResult | None = None,
) -> ConsumerWaitReplayResult:
    """Derive consumer-wait replay records from an overlap event graph.

    This is a lightweight bridge from the original event schedule abstraction
    to the consumer-wait abstraction used by offload and future TP perf timing.
    Each async event is replayed on its stream.  Its consumer is the first
    compute event that directly depends on it; if the async result leaves the
    local schedule, the consumer point is the local compute tail.

    The helper intentionally keeps the dependency model simple.  It is meant
    for module-local schedules where one async operation has at most one first
    compute-side consumer, which matches the currently supported TP bulk cases.
    """

    async_kind_set = set(async_kinds)
    async_stream_set = set(async_streams) if async_streams is not None else None
    if not events:
        return replay_consumer_waits(())

    result = schedule_events(events) if schedule_result is None else schedule_result
    scheduled_by_id = {event.id: event for event in result.event_records}
    stream_prev_end_by_id: Dict[str, float] = {}
    stream_tail: Dict[str, float] = {}
    for event in result.event_records:
        stream_prev_end_by_id[event.id] = stream_tail.get(event.stream, 0.0)
        stream_tail[event.stream] = event.end_ms

    compute_tail = max(
        (
            event.end_ms
            for event in result.event_records
            if event.kind == COMPUTE_KIND
        ),
        default=0.0,
    )
    specs: List[ConsumerWaitSpec] = []
    for event in result.event_records:
        if event.kind not in async_kind_set:
            continue
        if async_stream_set is not None and event.stream not in async_stream_set:
            continue
        trigger_ready = max(
            (scheduled_by_id[dep].end_ms for dep in event.deps),
            default=0.0,
        )
        consumer_ready = _event_consumer_ready_ms(
            async_event_id=event.id,
            events=events,
            scheduled_by_id=scheduled_by_id,
            stream_prev_end_by_id=stream_prev_end_by_id,
            compute_tail=compute_tail,
        )
        specs.append(
            ConsumerWaitSpec(
                id=event.id,
                async_duration_ms=event.duration_ms,
                trigger_ready_ms=trigger_ready,
                consumer_ready_ms=consumer_ready,
                async_stream=event.stream,
                metadata={
                    "source": "overlap_event_schedule",
                    "phase": event.phase,
                    "kind": event.kind,
                    "consumer_ready_source": (
                        "direct_compute_consumer"
                        if _has_direct_compute_consumer(event.id, events)
                        else "compute_tail"
                    ),
                    **dict(event.metadata),
                },
            )
        )

    return replay_consumer_waits(specs)


def load_overlap_events_from_json(
    json_path: str,
    duration_refs: Mapping[str, float] | None = None,
) -> Tuple[OverlapEvent, ...]:
    """Load an experimental overlap event spec from JSON."""

    with open(json_path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    return load_overlap_events_from_spec(spec, duration_refs=duration_refs)


def load_overlap_events_from_spec(
    spec: Mapping[str, Any],
    duration_refs: Mapping[str, float] | None = None,
) -> Tuple[OverlapEvent, ...]:
    """Convert an experimental real-derived spec into overlap events.

    This helper is intentionally small: it only resolves event fields and
    duration references. Scheduling semantics stay centralized in
    ``schedule_events``.
    """

    if not isinstance(spec, Mapping):
        raise ValueError("overlap schedule spec must be a mapping")
    schema_version = spec.get("schema_version", 1)
    if schema_version != 1:
        raise ValueError(f"unsupported overlap schedule schema_version: {schema_version}")

    raw_events = spec.get("events")
    if not isinstance(raw_events, list) or not raw_events:
        raise ValueError("overlap schedule spec must contain a non-empty events list")

    refs = {} if duration_refs is None else duration_refs
    return tuple(_event_from_spec(idx, raw_event, refs) for idx, raw_event in enumerate(raw_events))


def schedule_events(events: Sequence[OverlapEvent]) -> ScheduleResult:
    """Schedule a module-local event graph with deterministic list scheduling."""

    _validate_events(events)
    event_by_id = {event.id: event for event in events}
    original_index = {event.id: idx for idx, event in enumerate(events)}
    remaining = set(event_by_id)
    completed: Dict[str, ScheduledEvent] = {}
    stream_tail: Dict[str, float] = {}
    scheduled: List[ScheduledEvent] = []

    while remaining:
        ready = [
            event_by_id[event_id]
            for event_id in remaining
            if all(dep in completed for dep in event_by_id[event_id].deps)
        ]
        if not ready:
            blocked = {
                event_id: [dep for dep in event_by_id[event_id].deps if dep not in completed]
                for event_id in sorted(remaining, key=original_index.__getitem__)
            }
            raise ValueError(f"overlap schedule has a cycle or unsatisfied dependency: {blocked}")

        ready.sort(key=lambda event: original_index[event.id])
        for event in ready:
            dep_end = max((completed[dep].end_ms for dep in event.deps), default=0.0)
            start = max(stream_tail.get(event.stream, 0.0), dep_end)
            end = start + event.duration_ms
            scheduled_event = ScheduledEvent(
                id=event.id,
                phase=event.phase,
                kind=event.kind,
                stream=event.stream,
                start_ms=start,
                end_ms=end,
                duration_ms=event.duration_ms,
                deps=event.deps,
                inputs=event.inputs,
                outputs=event.outputs,
                saves_for_bwd=event.saves_for_bwd,
                metadata=event.metadata,
            )
            scheduled.append(scheduled_event)
            completed[event.id] = scheduled_event
            stream_tail[event.stream] = end
            remaining.remove(event.id)

    stream_records: Dict[str, List[ScheduledEvent]] = {}
    for event in scheduled:
        stream_records.setdefault(event.stream, []).append(event)

    makespan = max((event.end_ms for event in scheduled), default=0.0)
    compute_intervals = [
        (event.start_ms, event.end_ms)
        for event in scheduled
        if event.kind == COMPUTE_KIND and event.end_ms > event.start_ms
    ]
    comm_intervals = [
        (event.start_ms, event.end_ms)
        for event in scheduled
        if _is_transfer_kind(event.kind) and event.end_ms > event.start_ms
    ]
    wait_intervals = [
        (event.start_ms, event.end_ms)
        for event in scheduled
        if event.kind in (WAIT_KIND, "event_wait") and event.end_ms > event.start_ms
    ]

    return ScheduleResult(
        makespan_ms=makespan,
        exposed_comm_ms=_uncovered_duration(comm_intervals, compute_intervals),
        exposed_wait_ms=_interval_union_duration(wait_intervals),
        stream_records=stream_records,
        event_records=scheduled,
        tensor_lifetimes=_derive_tensor_lifetimes(scheduled),
    )


def render_schedule_timeline(
    schedule_result: ScheduleResult | Mapping[str, Any],
    width: int = 60,
) -> str:
    """Render a deterministic ASCII timeline for a schedule result.

    ``schedule_result`` may be a ``ScheduleResult`` or a dict from
    ``ScheduleResult.to_dict()`` / overlap debug export records.
    """

    if width < 10:
        raise ValueError(f"timeline width must be at least 10, got {width}")

    data = schedule_result.to_dict() if isinstance(schedule_result, ScheduleResult) else schedule_result
    if not isinstance(data, Mapping):
        raise ValueError("schedule_result must be a ScheduleResult or mapping")
    raw_events = data.get("event_records", [])
    if not isinstance(raw_events, Sequence) or isinstance(raw_events, (str, bytes)):
        raise ValueError("schedule_result event_records must be a sequence")

    events = [_timeline_event(raw_event) for raw_event in raw_events]
    makespan = float(
        data.get(
            "makespan_ms",
            max((event["end_ms"] for event in events), default=0.0),
        )
    )
    exposed_comm = float(data.get("exposed_comm_ms", 0.0))
    exposed_wait = float(data.get("exposed_wait_ms", 0.0))

    lines = [
        (
            f"makespan={makespan:.3f}ms "
            f"exposed_comm={exposed_comm:.3f}ms "
            f"exposed_wait={exposed_wait:.3f}ms"
        ),
        f"scale=0.000..{makespan:.3f}ms width={width}",
    ]
    stream_order = []
    for event in events:
        if event["stream"] not in stream_order:
            stream_order.append(event["stream"])

    for stream in stream_order:
        for event in (event for event in events if event["stream"] == stream):
            bar = _render_event_bar(event, makespan, width)
            lines.append(
                f"{stream:<12} |{bar}| "
                f"{event['id']} "
                f"[{event['start_ms']:.3f},{event['end_ms']:.3f}] "
                f"{event['kind']}"
            )
    return "\n".join(lines)


def _event_from_spec(
    idx: int,
    raw_event: Mapping[str, Any],
    duration_refs: Mapping[str, float],
) -> OverlapEvent:
    if not isinstance(raw_event, Mapping):
        raise ValueError(f"overlap event spec at index {idx} must be a mapping")
    if "id" not in raw_event:
        raise ValueError(f"overlap event spec at index {idx} is missing id")

    metadata = raw_event.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError(f"overlap event {raw_event['id']} metadata must be a mapping")
    metadata = dict(metadata)

    duration_ref = raw_event.get("duration_ref")
    if duration_ref is not None:
        if duration_ref not in duration_refs:
            raise ValueError(
                f"overlap event {raw_event['id']} references unknown duration_ref: {duration_ref}"
            )
        metadata.setdefault("duration_ref", duration_ref)

    return OverlapEvent(
        id=str(raw_event["id"]),
        phase=str(raw_event.get("phase", "")),
        kind=str(raw_event.get("kind", COMPUTE_KIND)),
        stream=str(raw_event.get("stream", "compute")),
        duration_ms=_resolve_event_duration(raw_event, duration_refs),
        deps=_tuple_field(raw_event, "deps"),
        inputs=_tuple_field(raw_event, "inputs"),
        outputs=_tuple_field(raw_event, "outputs"),
        saves_for_bwd=_tuple_field(raw_event, "saves_for_bwd"),
        metadata=metadata,
    )


def _resolve_event_duration(
    raw_event: Mapping[str, Any],
    duration_refs: Mapping[str, float],
) -> float:
    if "duration_ms" in raw_event:
        return float(raw_event["duration_ms"])
    duration_ref = raw_event.get("duration_ref")
    if duration_ref is None:
        return 0.0
    return float(duration_refs[duration_ref])


def _tuple_field(raw_event: Mapping[str, Any], field_name: str) -> Tuple[str, ...]:
    value = raw_event.get(field_name, ())
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"overlap event {raw_event.get('id')} field {field_name} must be a list")
    return tuple(str(item) for item in value)


def _event_consumer_ready_ms(
    async_event_id: str,
    events: Sequence[OverlapEvent],
    scheduled_by_id: Mapping[str, ScheduledEvent],
    stream_prev_end_by_id: Mapping[str, float],
    compute_tail: float,
) -> float:
    ready_times: List[float] = []
    for consumer in events:
        if consumer.kind != COMPUTE_KIND or async_event_id not in consumer.deps:
            continue
        other_dep_end = max(
            (
                scheduled_by_id[dep].end_ms
                for dep in consumer.deps
                if dep != async_event_id
            ),
            default=0.0,
        )
        ready_times.append(
            max(
                stream_prev_end_by_id.get(consumer.id, 0.0),
                other_dep_end,
            )
        )
    if ready_times:
        return min(ready_times)
    return compute_tail


def _has_direct_compute_consumer(
    async_event_id: str,
    events: Sequence[OverlapEvent],
) -> bool:
    return any(
        event.kind == COMPUTE_KIND and async_event_id in event.deps
        for event in events
    )


def _timeline_event(raw_event: ScheduledEvent | Mapping[str, Any]) -> Dict[str, Any]:
    event = raw_event.to_dict() if isinstance(raw_event, ScheduledEvent) else raw_event
    if not isinstance(event, Mapping):
        raise ValueError("schedule event record must be a ScheduledEvent or mapping")
    for field_name in ("id", "kind", "stream", "start_ms", "end_ms"):
        if field_name not in event:
            raise ValueError(f"schedule event record is missing {field_name}")
    return {
        "id": str(event["id"]),
        "kind": str(event["kind"]),
        "stream": str(event["stream"]),
        "start_ms": float(event["start_ms"]),
        "end_ms": float(event["end_ms"]),
    }


def _render_event_bar(event: Mapping[str, Any], makespan: float, width: int) -> str:
    bar = ["."] * width
    mark = _timeline_mark(event["kind"])
    if makespan <= 0:
        bar[0] = mark
        return "".join(bar)

    start = max(0.0, min(float(event["start_ms"]), makespan))
    end = max(start, min(float(event["end_ms"]), makespan))
    start_idx = min(width - 1, int(start / makespan * width))
    if end == start:
        end_idx = start_idx + 1
    else:
        end_idx = int((end / makespan * width) + 0.999999)
    end_idx = max(start_idx + 1, min(width, end_idx))
    for idx in range(start_idx, end_idx):
        bar[idx] = mark
    return "".join(bar)


def _timeline_mark(kind: str) -> str:
    if kind == COMPUTE_KIND:
        return "#"
    if _is_transfer_kind(kind):
        return "="
    if kind in (WAIT_KIND, "event_wait"):
        return "-"
    return "+"


def _is_transfer_kind(kind: str) -> bool:
    return kind == COMM_KIND or kind in {"offload_d2h", "offload_h2d"}


def _validate_events(events: Sequence[OverlapEvent]) -> None:
    seen = set()
    for event in events:
        if event.id in seen:
            raise ValueError(f"duplicate overlap event id: {event.id}")
        seen.add(event.id)
    missing = {
        dep
        for event in events
        for dep in event.deps
        if dep not in seen
    }
    if missing:
        raise ValueError(f"overlap schedule references missing dependencies: {sorted(missing)}")


def _interval_union_duration(intervals: Iterable[Tuple[float, float]]) -> float:
    merged = _merge_intervals(intervals)
    return sum(end - start for start, end in merged)


def _uncovered_duration(
    intervals: Iterable[Tuple[float, float]],
    covered_by: Iterable[Tuple[float, float]],
) -> float:
    covers = _merge_intervals(covered_by)
    total = 0.0
    for start, end in intervals:
        cursor = start
        for cover_start, cover_end in covers:
            if cover_end <= cursor:
                continue
            if cover_start >= end:
                break
            if cover_start > cursor:
                total += cover_start - cursor
            cursor = max(cursor, cover_end)
            if cursor >= end:
                break
        if cursor < end:
            total += end - cursor
    return total


def _merge_intervals(intervals: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
    valid = sorted((start, end) for start, end in intervals if end > start)
    if not valid:
        return []
    merged = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _derive_tensor_lifetimes(events: Sequence[ScheduledEvent]) -> Dict[str, TensorLifetime]:
    produced_by: Dict[str, ScheduledEvent] = {}
    first_use: Dict[str, float] = {}
    last_use: Dict[str, Tuple[float, str]] = {}
    saved_for_bwd = set()
    makespan = max((event.end_ms for event in events), default=0.0)

    for event in events:
        for tensor_id in event.outputs:
            produced_by.setdefault(tensor_id, event)
            first_use.setdefault(tensor_id, event.end_ms)
            _update_last_use(last_use, tensor_id, event.end_ms, event.id)
        for tensor_id in event.inputs:
            first_use.setdefault(tensor_id, event.start_ms)
            _update_last_use(last_use, tensor_id, event.end_ms, event.id)
        for tensor_id in event.saves_for_bwd:
            saved_for_bwd.add(tensor_id)
            first_use.setdefault(tensor_id, event.end_ms)
            _update_last_use(last_use, tensor_id, max(event.end_ms, makespan), event.id)

    lifetimes = {}
    for tensor_id in sorted(first_use):
        producer = produced_by.get(tensor_id)
        last_ts, last_event = last_use.get(tensor_id, (first_use[tensor_id], None))
        lifetimes[tensor_id] = TensorLifetime(
            tensor_id=tensor_id,
            producer_event=None if producer is None else producer.id,
            first_use_ms=first_use[tensor_id],
            last_use_ms=last_ts,
            last_user_event=last_event,
            saved_for_bwd=tensor_id in saved_for_bwd,
        )
    return lifetimes


def _update_last_use(
    last_use: Dict[str, Tuple[float, str]],
    tensor_id: str,
    use_t: float,
    event_id: str,
) -> None:
    prev = last_use.get(tensor_id)
    if prev is None or use_t >= prev[0]:
        last_use[tensor_id] = (use_t, event_id)
