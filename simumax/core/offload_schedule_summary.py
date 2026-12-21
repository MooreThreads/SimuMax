"""Fine-grained activation offload schedule summary helpers."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path


OFFLOAD_EVENT_NAMES = {
    "fwd_d2h",
    "bwd_h2d",
    "group_commit_forward",
    "group_commit_backward",
    "group_start_forward",
    "group_start_backward",
    "pre_reload_last_layer",
    "bulk_reload_group",
    "tensor_pop",
}

TRIGGER_NAMES = {
    "pre_reload_last_layer",
    "bulk_reload_group",
    "tensor_pop",
}


def _load_trace_events(trace_path):
    if isinstance(trace_path, (list, tuple)):
        return [event for event in trace_path if event.get("ph") == "X"]
    opener = gzip.open if str(trace_path).endswith(".gz") else open
    with opener(trace_path, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    events = payload.get("traceEvents", payload) if isinstance(payload, dict) else payload
    return [event for event in events if event.get("ph") == "X"]


def _event_ms(event):
    start = float(event.get("ts", 0.0)) / 1000.0
    dur = float(event.get("dur") or 0.0) / 1000.0
    return start, start + dur, dur


def _dep_by_name(event_info, name):
    for dep in event_info.get("wait_deps", []):
        if dep.get("name") == name:
            return dep
    return None


def _dep_time(event_info, name):
    dep = _dep_by_name(event_info, name)
    if dep is None:
        return None
    value = dep.get("time_ms")
    return float(value) if value is not None else None


def _offload_event_info(event):
    args = event.get("args", {}) or {}
    offload = dict(args.get("offload") or {})
    start, end, dur = _event_ms(event)
    return {
        "name": event.get("name"),
        "rank": str(event.get("pid")),
        "lane": args.get("lane"),
        "start_ms": start,
        "end_ms": end,
        "duration_ms": dur,
        "group_key": offload.get("group_key"),
        "group_name": offload.get("group_name"),
        "offload_bytes": int(offload.get("offload_bytes") or 0),
        "reload_mode": offload.get("reload_mode"),
        "wait_ms": float(offload.get("wait_ms") or 0.0),
        "prefetched": offload.get("prefetched"),
        "wait_deps": list(offload.get("wait_deps") or []),
    }


def _collect_trace_groups(events):
    groups = {}
    for event in events:
        name = event.get("name")
        if name not in OFFLOAD_EVENT_NAMES:
            continue
        info = _offload_event_info(event)
        group_key = info.get("group_key")
        if group_key is None:
            continue
        key = (info["rank"], group_key)
        group = groups.setdefault(
            key,
            {
                "rank": info["rank"],
                "group_key": group_key,
                "group_name": info.get("group_name"),
                "offload_bytes": info.get("offload_bytes", 0),
                "events": {},
                "triggers": [],
            },
        )
        if info.get("group_name") and not group.get("group_name"):
            group["group_name"] = info["group_name"]
        if info.get("offload_bytes"):
            group["offload_bytes"] = max(group.get("offload_bytes", 0), info["offload_bytes"])
        if name in TRIGGER_NAMES:
            group["triggers"].append(info)
        else:
            group["events"][name] = info
    return groups


def _flatten_schedule_records(schedule_records):
    if not schedule_records:
        return []
    if isinstance(schedule_records, list):
        return list(schedule_records)
    flattened = []
    for chunk_name, records in schedule_records.items():
        for record in records or []:
            item = dict(record)
            item.setdefault("chunk_name", chunk_name)
            flattened.append(item)
    return flattened


def _schedule_record_summary(schedule_records):
    records = [
        record
        for record in _flatten_schedule_records(schedule_records)
        if record.get("overlap_family") == "offload"
        or record.get("schedule_type") == "megatron_fine_grained_activation_offload"
    ]
    by_group = defaultdict(
        lambda: {
            "records": 0,
            "enabled_records": 0,
            "skipped_records": 0,
            "offload_bytes": 0,
            "skipped_bytes": 0,
        }
    )
    for record in records:
        group_name = record.get("group_name") or "unknown"
        item = by_group[group_name]
        offload_bytes = int(record.get("offload_bytes") or 0)
        item["records"] += 1
        item["offload_bytes"] += offload_bytes
        if record.get("enabled"):
            item["enabled_records"] += 1
        else:
            item["skipped_records"] += 1
            item["skipped_bytes"] += offload_bytes
    return {
        "records": len(records),
        "by_group": {name: dict(item) for name, item in sorted(by_group.items())},
    }


def _event_blocker(event_info):
    deps = event_info.get("wait_deps") or []
    if not deps:
        return None
    dep = max(deps, key=lambda item: float(item.get("time_ms") or 0.0))
    return {
        "name": dep.get("name"),
        "time_ms": float(dep.get("time_ms") or 0.0),
    }


def _complete_group_summary(group):
    events = group["events"]
    d2h = events.get("fwd_d2h")
    h2d = events.get("bwd_h2d")
    if d2h is None or h2d is None:
        return None
    commit_bwd = events.get("group_commit_backward")
    backward_consumer = events.get("group_start_backward")
    trigger = min(group["triggers"], key=lambda item: item["start_ms"]) if group["triggers"] else None

    if trigger is not None and trigger["name"] == "tensor_pop":
        # Demand reloads block at the saved-tensor pop site.  The
        # group_commit_backward marker may still exist, but it can report zero
        # wait because no preload was ready there.
        exposed_h2d_wait_ms = max(0.0, h2d["end_ms"] - trigger["start_ms"])
        consumer_start_ms = trigger["start_ms"]
    elif commit_bwd is not None:
        exposed_h2d_wait_ms = float(commit_bwd.get("wait_ms") or 0.0)
        consumer_start_ms = commit_bwd["start_ms"]
    elif backward_consumer is not None:
        exposed_h2d_wait_ms = max(0.0, h2d["end_ms"] - backward_consumer["start_ms"])
        consumer_start_ms = backward_consumer["start_ms"]
    else:
        exposed_h2d_wait_ms = 0.0
        consumer_start_ms = None

    h2d_trigger_t = _dep_time(h2d, "reload_trigger")
    h2d_tail_t = _dep_time(h2d, "offload_h2d_tail")
    offload_event_t = _dep_time(h2d, "offload_event")
    trigger_base_t = max(
        value
        for value in [h2d_trigger_t, h2d_tail_t]
        if value is not None
    ) if h2d_trigger_t is not None or h2d_tail_t is not None else h2d["start_ms"]

    return {
        "rank": group["rank"],
        "group_key": group["group_key"],
        "group_name": group.get("group_name") or "unknown",
        "offload_bytes": int(group.get("offload_bytes") or 0),
        "d2h": {
            "start_ms": d2h["start_ms"],
            "end_ms": d2h["end_ms"],
            "duration_ms": d2h["duration_ms"],
            "start_blocker": _event_blocker(d2h),
        },
        "h2d": {
            "start_ms": h2d["start_ms"],
            "end_ms": h2d["end_ms"],
            "duration_ms": h2d["duration_ms"],
            "reload_mode": h2d.get("reload_mode"),
            "start_blocker": _event_blocker(h2d),
            "blocked_by_d2h_ms": max(0.0, (offload_event_t or 0.0) - trigger_base_t),
        },
        "trigger": None
        if trigger is None
        else {
            "name": trigger["name"],
            "time_ms": trigger["start_ms"],
        },
        "consumer_start_ms": consumer_start_ms,
        "exposed_h2d_wait_ms": exposed_h2d_wait_ms,
        "hidden_h2d_ms": max(0.0, h2d["duration_ms"] - exposed_h2d_wait_ms),
        "serial_copy_ms": d2h["duration_ms"] + h2d["duration_ms"],
    }


def _lane_summary(groups, lane_name):
    by_rank = defaultdict(list)
    for group in groups:
        event = group.get("d2h" if lane_name == "offload_d2h" else "h2d")
        if event is None:
            continue
        by_rank[group["rank"]].append(event)

    summary = {}
    for rank, events in by_rank.items():
        starts = [event["start_ms"] for event in events]
        ends = [event["end_ms"] for event in events]
        total_duration = sum(event["duration_ms"] for event in events)
        active_window = max(ends) - min(starts) if starts else 0.0
        summary[rank] = {
            "events": len(events),
            "total_duration_ms": total_duration,
            "active_window_ms": active_window,
        }
    return dict(sorted(summary.items()))


def build_offload_schedule_summary(trace_path, schedule_records=None):
    events = _load_trace_events(trace_path)
    trace_groups = _collect_trace_groups(events)
    groups = [
        item
        for item in (_complete_group_summary(group) for group in trace_groups.values())
        if item is not None
    ]
    groups.sort(key=lambda item: (item["rank"], item["d2h"]["start_ms"], item["group_key"]))

    totals = {
        "groups": len(groups),
        "offloaded_bytes": sum(group["offload_bytes"] for group in groups),
        "serial_copy_ms": sum(group["serial_copy_ms"] for group in groups),
        "d2h_duration_ms": sum(group["d2h"]["duration_ms"] for group in groups),
        "h2d_duration_ms": sum(group["h2d"]["duration_ms"] for group in groups),
        "exposed_h2d_wait_ms": sum(group["exposed_h2d_wait_ms"] for group in groups),
        "hidden_h2d_ms": sum(group["hidden_h2d_ms"] for group in groups),
        "h2d_blocked_by_d2h_ms": sum(group["h2d"]["blocked_by_d2h_ms"] for group in groups),
    }
    def make_counter():
        return {
            "groups": 0,
            "offloaded_bytes": 0,
            "serial_copy_ms": 0.0,
            "exposed_h2d_wait_ms": 0.0,
            "hidden_h2d_ms": 0.0,
        }

    by_rank = defaultdict(make_counter)
    by_group = defaultdict(make_counter)
    for group in groups:
        rank_item = by_rank[group["rank"]]
        group_item = by_group[group["group_name"]]
        for item in (rank_item, group_item):
            item["groups"] += 1
            item["offloaded_bytes"] += group["offload_bytes"]
            item["serial_copy_ms"] += group["serial_copy_ms"]
            item["exposed_h2d_wait_ms"] += group["exposed_h2d_wait_ms"]
            item["hidden_h2d_ms"] += group["hidden_h2d_ms"]

    return {
        "schema": "simumax_offload_schedule_summary_v1",
        "semantics": {
            "serial_copy_ms": "sum of D2H and H2D copy durations before overlap",
            "exposed_h2d_wait_ms": "compute-stream wait exposed at the modeled first consumer",
            "hidden_h2d_ms": "H2D duration not exposed as compute wait",
            "h2d_blocked_by_d2h_ms": "H2D launch delay caused by unfinished D2H when it wins the wait-dep max",
            "lane_active_window_ms": "max end minus min start per rank and copy lane; not summed into wall time",
        },
        "totals": totals,
        "by_rank": {rank: dict(values) for rank, values in sorted(by_rank.items())},
        "by_group": {name: dict(values) for name, values in sorted(by_group.items())},
        "lanes": {
            "offload_d2h": _lane_summary(groups, "offload_d2h"),
            "offload_h2d": _lane_summary(groups, "offload_h2d"),
        },
        "schedule_records": _schedule_record_summary(schedule_records),
        "groups": groups,
    }


def export_offload_schedule_summary(trace_path, output_path, schedule_records=None):
    summary = build_offload_schedule_summary(trace_path, schedule_records=schedule_records)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    return summary
