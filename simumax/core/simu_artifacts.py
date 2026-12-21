"""Simulator artifact export helpers."""

from __future__ import annotations

import json
import os

try:
    import orjson
except ImportError:  # pragma: no cover - optional acceleration
    orjson = None


def _dump_json(path, payload, *, indent=False):
    if orjson is not None:
        option = orjson.OPT_INDENT_2 if indent else 0
        with open(path, "wb") as f:
            f.write(orjson.dumps(payload, option=option))
        return
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            payload,
            f,
            indent=4 if indent else None,
            separators=None if indent else (",", ":"),
        )


def should_enable_simu_memory_timeline(strategy, vp_size: int) -> bool:
    return (
        strategy.pp_size == 1
        or not getattr(strategy, "pp_comm_async", True)
        or getattr(strategy, "fine_grained_activation_offloading", False)
        or getattr(strategy, "split_gemm_backward", False)
        or strategy.pp_overlap_wgrad
        or strategy.pp_defer_output_deallocation
        or strategy.overlap_moe_expert_parallel_comm
        or strategy.wgrad_delay_enabled()
    )


def append_memory_events_to_trace(output_json_path, memory_tracker):
    with open(output_json_path, "r", encoding="utf-8") as f:
        tracing_events = json.load(f)
    tracing_events.extend(memory_tracker.events)
    _dump_json(output_json_path, tracing_events)


def export_simu_memory_artifacts(
    save_path,
    memory_tracker,
    pickle_module,
    *,
    memory_snapshot=False,
    memory_viz_snapshot=False,
):
    memory_summary_path = os.path.join(save_path, "simu_memory_result.json")
    _dump_json(memory_summary_path, memory_tracker.summary(), indent=True)

    if memory_snapshot:
        memory_snapshot_path = os.path.join(save_path, "simu_memory_snapshot.json")
        _dump_json(memory_snapshot_path, memory_tracker.snapshot(), indent=False)

    if memory_viz_snapshot:
        memory_viz_snapshot_path = os.path.join(save_path, "simu_memory_viz_snapshot.pickle")
        with open(memory_viz_snapshot_path, "wb") as f:
            pickle_module.dump(memory_tracker.memory_viz_snapshot(), f)
