"""Helpers for reading simulator trace artifacts."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any


def resolve_trace_path(path: str | Path) -> Path:
    """Resolve a legacy JSON trace name to the compressed artifact."""
    path = Path(path)
    if path.exists() or path.suffix != ".json":
        return path
    compressed = path.with_suffix(path.suffix + ".gz")
    return compressed if compressed.exists() else path


def load_trace_events(path: str | Path) -> list[dict[str, Any]]:
    path = resolve_trace_path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as trace_file:
        payload = json.load(trace_file)
    return payload["traceEvents"] if isinstance(payload, dict) else payload
