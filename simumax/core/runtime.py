"""Forward-driven runtime declarations.

This module intentionally stays independent from ``base_struct``.  Forward
code can use the small torch-like API here, while ``MetaModule`` owns lowering
these source-level records into simulator jobs.

The API is a SimuMax scheduling DSL, not a full CUDA runtime.  It models only
the stream, event, wait, communication, and local-action hints that affect the
existing timing or memory paths, especially TP/EP/PP overlap and offload.
Allocator-only behavior such as ``Tensor.record_stream`` remains a tensor-level
compatibility no-op.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import count
from typing import Any

import simumax.core.module_tree as module_tree


_DEFAULT_STREAM = "comp"
_stream_stack: ContextVar[tuple[str, ...]] = ContextVar(
    "simumax_runtime_stream_stack",
    default=(_DEFAULT_STREAM,),
)
_module_stack: ContextVar[tuple[Any, ...]] = ContextVar(
    "simumax_runtime_module_stack",
    default=(),
)
_cuda_device: ContextVar[int | str] = ContextVar(
    "simumax_runtime_cuda_device",
    default=0,
)
_event_counter = count()
_stream_counter = count()


def canonical_stream_name(stream: str | "RuntimeStream" | None) -> str:
    if isinstance(stream, RuntimeStream):
        stream = stream.name
    if stream is None:
        return current_stream_name()
    name = str(stream)
    if name in {"compute", "default", "default_stream"}:
        return _DEFAULT_STREAM
    return name


@dataclass(frozen=True)
class RuntimeRecord:
    kind: str
    module: Any = None
    stream: str = _DEFAULT_STREAM
    wait_stream: str | None = None
    signal_stream: str | None = None
    event_domain: str | None = None
    name: str | None = None
    metadata: dict[str, Any] | None = None


class RuntimeStream:
    """A lightweight stream handle usable as ``with stream("tp_comm")``."""

    def __init__(
        self,
        name: str | None = None,
        *,
        device=None,
        priority: int = 0,
        **kwargs,
    ):
        # ``torch.cuda.Stream`` treats the first positional argument as device.
        # SimuMax also accepts a string there as a convenient stable lane name.
        if name is not None and not isinstance(name, str):
            if device is None:
                device = name
            name = None
        if name is None:
            name = f"stream_{next(_stream_counter)}"
        self.name = canonical_stream_name(name)
        self.device = device
        self.priority = priority
        self.options = dict(kwargs)
        self._tokens = []

    def __enter__(self):
        stack = _stream_stack.get()
        self._tokens.append(_stream_stack.set(stack + (self.name,)))
        return self

    def __exit__(self, exc_type, exc, tb):
        _stream_stack.reset(self._tokens.pop())
        return False

    def wait_stream(self, wait_stream: str | "RuntimeStream"):
        record_wait_stream(self, wait_stream)
        return None

    def wait_event(self, event: "RuntimeEvent"):
        record_wait_event(self, event)
        return None

    def wait(self, event_or_stream: "RuntimeEvent" | str | "RuntimeStream"):
        if isinstance(event_or_stream, RuntimeEvent):
            return self.wait_event(event_or_stream)
        return self.wait_stream(event_or_stream)

    def record_event(self, event: "RuntimeEvent" | None = None):
        event = event or RuntimeEvent()
        event.record(self)
        return event

    def query(self):
        return True

    def synchronize(self):
        return None

    def __repr__(self):
        return f"RuntimeStream({self.name!r})"


class RuntimeEvent:
    """A torch-like event domain for cross-stream waits."""

    def __init__(
        self,
        name: str | None = None,
        *,
        enable_timing: bool = False,
        blocking: bool = False,
        interprocess: bool = False,
        **kwargs,
    ):
        # ``torch.cuda.Event(False)`` means ``enable_timing=False``.  Keep
        # string positional arguments as the SimuMax explicit event name.
        if isinstance(name, bool):
            enable_timing = name
            name = None
        suffix = next(_event_counter) if name is None else name
        self.name = f"event_{suffix}" if name is None else str(name)
        self.domain = f"event:{self.name}"
        self.enable_timing = bool(enable_timing)
        self.blocking = bool(blocking)
        self.interprocess = bool(interprocess)
        self.options = dict(kwargs)

    def record(self, stream: str | RuntimeStream | None = None):
        record_event(self, stream=stream)
        return None

    def wait(self, stream: str | RuntimeStream | None = None):
        record_wait_event(stream, self)
        return None

    def query(self):
        return True

    def synchronize(self):
        return None

    def elapsed_time(self, end_event: "RuntimeEvent"):
        if not isinstance(end_event, RuntimeEvent):
            raise TypeError(
                f"elapsed_time expects RuntimeEvent, got {type(end_event).__name__}"
            )
        return 0.0

    def __repr__(self):
        return f"RuntimeEvent({self.name!r})"


Stream = RuntimeStream
Event = RuntimeEvent


@dataclass(frozen=True)
class CudaDeviceProperties:
    """Small ``torch.cuda.get_device_properties`` compatible object.

    The simulator's actual hardware model comes from SimuSystem/SystemConfig.
    These fields only keep copied Megatron setup and perf-gating code runnable
    when it asks CUDA for basic capability metadata.
    """

    name: str = "SimuMax Virtual CUDA Device"
    major: int = 9
    minor: int = 0
    total_memory: int = 0
    multi_processor_count: int = 1
    uuid: str = "SIMUMAX-0000"
    l2_cache_size: int = 0
    max_threads_per_multi_processor: int = 2048
    shared_memory_per_block: int = 0
    regs_per_block: int = 0
    warp_size: int = 32

    def __repr__(self):
        return (
            f"_CudaDeviceProperties(name={self.name!r}, major={self.major}, "
            f"minor={self.minor}, total_memory={self.total_memory}, "
            f"multi_processor_count={self.multi_processor_count})"
        )


def _memory_snapshot_device_count(device=None):
    try:
        device = _canonical_cuda_device(device)
        if isinstance(device, int):
            return max(1, device + 1)
    except Exception:
        pass
    return 1


class CudaMemoryFacade:
    """Tiny ``torch.cuda.memory``-like namespace for memory debug code.

    SimuMax exposes modeled memory through perf/simulator outputs.  This
    namespace only keeps copied Megatron memory-debug wrappers runnable when
    they query or toggle CUDA allocator history.
    """

    def __init__(self):
        self.history_enabled = False
        self.history_options: dict[str, Any] = {}

    def _record_memory_history(self, enabled=True, *args, **kwargs):
        self.history_enabled = enabled not in (False, None, "disabled")
        self.history_options = dict(kwargs)
        if args:
            self.history_options["args"] = tuple(args)
        self.history_options["enabled"] = enabled
        return None

    def _snapshot(self, device=None):
        return {
            "schema": "simumax_cuda_memory_snapshot_v1",
            "history_enabled": bool(self.history_enabled),
            "history_options": dict(self.history_options),
            "segments": [],
            "device_traces": [
                [] for _ in range(_memory_snapshot_device_count(device))
            ],
        }

    def _dump_snapshot(self, filename, *args, **kwargs):
        import pickle

        with open(filename, "wb") as f:
            pickle.dump(self._snapshot(kwargs.get("device")), f)
        return None

    def memory_allocated(self, device=None):
        return 0

    def max_memory_allocated(self, device=None):
        return 0

    def memory_reserved(self, device=None):
        return 0

    def max_memory_reserved(self, device=None):
        return 0

    def reset_peak_memory_stats(self, device=None):
        return None

    def reset_accumulated_memory_stats(self, device=None):
        return None

    def empty_cache(self):
        return None

    def memory_stats(self, device=None):
        return {
            "allocated_bytes.all.current": 0,
            "allocated_bytes.all.peak": 0,
            "reserved_bytes.all.current": 0,
            "reserved_bytes.all.peak": 0,
        }

    def memory_summary(self, device=None, abbreviated=False):
        return "SimuMax CUDA memory facade: live allocator stats are modeled by perf outputs."


def _canonical_cuda_device(device=None):
    if device is None:
        return _cuda_device.get()
    if isinstance(device, str):
        if device == "cuda":
            return 0
        if device.startswith("cuda:"):
            suffix = device.split(":", 1)[1]
            if suffix:
                return int(suffix)
        return device
    return device


class CudaRuntimeFacade:
    """Torch-like namespace for stream/event declarations.

    This intentionally mirrors the small ``torch.cuda`` surface that forward
    code needs for runtime ordering. Device management, host-device execution,
    allocator ownership, and real synchronization are outside this shape-only
    runtime layer.
    """

    Stream = RuntimeStream
    Event = RuntimeEvent

    def __init__(self):
        self.memory = CudaMemoryFacade()
        self._device_properties = CudaDeviceProperties()

    def stream(self, stream_or_name: str | RuntimeStream | None = None):
        if stream_or_name is None:
            return current_stream()
        return stream(stream_or_name)

    def current_stream(self, device=None):
        return current_stream()

    def default_stream(self, device=None):
        return default_stream()

    def set_stream(self, stream_or_name: str | RuntimeStream | None):
        return set_stream(stream_or_name)

    def record_event(
        self,
        event: RuntimeEvent | None = None,
        stream: str | RuntimeStream | None = None,
    ):
        return record_event(event, stream=stream)

    def wait_stream(
        self,
        wait_stream: str | RuntimeStream,
        stream: str | RuntimeStream | None = None,
    ):
        record_wait_stream(stream, wait_stream)
        return None

    def wait_event(
        self,
        event: RuntimeEvent,
        stream: str | RuntimeStream | None = None,
    ):
        record_wait_event(stream, event)
        return None

    def wait(
        self,
        event_or_stream: RuntimeEvent | str | RuntimeStream,
        stream: str | RuntimeStream | None = None,
    ):
        return wait(event_or_stream, stream=stream)

    def is_available(self):
        return True

    def device_count(self):
        return 1

    def current_device(self):
        return _cuda_device.get()

    def set_device(self, device):
        _cuda_device.set(_canonical_cuda_device(device))

    def get_device_properties(self, device=None):
        _canonical_cuda_device(device)
        return self._device_properties

    def get_device_name(self, device=None):
        return self.get_device_properties(device).name

    def get_device_capability(self, device=None):
        properties = self.get_device_properties(device)
        return (properties.major, properties.minor)

    def get_arch_list(self):
        major, minor = self.get_device_capability()
        return [f"sm_{major}{minor}"]

    def is_bf16_supported(self, including_emulation=True):
        major, _ = self.get_device_capability()
        return major >= 8 or bool(including_emulation)

    def is_tf32_supported(self):
        major, _ = self.get_device_capability()
        return major >= 8

    @contextmanager
    def device(self, device):
        token = _cuda_device.set(_canonical_cuda_device(device))
        try:
            yield _cuda_device.get()
        finally:
            _cuda_device.reset(token)

    def synchronize(self, device=None):
        return None

    def empty_cache(self):
        return self.memory.empty_cache()

    def memory_allocated(self, device=None):
        return self.memory.memory_allocated(device)

    def max_memory_allocated(self, device=None):
        return self.memory.max_memory_allocated(device)

    def memory_reserved(self, device=None):
        return self.memory.memory_reserved(device)

    def max_memory_reserved(self, device=None):
        return self.memory.max_memory_reserved(device)

    def reset_peak_memory_stats(self, device=None):
        return self.memory.reset_peak_memory_stats(device)

    def reset_accumulated_memory_stats(self, device=None):
        return self.memory.reset_accumulated_memory_stats(device)

    def memory_stats(self, device=None):
        return self.memory.memory_stats(device)

    def memory_summary(self, device=None, abbreviated=False):
        return self.memory.memory_summary(device, abbreviated=abbreviated)


cuda = CudaRuntimeFacade()


def stream(name: str | RuntimeStream | None = None) -> RuntimeStream:
    if isinstance(name, RuntimeStream):
        return name
    return RuntimeStream(name)


def current_stream() -> RuntimeStream:
    return RuntimeStream(current_stream_name())


def default_stream() -> RuntimeStream:
    return RuntimeStream(_DEFAULT_STREAM)


def set_stream(stream_or_name: str | RuntimeStream | None):
    stream_name = canonical_stream_name(stream_or_name)
    stack = _stream_stack.get()
    if not stack:
        stack = (_DEFAULT_STREAM,)
    _stream_stack.set(stack[:-1] + (stream_name,))
    return None


def current_stream_name() -> str:
    stack = _stream_stack.get()
    return stack[-1] if stack else _DEFAULT_STREAM


def active_module():
    stack = _module_stack.get()
    return stack[-1] if stack else None


@contextmanager
def module_forward_context(module):
    stack = _module_stack.get()
    token = _module_stack.set(stack + (module,))
    try:
        yield
    finally:
        _module_stack.reset(token)


def _append_record(module, record: RuntimeRecord):
    if module is None:
        return None
    records = getattr(module, "_runtime_records", None)
    if records is None:
        records = []
        setattr(module, "_runtime_records", records)
    records.append(record)
    return record


def record_module_call(parent, module):
    stream_name = current_stream_name()
    setattr(module, "_runtime_stream", stream_name)
    return _append_record(
        parent,
        RuntimeRecord(kind="module", module=module, stream=stream_name),
    )


def record_wait_stream(
    stream: str | RuntimeStream | None,
    wait_stream: str | RuntimeStream,
    metadata: dict[str, Any] | None = None,
):
    stream_name = canonical_stream_name(stream)
    wait_stream_name = canonical_stream_name(wait_stream)
    return _append_record(
        active_module(),
        RuntimeRecord(
            kind="wait_stream",
            stream=stream_name,
            wait_stream=wait_stream_name,
            name=f"{stream_name}_wait_{wait_stream_name}",
            metadata=metadata,
        ),
    )


def record_event(
    event: RuntimeEvent | None = None,
    stream: str | RuntimeStream | None = None,
):
    event = event or RuntimeEvent()
    _record_signal(
        event.domain,
        stream=stream,
        name=f"{canonical_stream_name(stream)}_record_{event.name}",
    )
    return event


def _record_signal(
    signal_stream: str | RuntimeStream,
    stream: str | RuntimeStream | None = None,
    name: str | None = None,
):
    stream_name = canonical_stream_name(stream)
    signal_stream_name = canonical_stream_name(signal_stream)
    return _append_record(
        active_module(),
        RuntimeRecord(
            kind="event_record",
            stream=stream_name,
            signal_stream=signal_stream_name,
            event_domain=signal_stream_name,
            name=name or f"{stream_name}_record_{signal_stream_name}",
        ),
    )


def record_wait_event(
    stream: str | RuntimeStream | None,
    event: RuntimeEvent,
):
    stream_name = canonical_stream_name(stream)
    return _append_record(
        active_module(),
        RuntimeRecord(
            kind="wait_event",
            stream=stream_name,
            wait_stream=event.domain,
            event_domain=event.domain,
            name=f"{stream_name}_wait_{event.name}",
        ),
    )


def record_atom(
    *,
    fwd_cost: float = 0.0,
    bwd_cost: float = 0.0,
    recompute_cost: float | None = None,
    fwd_cost_attr: str | tuple[str, ...] | list[str] | None = None,
    bwd_cost_attr: str | tuple[str, ...] | list[str] | None = None,
    recompute_cost_attr: str | tuple[str, ...] | list[str] | None = None,
    stream: str | RuntimeStream | None = None,
    name: str | None = None,
    skip_if_zero: bool = False,
    enabled: bool = True,
):
    if not enabled:
        return None

    stream_name = canonical_stream_name(stream)
    return _append_record(
        active_module(),
        RuntimeRecord(
            kind="atom",
            stream=stream_name,
            name=name,
            metadata={
                "fwd_cost": fwd_cost,
                "bwd_cost": bwd_cost,
                "recompute_cost": recompute_cost,
                "fwd_cost_attr": fwd_cost_attr,
                "bwd_cost_attr": bwd_cost_attr,
                "recompute_cost_attr": recompute_cost_attr,
                "skip_if_zero": bool(skip_if_zero),
            },
        ),
    )


def record_offload_group_boundary(group, boundary):
    """Capture a source offload boundary among ordinary stream/event records."""
    if boundary not in {"start", "commit"}:
        raise ValueError(f"unknown offload boundary: {boundary}")
    return _append_record(
        active_module(),
        RuntimeRecord(kind=f"offload_group_{boundary}", stream=current_stream_name(),
                      name=f"{group.group_name}_{boundary}",
                      metadata={"group_name": group.group_name,
                                "occurrence": getattr(group, "occurrence", 0)}),
    )


def record_deepep_boundary(kind, position):
    return _append_record(active_module(), RuntimeRecord(
        kind="deepep_boundary", name=f"deepep_{kind}_{position}",
        metadata={"deepep_kind": kind, "position": position}))



def record_module_overlap_schedule(
    *,
    result_attr: str,
    group: str = "tp",
    specific_name: str | None = None,
    rendezvous_scope: str | None = None,
    name: str | None = None,
):
    return _append_record(
        active_module(),
        RuntimeRecord(
            kind="module_overlap_schedule",
            name=name or specific_name or "module_overlap",
            metadata={
                "result_attr": result_attr,
                "group": str(group),
                "specific_name": specific_name,
                "rendezvous_scope": rendezvous_scope,
            },
        ),
    )


def record_comm(
    op_name: str,
    *,
    group: str = "tp",
    fwd_cost: float = 0.0,
    bwd_cost: float = 0.0,
    fwd_cost_attr: str | None = None,
    bwd_cost_attr: str | None = None,
    stream: str | RuntimeStream | None = None,
    name: str | None = None,
    comm_id: str | None = None,
    comm_id_template: str | None = None,
    comm_id_prefix: str = "",
    comm_id_suffix: str = "",
    increment_comm_order: bool = True,
    group_rank: int | None = None,
    group_size: int | None = None,
    group_id: str | None = None,
    group_label: str | None = None,
    group_ranks: tuple[int, ...] | list[int] | None = None,
    model_info_name: str | None = None,
    layer_idx: int | None = None,
    global_rank: int | None = None,
):
    """Record a logical communication op for later simulator lowering.

    ``forward()`` code usually does not know the concrete rank inside a TP/EP
    group.  Keep those details symbolic here and let ``MetaModule.prefill``
    resolve them with the same rank-group helpers used by legacy prefill code.
    The default stream follows the current runtime stream, matching torch-like
    ``with stream(...)`` semantics.  Higher-level wrappers keep their own
    stream policy on top, such as distributed collectives defaulting to the
    current non-default stream or ``"comm"`` otherwise.
    """

    stream_name = canonical_stream_name(stream)
    return _append_record(
        active_module(),
        RuntimeRecord(
            kind="comm",
            stream=stream_name,
            name=str(op_name) if name is None else name,
            metadata={
                "op_name": str(op_name),
                "group": str(group),
                "fwd_cost": fwd_cost,
                "bwd_cost": bwd_cost,
                "fwd_cost_attr": fwd_cost_attr,
                "bwd_cost_attr": bwd_cost_attr,
                "comm_id": comm_id,
                "comm_id_template": comm_id_template,
                "comm_id_prefix": comm_id_prefix,
                "comm_id_suffix": comm_id_suffix,
                "increment_comm_order": increment_comm_order,
                "group_rank": group_rank,
                "group_size": group_size,
                "group_id": group_id,
                "group_label": group_label,
                "group_ranks": tuple(group_ranks) if group_ranks is not None else None,
                "model_info_name": model_info_name,
                "layer_idx": layer_idx,
                "global_rank": global_rank,
            },
        ),
    )


def wait_stream(wait_stream: str | RuntimeStream, stream: str | RuntimeStream | None = None):
    record_wait_stream(stream, wait_stream)
    return None


def wait_event(event: RuntimeEvent, stream: str | RuntimeStream | None = None):
    record_wait_event(stream, event)
    return None


def wait(
    event_or_stream: RuntimeEvent | str | RuntimeStream,
    stream: str | RuntimeStream | None = None,
):
    if isinstance(event_or_stream, RuntimeEvent):
        return wait_event(event_or_stream, stream=stream)
    return wait_stream(event_or_stream, stream=stream)


def iter_prefill_records(module):
    records = module_tree.forward_runtime_records(module)
    if records:
        return list(records)
    return [
        RuntimeRecord(
            kind="module",
            module=child,
            stream=module_tree.module_runtime_stream(child, default=_DEFAULT_STREAM),
        )
        for child in module_tree.module_children(
            module,
            include_unordered=False,
            prefer_runtime=False,
        )
    ]
