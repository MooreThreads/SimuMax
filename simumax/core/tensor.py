from typing import Callable, List, Tuple
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import os
import time

BPE = dict(
    bf16 = 2,
    fp16 = 2,
    fp32 = 4,
    fp64 = 8,
    fp8 = 1,
    uint8 = 1,
    int8 = 1,
    int16 = 2,
    int32 = 4,
    int64 = 8,
    bool = 1,
)


class Dtype:
    bfloat16 = "bf16"
    float16 = "fp16"
    float32 = "fp32"
    float64 = "fp64"
    double = "fp64"
    float8 = "fp8"
    float8_e4m3fn = "fp8"
    float8_e5m2 = "fp8"
    uint8 = "uint8"
    byte = "uint8"
    int8 = "int8"
    int16 = "int16"
    short = "int16"
    int32 = "int32"
    int64 = "int64"
    bool = "bool"


_DEFAULT_DTYPE: ContextVar = ContextVar(
    "simumax_default_dtype",
    default="bf16",
)
_GLOBAL_GRAD_ENABLED: ContextVar = ContextVar(
    "simumax_global_grad_enabled",
    default=True,
)
_FLOAT32_MATMUL_PRECISION: ContextVar = ContextVar(
    "simumax_float32_matmul_precision",
    default="highest",
)


preserve_format = "preserve_format"
contiguous_format = "contiguous_format"
channels_last = "channels_last"
strided = "strided"


def _normalize_dtype(dtype):
    if dtype is None:
        return _DEFAULT_DTYPE.get()
    if isinstance(dtype, str):
        lowered = dtype.lower().split(".")[-1]
    else:
        lowered = str(dtype).split(".")[-1].lower()
    aliases = {
        "bfloat16": "bf16",
        "float16": "fp16",
        "half": "fp16",
        "float32": "fp32",
        "float64": "fp64",
        "float": "fp32",
        "double": "fp64",
        "float8": "fp8",
        "float8_e4m3fn": "fp8",
        "float8_e5m2": "fp8",
        "uint8": "uint8",
        "byte": "uint8",
        "short": "int16",
        "int": "int32",
        "long": "int64",
        "bool": "bool",
        "boolean": "bool",
    }
    return aliases.get(lowered, lowered)


def get_default_dtype():
    return _DEFAULT_DTYPE.get()


def set_default_dtype(dtype):
    _DEFAULT_DTYPE.set(_normalize_dtype(dtype))


class autocast:
    """Torch-like autocast context for SimuTensor factory dtype defaults.

    SimuMax does not model implicit kernel-level casts here.  The context only
    changes the default dtype used by tensor factories when dtype is omitted,
    which is the part that affects shape-runtime memory accounting.
    """

    def __init__(
        self,
        device_type="cuda",
        dtype=None,
        enabled=True,
        cache_enabled=None,
        **kwargs,
    ):
        self.device_type = device_type
        self.dtype = _normalize_dtype(dtype or "bf16")
        self.enabled = bool(enabled)
        self.cache_enabled = cache_enabled
        self.options = dict(kwargs)
        self._token = None

    def __enter__(self):
        if self.enabled:
            self._token = _DEFAULT_DTYPE.set(self.dtype)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._token is not None:
            _DEFAULT_DTYPE.reset(self._token)
            self._token = None
        return False


class _AmpNamespace:
    autocast = autocast


amp = _AmpNamespace()


class _MatmulBackendNamespace:
    """State-only ``torch.backends.cuda.matmul`` compatibility flags."""

    def __init__(self):
        self.allow_tf32 = True
        self.allow_fp16_reduced_precision_reduction = True
        self.allow_bf16_reduced_precision_reduction = True
        self.allow_fp16_accumulation = False


class _CudnnBackendNamespace:
    """State-only ``torch.backends.cudnn`` compatibility flags."""

    def __init__(self):
        self.enabled = True
        self.benchmark = False
        self.deterministic = False
        self.allow_tf32 = True


class _SdpKernelContext:
    def __init__(
        self,
        backend,
        *,
        enable_flash=True,
        enable_math=True,
        enable_mem_efficient=True,
        enable_cudnn=True,
    ):
        self.backend = backend
        self.enable_flash = enable_flash
        self.enable_math = enable_math
        self.enable_mem_efficient = enable_mem_efficient
        self.enable_cudnn = enable_cudnn
        self._previous = None

    def __enter__(self):
        self._previous = (
            self.backend._flash_sdp_enabled,
            self.backend._math_sdp_enabled,
            self.backend._mem_efficient_sdp_enabled,
            self.backend._cudnn_sdp_enabled,
        )
        self.backend.enable_flash_sdp(self.enable_flash)
        self.backend.enable_math_sdp(self.enable_math)
        self.backend.enable_mem_efficient_sdp(self.enable_mem_efficient)
        self.backend.enable_cudnn_sdp(self.enable_cudnn)
        return self

    def __exit__(self, exc_type, exc, tb):
        (
            self.backend._flash_sdp_enabled,
            self.backend._math_sdp_enabled,
            self.backend._mem_efficient_sdp_enabled,
            self.backend._cudnn_sdp_enabled,
        ) = self._previous
        return False


class _CudaBackendNamespace:
    """Small ``torch.backends.cuda`` facade for perf setup code."""

    def __init__(self):
        self.matmul = _MatmulBackendNamespace()
        self._flash_sdp_enabled = True
        self._math_sdp_enabled = False
        self._mem_efficient_sdp_enabled = False
        self._cudnn_sdp_enabled = True

    def flash_sdp_enabled(self):
        return self._flash_sdp_enabled

    def enable_flash_sdp(self, enabled):
        self._flash_sdp_enabled = bool(enabled)

    def math_sdp_enabled(self):
        return self._math_sdp_enabled

    def enable_math_sdp(self, enabled):
        self._math_sdp_enabled = bool(enabled)

    def mem_efficient_sdp_enabled(self):
        return self._mem_efficient_sdp_enabled

    def enable_mem_efficient_sdp(self, enabled):
        self._mem_efficient_sdp_enabled = bool(enabled)

    def cudnn_sdp_enabled(self):
        return self._cudnn_sdp_enabled

    def enable_cudnn_sdp(self, enabled):
        self._cudnn_sdp_enabled = bool(enabled)

    def sdp_kernel(
        self,
        enable_flash=True,
        enable_math=True,
        enable_mem_efficient=True,
        enable_cudnn=True,
    ):
        return _SdpKernelContext(
            self,
            enable_flash=enable_flash,
            enable_math=enable_math,
            enable_mem_efficient=enable_mem_efficient,
            enable_cudnn=enable_cudnn,
        )


class _BackendsNamespace:
    """State-only subset of ``torch.backends`` relevant to perf setup."""

    def __init__(self):
        self.cuda = _CudaBackendNamespace()
        self.cudnn = _CudnnBackendNamespace()


backends = _BackendsNamespace()


def set_float32_matmul_precision(precision):
    precision = str(precision).lower()
    if precision not in {"highest", "high", "medium"}:
        raise ValueError(
            "float32 matmul precision must be one of: highest, high, medium"
        )
    _FLOAT32_MATMUL_PRECISION.set(precision)


def get_float32_matmul_precision():
    return _FLOAT32_MATMUL_PRECISION.get()


def _is_device_like(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if hasattr(value, "type") and not hasattr(value, "dtype"):
        return True
    if not isinstance(value, str):
        return False
    lowered = value.lower()
    return (
        lowered in {"cuda", "cpu", "meta"}
        or lowered.startswith("cuda:")
        or lowered.startswith("cpu:")
        or lowered.startswith("meta:")
    )


def _dtype_from_to_args(current_dtype, args, kwargs):
    dtype = kwargs.get("dtype", None)
    if dtype is not None:
        return _normalize_dtype(dtype)

    for arg in args:
        if arg is None:
            continue
        if hasattr(arg, "dtype"):
            return _normalize_dtype(arg.dtype)
        if _is_device_like(arg):
            continue
        normalized = _normalize_dtype(arg)
        if normalized in BPE:
            return normalized
    return _normalize_dtype(current_dtype)


def _device_from_to_args(current_device, args, kwargs):
    device = kwargs.get("device", None)
    if device is not None:
        return _normalize_device(device)

    for arg in args:
        if arg is None:
            continue
        if hasattr(arg, "device"):
            return _normalize_device(arg.device)
        if _is_device_like(arg):
            return _normalize_device(arg)
    return _normalize_device(current_device)


def _normalize_shape(shape):
    if isinstance(shape, int):
        return (int(shape),)
    return tuple(int(dim) for dim in shape)


def _prod(values):
    result = 1
    for value in values:
        result *= int(value)
    return result


def _compact_stride(shape):
    stride = []
    running = 1
    for dim in reversed(tuple(shape)):
        stride.append(running)
        running *= int(dim)
    return tuple(reversed(stride))


@dataclass(frozen=True)
class _FakeDevice:
    type: str = "meta"
    index: int = None

    def __str__(self):
        if self.index is None:
            return self.type
        return f"{self.type}:{self.index}"

    def __repr__(self):
        return str(self)


def _normalize_device(device=None):
    if device is None:
        return _FakeDevice()
    if isinstance(device, _FakeDevice):
        return device
    if isinstance(device, int):
        return _FakeDevice("cuda", int(device))
    if hasattr(device, "type"):
        device_type = str(device.type)
        index = getattr(device, "index", None)
        return _FakeDevice(device_type, index)
    if isinstance(device, str):
        lowered = device.lower()
        if ":" in lowered:
            device_type, index = lowered.split(":", 1)
            return _FakeDevice(device_type, int(index) if index else None)
        return _FakeDevice(lowered)
    return _FakeDevice(str(device))


@dataclass(frozen=True)
class _FakeTensorData:
    """Shape-only tensor metadata used by current tensor expression modeling."""

    shape: Tuple[int, ...]
    dtype: str = "bf16"
    stride_value: Tuple[int, ...] = None
    device: object = None

    def __post_init__(self):
        shape = _normalize_shape(self.shape)
        dtype = _normalize_dtype(self.dtype)
        device = _normalize_device(self.device)
        stride = self.stride_value
        if stride is None:
            stride = _compact_stride(shape)
        else:
            stride = tuple(int(dim) for dim in stride)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "stride_value", stride)
        object.__setattr__(self, "device", device)

    def stride(self):
        return self.stride_value

    def numel(self):
        if len(self.shape) == 0:
            return 0
        return _prod(self.shape)

    def is_contiguous(self):
        return self.stride_value == _compact_stride(self.shape)

    def view(self, *shape):
        shape = _normalize_view_shape(shape, self.numel())
        return _FakeTensorData(shape, self.dtype, device=self.device)

    def reshape(self, *shape):
        return self.view(*shape)

    def permute(self, *dims):
        dims = tuple(dim if dim >= 0 else len(self.shape) + dim for dim in dims)
        return _FakeTensorData(
            tuple(self.shape[dim] for dim in dims),
            self.dtype,
            tuple(self.stride_value[dim] for dim in dims),
            self.device,
        )

    def contiguous(self):
        return _FakeTensorData(self.shape, self.dtype, device=self.device)

    def clone(self):
        return _FakeTensorData(self.shape, self.dtype, device=self.device)

    def narrow(self, dim, start, length):
        dim = dim if dim >= 0 else len(self.shape) + dim
        shape = list(self.shape)
        shape[dim] = int(length)
        return _FakeTensorData(
            tuple(shape),
            self.dtype,
            self.stride_value,
            self.device,
        )

    def unsqueeze(self, dim):
        dim = dim if dim >= 0 else len(self.shape) + dim + 1
        shape = list(self.shape)
        shape.insert(dim, 1)
        return _FakeTensorData(tuple(shape), self.dtype, device=self.device)

    def squeeze(self, dim):
        dim = dim if dim >= 0 else len(self.shape) + dim
        shape = list(self.shape)
        shape.pop(dim)
        return _FakeTensorData(tuple(shape), self.dtype, device=self.device)

    def expand(self, *expand_sizes):
        if len(expand_sizes) != len(self.shape):
            raise ValueError(f"Expected {len(self.shape)} sizes, got {expand_sizes}")
        shape = []
        for old_size, new_size in zip(self.shape, expand_sizes):
            shape.append(old_size if int(new_size) == -1 else int(new_size))
        return _FakeTensorData(tuple(shape), self.dtype, device=self.device)

    def to(self, dtype, device=None):
        return _FakeTensorData(
            self.shape,
            _normalize_dtype(dtype),
            self.stride_value,
            self.device if device is None else device,
        )


@dataclass(frozen=True)
class PrimitiveCost:
    """Local primitive-function cost in bytes.

    This is intentionally independent from module/runtime cost objects. Loop 1
    uses it as a small, testable contract before any dense/MoE integration.
    """

    primitive_name: str
    accessed_mem: int = 0
    peak_mem_no_cache: int = 0


@dataclass(frozen=True)
class PrimitiveRecord:
    """A recorded primitive-function event for debug/capture flows."""

    primitive_name: str
    phase: str
    output_shapes: Tuple[Tuple[int, ...], ...]
    output_dtypes: Tuple[str, ...]
    output_strides: Tuple[Tuple[int, ...], ...] = ()
    accessed_mem: int = 0
    peak_mem_no_cache: int = 0
    grad_recording: bool = True
    scopes: Tuple[str, ...] = ()
    owners: Tuple[str, ...] = ()

    @property
    def output_shape(self):
        return self.output_shapes[0]

    @property
    def output_dtype(self):
        return self.output_dtypes[0]

    @property
    def output_stride(self):
        return self.output_strides[0]


@dataclass
class FunctionTraceContext:
    """Small grad-mode/profiler-style context for tensor primitive records."""

    phase: str = "fwd"
    grad_recording: bool = True
    recording_enabled: bool = True
    records: List[PrimitiveRecord] = field(default_factory=list)
    scopes: List[str] = field(default_factory=list)
    owners: List[str] = field(default_factory=list)
    backward_builders: List[object] = field(default_factory=list)
    custom_function_depth: int = 0

    def record(self, primitive_cost, output_tensors, backward_builder=None):
        if primitive_cost is None:
            return
        if not self.recording_enabled:
            return
        outputs = maybe_wrap_tensor_list(output_tensors)
        self.records.append(
            PrimitiveRecord(
                primitive_name=primitive_cost.primitive_name,
                phase=self.phase,
                output_shapes=tuple(tuple(output.shape) for output in outputs),
                output_dtypes=tuple(output.dtype for output in outputs),
                output_strides=tuple(
                    tuple(output.stride()) if hasattr(output, "stride") else ()
                    for output in outputs
                ),
                accessed_mem=primitive_cost.accessed_mem,
                peak_mem_no_cache=primitive_cost.peak_mem_no_cache,
                grad_recording=self.grad_recording,
                scopes=tuple(self.scopes),
                owners=tuple(self.owners),
            )
        )
        if (
            backward_builder is not None
            and self.grad_recording
            and self.phase in ("fwd", "recompute_fwd")
        ):
            self.backward_builders.append(backward_builder)

    def replay_backward(self):
        builders = list(reversed(self.backward_builders))
        outputs = []
        with use_function_trace_context(self):
            with function_phase("bwd"):
                with no_grad():
                    for builder in builders:
                        outputs.append(builder())
        return outputs

    def append_records(self, records):
        self.records.extend(records)

    def totals_by_phase(self):
        totals = {}
        for record in self.records:
            phase_totals = totals.setdefault(
                record.phase,
                {
                    "accessed_mem": 0,
                    "peak_mem_no_cache": 0,
                    "record_count": 0,
                },
            )
            phase_totals["accessed_mem"] += record.accessed_mem
            phase_totals["peak_mem_no_cache"] = max(
                phase_totals["peak_mem_no_cache"],
                record.peak_mem_no_cache,
            )
            phase_totals["record_count"] += 1
        return totals

    def totals_by_scope(self):
        totals = {}
        for record in self.records:
            scope = "/".join(record.scopes) if record.scopes else ""
            scope_totals = totals.setdefault(
                scope,
                {
                    "accessed_mem": 0,
                    "peak_mem_no_cache": 0,
                    "record_count": 0,
                    "by_phase": {},
                },
            )
            scope_totals["accessed_mem"] += record.accessed_mem
            scope_totals["peak_mem_no_cache"] = max(
                scope_totals["peak_mem_no_cache"],
                record.peak_mem_no_cache,
            )
            scope_totals["record_count"] += 1

            phase_totals = scope_totals["by_phase"].setdefault(
                record.phase,
                {
                    "accessed_mem": 0,
                    "peak_mem_no_cache": 0,
                    "record_count": 0,
                },
            )
            phase_totals["accessed_mem"] += record.accessed_mem
            phase_totals["peak_mem_no_cache"] = max(
                phase_totals["peak_mem_no_cache"],
                record.peak_mem_no_cache,
            )
            phase_totals["record_count"] += 1
        return totals

    def totals_by_owner(self):
        totals = {}
        for record in self.records:
            owner = "/".join(record.owners) if record.owners else ""
            owner_totals = totals.setdefault(
                owner,
                {
                    "accessed_mem": 0,
                    "peak_mem_no_cache": 0,
                    "record_count": 0,
                    "by_phase": {},
                },
            )
            owner_totals["accessed_mem"] += record.accessed_mem
            owner_totals["peak_mem_no_cache"] = max(
                owner_totals["peak_mem_no_cache"],
                record.peak_mem_no_cache,
            )
            owner_totals["record_count"] += 1

            phase_totals = owner_totals["by_phase"].setdefault(
                record.phase,
                {
                    "accessed_mem": 0,
                    "peak_mem_no_cache": 0,
                    "record_count": 0,
                },
            )
            phase_totals["accessed_mem"] += record.accessed_mem
            phase_totals["peak_mem_no_cache"] = max(
                phase_totals["peak_mem_no_cache"],
                record.peak_mem_no_cache,
            )
            phase_totals["record_count"] += 1
        return totals


_ACTIVE_FUNCTION_TRACE_CONTEXT: ContextVar = ContextVar(
    "simumax_active_function_trace_context",
    default=None,
)


def current_function_trace_context():
    return _ACTIVE_FUNCTION_TRACE_CONTEXT.get()


@contextmanager
def use_function_trace_context(context):
    token = _ACTIVE_FUNCTION_TRACE_CONTEXT.set(context)
    try:
        yield context
    finally:
        _ACTIVE_FUNCTION_TRACE_CONTEXT.reset(token)


@contextmanager
def no_grad():
    with grad_recording(False):
        yield


@contextmanager
def enable_grad():
    with grad_recording(True):
        yield


def inference_mode(mode=True):
    return no_grad() if mode else enable_grad()


def set_grad_enabled(enabled):
    return grad_recording(enabled)


def is_grad_enabled():
    context = current_function_trace_context()
    if context is None:
        return bool(_GLOBAL_GRAD_ENABLED.get())
    return bool(context.grad_recording)


@contextmanager
def grad_recording(enabled):
    token = _GLOBAL_GRAD_ENABLED.set(bool(enabled))
    context = current_function_trace_context()
    if context is None:
        try:
            yield
        finally:
            _GLOBAL_GRAD_ENABLED.reset(token)
        return
    previous = context.grad_recording
    context.grad_recording = bool(enabled)
    try:
        yield
    finally:
        context.grad_recording = previous
        _GLOBAL_GRAD_ENABLED.reset(token)


@contextmanager
def suspend_function_trace_recording():
    context = current_function_trace_context()
    if context is None:
        yield
        return
    previous = context.recording_enabled
    context.recording_enabled = False
    try:
        yield
    finally:
        context.recording_enabled = previous


@contextmanager
def function_phase(phase):
    context = current_function_trace_context()
    if context is None:
        yield
        return
    previous = context.phase
    context.phase = phase
    try:
        yield
    finally:
        context.phase = previous


@contextmanager
def function_scope(name):
    context = current_function_trace_context()
    if context is None:
        yield
        return
    context.scopes.append(name)
    try:
        yield
    finally:
        context.scopes.pop()


record_function = function_scope

_NVTX_SCOPE_STACK: ContextVar = ContextVar(
    "simumax_nvtx_scope_stack",
    default=(),
)


class _NvtxNamespace:
    """Tiny ``torch.cuda.nvtx``-like namespace for perf annotations.

    NVTX ranges are profiling labels.  In SimuMax they should never change
    modeled time or memory, but when a function trace is active it is useful to
    keep the labels as scopes so copied Megatron perf wrappers stay debuggable.
    """

    def range_push(self, message, *args, **kwargs):
        context = current_function_trace_context()
        if context is None:
            return 0
        context.scopes.append(str(message))
        _NVTX_SCOPE_STACK.set(_NVTX_SCOPE_STACK.get() + (context,))
        return len(context.scopes) - 1

    def range_pop(self, *args, **kwargs):
        context = current_function_trace_context()
        stack = _NVTX_SCOPE_STACK.get()
        if stack and context is stack[-1]:
            if context is not None and context.scopes:
                context.scopes.pop()
            _NVTX_SCOPE_STACK.set(stack[:-1])
        return 0

    def mark(self, message, *args, **kwargs):
        return None

    @contextmanager
    def range(self, message, *args, **kwargs):
        self.range_push(message, *args, **kwargs)
        try:
            yield
        finally:
            self.range_pop()

    def range_start(self, message, *args, **kwargs):
        self.range_push(message, *args, **kwargs)
        stack = _NVTX_SCOPE_STACK.get()
        return len(stack) - 1 if stack else 0

    def range_end(self, range_id=None, *args, **kwargs):
        self.range_pop()
        return None

    def annotate(self, message, *args, **kwargs):
        return self.range(message, *args, **kwargs)


nvtx = _NvtxNamespace()


class ProfilerActivity:
    CPU = "CPU"
    CUDA = "CUDA"
    MUSA = "MUSA"


class ProfilerAction:
    NONE = "NONE"
    WARMUP = "WARMUP"
    RECORD = "RECORD"
    RECORD_AND_SAVE = "RECORD_AND_SAVE"


class _ProfilerKeyAverages(list):
    def table(self, *args, **kwargs):
        return ""


class _ProfilerSchedule:
    def __init__(self, wait=0, warmup=0, active=1, repeat=0, skip_first=0, **kwargs):
        self.wait = int(wait)
        self.warmup = int(warmup)
        self.active = int(active)
        self.repeat = int(repeat)
        self.skip_first = int(skip_first)
        self.options = dict(kwargs)

    def __call__(self, step):
        step = int(step)
        if step < self.skip_first:
            return ProfilerAction.NONE
        cycle = self.wait + self.warmup + self.active
        if cycle <= 0:
            return ProfilerAction.NONE
        shifted = step - self.skip_first
        if self.repeat and shifted >= cycle * self.repeat:
            return ProfilerAction.NONE
        local_step = shifted % cycle
        if local_step < self.wait:
            return ProfilerAction.NONE
        if local_step < self.wait + self.warmup:
            return ProfilerAction.WARMUP
        if local_step == cycle - 1:
            return ProfilerAction.RECORD_AND_SAVE
        return ProfilerAction.RECORD


def schedule(**kwargs):
    return _ProfilerSchedule(**kwargs)


class profile:
    """No-op torch.profiler.profile-like context for copied perf wrappers."""

    def __init__(
        self,
        activities=None,
        schedule=None,
        on_trace_ready=None,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_flops=False,
        with_modules=False,
        **kwargs,
    ):
        self.activities = list(activities or ())
        self.schedule = schedule
        self.on_trace_ready = on_trace_ready
        self.record_shapes = bool(record_shapes)
        self.profile_memory = bool(profile_memory)
        self.with_stack = bool(with_stack)
        self.with_flops = bool(with_flops)
        self.with_modules = bool(with_modules)
        self.options = dict(kwargs)
        self.step_num = 0
        self.started = False
        self.stopped = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    def start(self):
        self.started = True
        self.stopped = False
        return None

    def stop(self):
        self.stopped = True
        return None

    def step(self):
        if self.schedule is not None:
            action = self.schedule(self.step_num)
            if action == ProfilerAction.RECORD_AND_SAVE and self.on_trace_ready:
                self.on_trace_ready(self)
        self.step_num += 1
        return None

    def export_chrome_trace(self, path):
        directory = os.path.dirname(os.fspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        payload = {
            "traceEvents": [],
            "displayTimeUnit": "ms",
            "metadata": {"source": "simumax.profiler"},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return None

    def key_averages(self, *args, **kwargs):
        return _ProfilerKeyAverages()

    def events(self):
        return []


def tensorboard_trace_handler(dir_name, worker_name=None, use_gzip=False):
    def handler(prof):
        os.makedirs(dir_name, exist_ok=True)
        worker = worker_name or "worker0"
        path = os.path.join(
            dir_name,
            f"{worker}.{int(time.time() * 1000)}.pt.trace.json",
        )
        prof.export_chrome_trace(path)

    return handler


class _ProfilerNamespace:
    ProfilerActivity = ProfilerActivity
    ProfilerAction = ProfilerAction
    profile = profile
    record_function = staticmethod(record_function)
    schedule = staticmethod(schedule)
    tensorboard_trace_handler = staticmethod(tensorboard_trace_handler)
    nvtx = nvtx


profiler = _ProfilerNamespace()


@contextmanager
def function_owner(name):
    context = current_function_trace_context()
    if context is None:
        yield
        return
    context.owners.append(name)
    try:
        yield
    finally:
        context.owners.pop()


@contextmanager
def custom_function_boundary():
    context = current_function_trace_context()
    if context is None:
        yield
        return
    context.custom_function_depth += 1
    try:
        yield
    finally:
        context.custom_function_depth -= 1


def inside_custom_function_boundary():
    context = current_function_trace_context()
    return context is not None and context.custom_function_depth > 0


@contextmanager
def custom_function_forward(name):
    """Record a Custom Function forward boundary.

    Like torch.autograd.Function.forward, internal primitive calls do not
    register automatic backward builders. The Custom Function owns its backward
    contract explicitly.
    """

    with function_owner(name):
        with function_scope(name):
            with custom_function_boundary():
                with no_grad():
                    yield


@contextmanager
def custom_function_backward(name):
    """Record a Custom Function backward boundary in bwd phase."""

    with function_owner(name):
        with function_scope(f"{name}.backward"):
            with function_phase("bwd"):
                with custom_function_boundary():
                    with no_grad():
                        yield


def _function_name(function):
    return getattr(function, "__name__", None) or function.__class__.__name__


def _run_checkpoint_forward(function, args, name, phase, grad_enabled):
    grad_cm = grad_recording(True) if grad_enabled else no_grad()
    with function_scope(name):
        with function_phase(phase):
            with grad_cm:
                return function(*args)


def checkpoint(
    function: Callable,
    distribute_saved_activations=False,
    *args,
    name=None,
    use_reentrant=None,
    preserve_rng_state=True,
    context_fn=None,
    determinism_check="default",
    debug=False,
    **kwargs,
):
    """Megatron-style activation checkpoint for SimuTensor traces.

    The forward pass is recorded under ``no_grad``.  During trace backward
    replay, the same forward function is rerun in ``recompute_fwd`` and its
    primitive backward builders are replayed.  RNG state is intentionally not
    modeled; ``distribute_saved_activations`` is intentionally unsupported.
    """

    if not isinstance(distribute_saved_activations, bool):
        args = (distribute_saved_activations,) + args
        distribute_saved_activations = False
    if distribute_saved_activations:
        raise NotImplementedError(
            "SimuTensor checkpoint does not support distribute_saved_activations"
        )
    if context_fn is not None:
        raise NotImplementedError("SimuTensor checkpoint does not support context_fn")
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(f"checkpoint() got unexpected keyword argument(s): {unexpected}")
    context = current_function_trace_context()
    checkpoint_name = name or _function_name(function)
    if context is None:
        return function(*args)

    outputs = _run_checkpoint_forward(
        function,
        args,
        checkpoint_name,
        context.phase,
        grad_enabled=False,
    )
    if context.grad_recording and context.phase in ("fwd", "recompute_fwd"):
        outer_context = context

        def backward_builder():
            replay_context = FunctionTraceContext(
                phase="recompute_fwd",
                grad_recording=True,
            )
            with use_function_trace_context(replay_context):
                recompute_outputs = _run_checkpoint_forward(
                    function,
                    args,
                    checkpoint_name,
                    "recompute_fwd",
                    grad_enabled=True,
                )
                replay_context.replay_backward()
            outer_context.append_records(replay_context.records)
            return recompute_outputs

        context.backward_builders.append(backward_builder)
    return outputs


class CheckpointWithoutOutput:
    """SimuTensor trace model of Megatron's CheckpointWithoutOutput.

    The object records a no-grad forward, then registers recompute replay when
    ``discard_output_and_register_recompute`` is called.  It does not model
    storage resize itself yet; lifetime modeling will consume this boundary
    later.
    """

    def __init__(self, name=None, fp8=False):
        if fp8:
            raise NotImplementedError(
                "SimuTensor CheckpointWithoutOutput does not support FP8"
            )
        self.name = name
        self.function = None
        self.args = None
        self.context = None
        self.outputs = None
        self.recompute_registered = False

    def checkpoint(self, function: Callable, *args, name=None):
        context = current_function_trace_context()
        checkpoint_name = name or self.name or _function_name(function)
        self.function = function
        self.args = args
        self.context = context
        if context is None:
            self.outputs = function(*args)
            return self.outputs
        self.outputs = _run_checkpoint_forward(
            function,
            args,
            checkpoint_name,
            context.phase,
            grad_enabled=False,
        )
        self.name = checkpoint_name
        return self.outputs

    def discard_output_and_register_recompute(self, hook_tensor=None):
        if self.context is None:
            return
        if self.recompute_registered:
            return
        if self.function is None or self.args is None:
            raise RuntimeError("checkpoint() must be called before discard")
        outer_context = self.context
        function = self.function
        args = self.args
        checkpoint_name = self.name or _function_name(function)

        def backward_builder():
            replay_context = FunctionTraceContext(
                phase="recompute_fwd",
                grad_recording=True,
            )
            with use_function_trace_context(replay_context):
                recompute_outputs = _run_checkpoint_forward(
                    function,
                    args,
                    checkpoint_name,
                    "recompute_fwd",
                    grad_enabled=True,
                )
                replay_context.replay_backward()
            outer_context.append_records(replay_context.records)
            return recompute_outputs

        outer_context.backward_builders.append(backward_builder)
        self.recompute_registered = True


@dataclass(frozen=True, init=False)
class SimuTensor:
    """A lightweight shape tensor for current local expression modeling.

    This intentionally models only the small surface used by the active
    add/cat/split tensor-expression path. Full torch-meta style stride
    semantics are deferred to the later meta-tensor runtime stage.
    """

    data: object
    dtype: str
    primitive_cost: PrimitiveCost

    def __init__(
        self,
        shape=(),
        dtype=None,
        stride_value: Tuple[int, ...] = None,
        primitive_cost: PrimitiveCost = None,
        data: object = None,
        requires_grad: bool = False,
        device=None,
    ):
        if data is None:
            shape = _normalize_shape(shape)
            dtype = _normalize_dtype(dtype)
            data = _FakeTensorData(shape, dtype, stride_value, device)
        else:
            dtype = _normalize_dtype(data.dtype if dtype is None else dtype)
            shape = tuple(int(dim) for dim in data.shape)
            stride = tuple(int(dim) for dim in data.stride()) if hasattr(data, "stride") else None
            device = getattr(data, "device", device)
            data = _FakeTensorData(shape, dtype, stride, device)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "primitive_cost", primitive_cost)
        object.__setattr__(self, "_requires_grad", bool(requires_grad))

    @property
    def requires_grad(self):
        return bool(getattr(self, "_requires_grad", False))

    @property
    def shape(self):
        return tuple(int(dim) for dim in self.data.shape)

    @property
    def stride_value(self):
        return tuple(int(dim) for dim in self.data.stride())

    @property
    def ndim(self):
        return len(self.shape)

    def dim(self):
        return self.ndim

    def ndimension(self):
        return self.ndim

    @property
    def device(self):
        return self.data.device

    @property
    def is_cuda(self):
        return self.device.type == "cuda"

    @property
    def is_meta(self):
        return self.device.type == "meta"

    @property
    def tensors(self):
        return [self]

    @property
    def mem_size(self):
        return self.numel() * self.element_size()

    def size(self, index=None):
        if index is None:
            return self.shape
        if index < 0:
            index += self.ndim
        if index < 0 or index >= self.ndim:
            raise IndexError(f"Index {index} is out of range for shape {self.shape}")
        return self.shape[index]

    def numel(self):
        if len(self.shape) == 0:
            return 0
        return _prod(self.shape)

    def nelement(self):
        return self.numel()

    def element_size(self):
        if self.dtype not in BPE:
            raise KeyError(f"Unsupported dtype {self.dtype}")
        return BPE[self.dtype]

    def get_memory_size(self):
        return self.mem_size

    def stride(self):
        return self.stride_value

    def is_contiguous(self):
        return bool(self.data.is_contiguous())

    def with_cost(self, primitive_cost, backward_builder=None):
        output = SimuTensor(
            data=self.data,
            dtype=self.dtype,
            primitive_cost=primitive_cost,
            requires_grad=self.requires_grad,
        )
        context = current_function_trace_context()
        if context is not None:
            context.record(primitive_cost, output, backward_builder=backward_builder)
        return output

    def detach(self):
        return SimuTensor(data=self.data, dtype=self.dtype, requires_grad=False)

    def detach_(self):
        return self.requires_grad_(False)

    def requires_grad_(self, requires_grad=True):
        object.__setattr__(self, "_requires_grad", bool(requires_grad))
        return self

    def to(self, *args, dtype=None, device=None, **kwargs):
        options = dict(kwargs)
        if dtype is not None:
            options["dtype"] = dtype
        if device is not None:
            options["device"] = device
        target_dtype = _dtype_from_to_args(self.dtype, args, options)
        target_device = _device_from_to_args(self.device, args, options)
        if target_dtype == self.dtype and target_device == self.device:
            return self
        return SimuTensor(
            data=self.data.to(target_dtype, device=target_device),
            dtype=target_dtype,
            device=target_device,
            requires_grad=self.requires_grad,
        )

    def cuda(self, device=None):
        target_device = "cuda" if device is None else device
        return self.to(device=target_device)

    def cpu(self):
        return self.to(device="cpu")

    def type_as(self, other):
        return self.to(other)

    def float(self):
        return self.to("fp32")

    def bfloat16(self):
        return self.to("bf16")

    def half(self):
        return self.to("fp16")

    def long(self):
        return self.to("int64")

    def int(self):
        return self.to("int32")

    def bool(self):
        return self.to("bool")

    def view(self, *shape):
        shape = _normalize_view_shape(shape, self.numel())
        return SimuTensor(
            data=self.data.view(*shape),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
        )

    def view_as(self, other):
        return self.view(other.shape)

    def reshape(self, *shape):
        shape = _normalize_view_shape(shape, self.numel())
        data = self.data.reshape(*shape)
        cost = None
        if not self.is_contiguous():
            output_mem = data.numel() * self.element_size()
            cost = PrimitiveCost(
                "reshape_copy",
                accessed_mem=self.mem_size + output_mem,
                peak_mem_no_cache=self.mem_size + output_mem,
            )
        output = SimuTensor(
            data=data,
            dtype=self.dtype,
            primitive_cost=cost,
            requires_grad=self.requires_grad,
        )
        if cost is None:
            return output
        return output.with_cost(
            cost,
            backward_builder=_copy_backward_builder(
                output.shape,
                output.dtype,
                output.device,
            ),
        )

    def reshape_as(self, other):
        return self.reshape(other.shape)

    def transpose(self, dim0, dim1):
        dims = list(range(self.ndim))
        dims[dim0], dims[dim1] = dims[dim1], dims[dim0]
        return self.permute(*dims)

    @property
    def T(self):
        return self.permute(*reversed(range(self.ndim)))

    def permute(self, *dims):
        if len(dims) != self.ndim:
            raise ValueError(f"Expected {self.ndim} dims, got {dims}")
        dims = tuple(dim if dim >= 0 else self.ndim + dim for dim in dims)
        if sorted(dims) != list(range(self.ndim)):
            raise ValueError(f"Invalid permutation {dims} for shape {self.shape}")
        return SimuTensor(
            data=self.data.permute(*dims),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
        )

    def movedim(self, source, destination):
        return self.permute(*_movedim_permutation(self.ndim, source, destination))

    def flatten(self, start_dim=0, end_dim=-1):
        return self.reshape(_normalize_flatten_shape(self.shape, start_dim, end_dim))

    def sum(self, dim=None, keepdim=False, dtype=None):
        output_shape = _normalize_sum_shape(self.shape, dim=dim, keepdim=keepdim)
        output_dtype = _normalize_dtype(dtype or self.dtype)
        output = tensor(output_shape, dtype=output_dtype, device=self.device)
        cost = PrimitiveCost(
            "sum",
            accessed_mem=self.mem_size + output.mem_size,
            peak_mem_no_cache=self.mem_size + output.mem_size,
        )
        return output.with_cost(cost)

    def isnan(self):
        output = tensor(self.shape, dtype="bool", device=self.device)
        cost = PrimitiveCost(
            "isnan",
            accessed_mem=self.mem_size + output.mem_size,
            peak_mem_no_cache=self.mem_size + output.mem_size,
        )
        return output.with_cost(cost)

    def triu(self, diagonal=0):
        return shape_preserving_unary("triu", self)

    def tril(self, diagonal=0):
        return shape_preserving_unary("tril", self)

    def clamp(self, min=None, max=None):
        _validate_clamp_bounds(min, max)
        return shape_preserving_unary("clamp", self)

    def clamp_(self, min=None, max=None):
        return self.clamp(min=min, max=max)

    def logical_not(self):
        return shape_preserving_unary("logical_not", self, dtype="bool")

    def logical_and(self, other):
        return logical_binary("logical_and", self, other)

    def __and__(self, other):
        return self.logical_and(other)

    def logical_or(self, other):
        return logical_binary("logical_or", self, other)

    def __or__(self, other):
        return self.logical_or(other)

    def __invert__(self):
        if self.dtype != "bool":
            raise TypeError("~ is supported for bool SimuTensor masks only")
        return self.logical_not()

    def masked_fill(self, mask, value):
        return _masked_fill_simu(self, mask, value)

    def where(self, condition, other):
        return _where_simu(condition, self, other)

    def contiguous(self):
        if self.is_contiguous():
            return self
        output = SimuTensor(
            data=self.data.contiguous(),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
        )
        cost = PrimitiveCost(
            "contiguous",
            accessed_mem=self.mem_size + output.mem_size,
            peak_mem_no_cache=self.mem_size + output.mem_size,
        )
        return output.with_cost(
            cost,
            backward_builder=_copy_backward_builder(
                output.shape,
                output.dtype,
                output.device,
            ),
        )

    def clone(self, *, memory_format=None):
        output = SimuTensor(
            data=self.data.clone(),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
        )
        cost = PrimitiveCost(
            "clone",
            accessed_mem=self.mem_size + output.mem_size,
            peak_mem_no_cache=self.mem_size + output.mem_size,
        )
        return output.with_cost(
            cost,
            backward_builder=_copy_backward_builder(
                output.shape,
                output.dtype,
                output.device,
            ),
        )

    def narrow(self, dim, start, length):
        return SimuTensor(
            data=self.data.narrow(dim, int(start), int(length)),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
        )

    def unsqueeze(self, dim):
        return SimuTensor(
            data=self.data.unsqueeze(dim),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
        )

    def squeeze(self, dim):
        dim = dim if dim >= 0 else self.ndim + dim
        if self.shape[dim] != 1:
            raise ValueError("squeeze dim size must be 1")
        return SimuTensor(
            data=self.data.squeeze(dim),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
        )

    def expand(self, *expand_sizes):
        if len(expand_sizes) != self.ndim:
            raise ValueError(f"Expected {self.ndim} sizes, got {expand_sizes}")
        return SimuTensor(
            data=self.data.expand(*expand_sizes),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
        )

    def expand_as(self, other):
        return self.expand(*other.shape)

    def repeat_interleave(self, repeats, dim=None):
        output_shape = _repeat_interleave_shape(self.shape, repeats, dim=dim)
        output = tensor(
            output_shape,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
        )
        cost = PrimitiveCost(
            "repeat_interleave",
            accessed_mem=self.mem_size + output.mem_size,
            peak_mem_no_cache=self.mem_size + output.mem_size,
        )
        return output.with_cost(
            cost,
            backward_builder=_repeat_interleave_backward_builder(
                self.shape,
                output.shape,
                output.dtype,
                output.device,
                _normalize_repeat_interleave(repeats),
                dim,
            ),
        )

    def record_stream(self, stream):
        """Keep torch allocator-hint compatibility without runtime semantics.

        ``torch.Tensor.record_stream`` only affects when the CUDA allocator may
        reuse storage. SimuMax models tensor lifetime at a coarser level, so this
        deliberately does not emit stream, wait, or memory records.
        """
        return self

    def new_empty(self, *size, dtype=None, device=None, requires_grad=None):
        if requires_grad is None:
            requires_grad = self.requires_grad
        return tensor(
            _factory_shape_from_args(size),
            dtype=dtype or self.dtype,
            device=self.device if device is None else device,
            requires_grad=requires_grad,
        )

    def new_zeros(self, *size, dtype=None, device=None, requires_grad=None):
        return self.new_empty(
            *size,
            dtype=dtype,
            device=device,
            requires_grad=requires_grad,
        )

    def new_ones(self, *size, dtype=None, device=None, requires_grad=None):
        return self.new_empty(
            *size,
            dtype=dtype,
            device=device,
            requires_grad=requires_grad,
        )

    def new_full(self, size, fill_value, dtype=None, device=None, requires_grad=None):
        return self.new_empty(
            size,
            dtype=dtype,
            device=device,
            requires_grad=requires_grad,
        )

    def split(self, split_size, dim=0):
        return split(self, split_size, dim=dim)

    def chunk(self, chunks, dim=0):
        return chunk(self, chunks, dim=dim)

    def __add__(self, other):
        if isinstance(other, SimuTensor):
            return elementwise_binary("add", self, other)
        return elementwise_scalar("add", self, other)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if isinstance(other, SimuTensor):
            return elementwise_binary("mul", self, other)
        return elementwise_scalar("mul", self, other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def mul(self, other):
        return self.__mul__(other)

    def lt(self, other):
        return comparison_binary_or_scalar("lt", self, other)

    def __lt__(self, other):
        return self.lt(other)

    def le(self, other):
        return comparison_binary_or_scalar("le", self, other)

    def __le__(self, other):
        return self.le(other)

    def gt(self, other):
        return comparison_binary_or_scalar("gt", self, other)

    def __gt__(self, other):
        return self.gt(other)

    def ge(self, other):
        return comparison_binary_or_scalar("ge", self, other)

    def __ge__(self, other):
        return self.ge(other)

    def __getitem__(self, index):
        return SimuTensor(
            shape=_normalize_index_shape(self.shape, index),
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
        )

    def __str__(self):
        return f"SimuTensor(shape={self.shape}, dtype={self.dtype})"

    def __repr__(self):
        return str(self)


def _normalize_view_shape(shape_args, numel):
    if len(shape_args) == 1 and not isinstance(shape_args[0], int):
        shape = list(shape_args[0])
    else:
        shape = list(shape_args)
    inferred_idx = None
    known = 1
    for idx, dim in enumerate(shape):
        dim = int(dim)
        if dim == -1:
            if inferred_idx is not None:
                raise ValueError("Only one dimension can be inferred")
            inferred_idx = idx
        else:
            known *= dim
            shape[idx] = dim
    if inferred_idx is not None:
        if known == 0 or numel % known != 0:
            raise ValueError(f"Cannot infer view shape {shape} for numel {numel}")
        shape[inferred_idx] = numel // known
    elif known != numel:
        raise ValueError(f"View shape {shape} does not match numel {numel}")
    return tuple(shape)


def _normalize_permute_dims(dims, ndim):
    if len(dims) == 1 and not isinstance(dims[0], int):
        dims = tuple(dims[0])
    dims = tuple(int(dim) for dim in dims)
    if len(dims) != ndim:
        raise ValueError(f"Expected {ndim} dims, got {dims}")
    dims = tuple(dim if dim >= 0 else ndim + dim for dim in dims)
    if sorted(dims) != list(range(ndim)):
        raise ValueError(f"Invalid permutation {dims} for ndim {ndim}")
    return dims


def _normalize_dim(dim, ndim, op_name="dim"):
    dim = int(dim)
    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= ndim:
        raise IndexError(f"{op_name} {dim} out of range for ndim {ndim}")
    return dim


def _normalize_stack_dim(dim, ndim):
    dim = int(dim)
    if dim < 0:
        dim += ndim + 1
    if dim < 0 or dim > ndim:
        raise IndexError(f"stack dim {dim} out of range for ndim {ndim}")
    return dim


def _chunk_sections(dim_size, chunks):
    chunks = int(chunks)
    if chunks <= 0:
        raise ValueError(f"chunks {chunks} must be positive")
    dim_size = int(dim_size)
    if dim_size == 0:
        return [0] * chunks
    chunk_size = (dim_size + chunks - 1) // chunks
    return [
        min(chunk_size, dim_size - start)
        for start in range(0, dim_size, chunk_size)
    ]


def _split_size_sections(dim_size, split_size):
    split_size = int(split_size)
    if split_size <= 0:
        raise ValueError(f"split_size {split_size} must be positive")
    dim_size = int(dim_size)
    if dim_size == 0:
        return [0]
    return [
        min(split_size, dim_size - start)
        for start in range(0, dim_size, split_size)
    ]


def _tensor_split_sections(dim_size, indices_or_sections):
    dim_size = int(dim_size)
    if isinstance(indices_or_sections, int):
        sections_count = int(indices_or_sections)
        if sections_count <= 0:
            raise ValueError(f"tensor_split sections {sections_count} must be positive")
        base, remainder = divmod(dim_size, sections_count)
        return [
            base + 1 if idx < remainder else base
            for idx in range(sections_count)
        ]
    indices = [int(index) for index in indices_or_sections]
    boundaries = [0] + indices + [dim_size]
    sections = []
    for start, end in zip(boundaries, boundaries[1:]):
        start = min(max(start, 0), dim_size)
        end = min(max(end, 0), dim_size)
        sections.append(max(end - start, 0))
    return sections


def _normalize_repeat_interleave(repeats):
    if isinstance(repeats, bool):
        repeats = int(repeats)
    if not isinstance(repeats, int):
        raise NotImplementedError(
            "repeat_interleave currently supports integer repeats only"
        )
    repeats = int(repeats)
    if repeats < 0:
        raise ValueError(f"repeat_interleave repeats {repeats} must be non-negative")
    return repeats


def _repeat_interleave_shape(shape, repeats, dim=None):
    shape = tuple(int(size) for size in shape)
    repeats = _normalize_repeat_interleave(repeats)
    if dim is None:
        return (_prod(shape) * repeats,)
    dim = _normalize_dim(dim, len(shape), "repeat_interleave")
    output_shape = list(shape)
    output_shape[dim] *= repeats
    return tuple(output_shape)


def _repeat_interleave_backward_builder(input_shape, output_shape, dtype, device, repeats, dim):
    def builder():
        grad_output = tensor(output_shape, dtype=dtype, device=device)
        if repeats == 0:
            return tensor(input_shape, dtype=dtype, device=device)
        if dim is None:
            flat = grad_output.reshape(_prod(input_shape), repeats)
            return flat.sum(dim=1).view(input_shape)
        normalized_dim = _normalize_dim(dim, len(input_shape), "repeat_interleave")
        expanded_shape = (
            tuple(input_shape[:normalized_dim])
            + (input_shape[normalized_dim], repeats)
            + tuple(input_shape[normalized_dim + 1 :])
        )
        return grad_output.reshape(expanded_shape).sum(dim=normalized_dim + 1)

    return builder


def _normalize_flatten_shape(shape, start_dim=0, end_dim=-1):
    shape = tuple(int(dim) for dim in shape)
    ndim = len(shape)
    if ndim == 0:
        return shape
    start_dim = _normalize_dim(start_dim, ndim, op_name="flatten start_dim")
    end_dim = _normalize_dim(end_dim, ndim, op_name="flatten end_dim")
    if start_dim > end_dim:
        raise ValueError(
            f"flatten start_dim {start_dim} must be <= end_dim {end_dim}"
        )
    flattened = _prod(shape[start_dim : end_dim + 1])
    return shape[:start_dim] + (flattened,) + shape[end_dim + 1 :]


def _normalize_sum_shape(shape, dim=None, keepdim=False):
    shape = tuple(int(size) for size in shape)
    if dim is None:
        return (1,)
    if isinstance(dim, (list, tuple)):
        dims = tuple(dim)
    else:
        dims = (dim,)
    if not dims:
        return shape or (1,)
    normalized = tuple(_normalize_dim(int(item), len(shape), "sum") for item in dims)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"sum dims must be unique, got {dim}")
    output_shape = list(shape)
    if keepdim:
        for item in normalized:
            output_shape[item] = 1
    else:
        for item in sorted(normalized, reverse=True):
            output_shape.pop(item)
    return tuple(output_shape) or (1,)


def _normalize_index_shape(shape, index):
    shape = tuple(int(size) for size in shape)
    if not isinstance(index, tuple):
        index = (index,)

    if index.count(Ellipsis) > 1:
        raise IndexError("an index can only have a single ellipsis")

    if Ellipsis in index:
        ellipsis_pos = index.index(Ellipsis)
        consumed = sum(1 for item in index if item is not Ellipsis and item is not None)
        fill = max(0, len(shape) - consumed)
        index = (
            index[:ellipsis_pos]
            + (slice(None),) * fill
            + index[ellipsis_pos + 1 :]
        )

    output_shape = []
    dim = 0
    for item in index:
        if item is None:
            output_shape.append(1)
            continue
        if dim >= len(shape):
            raise IndexError(f"too many indices for tensor of dimension {len(shape)}")
        dim_size = shape[dim]
        if isinstance(item, int):
            item = item if item >= 0 else dim_size + item
            if item < 0 or item >= dim_size:
                raise IndexError(
                    f"index {item} is out of bounds for dimension {dim} with size {dim_size}"
                )
            dim += 1
            continue
        if isinstance(item, slice):
            output_shape.append(len(range(*item.indices(dim_size))))
            dim += 1
            continue
        raise TypeError(f"unsupported tensor index type {type(item).__name__}")

    output_shape.extend(shape[dim:])
    return tuple(output_shape) or (1,)


def _movedim_permutation(ndim, source, destination):
    dims = list(range(ndim))
    source = _normalize_dim(source, ndim, op_name="movedim source")
    destination = _normalize_dim(destination, ndim, op_name="movedim destination")
    dim = dims.pop(source)
    dims.insert(destination, dim)
    return tuple(dims)


def _factory_shape_from_args(size_args, shape=None):
    if shape is not None and size_args:
        raise TypeError("Specify either positional sizes or shape=, not both")
    if shape is not None:
        return shape
    if not size_args:
        return ()
    if len(size_args) == 1:
        return size_args[0]
    return size_args


def _resolve_like_metadata(input_tensor, dtype=None, device=None, requires_grad=None):
    resolved_dtype = _normalize_dtype(dtype or getattr(input_tensor, "dtype", "bf16"))
    resolved_device = _normalize_device(
        getattr(input_tensor, "device", None) if device is None else device
    )
    if requires_grad is None:
        resolved_requires_grad = bool(getattr(input_tensor, "requires_grad", False))
    else:
        resolved_requires_grad = bool(requires_grad)
    return resolved_dtype, resolved_device, resolved_requires_grad


def _is_contiguous_memory_format(memory_format):
    if memory_format is None:
        return False
    normalized = str(memory_format).lower().split(".")[-1]
    return normalized == "contiguous_format"


def tensor(shape=(), dtype=None, device=None, requires_grad=False):
    if isinstance(device, bool) and requires_grad is False:
        requires_grad = device
        device = None
    return SimuTensor(
        shape=shape,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
    )


def empty(
    *size,
    shape=None,
    dtype=None,
    device=None,
    requires_grad=False,
    layout=None,
    pin_memory=False,
    memory_format=None,
):
    if isinstance(device, bool) and requires_grad is False:
        requires_grad = device
        device = None
    return tensor(
        shape=_factory_shape_from_args(size, shape),
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
    )


def zeros(
    *size,
    shape=None,
    dtype=None,
    device=None,
    requires_grad=False,
    layout=None,
    pin_memory=False,
    memory_format=None,
):
    return tensor(
        shape=_factory_shape_from_args(size, shape),
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
    )


def ones(
    *size,
    shape=None,
    dtype=None,
    device=None,
    requires_grad=False,
    layout=None,
    pin_memory=False,
    memory_format=None,
):
    return tensor(
        shape=_factory_shape_from_args(size, shape),
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
    )


def full(
    size=(),
    fill_value=0,
    *,
    dtype=None,
    device=None,
    requires_grad=False,
    layout=None,
    pin_memory=False,
    memory_format=None,
):
    return tensor(
        shape=size,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
    )


def empty_like(
    input_tensor,
    dtype=None,
    device=None,
    requires_grad=None,
    layout=None,
    memory_format=None,
    pin_memory=False,
):
    resolved_dtype, resolved_device, resolved_requires_grad = _resolve_like_metadata(
        input_tensor,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
    )
    if isinstance(input_tensor, SimuTensor):
        stride_value = (
            None
            if _is_contiguous_memory_format(memory_format)
            else input_tensor.stride()
        )
        return SimuTensor(
            shape=input_tensor.shape,
            dtype=resolved_dtype,
            stride_value=stride_value,
            device=resolved_device,
            requires_grad=resolved_requires_grad,
        )
    return tensor(
        input_tensor.shape,
        resolved_dtype,
        device=resolved_device,
        requires_grad=resolved_requires_grad,
    )


def zeros_like(
    input_tensor,
    dtype=None,
    device=None,
    requires_grad=None,
    layout=None,
    memory_format=None,
    pin_memory=False,
):
    return empty_like(
        input_tensor,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
        layout=layout,
        memory_format=memory_format,
        pin_memory=pin_memory,
    )


def ones_like(
    input_tensor,
    dtype=None,
    device=None,
    requires_grad=None,
    layout=None,
    memory_format=None,
    pin_memory=False,
):
    return empty_like(
        input_tensor,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
        layout=layout,
        memory_format=memory_format,
        pin_memory=pin_memory,
    )


def full_like(
    input_tensor,
    fill_value,
    dtype=None,
    device=None,
    requires_grad=None,
    layout=None,
    memory_format=None,
    pin_memory=False,
):
    return empty_like(
        input_tensor,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
        layout=layout,
        memory_format=memory_format,
        pin_memory=pin_memory,
    )


def _arange_length(start, end, step):
    if step == 0:
        raise ValueError("arange step must be non-zero")
    if step > 0:
        if start >= end:
            return 0
        return (end - start + step - 1) // step
    if start <= end:
        return 0
    step_abs = -step
    return (start - end + step_abs - 1) // step_abs


def arange(start=0, end=None, step=1, *, dtype=None, device=None, requires_grad=False):
    if end is None:
        start, end = 0, start
    start = int(start)
    end = int(end)
    step = int(step)
    resolved_dtype = _normalize_dtype(dtype or "int64")
    return tensor(
        (_arange_length(start, end, step),),
        dtype=resolved_dtype,
        device=device,
        requires_grad=requires_grad,
    )


def is_simu_tensor(value):
    return isinstance(value, SimuTensor)


def as_simu_tensor(value, dtype=None):
    if isinstance(value, SimuTensor):
        if dtype is None or value.dtype == _normalize_dtype(dtype):
            return value
        return SimuTensor(data=value.data, dtype=dtype, requires_grad=value.requires_grad)
    if isinstance(value, TensorSize):
        return tensor(
            value.shape,
            dtype=dtype or value.dtype,
            device=value.device,
            requires_grad=value.requires_grad,
        )
    if hasattr(value, "shape"):
        value_dtype = dtype or getattr(value, "dtype", "bf16")
        return SimuTensor(
            data=value,
            dtype=value_dtype,
            device=getattr(value, "device", None),
            requires_grad=getattr(value, "requires_grad", False),
        )
    return tensor(value, dtype=dtype or "bf16")


def as_tensor_size(value, dtype=None):
    if isinstance(value, TensorSize):
        if dtype is None or value.dtype == _normalize_dtype(dtype):
            return value
        return TensorSize(
            value.shape,
            dtype=_normalize_dtype(dtype),
            device=value.device,
            requires_grad=value.requires_grad,
        )
    if isinstance(value, SimuTensor):
        return TensorSize(
            value.shape,
            dtype=_normalize_dtype(dtype or value.dtype),
            device=value.device,
            requires_grad=value.requires_grad,
        )
    if hasattr(value, "shape"):
        value_dtype = _normalize_dtype(dtype or getattr(value, "dtype", "bf16"))
        return TensorSize(
            tuple(value.shape),
            dtype=value_dtype,
            device=getattr(value, "device", None),
            requires_grad=getattr(value, "requires_grad", False),
        )
    return TensorSize(_normalize_shape(value), dtype=_normalize_dtype(dtype))


def as_tensor_size_list(value, dtype=None):
    return [as_tensor_size(item, dtype=dtype) for item in maybe_wrap_tensor_list(value)]


def maybe_wrap_tensor_list(value):
    if value is None:
        return []
    if isinstance(value, (SimuTensor, TensorSize)):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def tensor_mem_size(value):
    if hasattr(value, "get_memory_size"):
        return value.get_memory_size()
    if hasattr(value, "numel") and hasattr(value, "element_size"):
        return value.numel() * value.element_size()
    raise TypeError(f"Cannot compute tensor memory size for {type(value)}")


def sum_tensor_mem(values):
    return sum(tensor_mem_size(value) for value in maybe_wrap_tensor_list(values))


def get_bsh_with_layout(input_tensor, layout="bsh"):
    shape = tuple(input_tensor.shape)
    if len(shape) != 3:
        raise ValueError(f"Expected a 3D tensor, got shape {shape}")
    if layout == "bsh":
        return shape
    if layout == "sbh":
        return (shape[1], shape[0], shape[2])
    raise ValueError(f"Unsupported tensor layout {layout}")


def create_tensor_with_layout(b, s, h, dtype="bf16", layout="bsh", device=None):
    if layout == "bsh":
        return tensor((b, s, h), dtype=dtype, device=device)
    if layout == "sbh":
        return tensor((s, b, h), dtype=dtype, device=device)
    raise ValueError(f"Unsupported tensor layout {layout}")


def _copy_backward_builder(output_shape, dtype, device=None):
    def builder():
        grad_output = tensor(output_shape, dtype=dtype, device=device)
        return grad_output.clone()

    return builder


def _with_cost_many(outputs, primitive_cost, backward_builder=None):
    cost_outputs = [
        SimuTensor(
            data=output.data,
            dtype=output.dtype,
            primitive_cost=primitive_cost,
            requires_grad=output.requires_grad,
        )
        for output in outputs
    ]
    context = current_function_trace_context()
    if context is not None:
        context.record(
            primitive_cost,
            cost_outputs,
            backward_builder=backward_builder,
        )
    return cost_outputs


def elementwise_binary(primitive_name, lhs, rhs):
    if not isinstance(lhs, SimuTensor) or not isinstance(rhs, SimuTensor):
        raise TypeError(f"{primitive_name} expects SimuTensor inputs")
    if lhs.shape != rhs.shape:
        raise ValueError(f"{primitive_name} shape mismatch: {lhs.shape} vs {rhs.shape}")
    if lhs.dtype != rhs.dtype:
        raise ValueError(f"{primitive_name} dtype mismatch: {lhs.dtype} vs {rhs.dtype}")
    if lhs.device != rhs.device:
        raise ValueError(f"{primitive_name} device mismatch: {lhs.device} vs {rhs.device}")
    output = tensor(lhs.shape, lhs.dtype, device=lhs.device)
    accessed = lhs.mem_size + rhs.mem_size + output.mem_size
    cost = PrimitiveCost(
        primitive_name,
        accessed_mem=accessed,
        peak_mem_no_cache=accessed,
    )
    backward_builder = None
    output_shape = output.shape
    output_dtype = output.dtype
    if primitive_name == "add":
        def backward_builder():
            grad_output = tensor(output_shape, dtype=output_dtype, device=lhs.device)
            return [
                tensor(grad_output.shape, dtype=grad_output.dtype, device=lhs.device),
                tensor(grad_output.shape, dtype=grad_output.dtype, device=lhs.device),
            ]
    elif primitive_name == "mul":
        def backward_builder():
            grad_output = tensor(output_shape, dtype=output_dtype, device=lhs.device)
            return [
                elementwise_binary("mul", grad_output, rhs),
                elementwise_binary("mul", grad_output, lhs),
            ]

    return output.with_cost(cost, backward_builder=backward_builder)


def shape_preserving_unary(primitive_name, input_tensor, dtype=None):
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError(f"{primitive_name} expects a SimuTensor input")
    output = tensor(
        input_tensor.shape,
        dtype=dtype or input_tensor.dtype,
        device=input_tensor.device,
        requires_grad=input_tensor.requires_grad,
    )
    accessed = input_tensor.mem_size + output.mem_size
    cost = PrimitiveCost(
        primitive_name,
        accessed_mem=accessed,
        peak_mem_no_cache=accessed,
    )
    return output.with_cost(cost)


def _validate_comparison_inputs(primitive_name, lhs, rhs):
    if not isinstance(lhs, (SimuTensor, TensorSize)):
        raise TypeError(f"{primitive_name} expects a tensor input")
    if isinstance(rhs, (SimuTensor, TensorSize)):
        if tuple(lhs.shape) != tuple(rhs.shape):
            raise ValueError(
                f"{primitive_name} shape mismatch: {lhs.shape} vs {rhs.shape}"
            )
        if _normalize_dtype(lhs.dtype) != _normalize_dtype(rhs.dtype):
            raise ValueError(
                f"{primitive_name} dtype mismatch: {lhs.dtype} vs {rhs.dtype}"
            )
        if lhs.device != rhs.device:
            raise ValueError(f"{primitive_name} device mismatch")


def comparison_binary_or_scalar(primitive_name, lhs, rhs):
    if not isinstance(lhs, SimuTensor):
        raise TypeError(f"{primitive_name} expects a SimuTensor input")
    _validate_comparison_inputs(primitive_name, lhs, rhs)
    output = tensor(
        lhs.shape,
        dtype="bool",
        device=lhs.device,
        requires_grad=False,
    )
    rhs_mem = rhs.mem_size if isinstance(rhs, (SimuTensor, TensorSize)) else 0
    accessed = lhs.mem_size + rhs_mem + output.mem_size
    cost = PrimitiveCost(
        primitive_name,
        accessed_mem=accessed,
        peak_mem_no_cache=accessed,
    )
    return output.with_cost(cost)


def _validate_logical_binary_inputs(primitive_name, lhs, rhs):
    if not isinstance(lhs, (SimuTensor, TensorSize)):
        raise TypeError(f"{primitive_name} expects a bool tensor input")
    if not isinstance(rhs, (SimuTensor, TensorSize)):
        raise TypeError(f"{primitive_name} expects a bool tensor input")
    if _normalize_dtype(lhs.dtype) != "bool" or _normalize_dtype(rhs.dtype) != "bool":
        raise TypeError(f"{primitive_name} expects bool tensor inputs")
    if tuple(lhs.shape) != tuple(rhs.shape):
        raise ValueError(
            f"{primitive_name} shape mismatch: {lhs.shape} vs {rhs.shape}"
        )
    if lhs.device != rhs.device:
        raise ValueError(f"{primitive_name} device mismatch")


def logical_binary(primitive_name, lhs, rhs):
    if not isinstance(lhs, SimuTensor):
        raise TypeError(f"{primitive_name} expects a SimuTensor input")
    if not isinstance(rhs, SimuTensor):
        raise TypeError(f"{primitive_name} expects a SimuTensor input")
    _validate_logical_binary_inputs(primitive_name, lhs, rhs)
    output = tensor(
        lhs.shape,
        dtype="bool",
        device=lhs.device,
        requires_grad=False,
    )
    accessed = lhs.mem_size + rhs.mem_size + output.mem_size
    cost = PrimitiveCost(
        primitive_name,
        accessed_mem=accessed,
        peak_mem_no_cache=accessed,
    )
    return output.with_cost(cost)


def _validate_clamp_bounds(min_value=None, max_value=None):
    if min_value is None and max_value is None:
        raise ValueError("clamp expects at least one of min or max")


def _validate_masked_fill_mask(input_tensor, mask_tensor):
    if not isinstance(mask_tensor, (SimuTensor, TensorSize)):
        raise TypeError("masked_fill expects a bool tensor mask")
    if _normalize_dtype(mask_tensor.dtype) != "bool":
        raise TypeError("masked_fill expects a bool tensor mask")
    if tuple(mask_tensor.shape) != tuple(input_tensor.shape):
        raise ValueError(
            f"masked_fill mask shape {mask_tensor.shape} does not match input {input_tensor.shape}"
        )
    if mask_tensor.device != input_tensor.device:
        raise ValueError("masked_fill device mismatch")


def _masked_fill_simu(input_tensor, mask_tensor, value):
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("masked_fill expects a SimuTensor input")
    _validate_masked_fill_mask(input_tensor, mask_tensor)
    output = tensor(
        input_tensor.shape,
        dtype=input_tensor.dtype,
        device=input_tensor.device,
        requires_grad=input_tensor.requires_grad,
    )
    accessed = input_tensor.mem_size + mask_tensor.mem_size + output.mem_size
    cost = PrimitiveCost(
        "masked_fill",
        accessed_mem=accessed,
        peak_mem_no_cache=accessed,
    )
    output_shape = output.shape
    output_dtype = output.dtype
    output_device = output.device
    mask_shape = tuple(mask_tensor.shape)

    def backward_builder():
        grad_output = tensor(output_shape, dtype=output_dtype, device=output_device)
        grad_mask = tensor(mask_shape, dtype="bool", device=output_device)
        return _masked_fill_simu(grad_output, grad_mask, 0)

    return output.with_cost(cost, backward_builder=backward_builder)


def _validate_where_inputs(condition_tensor, input_tensor, other_tensor):
    if not isinstance(condition_tensor, (SimuTensor, TensorSize)):
        raise TypeError("where expects a bool tensor condition")
    if not isinstance(input_tensor, (SimuTensor, TensorSize)):
        raise TypeError("where expects a tensor input")
    if not isinstance(other_tensor, (SimuTensor, TensorSize)):
        raise TypeError("where expects a tensor other")
    if _normalize_dtype(condition_tensor.dtype) != "bool":
        raise TypeError("where expects a bool tensor condition")
    if tuple(condition_tensor.shape) != tuple(input_tensor.shape):
        raise ValueError(
            f"where condition shape {condition_tensor.shape} does not match input {input_tensor.shape}"
        )
    if tuple(input_tensor.shape) != tuple(other_tensor.shape):
        raise ValueError(
            f"where input shape {input_tensor.shape} does not match other {other_tensor.shape}"
        )
    if _normalize_dtype(input_tensor.dtype) != _normalize_dtype(other_tensor.dtype):
        raise ValueError(
            f"where dtype mismatch: {input_tensor.dtype} vs {other_tensor.dtype}"
        )
    if condition_tensor.device != input_tensor.device:
        raise ValueError("where condition device mismatch")
    if input_tensor.device != other_tensor.device:
        raise ValueError("where input/other device mismatch")


def _where_simu(condition_tensor, input_tensor, other_tensor):
    if not isinstance(condition_tensor, SimuTensor):
        raise TypeError("where expects a SimuTensor condition")
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("where expects a SimuTensor input")
    if not isinstance(other_tensor, SimuTensor):
        raise TypeError("where expects a SimuTensor other")
    _validate_where_inputs(condition_tensor, input_tensor, other_tensor)
    output = tensor(
        input_tensor.shape,
        dtype=input_tensor.dtype,
        device=input_tensor.device,
        requires_grad=input_tensor.requires_grad or other_tensor.requires_grad,
    )
    accessed = (
        condition_tensor.mem_size
        + input_tensor.mem_size
        + other_tensor.mem_size
        + output.mem_size
    )
    cost = PrimitiveCost(
        "where",
        accessed_mem=accessed,
        peak_mem_no_cache=accessed,
    )
    output_shape = output.shape
    output_dtype = output.dtype
    output_device = output.device

    def backward_builder():
        grad_output = tensor(output_shape, dtype=output_dtype, device=output_device)
        zero_grad = tensor(output_shape, dtype=output_dtype, device=output_device)
        grad_input = _where_simu(condition_tensor, grad_output, zero_grad)
        grad_other = _where_simu(condition_tensor.logical_not(), zero_grad, grad_output)
        return [grad_input, grad_other]

    return output.with_cost(cost, backward_builder=backward_builder)


def elementwise_scalar(primitive_name, input_tensor, scalar):
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError(f"{primitive_name} expects a SimuTensor input")
    if isinstance(scalar, SimuTensor):
        return elementwise_binary(primitive_name, input_tensor, scalar)
    output = tensor(input_tensor.shape, input_tensor.dtype, device=input_tensor.device)
    cost = PrimitiveCost(
        primitive_name,
        accessed_mem=input_tensor.mem_size + output.mem_size,
        peak_mem_no_cache=input_tensor.mem_size + output.mem_size,
    )
    backward_builder = None
    if primitive_name == "mul":
        output_shape = output.shape
        output_dtype = output.dtype
        output_device = output.device

        def backward_builder():
            grad_output = tensor(output_shape, dtype=output_dtype, device=output_device)
            return elementwise_scalar("mul", grad_output, scalar)

    return output.with_cost(cost, backward_builder=backward_builder)


def mul(input_tensor, other):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.mul(other)
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("mul expects a tensor input")
    return input_tensor.mul(other)


def lt(input_tensor, other, *, enable_recompute=False, name=None):
    return _comparison_entrypoint(
        "lt",
        input_tensor,
        other,
        enable_recompute=enable_recompute,
        name=name,
    )


def le(input_tensor, other, *, enable_recompute=False, name=None):
    return _comparison_entrypoint(
        "le",
        input_tensor,
        other,
        enable_recompute=enable_recompute,
        name=name,
    )


def gt(input_tensor, other, *, enable_recompute=False, name=None):
    return _comparison_entrypoint(
        "gt",
        input_tensor,
        other,
        enable_recompute=enable_recompute,
        name=name,
    )


def ge(input_tensor, other, *, enable_recompute=False, name=None):
    return _comparison_entrypoint(
        "ge",
        input_tensor,
        other,
        enable_recompute=enable_recompute,
        name=name,
    )


def _comparison_entrypoint(
    primitive_name,
    input_tensor,
    other,
    *,
    enable_recompute=False,
    name=None,
):
    if isinstance(input_tensor, TensorSize):
        return input_tensor._comparison(
            primitive_name,
            other,
            enable_recompute=enable_recompute,
            name=name,
        )
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError(f"{primitive_name} expects a tensor input")
    return comparison_binary_or_scalar(primitive_name, input_tensor, other)


def tensor_sum(input_tensor, dim=None, keepdim=False, dtype=None):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.sum(dim=dim, keepdim=keepdim, dtype=dtype)
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("sum expects a tensor input")
    return input_tensor.sum(dim=dim, keepdim=keepdim, dtype=dtype)


def tensor_index(input_tensor, index, *, enable_recompute=False, name=None):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.index(
            index,
            enable_recompute=enable_recompute,
            name=name,
        )
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("tensor_index expects a tensor input")
    return input_tensor[index]


def isnan(input_tensor):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.isnan()
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("isnan expects a tensor input")
    return input_tensor.isnan()


def triu(input_tensor, diagonal=0, *, enable_recompute=False, name=None):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.triu(
            diagonal=diagonal,
            enable_recompute=enable_recompute,
            name=name,
        )
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("triu expects a tensor input")
    return input_tensor.triu(diagonal=diagonal)


def tril(input_tensor, diagonal=0, *, enable_recompute=False, name=None):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.tril(
            diagonal=diagonal,
            enable_recompute=enable_recompute,
            name=name,
        )
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("tril expects a tensor input")
    return input_tensor.tril(diagonal=diagonal)


def clamp(input_tensor, min=None, max=None, *, enable_recompute=False, name=None):
    _validate_clamp_bounds(min, max)
    if isinstance(input_tensor, TensorSize):
        return input_tensor.clamp(
            min=min,
            max=max,
            enable_recompute=enable_recompute,
            name=name,
        )
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("clamp expects a tensor input")
    return input_tensor.clamp(min=min, max=max)


def logical_not(input_tensor, *, enable_recompute=False, name=None):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.logical_not(
            enable_recompute=enable_recompute,
            name=name,
        )
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("logical_not expects a tensor input")
    return input_tensor.logical_not()


def logical_and(input_tensor, other, *, enable_recompute=False, name=None):
    return _logical_binary_entrypoint(
        "logical_and",
        input_tensor,
        other,
        enable_recompute=enable_recompute,
        name=name,
    )


def logical_or(input_tensor, other, *, enable_recompute=False, name=None):
    return _logical_binary_entrypoint(
        "logical_or",
        input_tensor,
        other,
        enable_recompute=enable_recompute,
        name=name,
    )


def _logical_binary_entrypoint(
    primitive_name,
    input_tensor,
    other,
    *,
    enable_recompute=False,
    name=None,
):
    if isinstance(input_tensor, TensorSize):
        return input_tensor._logical_binary(
            primitive_name,
            other,
            enable_recompute=enable_recompute,
            name=name,
        )
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError(f"{primitive_name} expects a tensor input")
    return logical_binary(primitive_name, input_tensor, other)


def masked_fill(input_tensor, mask, value, *, enable_recompute=False, name=None):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.masked_fill(
            mask,
            value,
            enable_recompute=enable_recompute,
            name=name,
        )
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("masked_fill expects a tensor input")
    return input_tensor.masked_fill(mask, value)


def where(condition, input_tensor, other_tensor, *, enable_recompute=False, name=None):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.where(
            condition,
            other_tensor,
            enable_recompute=enable_recompute,
            name=name,
        )
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("where expects a tensor input")
    return input_tensor.where(condition, other_tensor)


def split(input_tensor, split_size, dim=0):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.split(split_size, dim=dim)
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("split expects a SimuTensor input")
    dim = _normalize_dim(dim, input_tensor.ndim, "split")
    outputs = [
        tensor(
            tuple(
                section if axis == dim else size
                for axis, size in enumerate(input_tensor.shape)
            ),
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
        for section in _split_size_sections(input_tensor.shape[dim], split_size)
    ]
    cost = PrimitiveCost(
        "split",
        accessed_mem=0,
        peak_mem_no_cache=0,
    )
    output_shapes = [out.shape for out in outputs]
    output_dtype = input_tensor.dtype
    output_device = input_tensor.device

    def backward_builder():
        grad_outputs = [
            tensor(shape, dtype=output_dtype, device=output_device)
            for shape in output_shapes
        ]
        return cat(grad_outputs, dim=dim)

    return _with_cost_many(outputs, cost, backward_builder=backward_builder)


def tensor_split(input_tensor, indices_or_sections, dim=0, *, enable_recompute=False, name=None):
    if not isinstance(input_tensor, (SimuTensor, TensorSize)):
        raise TypeError("tensor_split expects a tensor input")
    dim = _normalize_dim(dim, input_tensor.ndim, "tensor_split")
    sections = _tensor_split_sections(input_tensor.shape[dim], indices_or_sections)
    if isinstance(input_tensor, TensorSize):
        return input_tensor.split(
            sections,
            dim=dim,
            enable_recompute=enable_recompute,
            name=name,
        )
    return split_sections(input_tensor, sections, dim=dim)


def repeat_interleave(input_tensor, repeats, dim=None, *, output_size=None, enable_recompute=False, name=None):
    if output_size is not None:
        raise NotImplementedError(
            "repeat_interleave output_size= is not supported by SimuMax"
        )
    if isinstance(input_tensor, TensorSize):
        return input_tensor.repeat_interleave(
            repeats,
            dim=dim,
            enable_recompute=enable_recompute,
            name=name,
        )
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("repeat_interleave expects a tensor input")
    return input_tensor.repeat_interleave(repeats, dim=dim)


def chunk(input_tensor, chunks, dim=0):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.chunk(chunks, dim=dim)
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("chunk expects a SimuTensor input")
    dim = _normalize_dim(dim, input_tensor.ndim, "chunk")
    return split_sections(
        input_tensor,
        _chunk_sections(input_tensor.shape[dim], chunks),
        dim=dim,
    )


def split_sections(input_tensor, split_size_or_sections, dim=0):
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("split_sections expects a SimuTensor input")
    dim = dim if dim >= 0 else input_tensor.ndim + dim
    if dim < 0 or dim >= input_tensor.ndim:
        raise IndexError(f"split dim {dim} out of range for {input_tensor.shape}")
    if isinstance(split_size_or_sections, int):
        split_count = int(split_size_or_sections)
        if split_count <= 0:
            raise ValueError(f"split count {split_count} must be positive")
        if input_tensor.shape[dim] % split_count != 0:
            raise ValueError(
                f"split count {split_count} does not divide dim {input_tensor.shape[dim]}"
            )
        sections = [input_tensor.shape[dim] // split_count] * split_count
    else:
        sections = [int(section) for section in split_size_or_sections]
        if any(section < 0 for section in sections):
            raise ValueError(f"split sections {sections} must be non-negative")
        if sum(sections) != input_tensor.shape[dim]:
            raise ValueError(
                f"split sections {sections} do not sum to dim {input_tensor.shape[dim]}"
            )
    outputs = []
    for section in sections:
        output_shape = list(input_tensor.shape)
        output_shape[dim] = section
        outputs.append(
            tensor(output_shape, dtype=input_tensor.dtype, device=input_tensor.device)
        )
    cost = PrimitiveCost(
        "split",
        accessed_mem=0,
        peak_mem_no_cache=0,
    )
    output_shapes = [out.shape for out in outputs]
    output_dtype = input_tensor.dtype
    output_device = input_tensor.device

    def backward_builder():
        grad_outputs = [
            tensor(shape, dtype=output_dtype, device=output_device)
            for shape in output_shapes
        ]
        return cat(grad_outputs, dim=dim)

    return _with_cost_many(outputs, cost, backward_builder=backward_builder)


def cat(tensors, dim=0, *, enable_recompute=False, name=None):
    tensors = list(tensors)
    if not tensors:
        raise ValueError("cat expects at least one tensor")
    if all(isinstance(item, TensorSize) for item in tensors):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_cat

            return local_tensor_cat(
                tensors,
                dim=dim,
                enable_recompute=enable_recompute,
                name=name,
            )

        dim = dim if dim >= 0 else len(tensors[0].shape) + dim
        if dim < 0 or dim >= len(tensors[0].shape):
            raise IndexError(f"cat dim {dim} out of range for {tensors[0].shape}")
        dtype = tensors[0].dtype
        device = tensors[0].device
        shape = list(tensors[0].shape)
        concat_dim = 0
        for item in tensors:
            if item.dtype != dtype:
                raise ValueError("cat dtype mismatch")
            if item.device != device:
                raise ValueError("cat device mismatch")
            if len(item.shape) != len(shape):
                raise ValueError("cat ndim mismatch")
            for idx, size in enumerate(item.shape):
                if idx == dim:
                    concat_dim += size
                elif size != shape[idx]:
                    raise ValueError(
                        f"cat shape mismatch: {item.shape} vs {tuple(shape)}"
                    )
        shape[dim] = concat_dim
        return TensorSize(shape, dtype=dtype, device=device)
    dim = dim if dim >= 0 else tensors[0].ndim + dim
    dtype = tensors[0].dtype
    device = tensors[0].device
    shape = list(tensors[0].shape)
    concat_dim = 0
    for item in tensors:
        if item.dtype != dtype:
            raise ValueError("cat dtype mismatch")
        if item.device != device:
            raise ValueError("cat device mismatch")
        if item.ndim != len(shape):
            raise ValueError("cat ndim mismatch")
        for idx, size in enumerate(item.shape):
            if idx == dim:
                concat_dim += size
            elif size != shape[idx]:
                raise ValueError(f"cat shape mismatch: {item.shape} vs {tuple(shape)}")
    shape[dim] = concat_dim
    output = tensor(shape, dtype, device=device)
    input_mem = sum(item.mem_size for item in tensors)
    cost = PrimitiveCost(
        "cat",
        accessed_mem=input_mem + output.mem_size,
        peak_mem_no_cache=input_mem + output.mem_size,
    )
    sections = [item.shape[dim] for item in tensors]
    output_shape = output.shape
    output_dtype = output.dtype
    output_device = output.device

    def backward_builder():
        grad_output = tensor(output_shape, dtype=output_dtype, device=output_device)
        return split_sections(grad_output, sections, dim=dim)

    return output.with_cost(cost, backward_builder=backward_builder)


def _stack_metadata(tensors, dim):
    tensors = list(tensors)
    if not tensors:
        raise ValueError("stack expects at least one tensor")
    dtype = tensors[0].dtype
    device = tensors[0].device
    input_shape = list(tensors[0].shape)
    dim = _normalize_stack_dim(dim, len(input_shape))
    requires_grad = False
    for item in tensors:
        requires_grad = requires_grad or bool(getattr(item, "requires_grad", False))
        if item.dtype != dtype:
            raise ValueError("stack dtype mismatch")
        if item.device != device:
            raise ValueError("stack device mismatch")
        if list(item.shape) != input_shape:
            raise ValueError(
                f"stack expects equal shapes, got {item.shape} and {tuple(input_shape)}"
            )
    output_shape = input_shape[:dim] + [len(tensors)] + input_shape[dim:]
    return tensors, output_shape, dtype, device, requires_grad, dim


def stack(tensors, dim=0, *, out=None, enable_recompute=False, name=None):
    if out is not None:
        raise NotImplementedError("stack out= is not supported by SimuMax")
    tensors = list(tensors)
    if all(isinstance(item, TensorSize) for item in tensors):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_stack

            return local_tensor_stack(
                tensors,
                dim=dim,
                enable_recompute=enable_recompute,
                name=name,
            )

        _, output_shape, dtype, device, requires_grad, _ = _stack_metadata(
            tensors,
            dim,
        )
        return TensorSize(
            output_shape,
            dtype=dtype,
            requires_grad=requires_grad,
            device=device,
        )
    if not all(isinstance(item, SimuTensor) for item in tensors):
        raise TypeError("stack expects SimuTensor or TensorSize inputs")
    tensors, output_shape, dtype, device, requires_grad, dim = _stack_metadata(
        tensors,
        dim,
    )
    output = tensor(
        output_shape,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
    )
    input_mem = sum(item.mem_size for item in tensors)
    cost = PrimitiveCost(
        "stack",
        accessed_mem=input_mem + output.mem_size,
        peak_mem_no_cache=input_mem + output.mem_size,
    )
    output_shape = output.shape
    output_dtype = output.dtype
    output_device = output.device

    def backward_builder():
        grad_output = tensor(output_shape, dtype=output_dtype, device=output_device)
        grad_sections = split_sections(grad_output, [1] * len(tensors), dim=dim)
        return [item.squeeze(dim) for item in grad_sections]

    return output.with_cost(cost, backward_builder=backward_builder)


def concat(tensors, dim=0):
    return cat(tensors, dim=dim)


def view(input_tensor, *shape):
    if not isinstance(input_tensor, (SimuTensor, TensorSize)):
        raise TypeError("view expects a tensor input")
    return input_tensor.view(*shape)


def reshape(input_tensor, *shape):
    if not isinstance(input_tensor, (SimuTensor, TensorSize)):
        raise TypeError("reshape expects a tensor input")
    return input_tensor.reshape(*shape)


def permute(input_tensor, *dims):
    if not isinstance(input_tensor, (SimuTensor, TensorSize)):
        raise TypeError("permute expects a tensor input")
    return input_tensor.permute(*dims)


def transpose(input_tensor, dim0, dim1):
    if not isinstance(input_tensor, (SimuTensor, TensorSize)):
        raise TypeError("transpose expects a tensor input")
    return input_tensor.transpose(dim0, dim1)


def unsqueeze(input_tensor, dim):
    if not isinstance(input_tensor, (SimuTensor, TensorSize)):
        raise TypeError("unsqueeze expects a tensor input")
    return input_tensor.unsqueeze(dim)


def squeeze(input_tensor, dim):
    if not isinstance(input_tensor, (SimuTensor, TensorSize)):
        raise TypeError("squeeze expects a tensor input")
    return input_tensor.squeeze(dim)


def expand(input_tensor, *expand_sizes):
    if not isinstance(input_tensor, (SimuTensor, TensorSize)):
        raise TypeError("expand expects a tensor input")
    return input_tensor.expand(*expand_sizes)


def narrow(input_tensor, dim, start, length):
    if isinstance(input_tensor, TensorSize):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_narrow

            return local_tensor_narrow(input_tensor, dim, start, length)
        return input_tensor.narrow(dim, start, length)
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("narrow expects a SimuTensor input")
    return input_tensor.narrow(dim, start, length)


def flatten(input_tensor, start_dim=0, end_dim=-1):
    if isinstance(input_tensor, TensorSize):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_flatten

            return local_tensor_flatten(input_tensor, start_dim, end_dim)
        return input_tensor.flatten(start_dim, end_dim)
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("flatten expects a tensor input")
    return input_tensor.flatten(start_dim, end_dim)


def movedim(input_tensor, source, destination):
    if isinstance(input_tensor, TensorSize):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_movedim

            return local_tensor_movedim(input_tensor, source, destination)
        return input_tensor.movedim(source, destination)
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("movedim expects a tensor input")
    return input_tensor.movedim(source, destination)


def clone(input_tensor, *, memory_format=None):
    if isinstance(input_tensor, TensorSize):
        return input_tensor.clone(memory_format=memory_format)
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("clone expects a SimuTensor input")
    return input_tensor.clone(memory_format=memory_format)


def contiguous(input_tensor):
    if not isinstance(input_tensor, (SimuTensor, TensorSize)):
        raise TypeError("contiguous expects a tensor input")
    return input_tensor.contiguous()


def require_contiguous(input_tensor, reason):
    if not isinstance(input_tensor, SimuTensor):
        raise TypeError("require_contiguous expects a SimuTensor input")
    if input_tensor.is_contiguous():
        return input_tensor
    scope_name = "require_contiguous"
    if reason:
        scope_name = f"{scope_name}:{reason}"
    with function_scope(scope_name):
        return input_tensor.contiguous()


def general_gemm(lhs, rhs, out_dtype=None, primitive_name="general_gemm"):
    if not inside_custom_function_boundary():
        raise RuntimeError(
            "general_gemm is a low-level kernel primitive and must be used "
            "inside a Custom Function boundary"
        )
    if not isinstance(lhs, SimuTensor) or not isinstance(rhs, SimuTensor):
        raise TypeError("general_gemm expects SimuTensor inputs")
    if lhs.ndim < 2 or rhs.ndim < 2:
        raise ValueError("general_gemm expects tensors with at least 2 dims")
    if lhs.shape[-1] != rhs.shape[-2]:
        raise ValueError(f"general_gemm shape mismatch: {lhs.shape} vs {rhs.shape}")
    if lhs.device != rhs.device:
        raise ValueError(f"general_gemm device mismatch: {lhs.device} vs {rhs.device}")
    dtype = _normalize_dtype(out_dtype or lhs.dtype)
    output_shape = tuple(lhs.shape[:-1]) + (rhs.shape[-1],)
    output = tensor(output_shape, dtype=dtype, device=lhs.device)
    cost = PrimitiveCost(primitive_name, accessed_mem=0, peak_mem_no_cache=0)
    return output.with_cost(cost)


def index_select(input_tensor, dim, index_tensor, out=None):
    if not isinstance(input_tensor, SimuTensor) or not isinstance(index_tensor, SimuTensor):
        raise TypeError("index_select expects SimuTensor inputs")
    if input_tensor.device != index_tensor.device:
        raise ValueError(
            f"index_select device mismatch: {input_tensor.device} vs {index_tensor.device}"
        )
    dim = dim if dim >= 0 else input_tensor.ndim + dim
    shape = list(input_tensor.shape)
    shape[dim] = index_tensor.numel()
    output = out if out is not None else tensor(
        shape,
        input_tensor.dtype,
        device=input_tensor.device,
    )
    if output.shape != tuple(shape):
        raise ValueError(f"out shape {output.shape} does not match expected {tuple(shape)}")
    if output.device != input_tensor.device:
        raise ValueError(
            f"out device {output.device} does not match input {input_tensor.device}"
        )
    cost = PrimitiveCost(
        "index_select",
        accessed_mem=2 * output.mem_size,
        peak_mem_no_cache=input_tensor.mem_size + index_tensor.mem_size + output.mem_size,
    )
    input_shape = input_tensor.shape
    input_dtype = input_tensor.dtype
    output_shape = output.shape
    index_shape = index_tensor.shape
    index_dtype = index_tensor.dtype
    input_device = input_tensor.device

    def backward_builder():
        grad_input = tensor(input_shape, dtype=input_dtype, device=input_device)
        grad_output = tensor(output_shape, dtype=input_dtype, device=input_device)
        grad_index = tensor(index_shape, dtype=index_dtype, device=input_device)
        return scatter_add(grad_input, dim, grad_index, grad_output)

    return output.with_cost(cost, backward_builder=backward_builder)


def scatter_add(input_tensor, dim, index_tensor, src_tensor):
    if not all(
        isinstance(item, SimuTensor)
        for item in (input_tensor, index_tensor, src_tensor)
    ):
        raise TypeError("scatter_add expects SimuTensor inputs")
    dim = dim if dim >= 0 else input_tensor.ndim + dim
    if dim < 0 or dim >= input_tensor.ndim:
        raise IndexError(f"scatter_add dim {dim} out of range for {input_tensor.shape}")
    if src_tensor.dtype != input_tensor.dtype:
        raise ValueError("scatter_add dtype mismatch")
    if input_tensor.device != index_tensor.device or input_tensor.device != src_tensor.device:
        raise ValueError("scatter_add device mismatch")
    if src_tensor.ndim != input_tensor.ndim:
        raise ValueError("scatter_add src ndim mismatch")
    for idx, size in enumerate(src_tensor.shape):
        if idx == dim:
            if size != index_tensor.numel():
                raise ValueError(
                    f"scatter_add index size {index_tensor.numel()} does not match src dim {size}"
                )
        elif size != input_tensor.shape[idx]:
            raise ValueError(
                f"scatter_add src shape {src_tensor.shape} incompatible with input {input_tensor.shape}"
            )

    output = tensor(
        input_tensor.shape,
        dtype=input_tensor.dtype,
        device=input_tensor.device,
    )
    cost = PrimitiveCost(
        "scatter_add",
        accessed_mem=input_tensor.mem_size + index_tensor.mem_size + src_tensor.mem_size + output.mem_size,
        peak_mem_no_cache=input_tensor.mem_size + index_tensor.mem_size + src_tensor.mem_size + output.mem_size,
    )
    return output.with_cost(cost)


class TensorSize:
    _id_counter = 0
    """record the shape of the tensor"""
    def __init__(
        self,
        shape: Tuple[int, ...],
        dtype: str = "bf16",
        grad_fn=None,
        requires_grad: bool = False,
        device=None,
    ):
        # self.shape = shape
        self.shape = list(_normalize_shape(shape))
        self.dtype = dtype
        self.requires_grad = bool(requires_grad)
        self.device = _normalize_device(device)
        self.id = TensorSize._id_counter
        TensorSize._id_counter += 1
        self._prev = set()
        if grad_fn is not None and hasattr(grad_fn, 'inputs'):
            for i in grad_fn.inputs:
                self._prev.add(i)

    @property
    def ndim(self):
        return len(self.shape)

    def dim(self):
        return self.ndim

    def ndimension(self):
        return self.ndim

    @property
    def is_cuda(self):
        return self.device.type == "cuda"

    @property
    def is_meta(self):
        return self.device.type == "meta"
    
    @property
    def tensors(self):
        return [self]
    
    def size(self, index: int=None) -> int:
        """
        Get the size at the specified index in the tuple.
        """
        if index == None:
            return self.shape
        if index < 0:
            index = len(self.shape) + index

        if 0 <= index < len(self.shape) or index == -1:
            shape = self.shape[index]
        else:
            raise IndexError(
                f"Index {index} is out of range for size tuple {self.shape}"
            )
        return shape

    def numel(self) -> int:
        if len(self.shape) == 0:
            return 0
        res = 1
        for x in self.shape:
            res *= x
        return res

    def nelement(self) -> int:
        return self.numel()
    
    def element_size(self) -> int:
        return BPE[self.dtype]
    
    @property
    def mem_size(self):
        return self.numel() * self.element_size()
    
    def get_memory_size(self):
        return self.numel() * self.element_size()

    def _shape_only_view(self, *args):
        # legacy shape-only behavior remains in-place outside active forward.
        self.shape = list(_normalize_view_shape(args, self.numel()))
        return self

    def view(self, *args, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_view

            return local_tensor_view(
                self,
                *args,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self._shape_only_view(*args)

    def view_as(self, other, *, enable_recompute=False, name=None):
        return self.view(
            other.shape,
            enable_recompute=enable_recompute,
            name=name,
        )

    def reshape(self, *args, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_reshape

            return local_tensor_reshape(
                self,
                *args,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self._shape_only_view(*args)

    def reshape_as(self, other, *, enable_recompute=False, name=None):
        return self.reshape(
            other.shape,
            enable_recompute=enable_recompute,
            name=name,
        )

    def index(self, index, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_index

            return local_tensor_index(
                tensor_size=self,
                index=index,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            _normalize_index_shape(self.shape, index),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
            device=self.device,
        )

    def __getitem__(self, index):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            return self.index(index)
        return self.shape[index]

    def new_with_dim(self, dim, new_size):
        new_shape = list(deepcopy(self.shape))
        new_shape[dim] = new_size
        return TensorSize(
            new_shape,
            dtype=self.dtype,
            requires_grad=self.requires_grad,
            device=self.device,
        )
    
    def new(self):
        shape = deepcopy(self.shape)
        return TensorSize(
            shape,
            dtype=self.dtype,
            requires_grad=self.requires_grad,
            device=self.device,
        )

    def clone(self, *, memory_format=None, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_clone

            return local_tensor_clone(
                self,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self.new()

    def detach(self):
        return TensorSize(
            deepcopy(self.shape),
            dtype=self.dtype,
            device=self.device,
        )

    def detach_(self):
        return self.requires_grad_(False)

    def requires_grad_(self, requires_grad=True):
        self.requires_grad = bool(requires_grad)
        return self

    def to(self, *args, dtype=None, device=None, **kwargs):
        options = dict(kwargs)
        if dtype is not None:
            options["dtype"] = dtype
        if device is not None:
            options["device"] = device
        target_dtype = _dtype_from_to_args(self.dtype, args, options)
        target_device = _device_from_to_args(self.device, args, options)
        if target_dtype == self.dtype and target_device == self.device:
            return self
        return TensorSize(
            deepcopy(self.shape),
            dtype=target_dtype,
            requires_grad=self.requires_grad,
            device=target_device,
        )

    def cuda(self, device=None):
        target_device = "cuda" if device is None else device
        return self.to(device=target_device)

    def cpu(self):
        return self.to(device="cpu")

    def type_as(self, other):
        return self.to(other)

    def float(self):
        return self.to("fp32")

    def bfloat16(self):
        return self.to("bf16")

    def half(self):
        return self.to("fp16")

    def long(self):
        return self.to("int64")

    def int(self):
        return self.to("int32")

    def bool(self):
        return self.to("bool")
    
    def unsqeeze(self, dim):
        # inplace
        if dim < 0:
            dim = len(self.shape) + dim + 1
        self.shape.insert(dim, 1)
        return self

    def unsqueeze(self, dim, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_unsqueeze

            return local_tensor_unsqueeze(
                tensor_size=self,
                unsqueeze_dim=dim,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self.unsqeeze(dim)

    def chunk(self, chunks, dim=0, *, enable_recompute=False, name=None):
        dim = _normalize_dim(dim, len(self.shape), "chunk")
        sections = _chunk_sections(self.shape[dim], chunks)
        from simumax.core.runtime import active_module

        if active_module() is not None:
            return self.split(
                sections,
                dim=dim,
                enable_recompute=enable_recompute,
                name=name,
            )
        return [self.new_with_dim(dim, section) for section in sections]

    def repeat_interleave(
        self,
        repeats,
        dim=None,
        *,
        enable_recompute=False,
        name=None,
    ):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_repeat_interleave

            return local_tensor_repeat_interleave(
                tensor_size=self,
                repeats=repeats,
                dim=dim,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            _repeat_interleave_shape(self.shape, repeats, dim=dim),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
            device=self.device,
        )

    def split(
        self,
        split_size_or_sections,
        dim=0,
        *,
        enable_recompute=False,
        name=None,
    ):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_split

            return local_tensor_split(
                tensor_size=self,
                split_size_or_sections=split_size_or_sections,
                split_dim=dim,
                enable_recompute=enable_recompute,
                name=name,
            )

        dim = _normalize_dim(dim, len(self.shape), "split")
        if isinstance(split_size_or_sections, int):
            sections = _split_size_sections(self.shape[dim], split_size_or_sections)
        else:
            sections = [int(section) for section in split_size_or_sections]
            if any(section < 0 for section in sections):
                raise ValueError(f"split sections {sections} must be non-negative")
            if sum(sections) != self.shape[dim]:
                raise ValueError(
                    f"split sections {sections} do not sum to dim {self.shape[dim]}"
                )
        return [self.new_with_dim(dim, section) for section in sections]
    
    @property
    def T(self):
        return self.permute(*reversed(range(len(self.shape))))
    
    def _shape_only_squeeze(self, dim):
        # inplace
        self.shape = list(self.shape)
        dim_size = self.shape.pop(dim)
        if dim_size != 1:
            raise ValueError("squeeze dim size must be 1")
        return self

    def squeeze(self, dim, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_squeeze

            return local_tensor_squeeze(
                tensor_size=self,
                squeeze_dim=dim,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self._shape_only_squeeze(dim)
    
    def _shape_only_expand(self, *expand_sizes):
        if len(expand_sizes) == 1 and not isinstance(expand_sizes[0], int):
            expand_sizes = tuple(expand_sizes[0])
        assert len(expand_sizes) == len(self.shape)
        for i, size in enumerate(expand_sizes):
            if size != -1:
                self.shape[i] = size
        return self

    def expand(self, *expand_sizes, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_expand

            return local_tensor_expand(
                self,
                *expand_sizes,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self._shape_only_expand(*expand_sizes)

    def expand_as(self, other, *, enable_recompute=False, name=None):
        return self.expand(
            *other.shape,
            enable_recompute=enable_recompute,
            name=name,
        )

    def _shape_only_narrow(self, dim, start, length):
        dim = dim if dim >= 0 else len(self.shape) + dim
        if dim < 0 or dim >= len(self.shape):
            raise IndexError(f"narrow dim {dim} out of range for {self.shape}")
        start = int(start)
        length = int(length)
        if start < 0:
            raise ValueError("narrow start must be non-negative")
        if length < 0:
            raise ValueError("narrow length must be non-negative")
        if start + length > self.shape[dim]:
            raise ValueError(
                f"narrow range start={start}, length={length} exceeds dim size {self.shape[dim]}"
            )
        self.shape[dim] = length
        return self

    def narrow(self, dim, start, length, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_narrow

            return local_tensor_narrow(
                self,
                dim,
                start,
                length,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self._shape_only_narrow(dim, start, length)

    def _shape_only_flatten(self, start_dim=0, end_dim=-1):
        self.shape = list(_normalize_flatten_shape(self.shape, start_dim, end_dim))
        return self

    def flatten(
        self,
        start_dim=0,
        end_dim=-1,
        *,
        enable_recompute=False,
        name=None,
    ):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_flatten

            return local_tensor_flatten(
                self,
                start_dim,
                end_dim,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self.new()._shape_only_flatten(start_dim, end_dim)

    def _shape_only_permute(self, *dims):
        dims = _normalize_permute_dims(dims, len(self.shape))
        self.shape = [self.shape[dim] for dim in dims]
        return self

    def permute(self, *dims, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_permute

            return local_tensor_permute(
                self,
                *dims,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self.new()._shape_only_permute(*dims)

    def _shape_only_movedim(self, source, destination):
        return self._shape_only_permute(
            *_movedim_permutation(len(self.shape), source, destination)
        )

    def movedim(
        self,
        source,
        destination,
        *,
        enable_recompute=False,
        name=None,
    ):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_movedim

            return local_tensor_movedim(
                self,
                source,
                destination,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self.new()._shape_only_movedim(source, destination)

    def _shape_only_transpose(self, dim0, dim1):
        ndim = len(self.shape)
        dim0 = dim0 if dim0 >= 0 else ndim + dim0
        dim1 = dim1 if dim1 >= 0 else ndim + dim1
        if dim0 < 0 or dim0 >= ndim:
            raise IndexError(f"transpose dim0 {dim0} out of range for {self.shape}")
        if dim1 < 0 or dim1 >= ndim:
            raise IndexError(f"transpose dim1 {dim1} out of range for {self.shape}")
        new_shape = list(self.shape)
        new_shape[dim0], new_shape[dim1] = new_shape[dim1], new_shape[dim0]
        self.shape = new_shape
        return self

    def transpose(self, dim0, dim1, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_transpose

            return local_tensor_transpose(
                tensor_size=self,
                dim0=dim0,
                dim1=dim1,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self.new()._shape_only_transpose(dim0, dim1)
    
    def is_contiguous(self):
        # TODO(sherry): implement this
        return True
    
    def contiguous(self, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_contiguous

            return local_tensor_contiguous(
                self,
                enable_recompute=enable_recompute,
                name=name,
            )
        return self

    def record_stream(self, stream):
        """Keep torch allocator-hint compatibility without runtime semantics.

        ``torch.Tensor.record_stream`` only affects when the CUDA allocator may
        reuse storage. SimuMax models tensor lifetime at a coarser level, so this
        deliberately does not emit stream, wait, or memory records.
        """
        return self

    def new_empty(self, *size, dtype=None, device=None, requires_grad=None):
        if requires_grad is None:
            requires_grad = self.requires_grad
        return TensorSize(
            _factory_shape_from_args(size),
            dtype=dtype or self.dtype,
            requires_grad=requires_grad,
            device=self.device if device is None else device,
        )

    def new_zeros(self, *size, dtype=None, device=None, requires_grad=None):
        return self.new_empty(
            *size,
            dtype=dtype,
            device=device,
            requires_grad=requires_grad,
        )

    def new_ones(self, *size, dtype=None, device=None, requires_grad=None):
        return self.new_empty(
            *size,
            dtype=dtype,
            device=device,
            requires_grad=requires_grad,
        )

    def new_full(self, size, fill_value, dtype=None, device=None, requires_grad=None):
        return self.new_empty(
            size,
            dtype=dtype,
            device=device,
            requires_grad=requires_grad,
        )
    
    def add(self, other, *, enable_recompute=False, name=None):
        if not isinstance(other, TensorSize):
            raise TypeError(
                f"TensorSize.add expects TensorSize, got {type(other).__name__}"
            )

        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_add

            return local_tensor_add(
                tensor_size1=self,
                tensor_size2=other,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            deepcopy(self.shape),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
            device=self.device,
        )

    def __add__(self, other):
        return self.add(other)

    def __radd__(self, other):
        if isinstance(other, TensorSize):
            return other.add(self)
        raise TypeError(
            f"TensorSize addition expects TensorSize, got {type(other).__name__}"
        )

    def mul(self, other, *, enable_recompute=False, name=None):
        if isinstance(other, TensorSize):
            if self.shape != other.shape:
                raise ValueError(
                    f"TensorSize.mul shape mismatch: {self.shape} vs {other.shape}"
                )
            if self.dtype != other.dtype:
                raise ValueError(
                    f"TensorSize.mul dtype mismatch: {self.dtype} vs {other.dtype}"
                )
            if self.device != other.device:
                raise ValueError(
                    f"TensorSize.mul device mismatch: {self.device} vs {other.device}"
                )

        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_mul

            return local_tensor_mul(
                tensor_size1=self,
                tensor_size2=other,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            deepcopy(self.shape),
            dtype=self.dtype,
            requires_grad=self.requires_grad
            or bool(getattr(other, "requires_grad", False)),
            device=self.device,
        )

    def __mul__(self, other):
        return self.mul(other)

    def __rmul__(self, other):
        return self.mul(other)

    def _comparison(self, primitive_name, other, *, enable_recompute=False, name=None):
        _validate_comparison_inputs(primitive_name, self, other)
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_compare

            return local_tensor_compare(
                primitive_name=primitive_name,
                tensor_size1=self,
                tensor_size2=other,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            deepcopy(self.shape),
            dtype="bool",
            requires_grad=False,
            device=self.device,
        )

    def lt(self, other, *, enable_recompute=False, name=None):
        return self._comparison(
            "lt",
            other,
            enable_recompute=enable_recompute,
            name=name,
        )

    def __lt__(self, other):
        return self.lt(other)

    def le(self, other, *, enable_recompute=False, name=None):
        return self._comparison(
            "le",
            other,
            enable_recompute=enable_recompute,
            name=name,
        )

    def __le__(self, other):
        return self.le(other)

    def gt(self, other, *, enable_recompute=False, name=None):
        return self._comparison(
            "gt",
            other,
            enable_recompute=enable_recompute,
            name=name,
        )

    def __gt__(self, other):
        return self.gt(other)

    def ge(self, other, *, enable_recompute=False, name=None):
        return self._comparison(
            "ge",
            other,
            enable_recompute=enable_recompute,
            name=name,
        )

    def __ge__(self, other):
        return self.ge(other)

    def sum(self, dim=None, keepdim=False, dtype=None, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_sum

            return local_tensor_sum(
                tensor_size=self,
                dim=dim,
                keepdim=keepdim,
                dtype=dtype,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            _normalize_sum_shape(self.shape, dim=dim, keepdim=keepdim),
            dtype=_normalize_dtype(dtype or self.dtype),
            requires_grad=self.requires_grad,
            device=self.device,
        )

    def isnan(self, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_isnan

            return local_tensor_isnan(
                tensor_size=self,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            deepcopy(self.shape),
            dtype="bool",
            requires_grad=False,
            device=self.device,
        )

    def triu(self, diagonal=0, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_triu

            return local_tensor_triu(
                tensor_size=self,
                diagonal=diagonal,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            deepcopy(self.shape),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
            device=self.device,
        )

    def tril(self, diagonal=0, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_tril

            return local_tensor_tril(
                tensor_size=self,
                diagonal=diagonal,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            deepcopy(self.shape),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
            device=self.device,
        )

    def clamp(self, min=None, max=None, *, enable_recompute=False, name=None):
        _validate_clamp_bounds(min, max)
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_clamp

            return local_tensor_clamp(
                tensor_size=self,
                min_value=min,
                max_value=max,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            deepcopy(self.shape),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
            device=self.device,
        )

    def clamp_(self, min=None, max=None, *, enable_recompute=False, name=None):
        return self.clamp(
            min=min,
            max=max,
            enable_recompute=enable_recompute,
            name=name,
        )

    def logical_not(self, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_logical_not

            return local_tensor_logical_not(
                tensor_size=self,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            deepcopy(self.shape),
            dtype="bool",
            requires_grad=False,
            device=self.device,
        )

    def _logical_binary(self, primitive_name, other, *, enable_recompute=False, name=None):
        _validate_logical_binary_inputs(primitive_name, self, other)
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_logical_binary

            return local_tensor_logical_binary(
                primitive_name=primitive_name,
                tensor_size1=self,
                tensor_size2=other,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            deepcopy(self.shape),
            dtype="bool",
            requires_grad=False,
            device=self.device,
        )

    def logical_and(self, other, *, enable_recompute=False, name=None):
        return self._logical_binary(
            "logical_and",
            other,
            enable_recompute=enable_recompute,
            name=name,
        )

    def __and__(self, other):
        return self.logical_and(other)

    def logical_or(self, other, *, enable_recompute=False, name=None):
        return self._logical_binary(
            "logical_or",
            other,
            enable_recompute=enable_recompute,
            name=name,
        )

    def __or__(self, other):
        return self.logical_or(other)

    def masked_fill(self, mask, value, *, enable_recompute=False, name=None):
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_masked_fill

            return local_tensor_masked_fill(
                tensor_size=self,
                mask_tensor=mask,
                value=value,
                enable_recompute=enable_recompute,
                name=name,
            )
        _validate_masked_fill_mask(self, mask)
        return TensorSize(
            deepcopy(self.shape),
            dtype=self.dtype,
            requires_grad=self.requires_grad,
            device=self.device,
        )

    def where(self, condition, other, *, enable_recompute=False, name=None):
        _validate_where_inputs(condition, self, other)
        from simumax.core.runtime import active_module

        if active_module() is not None:
            from simumax.core.transformer.local_expression_functions import local_tensor_where

            return local_tensor_where(
                condition_tensor=condition,
                input_tensor=self,
                other_tensor=other,
                enable_recompute=enable_recompute,
                name=name,
            )
        return TensorSize(
            deepcopy(self.shape),
            dtype=self.dtype,
            requires_grad=self.requires_grad
            or bool(getattr(other, "requires_grad", False)),
            device=self.device,
        )

    def __invert__(self):
        if self.dtype != "bool":
            raise TypeError("~ is supported for bool TensorSize masks only")
        return self.logical_not()

    def __str__(self):
        # return f"TensorSize(shape={self.shape}, dtype={self.dtype}, mem_size={self.mem_size/1024/1024:.4f} MB)"
        return f"TensorSize(shape={self.shape}, dtype={self.dtype})"

FakeTensor = TensorSize


class Parameter(TensorSize):
    """Lightweight torch.nn.Parameter-like metadata for model memory surfaces."""

    _is_simumax_parameter = True

    def __init__(self, data=None, requires_grad: bool = True, dtype=None, device=None):
        if data is None:
            shape = ()
            resolved_dtype = _normalize_dtype(dtype)
            resolved_device = _normalize_device(device)
        elif isinstance(data, (TensorSize, SimuTensor)):
            shape = data.shape
            resolved_dtype = _normalize_dtype(dtype or data.dtype)
            resolved_device = data.device if device is None else _normalize_device(device)
        elif hasattr(data, "shape"):
            shape = tuple(data.shape)
            resolved_dtype = _normalize_dtype(dtype or getattr(data, "dtype", None))
            resolved_device = _normalize_device(
                getattr(data, "device", None) if device is None else device
            )
        else:
            shape = data
            resolved_dtype = _normalize_dtype(dtype)
            resolved_device = _normalize_device(device)
        super().__init__(
            shape,
            dtype=resolved_dtype,
            requires_grad=requires_grad,
            device=resolved_device,
        )

    @property
    def data(self):
        return TensorSize(
            deepcopy(self.shape),
            dtype=self.dtype,
            requires_grad=False,
            device=self.device,
        )

    def __repr__(self):
        return (
            f"Parameter(shape={self.shape}, dtype={self.dtype}, "
            f"requires_grad={self.requires_grad})"
        )


class Float8Tensor(TensorSize):
    def __init__(self, shape):
        super().__init__(shape)
        self.dtype = "fp8"
