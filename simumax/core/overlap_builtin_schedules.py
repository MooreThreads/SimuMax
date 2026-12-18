"""Built-in overlap schedule builders.

This module translates family-specific rules, starting with TP Linear overlap,
into the family-agnostic ``OverlapEvent`` IR owned by ``overlap_engine``. It may
know about real framework roles and flags; the engine should not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

from simumax.core.overlap_engine import COMM_KIND, COMPUTE_KIND, OverlapEvent


FWD_PHASE = "fwd"
BWD_GRAD_ACT_PHASE = "bwd_grad_act"
BWD_GRAD_W_PHASE = "bwd_grad_w"


@dataclass(frozen=True)
class TPLinearOverlapConfig:
    """Configuration flags mirrored from Megatron/TransformerEngine TP overlap."""

    impl: str = "te"
    tp_size: int = 1
    sequence_parallel: bool = False
    tp_comm_overlap: bool = False
    tp_comm_async_op: bool = False
    overlap_ag: bool = True
    overlap_rs: bool = True
    overlap_rs_dgrad: bool = False
    bulk_dgrad: bool = True
    bulk_wgrad: bool = True
    te_buffer_name: str = ""

    def __post_init__(self):
        if self.tp_size < 1:
            raise ValueError(f"tp_size must be positive, got {self.tp_size}")
        if self.impl not in ("te", "megatron_native"):
            raise ValueError(f"unsupported TP Linear impl: {self.impl}")

    @property
    def active(self) -> bool:
        return (
            self.impl == "te"
            and self.tp_comm_overlap
            and self.sequence_parallel
            and self.tp_size > 1
        )

    @property
    def baseline_async_op_active(self) -> bool:
        return self.tp_comm_async_op and self.sequence_parallel and self.tp_size > 1

    @property
    def effective_overlap_ag(self) -> bool:
        return self.active and self.overlap_ag

    @property
    def effective_overlap_rs(self) -> bool:
        return self.active and self.overlap_rs

    @property
    def effective_overlap_rs_dgrad(self) -> bool:
        return self.active and self.overlap_rs_dgrad

    @property
    def effective_bulk_dgrad(self) -> bool:
        return self.active and self.bulk_dgrad and not self.effective_overlap_rs_dgrad

    @property
    def effective_bulk_wgrad(self) -> bool:
        return self.active and self.bulk_wgrad and not self.effective_overlap_rs_dgrad

    @property
    def effective_async_op_dgrad(self) -> bool:
        return self.baseline_async_op_active and not self.effective_bulk_dgrad

    @property
    def effective_async_op_wgrad(self) -> bool:
        return (
            self.baseline_async_op_active
            and not self.effective_bulk_wgrad
            and not self.effective_overlap_rs_dgrad
        )

    @property
    def input_ag_dgrad_overlap_source(self) -> str:
        if self.effective_bulk_dgrad:
            return "te_userbuffer_bulk"
        if self.effective_async_op_dgrad:
            return "nccl_async_op"
        return ""

    @property
    def dgrad_rs_wgrad_overlap_source(self) -> str:
        if self.effective_bulk_wgrad:
            return "te_userbuffer_bulk"
        if self.effective_async_op_wgrad:
            return "nccl_async_op"
        return ""


@dataclass(frozen=True)
class TPLinearTimings:
    """Phase timings used by debug TP Linear schedule builders."""

    fwd_compute_ms: float = 0.0
    bwd_grad_act_compute_ms: float = 0.0
    bwd_grad_w_compute_ms: float = 0.0
    fwd_all_gather_ms: float = 0.0
    fwd_reduce_scatter_ms: float = 0.0
    bwd_grad_act_all_gather_ms: float = 0.0
    bwd_grad_act_reduce_scatter_ms: float = 0.0
    bwd_grad_w_all_gather_ms: float = 0.0
    bwd_grad_w_reduce_scatter_ms: float = 0.0

    def __post_init__(self):
        for field_name, value in self.__dict__.items():
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative, got {value}")


@dataclass(frozen=True)
class TPLinearSchedule:
    """Debug schedule split by phase for one TP Linear module."""

    module_type: str
    phase_events: Mapping[str, Tuple[OverlapEvent, ...]]
    backward_order: Tuple[OverlapEvent, ...] = ()

    def events_for_phase(self, phase: str) -> Tuple[OverlapEvent, ...]:
        return self.phase_events.get(phase, ())

    def forward_events(self) -> Tuple[OverlapEvent, ...]:
        return self.events_for_phase(FWD_PHASE)

    def backward_events(self) -> Tuple[OverlapEvent, ...]:
        if self.backward_order:
            return self.backward_order
        return (
            self.events_for_phase(BWD_GRAD_ACT_PHASE)
            + self.events_for_phase(BWD_GRAD_W_PHASE)
        )


@dataclass(frozen=True)
class OffloadGroupTimings:
    """Timings for one fine-grained activation offload group."""

    fwd_compute_ms: float = 0.0
    bwd_compute_ms: float = 0.0
    d2h_ms: float = 0.0
    h2d_ms: float = 0.0
    offload_bytes: int = 0

    def __post_init__(self):
        for field_name in ("fwd_compute_ms", "bwd_compute_ms", "d2h_ms", "h2d_ms"):
            value = getattr(self, field_name)
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative, got {value}")
        if self.offload_bytes < 0:
            raise ValueError(f"offload_bytes must be non-negative, got {self.offload_bytes}")


@dataclass(frozen=True)
class OffloadGroupSchedule:
    """Debug schedule for one fine-grained activation offload group."""

    group_name: str
    phase_events: Mapping[str, Tuple[OverlapEvent, ...]]

    def events_for_phase(self, phase: str) -> Tuple[OverlapEvent, ...]:
        return self.phase_events.get(phase, ())

    def forward_events(self) -> Tuple[OverlapEvent, ...]:
        return self.events_for_phase(FWD_PHASE)

    def backward_events(self) -> Tuple[OverlapEvent, ...]:
        return self.events_for_phase("bwd")


def build_expert_fc1_offload_schedule(
    prefix: str,
    timings: OffloadGroupTimings,
    min_offloaded_bytes: int = 0,
) -> OffloadGroupSchedule:
    """Build Megatron's expert_fc1 fine-grained activation offload schedule."""

    _validate_prefix(prefix)
    if min_offloaded_bytes < 0:
        raise ValueError(f"min_offloaded_bytes must be non-negative, got {min_offloaded_bytes}")
    enabled = timings.offload_bytes >= min_offloaded_bytes and timings.offload_bytes > 0
    group_name = "expert_fc1"
    fwd_start = _event_id(prefix, "group_start_forward")
    fwd_compute = _event_id(prefix, "fwd_compute")
    fwd_commit = _event_id(prefix, "group_commit_forward")
    bwd_h2d = _event_id(prefix, "bwd_h2d")
    bwd_compute = _event_id(prefix, "bwd_compute")
    bwd_start = _event_id(prefix, "group_start_backward")

    fwd = []
    if enabled:
        fwd.append(
            _offload_compute_event(
                fwd_start,
                FWD_PHASE,
                0.0,
                group_name,
                inputs=("fc1_input",),
                outputs=("fc1_input"),
                metadata_extra={
                    "ignore_schedule_ready": True,
                    "trace_marker": "group_start.forward",
                },
            )
        )
        fwd_compute_deps = (fwd_start,)
    else:
        fwd_compute_deps = ()
    fwd.append(
        _offload_compute_event(
            fwd_compute,
            FWD_PHASE,
            timings.fwd_compute_ms,
            group_name,
            deps=fwd_compute_deps,
            inputs=("fc1_input",),
            outputs=("fc1_output",),
            saves_for_bwd=("fc1_input",),
            metadata_extra={"skip_bulk_reload": enabled},
        )
    )
    if enabled:
        fwd.append(
            _offload_compute_event(
                fwd_commit,
                FWD_PHASE,
                0.0,
                group_name,
                deps=(fwd_compute,),
                inputs=("fc1_input",),
                outputs=("fc1_input"),
                metadata_extra={
                    "ignore_schedule_ready": True,
                    "trace_marker": "group_commit.forward",
                },
            )
        )
        fwd.append(
            _offload_transfer_event(
                _event_id(prefix, "fwd_d2h"),
                FWD_PHASE,
                "offload_d2h",
                "offload_d2h",
                timings.d2h_ms,
                group_name,
                timings.offload_bytes,
                deps=(fwd_commit,),
                inputs=("fc1_input",),
                outputs=("fc1_input.cpu",),
                join_compute=False,
                release_at="group_commit.forward",
            )
        )

    bwd = []
    if enabled:
        bwd.append(
            _offload_transfer_event(
                bwd_h2d,
                "bwd",
                "offload_h2d",
                "offload_h2d",
                timings.h2d_ms,
                group_name,
                timings.offload_bytes,
                inputs=("fc1_input.cpu",),
                outputs=("fc1_input",),
                reload_for="expert_fc1.bwd_compute",
            )
        )
        bwd_deps = (bwd_h2d,)
    else:
        bwd_deps = ()
    bwd.append(
        _offload_compute_event(
            bwd_compute,
            "bwd",
            timings.bwd_compute_ms,
            group_name,
            deps=bwd_deps,
            inputs=("grad_output", "fc1_input"),
            outputs=("grad_input", "grad_weight"),
            metadata_extra={"skip_bulk_reload": enabled},
        )
    )
    if enabled:
        bwd.append(
            _offload_compute_event(
                bwd_start,
                "bwd",
                0.0,
                group_name,
                deps=(bwd_compute,),
                inputs=("fc1_input",),
                outputs=("fc1_input"),
                metadata_extra={
                    "bulk_reload_marker": True,
                    "ignore_schedule_ready": True,
                    "trace_marker": "group_start.backward",
                },
            )
        )

    return OffloadGroupSchedule(
        group_name=group_name,
        phase_events={FWD_PHASE: tuple(fwd), "bwd": tuple(bwd)},
    )


def build_tp_linear_col_schedule(
    prefix: str,
    timings: TPLinearTimings,
    config: TPLinearOverlapConfig,
) -> TPLinearSchedule:
    """Build a debug schedule for a column-parallel Linear."""

    _validate_prefix(prefix)
    _validate_supported_tp_overlap_config(config)
    fwd = []
    bwd_grad_act = []
    bwd_grad_w = []

    fwd_ag = _event_id(prefix, "fwd_input_all_gather")
    fwd_gemm = _event_id(prefix, "fwd_gemm")
    if _has_tp_comm(config) and timings.fwd_all_gather_ms > 0:
        fwd.append(
            _comm_event(
                fwd_ag,
                FWD_PHASE,
                "all_gather",
                timings.fwd_all_gather_ms,
                config,
                "column_fwd_ag",
                outputs=("input_full",),
                abstract_chunk_overlap=config.effective_overlap_ag,
            )
        )
        fwd_deps = () if config.effective_overlap_ag else (fwd_ag,)
    else:
        fwd_deps = ()
    fwd_inputs = ("input",) if not fwd_deps else ("input_full",)
    fwd.append(
        _compute_event(
            fwd_gemm,
            FWD_PHASE,
            timings.fwd_compute_ms,
            deps=fwd_deps,
            inputs=fwd_inputs,
            outputs=("output",),
            saves_for_bwd=("input",),
            config=config,
            te_overlap_mode="ag_gemm" if config.effective_overlap_ag else "",
        )
    )

    bwd_w_ag = _event_id(prefix, "bwd_wgrad_input_all_gather")
    wgrad_gemm = _event_id(prefix, "bwd_wgrad_gemm")
    bwd_w_ag_event = None
    bulk_wgrad_active = config.effective_bulk_wgrad
    bulk_dgrad_active = config.effective_bulk_dgrad
    input_ag_dgrad_source = config.input_ag_dgrad_overlap_source
    dgrad_rs_wgrad_source = config.dgrad_rs_wgrad_overlap_source
    overlap_rs_dgrad_active = config.effective_overlap_rs_dgrad
    if _has_tp_comm(config) and timings.bwd_grad_w_all_gather_ms > 0:
        bwd_w_ag_event = _comm_event(
            bwd_w_ag,
            BWD_GRAD_W_PHASE,
            "all_gather",
            timings.bwd_grad_w_all_gather_ms,
            config,
            "column_bwd_wgrad_input_ag",
            inputs=("input",),
            outputs=("input_full",),
            abstract_chunk_overlap=bulk_dgrad_active,
        )
        dgrad_deps = () if input_ag_dgrad_source else (bwd_w_ag,)
        wgrad_deps = (bwd_w_ag,)
    else:
        dgrad_deps = ()
        wgrad_deps = ()

    dgrad_gemm = _event_id(prefix, "bwd_dgrad_gemm")
    if overlap_rs_dgrad_active:
        dgrad_overlap_mode = "rs_dgrad"
    elif bulk_dgrad_active:
        dgrad_overlap_mode = "ag_dgrad_bulk"
    elif input_ag_dgrad_source == "nccl_async_op":
        dgrad_overlap_mode = "ag_dgrad_async_op"
    else:
        dgrad_overlap_mode = ""
    bwd_grad_act.append(
        _compute_event(
            dgrad_gemm,
            BWD_GRAD_ACT_PHASE,
            timings.bwd_grad_act_compute_ms,
            deps=dgrad_deps,
            inputs=("grad_output", "weight"),
            outputs=("grad_input_full",),
            config=config,
            te_overlap_mode=dgrad_overlap_mode,
        )
    )

    dgrad_rs = _event_id(prefix, "bwd_dgrad_reduce_scatter")
    dgrad_rs_present = _has_tp_comm(config) and timings.bwd_grad_act_reduce_scatter_ms > 0
    if dgrad_rs_present:
        if overlap_rs_dgrad_active:
            dgrad_rs_deps = dgrad_deps
        else:
            dgrad_rs_deps = (dgrad_gemm,)
        dgrad_rs_overlap_mode = (
            "rs_dgrad" if overlap_rs_dgrad_active
            else "rs_wgrad_bulk" if dgrad_rs_wgrad_source == "te_userbuffer_bulk"
            else "rs_wgrad_async_op" if dgrad_rs_wgrad_source == "nccl_async_op"
            else ""
        )
        bwd_grad_act.append(
            _comm_event(
                dgrad_rs,
                BWD_GRAD_ACT_PHASE,
                "reduce_scatter",
                timings.bwd_grad_act_reduce_scatter_ms,
                config,
                dgrad_rs_overlap_mode,
                deps=dgrad_rs_deps,
                inputs=() if overlap_rs_dgrad_active else ("grad_input_full",),
                outputs=("grad_input",),
                abstract_chunk_overlap=overlap_rs_dgrad_active,
            )
        )
        if dgrad_rs_wgrad_source or overlap_rs_dgrad_active:
            wgrad_deps = wgrad_deps + (dgrad_gemm,)
        else:
            wgrad_deps = wgrad_deps + (dgrad_rs,)

    if bwd_w_ag_event is not None:
        bwd_grad_w.append(bwd_w_ag_event)

    bwd_grad_w.append(
        _compute_event(
            wgrad_gemm,
            BWD_GRAD_W_PHASE,
            timings.bwd_grad_w_compute_ms,
            deps=wgrad_deps,
            inputs=(
                "input_full" if timings.bwd_grad_w_all_gather_ms > 0 else "input",
                "grad_output",
            ),
            outputs=("grad_weight",),
            config=config,
            te_overlap_mode=(
                "rs_wgrad_bulk" if dgrad_rs_wgrad_source == "te_userbuffer_bulk" and dgrad_rs_present
                else "rs_wgrad_async_op" if dgrad_rs_wgrad_source == "nccl_async_op" and dgrad_rs_present
                else ""
            ),
        )
    )

    if bwd_grad_w and bwd_grad_w[0].id == bwd_w_ag:
        backward_order = tuple(bwd_grad_w[:1] + bwd_grad_act + bwd_grad_w[1:])
    else:
        backward_order = tuple(bwd_grad_act + bwd_grad_w)

    return TPLinearSchedule(
        module_type="LinearCol",
        phase_events={
            FWD_PHASE: tuple(fwd),
            BWD_GRAD_ACT_PHASE: tuple(bwd_grad_act),
            BWD_GRAD_W_PHASE: tuple(bwd_grad_w),
        },
        backward_order=backward_order,
    )


def build_tp_linear_row_schedule(
    prefix: str,
    timings: TPLinearTimings,
    config: TPLinearOverlapConfig,
) -> TPLinearSchedule:
    """Build a debug schedule for a row-parallel Linear."""

    _validate_prefix(prefix)
    _validate_supported_tp_overlap_config(config)
    fwd = []
    bwd_grad_act = []
    bwd_grad_w = []

    fwd_gemm = _event_id(prefix, "fwd_gemm")
    fwd.append(
        _compute_event(
            fwd_gemm,
            FWD_PHASE,
            timings.fwd_compute_ms,
            inputs=("input",),
            outputs=("output_full",),
            saves_for_bwd=("input",),
            config=config,
            te_overlap_mode="gemm_rs" if config.effective_overlap_rs else "",
        )
    )

    fwd_rs = _event_id(prefix, "fwd_output_reduce_scatter")
    if _has_tp_comm(config) and timings.fwd_reduce_scatter_ms > 0:
        chunked_rs = config.effective_overlap_rs
        fwd.append(
            _comm_event(
                fwd_rs,
                FWD_PHASE,
                "reduce_scatter",
                timings.fwd_reduce_scatter_ms,
                config,
                "row_fwd_rs",
                deps=() if chunked_rs else (fwd_gemm,),
                inputs=() if chunked_rs else ("output_full",),
                outputs=("output",),
                abstract_chunk_overlap=chunked_rs,
            )
        )

    bwd_ag = _event_id(prefix, "bwd_grad_output_all_gather")
    if _has_tp_comm(config) and timings.bwd_grad_act_all_gather_ms > 0:
        bwd_grad_act.append(
            _comm_event(
                bwd_ag,
                BWD_GRAD_ACT_PHASE,
                "all_gather",
                timings.bwd_grad_act_all_gather_ms,
                config,
                "row_bwd_grad_output_ag",
                inputs=("grad_output",),
                outputs=("grad_output_full",),
                abstract_chunk_overlap=config.effective_overlap_ag,
            )
        )
        bwd_deps = () if config.effective_overlap_ag else (bwd_ag,)
    else:
        bwd_deps = ()
    bwd_grad_output = "grad_output" if not bwd_deps else "grad_output_full"

    bwd_grad_act.append(
        _compute_event(
            _event_id(prefix, "bwd_dgrad_gemm"),
            BWD_GRAD_ACT_PHASE,
            timings.bwd_grad_act_compute_ms,
            deps=bwd_deps,
            inputs=(bwd_grad_output, "weight"),
            outputs=("grad_input",),
            config=config,
            te_overlap_mode="ag_dgrad" if config.effective_overlap_ag else "",
        )
    )
    bwd_grad_w.append(
        _compute_event(
            _event_id(prefix, "bwd_wgrad_gemm"),
            BWD_GRAD_W_PHASE,
            timings.bwd_grad_w_compute_ms,
            deps=bwd_deps,
            inputs=("input", bwd_grad_output),
            outputs=("grad_weight",),
            config=config,
        )
    )

    return TPLinearSchedule(
        module_type="LinearRow",
        phase_events={
            FWD_PHASE: tuple(fwd),
            BWD_GRAD_ACT_PHASE: tuple(bwd_grad_act),
            BWD_GRAD_W_PHASE: tuple(bwd_grad_w),
        },
    )


def _has_tp_comm(config: TPLinearOverlapConfig) -> bool:
    return config.sequence_parallel and config.tp_size > 1


def _event_id(prefix: str, suffix: str) -> str:
    return f"{prefix}.{suffix}"


def _validate_prefix(prefix: str) -> None:
    if not prefix:
        raise ValueError("schedule prefix must be non-empty")


def _validate_supported_tp_overlap_config(config: TPLinearOverlapConfig) -> None:
    """Guard unsupported TE Userbuffer modes while preserving public knobs."""

    if not config.active:
        return
    unsupported = []
    if config.overlap_ag:
        unsupported.append("tp_comm_overlap_ag")
    if config.overlap_rs:
        unsupported.append("tp_comm_overlap_rs")
    if config.overlap_rs_dgrad:
        unsupported.append("tp_comm_overlap_rs_dgrad")
    if unsupported:
        raise NotImplementedError(
            "SimuMax currently supports only TP column-backward bulk overlap "
            "(`tp_comm_bulk_dgrad`, `tp_comm_bulk_wgrad`) and NCCL async fallback. "
            f"Unsupported TE Userbuffer modes enabled: {', '.join(unsupported)}. "
            "For the supported TE bulk path, set "
            "`tp_comm_overlap=true`, `tp_comm_overlap_ag=false`, "
            "`tp_comm_overlap_rs=false`, `tp_comm_overlap_rs_dgrad=false`, "
            "and keep at least one of `tp_comm_bulk_dgrad` or "
            "`tp_comm_bulk_wgrad` enabled. The default flag values intentionally "
            "match Megatron/Transformer Engine; this guard only means SimuMax "
            "has not implemented those TE pipeline modes yet."
        )


def _comm_event(
    event_id: str,
    phase: str,
    collective: str,
    duration_ms: float,
    config: TPLinearOverlapConfig,
    te_overlap_mode: str,
    deps: Tuple[str, ...] = (),
    inputs: Tuple[str, ...] = (),
    outputs: Tuple[str, ...] = (),
    abstract_chunk_overlap: bool = False,
) -> OverlapEvent:
    return OverlapEvent(
        id=event_id,
        phase=phase,
        kind=COMM_KIND,
        stream="tp_comm",
        duration_ms=duration_ms,
        deps=deps,
        inputs=inputs,
        outputs=outputs,
        metadata=_metadata(
            config,
            collective=collective,
            te_overlap_mode=te_overlap_mode,
            abstract_chunk_overlap=abstract_chunk_overlap,
        ),
    )


def _compute_event(
    event_id: str,
    phase: str,
    duration_ms: float,
    config: TPLinearOverlapConfig,
    deps: Tuple[str, ...] = (),
    inputs: Tuple[str, ...] = (),
    outputs: Tuple[str, ...] = (),
    saves_for_bwd: Tuple[str, ...] = (),
    te_overlap_mode: str = "",
) -> OverlapEvent:
    return OverlapEvent(
        id=event_id,
        phase=phase,
        kind=COMPUTE_KIND,
        stream="compute",
        duration_ms=duration_ms,
        deps=deps,
        inputs=inputs,
        outputs=outputs,
        saves_for_bwd=saves_for_bwd,
        metadata=_metadata(
            config,
            collective="",
            te_overlap_mode=te_overlap_mode,
            abstract_chunk_overlap=bool(te_overlap_mode),
        ),
    )


def _offload_transfer_event(
    event_id: str,
    phase: str,
    kind: str,
    stream: str,
    duration_ms: float,
    group_name: str,
    offload_bytes: int,
    deps: Tuple[str, ...] = (),
    inputs: Tuple[str, ...] = (),
    outputs: Tuple[str, ...] = (),
    join_compute: bool = True,
    release_at: str | None = None,
    reload_for: str | None = None,
) -> OverlapEvent:
    metadata = {
        "overlap_family": "offload",
        "source": "megatron_fine_grained_activation_offload",
        "group_name": group_name,
        "offload_bytes": int(offload_bytes),
        "join_compute": join_compute,
    }
    if release_at:
        metadata["release_at"] = release_at
        metadata["release_bytes"] = int(offload_bytes)
        metadata["memory_semantics"] = "group_commit_natural_release_approx"
    if reload_for:
        metadata["reload_for"] = reload_for
    return OverlapEvent(
        id=event_id,
        phase=phase,
        kind=kind,
        stream=stream,
        duration_ms=duration_ms,
        deps=deps,
        inputs=inputs,
        outputs=outputs,
        metadata=metadata,
    )


def _offload_compute_event(
    event_id: str,
    phase: str,
    duration_ms: float,
    group_name: str,
    deps: Tuple[str, ...] = (),
    inputs: Tuple[str, ...] = (),
    outputs: Tuple[str, ...] = (),
    saves_for_bwd: Tuple[str, ...] = (),
    metadata_extra: Mapping[str, object] | None = None,
) -> OverlapEvent:
    metadata = {
        "overlap_family": "offload",
        "source": "megatron_fine_grained_activation_offload",
        "group_name": group_name,
    }
    if metadata_extra:
        metadata.update(metadata_extra)
    return OverlapEvent(
        id=event_id,
        phase=phase,
        kind=COMPUTE_KIND,
        stream="compute",
        duration_ms=duration_ms,
        deps=deps,
        inputs=inputs,
        outputs=outputs,
        saves_for_bwd=saves_for_bwd,
        metadata=metadata,
    )


def _metadata(
    config: TPLinearOverlapConfig,
    collective: str,
    te_overlap_mode: str,
    abstract_chunk_overlap: bool,
) -> Dict[str, object]:
    return {
        "overlap_family": "tp",
        "source": "megatron_te_tp_overlap_abstracted",
        "debug_only": True,
        "impl": config.impl,
        "collective": collective,
        "te_buffer_name": config.te_buffer_name,
        "te_overlap_mode": te_overlap_mode,
        "abstract_chunk_overlap": abstract_chunk_overlap,
        "tp_size": config.tp_size,
        "sequence_parallel": config.sequence_parallel,
        "tp_comm_overlap": config.tp_comm_overlap,
        "tp_comm_async_op": config.tp_comm_async_op,
        "overlap_ag": config.overlap_ag,
        "overlap_rs": config.overlap_rs,
        "overlap_rs_dgrad": config.overlap_rs_dgrad,
        "bulk_dgrad": config.bulk_dgrad,
        "bulk_wgrad": config.bulk_wgrad,
        "effective_overlap_ag": config.effective_overlap_ag,
        "effective_overlap_rs": config.effective_overlap_rs,
        "effective_overlap_rs_dgrad": config.effective_overlap_rs_dgrad,
        "effective_bulk_dgrad": config.effective_bulk_dgrad,
        "effective_bulk_wgrad": config.effective_bulk_wgrad,
        "baseline_async_op_active": config.baseline_async_op_active,
        "effective_async_op_dgrad": config.effective_async_op_dgrad,
        "effective_async_op_wgrad": config.effective_async_op_wgrad,
        "input_ag_dgrad_overlap_source": config.input_ag_dgrad_overlap_source,
        "dgrad_rs_wgrad_overlap_source": config.dgrad_rs_wgrad_overlap_source,
    }
