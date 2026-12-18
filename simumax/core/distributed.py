"""Small torch.distributed-like facade for forward-driven SimuMax code."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import count
from typing import Any

from simumax.core.runtime import (
    active_module,
    current_stream_name,
    record_comm,
    record_wait_stream,
)


_STREAM_UNSET = object()
_DEFAULT_COLLECTIVE_STREAM = "comm"
_DEFAULT_P2P_STREAM = "pp_comm"


class ReduceOp:
    SUM = "sum"
    AVG = "avg"
    PRODUCT = "product"
    MIN = "min"
    MAX = "max"
    BAND = "band"
    BOR = "bor"
    BXOR = "bxor"


@dataclass(frozen=True)
class ProcessGroup:
    """Symbolic process-group handle accepted by distributed collectives."""

    group: str = "world"
    size: int | None = None
    rank: int | None = None
    id: str | int | None = None
    label: str | None = None
    ranks: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.ranks is None:
            return
        ranks = tuple(int(rank) for rank in self.ranks)
        object.__setattr__(self, "ranks", ranks)
        if self.size is None:
            object.__setattr__(self, "size", len(ranks))


class _GroupNamespace:
    WORLD = ProcessGroup(group="world", id="world", label="world_group")


group = _GroupNamespace()


class GroupMember:
    WORLD = group.WORLD
    NON_GROUP_MEMBER = None


@dataclass
class Work:
    """Torch-like async work handle.

    SimuMax collectives are declarations, so completion is immediate from the
    Python user's perspective; ordering is represented in the runtime records.
    """

    tensor: Any = None
    op_name: str = "all_reduce"
    wait_hook: Any = None
    _waited: bool = False

    def wait(self):
        if self.wait_hook is not None and not self._waited:
            self._waited = True
            result = self.wait_hook()
            if result is not None:
                return result
        return self.tensor

    def is_completed(self):
        return True

    def is_success(self):
        return True

    def exception(self):
        return None


_group_counter = count()
_initialized = True
_backend = "simu"
_world_size = 1
_rank = 0


@dataclass(frozen=True, init=False)
class P2POp:
    """Torch-like point-to-point batch operation descriptor."""

    op: Any
    tensor: Any
    peer: int | None = None
    group: Any = None
    tag: int = 0
    group_peer: int | None = None
    stream: Any = _STREAM_UNSET
    name: str | None = None
    fwd_cost: float = 0.0
    bwd_cost: float = 0.0
    fwd_cost_attr: str | None = None
    bwd_cost_attr: str | None = None
    kwargs: dict[str, Any] | None = None

    def __init__(
        self,
        op,
        tensor,
        peer: int | None = None,
        group: Any = None,
        tag: int = 0,
        group_peer: int | None = None,
        *,
        stream=_STREAM_UNSET,
        name=None,
        fwd_cost=0.0,
        bwd_cost=0.0,
        fwd_cost_attr=None,
        bwd_cost_attr=None,
        **kwargs,
    ):
        object.__setattr__(self, "op", op)
        object.__setattr__(self, "tensor", tensor)
        object.__setattr__(self, "peer", None if peer is None else int(peer))
        object.__setattr__(self, "group", group)
        object.__setattr__(self, "tag", int(tag))
        object.__setattr__(self, "group_peer", group_peer)
        object.__setattr__(self, "stream", stream)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "fwd_cost", fwd_cost)
        object.__setattr__(self, "bwd_cost", bwd_cost)
        object.__setattr__(self, "fwd_cost_attr", fwd_cost_attr)
        object.__setattr__(self, "bwd_cost_attr", bwd_cost_attr)
        object.__setattr__(self, "kwargs", dict(kwargs))

        if peer is None and group_peer is None:
            raise TypeError("P2POp requires peer or group_peer")
        if peer is not None:
            return
        group_ranks = _normalize_ranks(getattr(group, "ranks", None))
        resolved_group_peer = int(group_peer)
        if group_ranks is None:
            object.__setattr__(self, "peer", resolved_group_peer)
            return
        if resolved_group_peer < 0 or resolved_group_peer >= len(group_ranks):
            raise ValueError(
                f"group_peer {resolved_group_peer} is out of range for group ranks {group_ranks}"
            )
        object.__setattr__(self, "peer", int(group_ranks[resolved_group_peer]))


def _normalize_reduce_op(op):
    if op is None:
        return ReduceOp.SUM
    if isinstance(op, str):
        return op.lower().split(".")[-1]
    return str(op).lower().split(".")[-1]


def _group_from_name(name):
    lowered = str(name).lower()
    exact_aliases = {
        "dp_cp": "dp_cp",
        "data_context_parallel": "dp_cp",
        "data_context": "dp_cp",
        "expert_data_parallel": "edp",
        "edp": "edp",
    }
    if lowered in exact_aliases:
        return exact_aliases[lowered]

    aliases = {
        "tensor": "tp",
        "tensor_model_parallel": "tp",
        "tp": "tp",
        "context": "cp",
        "context_parallel": "cp",
        "cp": "cp",
        "data": "dp",
        "data_parallel": "dp",
        "dp": "dp",
        "expert": "ep",
        "expert_parallel": "ep",
        "ep": "ep",
        "pipeline": "pp",
        "pipeline_model_parallel": "pp",
        "pp": "pp",
        "world": "world",
    }
    for key, group in aliases.items():
        if key in lowered:
            return group
    return str(name)


def _resolve_group(group):
    if group is None:
        return {
            "group": "world",
            "group_rank": None,
            "group_size": None,
            "group_id": None,
            "group_label": None,
            "group_ranks": None,
        }
    if isinstance(group, ProcessGroup):
        return {
            "group": group.group,
            "group_rank": group.rank,
            "group_size": group.size,
            "group_id": group.id,
            "group_label": group.label,
            "group_ranks": group.ranks,
        }
    if isinstance(group, str):
        return {
            "group": _group_from_name(group),
            "group_rank": None,
            "group_size": None,
            "group_id": None,
            "group_label": None,
            "group_ranks": None,
        }

    runtime_group = getattr(group, "simumax_group", None) or getattr(
        group, "runtime_group", None
    )
    group_name = (
        runtime_group
        or getattr(group, "group", None)
        or getattr(group, "group_name", None)
        or getattr(group, "name", None)
    )
    if group_name is None:
        group_name = group.__class__.__name__
    return {
        "group": _group_from_name(group_name),
        "group_rank": getattr(group, "rank", None),
        "group_size": getattr(group, "size", None),
        "group_id": getattr(group, "id", None),
        "group_label": getattr(group, "label", None),
        "group_ranks": _normalize_ranks(getattr(group, "ranks", None)),
    }


def _resolve_stream(stream, default_stream):
    if stream is not _STREAM_UNSET:
        return stream
    stream_name = current_stream_name()
    if stream_name != "comp":
        return stream_name
    return default_stream


def _normalize_ranks(ranks):
    if ranks is None:
        return None
    return tuple(int(rank) for rank in ranks)


def _rank_in_group(ranks, global_rank=None):
    if ranks is None:
        return None
    global_rank = _rank if global_rank is None else int(global_rank)
    try:
        return tuple(ranks).index(global_rank)
    except ValueError:
        return None


def new_group(
    ranks=None,
    timeout=None,
    backend=None,
    pg_options=None,
    use_local_synchronization=False,
    group_desc=None,
):
    ranks = _normalize_ranks(ranks)
    group_id = (
        group_desc if group_desc is not None else f"user_group_{next(_group_counter)}"
    )
    group_name = _group_from_name(group_desc) if group_desc is not None else "world"
    group_label = f"{group_name}_group" if group_desc is not None else "custom_group"
    size = len(ranks) if ranks is not None else None
    return ProcessGroup(
        group=group_name,
        size=size,
        rank=_rank_in_group(ranks),
        id=group_id,
        label=group_label,
        ranks=ranks,
    )


def init_process_group(
    backend=None,
    init_method=None,
    timeout=None,
    world_size=-1,
    rank=-1,
    store=None,
    group_name="",
    pg_options=None,
    device_id=None,
    **kwargs,
):
    global _initialized, _backend, _world_size, _rank
    _initialized = True
    if backend is not None:
        _backend = str(backend)
    if world_size not in (None, -1):
        _world_size = int(world_size)
    if rank not in (None, -1):
        _rank = int(rank)
    return None


def destroy_process_group(group=None):
    global _initialized, _backend, _world_size, _rank
    if group is None:
        _initialized = True
        _backend = "simu"
        _world_size = 1
        _rank = 0
    return None


def is_available():
    return True


def is_initialized():
    return _initialized


def get_backend(group=None):
    return _backend


def get_world_size(group=None):
    if isinstance(group, ProcessGroup) and group.size is not None:
        return group.size
    return _world_size


def get_rank(group=None):
    if not isinstance(group, ProcessGroup):
        return _rank
    if group.rank is not None:
        return group.rank
    group_rank = _rank_in_group(group.ranks)
    return -1 if group_rank is None else group_rank


def get_process_group_ranks(group):
    if isinstance(group, ProcessGroup) and group.ranks is not None:
        return list(group.ranks)
    return list(range(get_world_size(group)))


def get_global_rank(group, group_rank):
    group_rank = int(group_rank)
    if isinstance(group, ProcessGroup) and group.ranks is not None:
        return group.ranks[group_rank]
    return group_rank


def get_group_rank(group, global_rank):
    global_rank = int(global_rank)
    if isinstance(group, ProcessGroup) and group.ranks is not None:
        return group.ranks.index(global_rank)
    return global_rank


def barrier(
    group=None,
    async_op=False,
    device_ids=None,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    if active_module() is None:
        work = Work(tensor=None, op_name="barrier")
        return work if async_op else None
    return _record_collective(
        "barrier",
        None,
        group=group,
        async_op=async_op,
        stream=stream,
        name=name or "barrier",
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )


def _record_collective(
    op_name,
    tensor,
    *,
    group=None,
    op=None,
    async_op=False,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    stream = _resolve_stream(stream, _DEFAULT_COLLECTIVE_STREAM)
    if active_module() is None:
        work = Work(tensor=tensor, op_name=op_name)
        return work if async_op else None

    group_info = _resolve_group(group)
    record_comm(
        op_name,
        group=group_info["group"],
        group_rank=group_info["group_rank"],
        group_size=group_info["group_size"],
        group_id=group_info["group_id"],
        group_label=group_info["group_label"],
        group_ranks=group_info["group_ranks"],
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        stream=stream,
        name=name or op_name,
        comm_id=kwargs.get("comm_id"),
        comm_id_template=kwargs.get("comm_id_template"),
        comm_id_prefix=kwargs.get("comm_id_prefix", ""),
        comm_id_suffix=kwargs.get("comm_id_suffix", ""),
        increment_comm_order=kwargs.get("increment_comm_order", True),
        global_rank=kwargs.get("global_rank"),
        model_info_name=kwargs.get("model_info_name"),
        layer_idx=kwargs.get("layer_idx"),
    )
    def _wait_collective():
        if active_module() is not None:
            wait_metadata = dict(group_info)
            if kwargs.get("global_rank") is not None:
                wait_metadata["global_rank"] = kwargs.get("global_rank")
            record_wait_stream(None, stream, metadata=wait_metadata)
        return tensor

    work = Work(
        tensor=tensor,
        op_name=op_name,
        wait_hook=_wait_collective if async_op else None,
    )
    return work if async_op else None


def collective_net_op_time(
    system,
    op_name,
    comm_size,
    *,
    comm_num,
    net,
    comm_stage=None,
    strategy=None,
):
    return system.compute_net_op_time(
        op_name,
        comm_size,
        comm_num=comm_num,
        net=net,
        comm_stage=comm_stage or op_name,
        strategy=strategy,
    )


def all_reduce(
    tensor,
    op=ReduceOp.SUM,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return _record_collective(
        "all_reduce",
        tensor,
        group=group,
        op=_normalize_reduce_op(op),
        async_op=async_op,
        stream=stream,
        name=name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )


def all_gather_into_tensor(
    output_tensor,
    input_tensor,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return _record_collective(
        "all_gather",
        output_tensor,
        group=group,
        async_op=async_op,
        stream=stream,
        name=name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )


def _all_gather_base(
    output_tensor,
    input_tensor,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return all_gather_into_tensor(
        output_tensor,
        input_tensor,
        group=group,
        async_op=async_op,
        stream=stream,
        name=name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )


def all_gather(
    tensor_list,
    tensor,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return _record_collective(
        "all_gather",
        tensor_list,
        group=group,
        async_op=async_op,
        stream=stream,
        name=name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )


def gather(
    tensor,
    gather_list=None,
    dst=0,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    wait_result = gather_list if gather_list is not None else tensor
    return _record_collective(
        "gather",
        wait_result,
        group=group,
        async_op=async_op,
        stream=stream,
        name=name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        dst=dst,
        **kwargs,
    )


def reduce_scatter_tensor(
    output,
    input,
    op=ReduceOp.SUM,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return _record_collective(
        "reduce_scatter",
        output,
        group=group,
        op=_normalize_reduce_op(op),
        async_op=async_op,
        stream=stream,
        name=name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )


def _reduce_scatter_base(
    output,
    input,
    op=ReduceOp.SUM,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return reduce_scatter_tensor(
        output,
        input,
        op=op,
        group=group,
        async_op=async_op,
        stream=stream,
        name=name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )


def reduce_scatter(
    output,
    input_list,
    op=ReduceOp.SUM,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return reduce_scatter_tensor(
        output,
        input_list,
        op=op,
        group=group,
        async_op=async_op,
        stream=stream,
        name=name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )


def reduce(
    tensor,
    dst,
    op=ReduceOp.SUM,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return _record_collective(
        "reduce",
        tensor,
        group=group,
        op=_normalize_reduce_op(op),
        async_op=async_op,
        stream=stream,
        name=name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        dst=dst,
        **kwargs,
    )


def all_to_all_single(
    output,
    input,
    output_split_sizes=None,
    input_split_sizes=None,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return _record_collective(
        "all2all",
        output,
        group=group,
        async_op=async_op,
        stream=stream,
        name=name or "all_to_all_single",
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )


def all_to_all(
    output_tensor_list,
    input_tensor_list,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return _record_collective(
        "all2all",
        output_tensor_list,
        group=group,
        async_op=async_op,
        stream=stream,
        name=name or "all_to_all",
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )


def broadcast(
    tensor,
    src,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return _record_collective(
        "broadcast",
        tensor,
        group=group,
        async_op=async_op,
        stream=stream,
        name=name or "broadcast",
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        src=src,
        **kwargs,
    )


def scatter(
    tensor,
    scatter_list=None,
    src=0,
    group=None,
    async_op=False,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    return _record_collective(
        "scatter",
        tensor,
        group=group,
        async_op=async_op,
        stream=stream,
        name=name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        src=src,
        scatter_list=scatter_list,
        **kwargs,
    )


def _p2p_comm_id_template(*, src, dst, tag):
    return f"send_recv-{src}-{dst}-tag:{int(tag)}-{{model_info}}"


def _record_p2p(
    op_name,
    tensor,
    *,
    src=None,
    dst=None,
    group=None,
    tag=0,
    async_op=True,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    increment_comm_order=True,
    **kwargs,
):
    stream = _resolve_stream(stream, _DEFAULT_P2P_STREAM)
    if src is None and dst is None:
        raise TypeError("p2p operation requires src or dst")
    if op_name in {"async_send", "sync_send"}:
        if dst is None:
            raise TypeError("send operation requires dst")
        src_expr = kwargs.get("src", "{global_rank}")
        dst_expr = dst
    else:
        if src is None:
            raise TypeError("recv operation requires src")
        src_expr = src
        dst_expr = kwargs.get("dst", "{global_rank}")
    comm_id_template = kwargs.get("comm_id_template") or _p2p_comm_id_template(
        src=src_expr,
        dst=dst_expr,
        tag=tag,
    )
    return _record_collective(
        op_name,
        tensor,
        group=group or "pp",
        async_op=async_op,
        stream=stream,
        name=name or op_name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        comm_id=kwargs.get("comm_id"),
        comm_id_template=comm_id_template,
        increment_comm_order=increment_comm_order,
        model_info_name=kwargs.get("model_info_name"),
        layer_idx=kwargs.get("layer_idx"),
        global_rank=kwargs.get("global_rank"),
    )


def isend(
    tensor,
    dst,
    group=None,
    tag=0,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    work = _record_p2p(
        "async_send",
        tensor,
        dst=dst,
        group=group,
        tag=tag,
        async_op=True,
        stream=stream,
        name=name or "isend",
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )
    return work


def irecv(
    tensor,
    src=None,
    group=None,
    tag=0,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    if src is None:
        raise TypeError("irecv requires src")
    stream = _resolve_stream(stream, _DEFAULT_P2P_STREAM)
    p2p_kwargs = dict(kwargs)
    comm_id_template = p2p_kwargs.pop("comm_id_template", None) or _p2p_comm_id_template(
        src=src,
        dst=p2p_kwargs.get("dst", "{global_rank}"),
        tag=tag,
    )
    _record_p2p(
        "async_recv",
        tensor,
        src=src,
        group=group,
        tag=tag,
        async_op=True,
        stream=stream,
        name=name or "irecv",
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        comm_id_template=comm_id_template,
        **p2p_kwargs,
    )

    def _wait_recv():
        _record_p2p(
            "async_wait_recv",
            tensor,
            src=src,
            group=group,
            tag=tag,
            async_op=False,
            stream=stream,
            name=(f"{name}_wait" if name else "irecv_wait"),
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            fwd_cost_attr=fwd_cost_attr,
            bwd_cost_attr=bwd_cost_attr,
            comm_id_template=comm_id_template,
            increment_comm_order=False,
            **p2p_kwargs,
        )
        return tensor

    return Work(tensor=tensor, op_name="irecv", wait_hook=_wait_recv)


def send(
    tensor,
    dst,
    group=None,
    tag=0,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    _record_p2p(
        "sync_send",
        tensor,
        dst=dst,
        group=group,
        tag=tag,
        async_op=False,
        stream=stream,
        name=name or "send",
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )
    return None


def recv(
    tensor,
    src=None,
    group=None,
    tag=0,
    *,
    stream=_STREAM_UNSET,
    name=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    **kwargs,
):
    if src is None:
        raise TypeError("recv requires src")
    _record_p2p(
        "sync_wait_recv",
        tensor,
        src=src,
        group=group,
        tag=tag,
        async_op=False,
        stream=stream,
        name=name or "recv",
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        **kwargs,
    )
    return None


def batch_isend_irecv(p2p_op_list):
    works = []
    for p2p_op in p2p_op_list:
        if not isinstance(p2p_op, P2POp):
            raise TypeError(
                f"batch_isend_irecv expects P2POp entries, got {type(p2p_op).__name__}"
            )
        call_kwargs = {
            "group": p2p_op.group,
            "tag": p2p_op.tag,
        }
        if p2p_op.stream is not _STREAM_UNSET:
            call_kwargs["stream"] = p2p_op.stream
        if p2p_op.name is not None:
            call_kwargs["name"] = p2p_op.name
        if p2p_op.fwd_cost:
            call_kwargs["fwd_cost"] = p2p_op.fwd_cost
        if p2p_op.bwd_cost:
            call_kwargs["bwd_cost"] = p2p_op.bwd_cost
        if p2p_op.fwd_cost_attr is not None:
            call_kwargs["fwd_cost_attr"] = p2p_op.fwd_cost_attr
        if p2p_op.bwd_cost_attr is not None:
            call_kwargs["bwd_cost_attr"] = p2p_op.bwd_cost_attr
        call_kwargs.update(p2p_op.kwargs or {})
        work = p2p_op.op(
            p2p_op.tensor,
            p2p_op.peer,
            **call_kwargs,
        )
        if work is None:
            work = Work(tensor=p2p_op.tensor, op_name=getattr(p2p_op.op, "__name__", "p2p"))
        works.append(work)
    return works
