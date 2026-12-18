"""Megatron-style tensor-parallel mapping helpers for SimuMax tensors."""

from __future__ import annotations

import simumax.core.distributed as distributed
from simumax.core.model_struct import InputOutputInfo
from simumax.core.runtime import record_comm
from simumax.core.tp_overlap_runtime import (
    linear_module_overlap_schedule,
    module_overlap_enabled,
    module_overlap_schedule,
)


def _as_tensor(value):
    if isinstance(value, InputOutputInfo):
        return value[0]
    return value


def _record_backward_all_gather(
    *,
    group,
    stream,
    fwd_cost,
    bwd_cost,
    fwd_cost_attr,
    bwd_cost_attr,
    name,
    model_info_name,
    layer_idx,
):
    record_comm(
        "all_gather_bwd",
        group=group,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        stream=stream,
        name=name,
        model_info_name=model_info_name,
        layer_idx=layer_idx,
    )


def tp_net_op_time(
    system,
    strategy,
    op_name,
    comm_size,
    *,
    comm_stage=None,
):
    if strategy.tp_size <= 1:
        return 0.0
    networks = getattr(system, "networks", None) or {}
    network = networks.get(strategy.tp_net)
    tp_op = f"{op_name}:tp"
    op_key = tp_op if tp_op in getattr(network, "op_by_comm_num", {}) else op_name
    return system.compute_net_op_time(
        op_key,
        comm_size,
        comm_num=strategy.tp_size,
        net=strategy.tp_net,
        comm_stage=comm_stage or op_name,
    )


def copy_to_tensor_model_parallel_region(
    input_,
    *,
    tp_size=1,
    group="tp",
    stream="comm",
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    name=None,
    model_info_name=None,
    layer_idx=None,
):
    """Forward identity, backward all-reduce over the tensor-parallel group."""

    tensor = _as_tensor(input_)
    if tp_size > 1:
        record_comm(
            "all_reduce",
            group=group,
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            fwd_cost_attr=fwd_cost_attr,
            bwd_cost_attr=bwd_cost_attr,
            stream=stream,
            name=name,
            model_info_name=model_info_name,
            layer_idx=layer_idx,
        )
    return tensor


def gather_from_tensor_model_parallel_region(
    input_,
    *,
    tp_size,
    dim=-1,
    group="tp",
    stream="comm",
    output=None,
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    name=None,
    model_info_name=None,
    layer_idx=None,
):
    """Forward all-gather over tensor-parallel ranks, backward local split."""

    tensor = _as_tensor(input_)
    if output is None:
        output = tensor.new_with_dim(dim, tensor.size(dim) * tp_size)
    if tp_size > 1:
        distributed.all_gather_into_tensor(
            output,
            tensor,
            group=group,
            stream=stream,
            name=name,
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            fwd_cost_attr=fwd_cost_attr,
            bwd_cost_attr=bwd_cost_attr,
            model_info_name=model_info_name,
            layer_idx=layer_idx,
        )
    return output


def gather_from_sequence_parallel_region_backward(
    input_,
    *,
    tp_size,
    group="tp",
    stream="comm",
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    name=None,
    model_info_name=None,
    layer_idx=None,
):
    """Forward identity, backward all-gather for sequence-parallel tensors."""

    tensor = _as_tensor(input_)
    if tp_size > 1:
        _record_backward_all_gather(
            group=group,
            stream=stream,
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            fwd_cost_attr=fwd_cost_attr,
            bwd_cost_attr=bwd_cost_attr,
            name=name,
            model_info_name=model_info_name,
            layer_idx=layer_idx,
        )
    return tensor


def scatter_to_sequence_parallel_region(
    input_,
    *,
    tp_size,
    seq_dim=1,
    group="tp",
    stream="comm",
    fwd_cost=0.0,
    bwd_cost=0.0,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    name=None,
    model_info_name=None,
    layer_idx=None,
):
    """Forward local sequence split, backward all-gather over TP ranks."""

    tensor = _as_tensor(input_)
    output = (
        tensor.new_with_dim(seq_dim, tensor.size(seq_dim) // tp_size)
        if tp_size > 1
        else tensor.new()
    )
    if tp_size > 1:
        _record_backward_all_gather(
            group=group,
            stream=stream,
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            fwd_cost_attr=fwd_cost_attr,
            bwd_cost_attr=bwd_cost_attr,
            name=name,
            model_info_name=model_info_name,
            layer_idx=layer_idx,
        )
    return output


__all__ = [
    "copy_to_tensor_model_parallel_region",
    "gather_from_tensor_model_parallel_region",
    "gather_from_sequence_parallel_region_backward",
    "linear_module_overlap_schedule",
    "module_overlap_enabled",
    "module_overlap_schedule",
    "scatter_to_sequence_parallel_region",
    "tp_net_op_time",
]
