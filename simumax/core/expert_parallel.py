"""Expert-parallel runtime helpers for MoE forward traces."""

from __future__ import annotations

from simumax.core.runtime import record_atom, record_comm


def local_action(
    name,
    *,
    fwd_cost=0,
    bwd_cost=0,
    stream=None,
):
    record_atom(
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        stream=stream,
        name=name,
    )


def deepep_boundary(kind, position):
    from simumax.core.runtime import record_deepep_boundary
    return record_deepep_boundary(kind, position)


def configure_deepep_moe_offload_runtime(offload_group):
    """Attach DeepEP/offload runtime hints through the expert-parallel facade."""

    from simumax.core.megatron_runtime import configure_deepep_moe_offload_runtime

    return configure_deepep_moe_offload_runtime(offload_group)


def commit_deepep_moe_offload(offload_group, target_module):
    if not offload_group:
        return offload_group
    from simumax.core.megatron_runtime import commit_activation_offload

    configure_deepep_moe_offload_runtime(offload_group)
    return commit_activation_offload(offload_group, target_module)


def expert_net_op_time(
    system,
    op_name,
    comm_size,
    *,
    comm_num,
    net,
    comm_stage=None,
):
    return system.compute_net_op_time(
        op_name,
        comm_size,
        comm_num=comm_num,
        net=net,
        comm_stage=comm_stage or op_name,
    )


def deepep_net_op_time(
    system,
    strategy,
    op_name,
    comm_size,
    *,
    comm_num,
    comm_stage=None,
):
    return expert_net_op_time(
        system,
        op_name,
        comm_size,
        comm_num=comm_num,
        net=strategy.ep_net,
        comm_stage=comm_stage,
    )


def _record_expert_comm(
    op_name,
    group,
    name,
    *,
    fwd_cost=0,
    bwd_cost=0,
    stream=None,
    comm_id_prefix="",
    model_info_name=None,
    layer_idx=None,
):
    record_comm(
        op_name,
        group=group,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        stream=stream or "comm",
        name=name,
        comm_id_prefix=comm_id_prefix,
        model_info_name=model_info_name,
        layer_idx=layer_idx,
    )


def deepep_comm(
    name,
    *,
    fwd_cost=0,
    bwd_cost=0,
    stream=None,
    model_info_name=None,
    layer_idx=None,
):
    _record_expert_comm(
        "comm",
        "deepep",
        name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        stream=stream,
        comm_id_prefix=name,
        model_info_name=model_info_name,
        layer_idx=layer_idx,
    )


def expert_all_to_all(
    name,
    *,
    fwd_cost=0,
    bwd_cost=0,
    model_info_name=None,
    layer_idx=None,
):
    _record_expert_comm(
        "all2all",
        "ep",
        name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        model_info_name=model_info_name,
        layer_idx=layer_idx,
    )


def expert_tensor_all_gather(
    name,
    *,
    fwd_cost=0,
    bwd_cost=0,
    model_info_name=None,
    layer_idx=None,
):
    _record_expert_comm(
        "all_gather",
        "tp",
        name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        model_info_name=model_info_name,
        layer_idx=layer_idx,
    )


def expert_tensor_reduce_scatter(
    name,
    *,
    fwd_cost=0,
    bwd_cost=0,
    model_info_name=None,
    layer_idx=None,
):
    _record_expert_comm(
        "reduce_scatter",
        "tp",
        name,
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        model_info_name=model_info_name,
        layer_idx=layer_idx,
    )


__all__ = [
    "commit_deepep_moe_offload",
    "configure_deepep_moe_offload_runtime",
    "deepep_comm",
    "deepep_net_op_time",
    "expert_all_to_all",
    "expert_net_op_time",
    "expert_tensor_all_gather",
    "expert_tensor_reduce_scatter",
    "local_action",
]
