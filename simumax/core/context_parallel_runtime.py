"""Context-parallel communication runtime helpers."""

from __future__ import annotations

from simumax.core.runtime import record_comm


def attention_cp_enabled(strategy):
    return strategy.cp_size > 1


def attention_a2a_enabled(strategy):
    return attention_cp_enabled(strategy) and strategy.cp_comm_type == "a2a"


def attention_a2a_separate_attention_autograd(strategy):
    return attention_a2a_enabled(strategy) and strategy.cp_attention_impl == "musa"


def attention_a2a_saved_output_is_independent(strategy):
    """One runtime implementation controls memory and communication semantics."""
    return attention_a2a_enabled(strategy) and (
        attention_a2a_separate_attention_autograd(strategy)
        or strategy.te_cp_a2a_saves_pre_posta2a_output
    )


def attention_all_gather_enabled(strategy):
    return attention_cp_enabled(strategy) and strategy.cp_comm_type == "all_gather"


def attention_a2a_stage_specs(
    input_info,
    *,
    strategy,
    head_num,
    kv_head_num,
    head_size,
    v_head_dim,
    element_size,
):
    if not attention_a2a_enabled(strategy):
        return None

    batch_size = input_info.tensors[0].size(0)
    seq_len = input_info.tensors[0].size(1)
    q_mem = batch_size * head_num * seq_len * head_size * element_size
    k_mem = batch_size * kv_head_num * seq_len * head_size * element_size
    v_mem = batch_size * kv_head_num * seq_len * v_head_dim * element_size
    o_do_mem = batch_size * head_num * seq_len * v_head_dim * element_size
    bwd_pre = [("Attention_BWD_CP2_DOUT", o_do_mem)]
    if not attention_a2a_saved_output_is_independent(strategy):
        bwd_pre.insert(0, ("Attention_BWD_CP2_OUT", o_do_mem))
    return {
        "fwd_pre": [
            ("Attention_FWD_CP1_Q", q_mem),
            ("Attention_FWD_CP1_K", k_mem),
            ("Attention_FWD_CP1_V", v_mem),
        ],
        "fwd_post": [("Attention_FWD_CP2", o_do_mem)],
        "bwd_pre": bwd_pre,
        "bwd_post": [
            ("Attention_BWD_CP1_DQ", q_mem),
            ("Attention_BWD_CP1_DK", k_mem),
            ("Attention_BWD_CP1_DV", v_mem),
        ],
    }


def attention_all_gather_stage_costs(
    input_info,
    *,
    strategy,
    system,
    kv_head_num,
    head_size,
    v_head_dim,
    element_size,
    dtype_size,
):
    if not attention_all_gather_enabled(strategy):
        return {
            "fwd_net_time": 0.0,
            "bwd_net_time": 0.0,
        }

    batch_size = input_info.tensors[0].size(0)
    seq_len = input_info.tensors[0].size(1)
    k_size = batch_size * kv_head_num * seq_len * head_size
    v_size = batch_size * kv_head_num * seq_len * v_head_dim
    kv_mem = (k_size + v_size) * element_size
    fwd_comm_size = kv_mem * strategy.cp_size * dtype_size
    fwd_net_time = system.compute_net_op_time(
        "all_gather",
        fwd_comm_size,
        comm_num=strategy.cp_size,
        net=strategy.cp_net,
        comm_stage="Attention_FWD_CP",
    )
    bwd_net_time = system.compute_net_op_time(
        "all_gather",
        fwd_comm_size,
        comm_num=strategy.cp_size,
        net=strategy.cp_net,
        comm_stage="Attention_BWD_CP1",
    )
    bwd_net_time += system.compute_net_op_time(
        "reduce_scatter",
        fwd_comm_size,
        comm_num=strategy.cp_size,
        net=strategy.cp_net,
        comm_stage="Attention_BWD_CP2",
    )
    return {
        "fwd_net_time": fwd_net_time,
        "bwd_net_time": bwd_net_time,
    }


def all_to_all_stage(
    stage_name,
    *,
    phase,
    cost,
    group="cp",
    stream="comm",
    model_info_name=None,
):
    """Record one staged context-parallel all-to-all phase."""

    if phase not in {"fwd", "bwd"}:
        raise ValueError(
            "context-parallel all-to-all phase must be fwd or bwd, "
            f"got {phase!r}"
        )
    op_name = "all2all_fwd" if phase == "fwd" else "all2all_bwd"
    record_comm(
        op_name,
        group=group,
        fwd_cost=cost if phase == "fwd" else 0,
        bwd_cost=cost if phase == "bwd" else 0,
        stream=stream,
        name="",
        model_info_name=model_info_name,
        comm_id_suffix=f"-stage:{stage_name}",
    )


def _all_to_all_stage_cost(stage_name, comm_size, *, strategy, system):
    return system.compute_net_op_time(
        "all2all",
        comm_size,
        comm_num=strategy.cp_size,
        net=strategy.cp_net,
        comm_stage=stage_name,
    )


def _record_all_to_all_stage_spec(
    phase,
    stage_name,
    comm_size,
    *,
    strategy,
    system,
    group,
    stream,
    model_info_name,
):
    cost = _all_to_all_stage_cost(
        stage_name,
        comm_size,
        strategy=strategy,
        system=system,
    )
    all_to_all_stage(
        stage_name,
        phase=phase,
        cost=cost,
        group=group,
        stream=stream,
        model_info_name=model_info_name,
    )


def all_to_all_stage_specs(
    stage_specs,
    *,
    strategy,
    system,
    model_info_name=None,
    group="cp",
    stream="comm",
):
    """Record the staged CP A2A runtime sequence from declarative stage specs."""

    if stage_specs is None:
        return

    ordered_stage_specs = (
        ("fwd", stage_specs["fwd_pre"]),
        ("bwd", reversed(stage_specs["bwd_post"])),
        ("fwd", stage_specs["fwd_post"]),
        ("bwd", reversed(stage_specs["bwd_pre"])),
    )
    for phase, stage_group in ordered_stage_specs:
        for stage_name, comm_size in stage_group:
            _record_all_to_all_stage_spec(
                phase,
                stage_name,
                comm_size,
                strategy=strategy,
                system=system,
                group=group,
                stream=stream,
                model_info_name=model_info_name,
            )


def record_attention_a2a_runtime(
    input_info,
    *,
    strategy,
    system,
    head_num,
    kv_head_num,
    head_size,
    v_head_dim,
    element_size,
    model_info_name=None,
    group="cp",
    stream="comm",
):
    """Record attention CP A2A runtime stages from attention tensor shapes."""

    return all_to_all_stage_specs(
        attention_a2a_stage_specs(
            input_info,
            strategy=strategy,
            head_num=head_num,
            kv_head_num=kv_head_num,
            head_size=head_size,
            v_head_dim=v_head_dim,
            element_size=element_size,
        ),
        strategy=strategy,
        system=system,
        model_info_name=model_info_name,
        group=group,
        stream=stream,
    )


def attention_a2a_stage_costs(stage_specs, *, strategy, system):
    if stage_specs is None:
        return {
            "fwd_net_time": 0.0,
            "bwd_grad_act_net_time": 0.0,
        }

    return {
        "fwd_net_time": sum(
            _all_to_all_stage_cost(
                stage_name,
                comm_size,
                strategy=strategy,
                system=system,
            )
            for stage_name, comm_size in (
                stage_specs["fwd_pre"] + stage_specs["fwd_post"]
            )
        ),
        "bwd_grad_act_net_time": sum(
            _all_to_all_stage_cost(
                stage_name,
                comm_size,
                strategy=strategy,
                system=system,
            )
            for stage_name, comm_size in (
                stage_specs["bwd_post"] + stage_specs["bwd_pre"]
            )
        ),
    }


__all__ = [
    "all_to_all_stage",
    "all_to_all_stage_specs",
    "attention_a2a_enabled",
    "attention_a2a_stage_costs",
    "attention_a2a_stage_specs",
    "attention_all_gather_enabled",
    "attention_all_gather_stage_costs",
    "attention_cp_enabled",
    "record_attention_a2a_runtime",
]
