from simumax.core.config import StrategyConfig
from simumax.core.runtime import record_module_overlap_schedule
from simumax.core.overlap_builtin_schedules import (
    TPLinearOverlapConfig,
    TPLinearTimings,
    build_tp_linear_col_schedule,
    build_tp_linear_row_schedule,
)
from simumax.core.overlap_engine import replay_event_consumer_waits, schedule_events


def module_overlap_schedule(
    *,
    result_attr="_tp_overlap_schedule_results",
    group="tp",
    specific_name=None,
):
    return record_module_overlap_schedule(
        result_attr=result_attr,
        group=group,
        specific_name=specific_name,
    )


def module_overlap_enabled(strategy: StrategyConfig, impl: str) -> bool:
    if not (
        strategy.enable_module_overlap
        and strategy.overlap_scope == "module"
        and "tp" in set(strategy.overlap_families or [])
        and strategy.enable_sequence_parallel
        and strategy.tp_size > 1
    ):
        return False
    if impl == "te":
        return strategy.tp_comm_overlap or strategy.tp_comm_async_op
    if impl == "megatron_native":
        return strategy.tp_comm_async_op
    raise ValueError(f"unsupported TP Linear impl: {impl}")


def linear_module_overlap_schedule(
    strategy: StrategyConfig,
    impl: str,
    module_name: str,
) -> bool:
    if not module_overlap_enabled(strategy, impl):
        return False
    module_overlap_schedule(
        result_attr="_tp_overlap_schedule_results",
        group="tp",
        specific_name=f"{module_name}TPOverlap",
    )
    return True


def tp_module_overlap_enabled(strategy: StrategyConfig, impl: str) -> bool:
    return module_overlap_enabled(strategy, impl)


def tp_overlap_config(
    strategy: StrategyConfig,
    te_buffer_name: str,
    impl: str,
) -> TPLinearOverlapConfig:
    return TPLinearOverlapConfig(
        impl=impl,
        tp_size=strategy.tp_size,
        sequence_parallel=strategy.enable_sequence_parallel,
        tp_comm_overlap=strategy.tp_comm_overlap,
        tp_comm_async_op=strategy.tp_comm_async_op,
        overlap_ag=strategy.tp_comm_overlap_ag,
        overlap_rs=strategy.tp_comm_overlap_rs,
        overlap_rs_dgrad=strategy.tp_comm_overlap_rs_dgrad,
        bulk_dgrad=strategy.tp_comm_bulk_dgrad,
        bulk_wgrad=strategy.tp_comm_bulk_wgrad,
        te_buffer_name=te_buffer_name,
    )


def apply_tp_overlap_cost_info(module, schedule):
    fwd_result = schedule_events(schedule.forward_events())
    bwd_result = schedule_events(schedule.backward_events())
    fwd_consumer_wait = replay_event_consumer_waits(
        schedule.forward_events(),
        schedule_result=fwd_result,
    )
    bwd_consumer_wait = replay_event_consumer_waits(
        schedule.backward_events(),
        schedule_result=bwd_result,
    )
    original_net_times = {
        "fwd_net_time": module._cost_info.fwd_net_time,
        "bwd_grad_act_net_time": module._cost_info.bwd_grad_act_net_time,
        "bwd_grad_w_net_time": module._cost_info.bwd_grad_w_net_time,
        "recompute_net_time": module._cost_info.recompute_net_time,
    }

    module._cost_info.fwd_net_time = fwd_consumer_wait.exposed_wait_ms
    module._cost_info.fwd_net_exposed_time = fwd_consumer_wait.exposed_wait_ms
    module._cost_info.bwd_grad_act_net_time = bwd_consumer_wait.exposed_wait_ms
    module._cost_info.bwd_grad_w_net_time = 0.0
    module._cost_info.bwd_net_exposed_time = bwd_consumer_wait.exposed_wait_ms

    if module.enable_recompute:
        module._cost_info.recompute_compute_time = module._cost_info.fwd_compute_time
        module._cost_info.recompute_net_time = fwd_consumer_wait.exposed_wait_ms
        module._cost_info.recompute_net_exposed_time = fwd_consumer_wait.exposed_wait_ms

    module._tp_overlap_schedule_results = {
        "fwd": fwd_result,
        "bwd": bwd_result,
    }
    module._overlap_schedule_records = [
        {
            "family": "tp",
            "scope": "module",
            "module_type": module.__class__.__name__,
            "module_name": module.name or module.specific_name or module.__class__.__name__,
            "full_name": module.full_name,
            "schedule_type": schedule.module_type,
            "cost_updates": {
                "original": original_net_times,
                "effective": {
                    "fwd_net_time": module._cost_info.fwd_net_time,
                    "bwd_grad_act_net_time": module._cost_info.bwd_grad_act_net_time,
                    "bwd_grad_w_net_time": module._cost_info.bwd_grad_w_net_time,
                    "recompute_net_time": module._cost_info.recompute_net_time,
                },
            },
            "phases": {
                "fwd": fwd_result.to_dict(),
                "bwd": bwd_result.to_dict(),
            },
            "consumer_wait_replay": {
                "fwd": fwd_consumer_wait.to_dict(),
                "bwd": bwd_consumer_wait.to_dict(),
            },
        }
    ]


def apply_tp_linear_col_overlap_cost_info(module):
    timings = TPLinearTimings(
        fwd_compute_ms=module._cost_info.fwd_compute_time,
        bwd_grad_act_compute_ms=module._cost_info.bwd_grad_act_time,
        bwd_grad_w_compute_ms=module._cost_info.bwd_grad_w_time,
        fwd_all_gather_ms=module._cost_info.fwd_net_time,
        bwd_grad_act_reduce_scatter_ms=module._cost_info.bwd_grad_act_net_time,
        bwd_grad_w_all_gather_ms=module._cost_info.bwd_grad_w_net_time,
    )
    schedule = build_tp_linear_col_schedule(
        prefix=module.name or module.specific_name or "linear_col",
        timings=timings,
        config=tp_overlap_config(
            module.strategy,
            module.name or "qkv",
            module.tp_overlap_impl,
        ),
    )
    apply_tp_overlap_cost_info(module, schedule)


def apply_tp_linear_row_overlap_cost_info(module):
    timings = TPLinearTimings(
        fwd_compute_ms=module._cost_info.fwd_compute_time,
        bwd_grad_act_compute_ms=module._cost_info.bwd_grad_act_time,
        bwd_grad_w_compute_ms=module._cost_info.bwd_grad_w_time,
        fwd_reduce_scatter_ms=module._cost_info.fwd_net_time,
        bwd_grad_act_all_gather_ms=module._cost_info.bwd_grad_act_net_time,
    )
    schedule = build_tp_linear_row_schedule(
        prefix=module.name or module.specific_name or "linear_row",
        timings=timings,
        config=tp_overlap_config(
            module.strategy,
            module.name or "proj",
            module.tp_overlap_impl,
        ),
    )
    apply_tp_overlap_cost_info(module, schedule)
