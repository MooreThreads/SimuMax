"""Megatron-aligned recompute replay helpers.

SimuMax does not run real autograd, so recompute is modeled as a replay of the
checkpointed forward region.  Output-discard ownership and trigger timing are
handled by the Megatron runtime lowering instead of legacy tail markers.
"""


def recompute_replay_enabled(module) -> bool:
    return bool(
        getattr(module.strategy, "enable_recompute", False)
        and getattr(module, "enable_recompute", False)
    )


def recompute_replay_reuses_forward(module) -> bool:
    return recompute_replay_enabled(module)


def apply_recompute_replay_compute_info(module) -> None:
    if recompute_replay_reuses_forward(module):
        module._compute_info.recompute_flops = module._compute_info.fwd_flops
        module._compute_info.recompute_accessed_mem = (
            module._compute_info.fwd_accessed_mem
        )
        return

    module._compute_info.recompute_flops = 0
    module._compute_info.recompute_accessed_mem = 0


def apply_recompute_replay_cost_info(module) -> None:
    if recompute_replay_enabled(module):
        module._cost_info.recompute_compute_time = module._cost_info.fwd_compute_time
        module._cost_info.recompute_net_time = module._cost_info.fwd_net_time
        module._cost_info.recompute_net_exposed_time = module._cost_info.fwd_net_exposed_time
        return

    module._cost_info.recompute_compute_time = 0
    module._cost_info.recompute_net_time = 0
    module._cost_info.recompute_net_exposed_time = 0
