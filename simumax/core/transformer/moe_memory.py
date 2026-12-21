"""Implementation-specific MoE temporary-storage lifetimes.

Keep eager-runtime ownership rules here, separate from model topology,
permutation shape arithmetic and communication scheduling.
"""

from simumax.core.module_tree import leaf_modules


def apply_deepep_eager_hidden_lifetime(expert_mlp):
    """Account for received_hidden retained by the current eager caller.

    Scope: DeepEP dispatch -> local permutation -> expert compute -> combine.
    The caller keeps the received storage alive across that region. This is
    an implementation lifetime, not an inherent DeepEP algorithm cost.
    If the dispatcher releases it earlier or aliases the permuted storage,
    narrow/remove this rule after checking the new allocation lifetimes.
    It changes operator-local forward/recompute and layout-conversion peaks;
    it must never add a saved activation cache across microbatches.
    """

    # Megatron's eager caller keeps received hidden through expert compute
    # and combine, alongside permuted hidden. Account for it in each op's
    # forward/recompute peak, not as cache retained across microbatches.
    received = expert_mlp.permutation.deepep_received_hidden_bytes
    permuted = expert_mlp.permutation.output_info_.tensors[0].mem_size
    for module in (expert_mlp.group_linear1, expert_mlp.expert_activation_layer,
                   expert_mlp.group_linear2, expert_mlp.unpermutation):
        for leaf in leaf_modules(module):
            leaf.get_act_info().fwd_peak_mem_no_cache += received
    for projection in (expert_mlp.group_linear1, expert_mlp.group_linear2):
        for leaf in leaf_modules(projection):
            leaf.get_act_info().fwd_hook_live_bytes = received
    expert_mlp.permutation.get_act_info().fwd_peak_mem_no_cache = max(
        expert_mlp.permutation.get_act_info().fwd_peak_mem_no_cache,
        received + permuted,
    )
    # Reverse layout conversion needs both gradient layouts transiently;
    # neither is an extra saved forward activation.
    for module in (expert_mlp.permutation, expert_mlp.unpermutation):
        act = module.get_act_info()
        act.bwd_peak_mem_no_cache = max(
            act.bwd_peak_mem_no_cache, received + permuted
        )
