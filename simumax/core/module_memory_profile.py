"""Memory-profile helpers for runtime-driven simulator prefill."""

from simumax.core import saved_tensor
from simumax.core.model_struct import RecomputeStatus
from simumax.core.simu_memory import OpMemoryProfile
from simumax.core.native_linear_memory import transient_dummy_wgrad_bytes, pooled_dummy_wgrad_bytes


def checkpoint_input_cache_mem(module):
    return module.all_input_element_num()


def discarded_checkpoint_input_cache_mem(module):
    if getattr(module, "saved_inputs_are_independent", False):
        return 0
    already_saved_bytes = 0
    if saved_tensor.activation_input_already_saved(module):
        already_saved_bytes = int(saved_tensor.activation_input_already_saved_bytes(module))
        if already_saved_bytes <= 0:
            already_saved_bytes = int(module.checkpoint_input_cache_mem())

    if not getattr(module, "megatron_discarded_checkpoint_input", False):
        return min(
            already_saved_bytes,
            int(module.get_act_info().total_activation_mem_cache),
        )

    discarded_bytes = int(
        getattr(module, "megatron_discarded_checkpoint_input_bytes", 0)
    )
    if discarded_bytes <= 0:
        discarded_bytes = int(module.checkpoint_input_cache_mem())
    discarded_bytes = max(discarded_bytes, already_saved_bytes)

    act_info = module.get_act_info()
    return min(
        int(discarded_bytes),
        int(act_info.total_activation_mem_cache),
    )


def effective_checkpoint_input_cache_mem(module):
    return max(
        0,
        int(module.checkpoint_input_cache_mem())
        - int(module.discarded_checkpoint_input_cache_mem()),
    )


def forward_activation_cache_mem(module):
    act_info = module.get_act_info()
    return max(
        0,
        int(act_info.total_activation_mem_cache)
        - int(module.discarded_checkpoint_input_cache_mem()),
    )


def build_simu_mem_profile(
    module,
    phase: str = "fwd",
    include_checkpoint_extra: bool = True,
):
    if not module.is_leaf_module or not module._info_ready:
        return None

    act_info = module.get_act_info()
    cache_size_bytes = 0
    cache_alloc_phase = None
    checkpoint_extra_input_cache_bytes = 0
    if module.strategy.enable_recompute and module.enable_recompute:
        recompute_peak_mem_no_cache = act_info.fwd_peak_mem_no_cache
        if module.recompute_status == RecomputeStatus.FIRST:
            if not module.offload_inputs:
                cache_size_bytes = module.effective_checkpoint_input_cache_mem()
                cache_alloc_phase = "fwd"
            if include_checkpoint_extra:
                checkpoint_extra_input_cache_bytes = int(
                    getattr(module, "checkpoint_extra_input_cache_bytes", 0)
                )
        else:
            cache_size_bytes = act_info.total_activation_mem_cache
            cache_alloc_phase = "recompute_fwd"
    else:
        cache_size_bytes = module.forward_activation_cache_mem()
        cache_alloc_phase = "fwd"
        recompute_peak_mem_no_cache = 0

    profile = OpMemoryProfile(
        op_name=module.full_name or module.call_stk,
        fwd_peak_mem_no_cache=int(act_info.fwd_peak_mem_no_cache),
        bwd_peak_mem_no_cache=int(act_info.bwd_peak_mem_no_cache),
        recompute_peak_mem_no_cache=int(recompute_peak_mem_no_cache),
        cache_size_bytes=int(cache_size_bytes),
        cache_alloc_phase=cache_alloc_phase,
        cache_token_scope=module.call_stk,
        weight_grad_key=getattr(module, "weight_identity", None),
        weight_grad_pooled_bytes=pooled_dummy_wgrad_bytes(module),
        weight_grad_return_bytes=(
            module.returned_weight_grad_bytes()
            if hasattr(module, "returned_weight_grad_bytes")
            else transient_dummy_wgrad_bytes(module)
        ),
        extra_cache_tokens=(
            [
                {
                    "op_name": f"{module.full_name or module.call_stk}.checkpoint_input",
                    "size_bytes": int(checkpoint_extra_input_cache_bytes),
                    "alloc_phase": "fwd",
                    "release_phase": "bwd",
                    "token_scope": module.call_stk,
                }
            ]
            if checkpoint_extra_input_cache_bytes > 0
            else []
        ),
    )
    from simumax.core.gemm_backward import split_backward_enabled

    if split_backward_enabled(module):
        profile.weight_grad_release_phase = "wgrad"
        profile.cache_release_phase = "wgrad"
        for token in profile.extra_cache_tokens:
            token["release_phase"] = "wgrad"
    from simumax.core.simu_tensor_stats import attach_hidden_hook_profile
    return attach_hidden_hook_profile(module, profile)
