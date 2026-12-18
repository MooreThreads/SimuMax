"""Context-parallel communication helpers for forward-driven modules."""

from __future__ import annotations

from simumax.core.context_parallel_runtime import (
    _all_to_all_stage_cost,
    _record_all_to_all_stage_spec,
    all_to_all_stage,
    all_to_all_stage_specs,
    attention_a2a_enabled,
    attention_a2a_saved_output_is_independent,
    attention_a2a_separate_attention_autograd,
    attention_a2a_stage_costs,
    attention_a2a_stage_specs,
    attention_all_gather_enabled,
    attention_all_gather_stage_costs,
    attention_cp_enabled,
    record_attention_a2a_runtime,
)


def attention_saved_output_cache_mem(
    out_mem,
    *,
    cache_outputs=False,
    a2a_saved_output_is_independent=False,
):
    return out_mem if (cache_outputs or a2a_saved_output_is_independent) else 0


def a2a_three_tensor_peak(first_mem, second_mem, third_mem, *, mode="async_cp"):
    total_mem = first_mem + second_mem + third_mem
    if mode == "sync_cp":
        # Serial q -> k -> v helper peak is not symmetric. The sync_cp real
        # snapshot peaks when original/send buffers, raw recv suffix, and
        # returned prefix are live at once.
        return 2 * total_mem + (second_mem + third_mem) + (first_mem + second_mem)
    return 4 * total_mem


def a2a_two_tensor_peak(first_mem, second_mem, *, mode="async_cp"):
    total_mem = first_mem + second_mem
    if mode == "sync_cp":
        # Caller originals stay live until tuple assignment completes:
        # original(x0, x1) + send(x0, x1) + raw(x1) + returned(x0).
        return 3 * total_mem + max(first_mem, second_mem)
    return 4 * total_mem


def a2a_one_tensor_peak(tensor_mem):
    return 4 * tensor_mem


def attention_a2a_flash_peak_info(
    q_mem,
    k_mem,
    v_mem,
    out_mem,
    *,
    mode="async_cp",
    saved_output_cache_mem=0,
    bwd_workspace_mem=0,
    saves_pre_posta2a_output=False,
    separate_attention_autograd=False,
    lse_mem=0,
):
    qkv_mem = q_mem + k_mem + v_mem
    peak_fwd_prea2a = a2a_three_tensor_peak(q_mem, k_mem, v_mem, mode=mode)
    peak_fwd_fa = 3 * qkv_mem + out_mem
    peak_fwd_posta2a = 2 * qkv_mem + a2a_one_tensor_peak(out_mem)
    if saves_pre_posta2a_output:
        peak_bwd_prea2a = saved_output_cache_mem + a2a_one_tensor_peak(out_mem)
        out_like_baseline = saved_output_cache_mem + 2 * out_mem
    else:
        peak_bwd_prea2a = a2a_two_tensor_peak(out_mem, out_mem, mode=mode)
        out_like_baseline = 4 * out_mem
    peak_bwd_fa_prepare = qkv_mem + out_like_baseline
    peak_bwd_fa_kernel = (
        2 * qkv_mem
        + out_like_baseline
        + q_mem
        + k_mem
        + bwd_workspace_mem
    )
    peak_bwd_fa_finalize = qkv_mem + out_like_baseline
    peak_bwd_fa = max(
        peak_bwd_fa_prepare,
        peak_bwd_fa_kernel,
        peak_bwd_fa_finalize,
    )
    peak_bwd_posta2a = out_like_baseline + a2a_three_tensor_peak(
        q_mem,
        k_mem,
        v_mem,
        mode=mode,
    )
    if separate_attention_autograd:
        # These are total attention-owned live bytes, including saved cache,
        # unlike the legacy extra-workspace bounds above. The FA autograd
        # node releases Q/K/V, O, LSE and dO before the input-A2A adjoint.
        # Keep each phase's own live set; never combine released FA tensors
        # with the subsequent dQ/dK/dV exchange peak.
        saved = qkv_mem + lse_mem + saved_output_cache_mem
        peak_bwd_prea2a = saved + a2a_one_tensor_peak(out_mem)
        peak_bwd_fa_prepare = qkv_mem + lse_mem + 2 * out_mem
        peak_bwd_fa_kernel = (
            2 * qkv_mem + lse_mem + 2 * out_mem + bwd_workspace_mem
        )
        peak_bwd_fa_finalize = 2 * qkv_mem + lse_mem + 2 * out_mem
        peak_bwd_fa = max(
            peak_bwd_fa_prepare, peak_bwd_fa_kernel, peak_bwd_fa_finalize
        )
        peak_bwd_posta2a = a2a_three_tensor_peak(
            q_mem, k_mem, v_mem, mode=mode
        )
    return {
        "peak_fwd_prea2a": peak_fwd_prea2a,
        "peak_fwd_fa": peak_fwd_fa,
        "peak_fwd_posta2a": peak_fwd_posta2a,
        "peak_bwd_prea2a": peak_bwd_prea2a,
        "peak_bwd_fa_prepare": peak_bwd_fa_prepare,
        "peak_bwd_fa_kernel": peak_bwd_fa_kernel,
        "peak_bwd_fa_finalize": peak_bwd_fa_finalize,
        "peak_bwd_fa": peak_bwd_fa,
        "peak_bwd_posta2a": peak_bwd_posta2a,
    }


__all__ = [
    "a2a_one_tensor_peak",
    "a2a_three_tensor_peak",
    "a2a_two_tensor_peak",
    "attention_a2a_enabled",
    "attention_a2a_stage_specs",
    "attention_a2a_stage_costs",
    "attention_a2a_flash_peak_info",
    "attention_a2a_saved_output_is_independent",
    "attention_all_gather_enabled",
    "attention_all_gather_stage_costs",
    "attention_cp_enabled",
    "attention_saved_output_cache_mem",
    "all_to_all_stage",
    "all_to_all_stage_specs",
    "record_attention_a2a_runtime",
]
