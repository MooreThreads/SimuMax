"""Memory estimate for the periodic Megatron tensor-observability pass.

The implementation modeled here is the copied training patch's current
``log_params/log_grads/log_updates=all`` behavior.  It intentionally reports a
separate periodic peak instead of folding observability into every training
iteration.
"""

from __future__ import annotations

from simumax.core.config import DEFAULT_MULTIPROCESSOR_COUNT
from simumax.core.optimizer_state import (
    ADAM_STATE_BYTES_PER_PARAM,
    FP32_BYTES,
    MUON_STATE_BYTES_PER_PARAM,
    distopt_local_param_ranges,
    _stage_owner_pairs,
    optimizer_group_size,
    ping_pong_owned,
    uses_layer_wise_sharding,
)


def _fused_reduction_workspace(numel, multiprocessor_count):
    if not numel:
        return 0
    programs = min((numel + 2047) // 2048, 16 * multiprocessor_count)
    return (3 * programs + 4) * FP32_BYTES


def tensor_stats_reducer_bytes(numel, dtype, multiprocessor_count):
    if multiprocessor_count is not None:
        return _fused_reduction_workspace(numel, multiprocessor_count)
    return (2 + (dtype != "fp32")) * FP32_BYTES * numel


def tensor_stats_forward_hook_bytes(numel, dtype, multiprocessor_count, *, swiglu=False):
    workspace = tensor_stats_reducer_bytes(numel, dtype, multiprocessor_count)
    if swiglu and multiprocessor_count is None:
        half = numel // 2
        product = half * FP32_BYTES
        workspace = max(workspace, product + tensor_stats_reducer_bytes(half, "fp32", None))
    return workspace


def _adam_update_memory(numels, snapshot, multiprocessor_count, gradient_workspace):
    largest = max(numels, default=0)
    if not largest:
        return 0
    delta_and_reduce = largest * FP32_BYTES + tensor_stats_reducer_bytes(
        largest, "fp32", multiprocessor_count
    )
    if multiprocessor_count is None:
        return snapshot + delta_and_reduce
    return snapshot + max(
        delta_and_reduce,
        largest * FP32_BYTES + gradient_workspace,
        max((previous + current for previous, current in zip(numels, numels[1:])), default=0)
        * FP32_BYTES,
    )


def _legacy_adam_shards(params, strategy):
    dense, expert = (
        ping_pong_owned(
            [(numel, state_bytes, index) for index, (numel, expert, state_bytes) in enumerate(params)
             if expert == is_expert],
            optimizer_group_size(strategy, is_expert=is_expert),
        )
        for is_expert in (False, True)
    )
    return dense, expert


def _adam_distopt_shards(model_infos, strategy):
    group_size = optimizer_group_size(strategy, is_expert=False)
    local_numels = [[] for _ in range(group_size)]
    for index, info in enumerate(model_infos):
        adam_params = [
            (numel, state_bytes)
            for numel, expert, state_bytes in info.optimizer_params
            if not expert and state_bytes == ADAM_STATE_BYTES_PER_PARAM
        ]
        bucket_size = (
            getattr(strategy, "ddp_bucket_size", None)
            if index == 0 and getattr(strategy, "overlap_grad_reduce", False)
            else None
        )
        for rank, local in enumerate(distopt_local_param_ranges(
            adam_params, group_size, bucket_size,
            getattr(strategy, "ddp_pad_buckets_for_high_nccl_busbw", False),
        )):
            local_numels[rank].extend(numel for _, numel in sorted(local))
    return local_numels


def _precomputed_adam_shards(infos, strategy):
    pad = getattr(strategy, 'ddp_pad_buckets_for_high_nccl_busbw', False)
    local = {}
    for is_expert in (False, True):
        size = optimizer_group_size(strategy, is_expert=is_expert)
        local[is_expert] = [[] for _ in range(size)]
        for chunk, info in enumerate(infos):
            entries = [(index, numel) for index, (numel, expert, state) in enumerate(info.optimizer_params)
                       if expert == is_expert and state == ADAM_STATE_BYTES_PER_PARAM]
            ranges = distopt_local_param_ranges(
                [(numel, ADAM_STATE_BYTES_PER_PARAM) for _, numel in entries],
                size, getattr(strategy, 'ddp_bucket_size', None), pad,
            )
            for rank, owned in enumerate(ranges):
                local[is_expert][rank].extend((chunk, entries[index][0], numel) for index, numel in owned)

    return local


def adam_owner_numels(model_info, strategy, chunk_model_infos=None):
    params = model_info.optimizer_params
    infos = chunk_model_infos or [model_info]
    pairs = dict.fromkeys(_stage_owner_pairs(strategy))
    if not uses_layer_wise_sharding(strategy) and getattr(strategy, 'zero_state', 1) == 0:
        full = [numel for numel, _, state in params if state == ADAM_STATE_BYTES_PER_PARAM]
        return {pair: full for pair in pairs}
    if getattr(strategy, 'adam_param_distopt', False):
        shards = _adam_distopt_shards(infos, strategy)
        return {pair: shards[pair[0]] for pair in pairs}
    if uses_layer_wise_sharding(strategy) and not getattr(strategy, 'use_layer_wise_param_layout', True):
        dense, expert = _legacy_adam_shards(params, strategy)
        return {
            (rank, edp): [numel for numel, state, _ in sorted(
                dense[rank] + expert[edp], key=lambda entry: entry[2]
            ) if state == ADAM_STATE_BYTES_PER_PARAM]
            for rank, edp in pairs
        }
    local = _precomputed_adam_shards(infos, strategy)
    return {
        (rank, edp): [numel for _, _, numel in sorted(local[False][rank] + local[True][edp])]
        for rank, edp in pairs
    }


def reducer_workspaces(model_info, strategy, multiprocessor_count):
    params = model_info.optimizer_params
    if not params:
        return None
    if getattr(strategy, 'tensor_stats_mode', 'eager') == 'eager':
        multiprocessor_count = None
    largest_param = max(numel for numel, _, _ in params)
    parameter_workspace = tensor_stats_reducer_bytes(largest_param, strategy.dtype, multiprocessor_count)
    gradient_workspace = tensor_stats_reducer_bytes(
        largest_param, "fp32" if strategy.use_fp32_accum_grad else strategy.dtype,
        multiprocessor_count,
    )

    muon_numels = [
        numel
        for numel, _, state_bytes in params
        if state_bytes == MUON_STATE_BYTES_PER_PARAM
    ]
    # Muon's FP32 update already exists when the recorder runs.  abs() and
    # square() are the two additional full-sized tensors.
    muon_update_workspace = tensor_stats_reducer_bytes(
        max(muon_numels, default=0), "fp32", multiprocessor_count
    )

    return largest_param, parameter_workspace, gradient_workspace, muon_update_workspace


def tensor_stats_workspace_bytes(
    model_info, strategy, optimizer_workspace_bytes=0, *,
    multiprocessor_count=DEFAULT_MULTIPROCESSOR_COUNT, chunk_model_infos=None,
    owner_rank=None, expert_owner=None, owner_numels=None, common=None,
):
    """Estimate the largest extra allocation of one tensor-stats iteration.

    The result covers parameter, gradient and update statistics.  Forward
    hidden-state hooks are intentionally not folded into this helper because
    their tensor shapes depend on runtime routing/capacity; callers should
    treat the result as the modeled dominant parameter-observability peak.

    Fused mode assumes row-viewable inputs and FP32 optimizer main parameters.
    Adam snapshots and explicit deltas still allocate memory: evaluating the
    next delta or gradient stats can overlap the previous delta's lifetime.
    """

    mode = getattr(strategy, "tensor_stats_mode", "eager")
    if mode not in ("eager", "fused"):
        raise ValueError(f"Unknown tensor_stats_mode: {mode!r}")
    if mode == "fused" and (type(multiprocessor_count) is not int or multiprocessor_count <= 0):
        raise ValueError("fused Tensor Stats requires a positive accelerator.multiprocessor_count")
    if mode == "eager":
        multiprocessor_count = None

    params = model_info.optimizer_params
    if not params:
        return 0, {
            "path": "none",
            "mode": mode,
            "peak_workspace_bytes": 0,
            "semantics": "no parameters",
        }

    if common is None:
        common = reducer_workspaces(model_info, strategy, multiprocessor_count)
    largest_param, parameter_workspace, gradient_workspace, muon_update_workspace = common

    def adam_workspace(numels, snapshot):
        return _adam_update_memory(numels, snapshot, multiprocessor_count, gradient_workspace)

    if owner_numels is None:
        owner_numels = adam_owner_numels(model_info, strategy, chunk_model_infos)
    if owner_rank is not None and expert_owner is not None:
        rows = [((owner_rank, expert_owner), owner_numels[owner_rank, expert_owner])]
    else:
        rows = owner_numels.items()
    best = None
    for (dense, expert), numels in rows:
        if owner_rank is not None and dense != owner_rank:
            continue
        if expert_owner is not None and expert != expert_owner:
            continue
        snapshot = sum(numels) * FP32_BYTES
        update = adam_workspace(numels, snapshot)
        if best is None or update > best[1]:
            best = snapshot, update, dense
    if best is None:
        raise ValueError('Invalid physical optimizer owner pair')
    adam_snapshot, adam_update_workspace, adam_owner_rank = best
    snapshot_param_sync_overlap = adam_snapshot + optimizer_workspace_bytes
    candidates = {
        "parameter_stats": parameter_workspace,
        "gradient_stats": adam_snapshot + gradient_workspace,
        "muon_update_stats": muon_update_workspace,
        "adam_update_stats": adam_update_workspace,
        "adam_snapshot_plus_param_sync": snapshot_param_sync_overlap,
    }
    if mode == "fused":
        candidates["adam_snapshot_plus_muon_stats"] = adam_snapshot + muon_update_workspace
    peak_path = max(candidates, key=candidates.get)
    peak_workspace = candidates[peak_path]
    return peak_workspace, {
        "path": peak_path,
        "mode": mode,
        "peak_workspace_bytes": peak_workspace,
        "phase_workspace_bytes": {
            "before_forward": parameter_workspace,
            "optimizer_with_snapshot": max(
                snapshot_param_sync_overlap, adam_snapshot + muon_update_workspace
            ),
            "after_optimizer_with_snapshot": max(adam_snapshot + gradient_workspace, adam_update_workspace),
        },
        "parameter_workspace_bytes": parameter_workspace,
        "gradient_workspace_bytes": gradient_workspace,
        "muon_update_workspace_bytes": muon_update_workspace,
        "adam_update_workspace_bytes": adam_update_workspace,
        "adam_snapshot_bytes": adam_snapshot,
        "snapshot_param_sync_overlap_bytes": snapshot_param_sync_overlap,
        "largest_parameter_numel": largest_param,
        "adam_owner_dp_rank": adam_owner_rank,
        "interval_semantics": "periodic observability iteration only",
        "coverage": "params+grads+updates; hidden-state hooks excluded",
    }
