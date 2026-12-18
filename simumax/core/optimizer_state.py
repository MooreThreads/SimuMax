"""Optimizer-state memory for Adam (DistributedOptimizer) and Muon (LayerWise).

Adam with the distributed optimizer shards fp32 master + exp_avg + exp_avg_sq
over the (expert) data-parallel group. Equal padded bucket shards can contain
different numbers of actual parameter elements; Muon's Adam fallback state
is resolved from those local parameter ranges rather than averaged totals.

Megatron's ``--optimizer muon --use-distributed-optimizer`` builds a
``LayerWiseDistributedOptimizer`` instead: whole parameters are dealt to
data-parallel ranks (``_shard_params_ping_pong``: sort by numel, assign in a
0..N-1,N-1..0 loop; dense params over DP x CP, expert params over expert DP),
and the state lives only on the owner rank.  2D matrices are updated by Muon
(fp32 master + momentum); embedding / output layer and non-2D params (norms)
fall back to Adam.  Ranks of one stage therefore differ, and the rank that
owns the embedding or output layer is typically the largest.
"""

from __future__ import annotations

import math

FP32_BYTES = 4
ADAM_STATE_BYTES_PER_PARAM = 3 * FP32_BYTES  # master + exp_avg + exp_avg_sq
MUON_STATE_BYTES_PER_PARAM = 2 * FP32_BYTES  # master + momentum_buffer


def param_state_bytes(strategy, *, is_matrix, is_embedding_or_output=False):
    """Optimizer-state bytes per element of one parameter (unsharded)."""
    if strategy.optimizer == "muon" and is_matrix and not is_embedding_or_output:
        return MUON_STATE_BYTES_PER_PARAM
    return ADAM_STATE_BYTES_PER_PARAM


def leaf_state_bytes(
    module,
    param_numels,
    *,
    is_expert,
    matrix_shape=None,
    is_embedding_or_output=False,
):
    """Record a leaf's parameters and return its average per-rank state bytes.

    These leaf values retain the historical Adam average estimate. Muon's
    whole-parameter state and byte-sharded Adam fallback are resolved from
    their actual owners and local ranges at stage level.
    ``matrix_shape`` is the local ``(rows, cols)`` of each 2D parameter
    (``None`` for norms); Muon uses it for the Newton-Schulz cost.
    """
    strategy = module.strategy
    per_param = param_state_bytes(
        strategy,
        is_matrix=matrix_shape is not None,
        is_embedding_or_output=is_embedding_or_output,
    )
    params = tuple((int(numel), bool(is_expert), per_param) for numel in param_numels)
    module._model_info.optimizer_params = params
    ns_flops = 0.0
    if per_param == MUON_STATE_BYTES_PER_PARAM:
        rows, cols = matrix_shape
        split = getattr(module, "muon_ns_row_split", (1,))
        ns_flops = sum(
            newton_schulz_flops(rows * part / sum(split), cols, strategy.muon_num_ns_steps)
            for part in split
        )
    module._model_info.muon_ns_flops = (ns_flops,) * len(params)
    state_bytes = sum(numel * per_param for numel, _, _ in params)
    if strategy.zero_state >= 1:
        state_bytes /= optimizer_group_size(strategy, is_expert=is_expert)
    return state_bytes


def newton_schulz_flops(rows, cols, steps):
    """GEMM FLOPs of ``steps`` quintic Newton-Schulz iterations on one matrix.

    With ``m <= n``, each step computes ``A = X X^T`` (m x n x m),
    ``B = b A + c A A`` (m x m x m) and ``X = a X + B X`` (m x m x n).
    """
    m, n = sorted((rows, cols))
    return steps * (4 * m * m * n + 2 * m**3)


def optimizer_group_size(strategy, *, is_expert):
    if is_expert:
        return strategy.edp_size
    return strategy.dp_size * strategy.cp_size


def uses_layer_wise_sharding(strategy):
    return strategy.optimizer == "muon"


def _pad_to_divisor(value, divisor):
    if value == 0:
        return 0
    return math.ceil(value / divisor) * divisor


def _bucket_end_divisor(group_size, pad_for_high_busbw):
    values = (group_size, 128, 2**16) if pad_for_high_busbw else (group_size, 128)
    return math.lcm(*values)


def _is_layer_wise_param(strategy, state_bytes_per_param):
    return (
        strategy.optimizer == "muon"
        and state_bytes_per_param == MUON_STATE_BYTES_PER_PARAM
    )


def _distopt_buffer_layout(params, group_size, bucket_size, pad_for_high_busbw):
    """Megatron byte-sharded DistributedOptimizer buffer layout.

    Returns ``(buffer_numel, buckets)``; each bucket is ``(start, end,
    param_ranges)`` with ``param_ranges`` as ``(param_index, start, end)``.
    Params are laid out in reverse order with 64-element alignment, and every
    bucket is padded so it splits into ``group_size`` equal shards.
    """
    if not params:
        return 0, []
    divisor = _bucket_end_divisor(group_size, pad_for_high_busbw)
    cursor = 0
    buckets = []
    bucket_start = 0
    ranges = []
    for index in reversed(range(len(params))):
        cursor = _pad_to_divisor(cursor, 64)
        ranges.append((index, cursor, cursor + params[index][0]))
        cursor += params[index][0]
        if bucket_size is not None and cursor - bucket_start >= bucket_size:
            cursor = _pad_to_divisor(cursor, divisor)
            buckets.append((bucket_start, cursor, ranges))
            bucket_start, ranges = cursor, []
    if ranges:
        cursor = _pad_to_divisor(cursor, divisor)
        buckets.append((bucket_start, cursor, ranges))
    return cursor, buckets


def _distopt_layout_numel(params, group_size, bucket_size, pad_for_high_busbw):
    """Megatron byte-sharded DistributedOptimizer buffer length."""
    return _distopt_buffer_layout(params, group_size, bucket_size, pad_for_high_busbw)[
        0
    ]


def distopt_local_param_ranges(params, group_size, bucket_size, pad_for_high_busbw):
    """Per rank: (original parameter index, local numel) in bucket traversal order.

    Every bucket is split into ``group_size`` contiguous equal shards, so a
    param may sit entirely on one rank rather than being split evenly.
    """
    _, buckets = _distopt_buffer_layout(
        params, group_size, bucket_size, pad_for_high_busbw
    )
    local = [[] for _ in range(group_size)]
    for start, end, ranges in buckets:
        shard = (end - start) // group_size
        for rank in range(group_size):
            lo, hi = start + rank * shard, start + (rank + 1) * shard
            for index, p_start, p_end in ranges:
                overlap = min(hi, p_end) - max(lo, p_start)
                if overlap > 0:
                    local[rank].append((index, overlap))
    return local


def distopt_local_param_numels(params, group_size, bucket_size, pad_for_high_busbw):
    return [
        [numel for _, numel in local]
        for local in distopt_local_param_ranges(params, group_size, bucket_size, pad_for_high_busbw)
    ]


def _layer_wise_layout(params, group_size, bucket_size, pad_for_high_busbw):
    """Return padded buffer numel, whole-param optimizer state per shard,
    the buckets and the params owned by each shard.

    This mirrors ``LayerWiseDistributedOptimizer._compute_per_buffer_param_layout``:
    reverse parameter order, form contiguous-backprop buckets, then LPT-pack
    whole parameters into equal-sized, 64-element-aligned shards.  ``params``
    items start with ``(numel, state_bytes_per_param)``.
    """
    owned = [[] for _ in range(group_size)]
    if not params:
        return 0, [0] * group_size, [], owned

    bucket_divisor = _bucket_end_divisor(group_size, pad_for_high_busbw)
    shard_divisor = math.lcm(64, bucket_divisor // group_size)
    shard_state = [0] * group_size
    buckets = []

    def emit(chunk):
        if not chunk:
            return
        shard_cursors = [0] * group_size
        assignments = [[] for _ in range(group_size)]
        for param in sorted(chunk, key=lambda item: -item[0]):
            numel = param[0]
            shard = min(range(group_size), key=shard_cursors.__getitem__)
            shard_cursors[shard] = _pad_to_divisor(shard_cursors[shard], 64)
            shard_cursors[shard] += numel
            assignments[shard].append(numel)
            owned[shard].append(param)
            shard_state[shard] += numel * param[1]
        padded_shard_numel = _pad_to_divisor(max(shard_cursors), shard_divisor)
        buckets.append(
            dict(
                raw_numel=sum(param[0] for param in chunk),
                padded_numel=group_size * padded_shard_numel,
                padded_shard_numel=padded_shard_numel,
                nonempty_shards=sum(bool(items) for items in assignments),
                largest_param_numel=max(param[0] for param in chunk),
            )
        )

    chunk = []
    chunk_numel = 0
    chunk_max_param = 0
    for param in reversed(params):
        numel = param[0]
        chunk.append(param)
        chunk_numel += numel
        chunk_max_param = max(chunk_max_param, numel)
        if bucket_size is not None:
            threshold = max(bucket_size, int(group_size * chunk_max_param * 0.9))
            if chunk_numel >= threshold:
                emit(chunk)
                chunk = []
                chunk_numel = 0
                chunk_max_param = 0
    emit(chunk)
    return sum(bucket["padded_numel"] for bucket in buckets), shard_state, buckets, owned


def precomputed_layout_memory(model_info, strategy):
    """Persistent padding and per-rank state for Muon's default DDP layout."""
    if not uses_layer_wise_sharding(strategy) or not getattr(
        strategy, "use_layer_wise_param_layout", True
    ):
        return None

    bucket_size = getattr(strategy, "ddp_bucket_size", None)
    pad_for_high_busbw = getattr(strategy, "ddp_pad_buckets_for_high_nccl_busbw", False)
    groups = {}
    for numel, is_expert, state_bytes_per_param in model_info.optimizer_params:
        managed = _is_layer_wise_param(strategy, state_bytes_per_param)
        groups.setdefault((bool(is_expert), managed), []).append(
            (int(numel), int(state_bytes_per_param))
        )

    dp_cp_size = strategy.dp_size * strategy.cp_size
    edp_size = strategy.edp_size
    dense_state_by_rank = [0] * dp_cp_size
    expert_state_by_rank = [0] * edp_size
    dense_raw_numel = dense_padded_numel = 0
    expert_raw_numel = expert_padded_numel = 0
    group_details = []

    for (is_expert, managed), params in groups.items():
        group_size = edp_size if is_expert else dp_cp_size
        raw_numel = sum(numel for numel, _ in params)
        if managed:
            padded_numel, state_by_rank, buckets, _ = _layer_wise_layout(
                params, group_size, bucket_size, pad_for_high_busbw
            )
            target = expert_state_by_rank if is_expert else dense_state_by_rank
            for rank, state_bytes in enumerate(state_by_rank):
                target[rank] += state_bytes
            layout = "layer_wise_whole_param_lpt"
        else:
            padded_numel = _distopt_layout_numel(
                params, group_size, bucket_size, pad_for_high_busbw
            )
            local_numels = distopt_local_param_numels(
                params, group_size, bucket_size, pad_for_high_busbw
            )
            state_by_rank = [
                sum(local) * ADAM_STATE_BYTES_PER_PARAM for local in local_numels
            ]
            target = expert_state_by_rank if is_expert else dense_state_by_rank
            for rank in range(group_size):
                target[rank] += state_by_rank[rank]
            buckets = []
            layout = "distributed_optimizer_byte_sharded"
        if is_expert:
            expert_raw_numel += raw_numel
            expert_padded_numel += padded_numel
        else:
            dense_raw_numel += raw_numel
            dense_padded_numel += padded_numel
        group_details.append(
            dict(
                is_expert=is_expert,
                managed_by_layer_wise=managed,
                layout=layout,
                group_size=group_size,
                param_count=len(params),
                raw_numel=raw_numel,
                padded_numel=padded_numel,
                padding_numel=padded_numel - raw_numel,
                buckets=buckets,
            )
        )

    def padding_bytes(raw_numel, padded_numel, weight_bytes, grad_bytes):
        padding_numel = padded_numel - raw_numel
        if padding_numel <= 0 or raw_numel <= 0:
            return 0, 0
        return (
            padding_numel * weight_bytes / raw_numel,
            padding_numel * grad_bytes / raw_numel,
        )

    dense_weight_padding, dense_grad_padding = padding_bytes(
        dense_raw_numel,
        dense_padded_numel,
        model_info.dense_weight_bytes,
        model_info.dense_grad_bytes,
    )
    expert_weight_padding, expert_grad_padding = padding_bytes(
        expert_raw_numel,
        expert_padded_numel,
        model_info.moe_weight_bytes,
        model_info.moe_grad_bytes,
    )
    return dict(
        path="precomputed_layer_wise_param_layout",
        dense_weight_padding_bytes=dense_weight_padding,
        dense_grad_padding_bytes=dense_grad_padding,
        expert_weight_padding_bytes=expert_weight_padding,
        expert_grad_padding_bytes=expert_grad_padding,
        dense_state_by_rank=dense_state_by_rank,
        expert_state_by_rank=expert_state_by_rank,
        groups=group_details,
    )


def precomputed_layout_memory_for_chunks(chunk_model_infos, strategy):
    """Precomputed layout of one rank holding several model chunks (VPP).

    Megatron wraps every model chunk in its own DDP instance with its own
    layout (``wrap_model_chunks_with_ddp``), so whole-param LPT assignment and
    bucket padding are per chunk; per-rank state and padding are summed.
    """
    if getattr(strategy, "adam_param_distopt", False):
        return adam_distopt_layout(chunk_model_infos, strategy)
    layouts = [precomputed_layout_memory(info, strategy) for info in chunk_model_infos]
    if not layouts or layouts[0] is None:
        return None
    if len(layouts) == 1:
        return layouts[0]
    merged = dict(layouts[0])
    for key in (
        "dense_weight_padding_bytes",
        "dense_grad_padding_bytes",
        "expert_weight_padding_bytes",
        "expert_grad_padding_bytes",
    ):
        merged[key] = sum(layout[key] for layout in layouts)
    for key in ("dense_state_by_rank", "expert_state_by_rank"):
        merged[key] = [
            sum(values) for values in zip(*(layout[key] for layout in layouts))
        ]
    merged["groups"] = [group for layout in layouts for group in layout["groups"]]
    merged["chunk_count"] = len(layouts)
    return merged


def adam_distopt_layout(chunk_model_infos, strategy):
    """PR89: stage-wide whole Muon owners, per-DDP-chunk byte-sharded Adam.

    Adam weight storage aliases the existing BF16 parameter buffer; only its
    buffer padding is additional. Main-grad storage follows the accumulation
    dtype; Adam master/moment state remains FP32 (12B/element).
    """
    sizes = (strategy.dp_size * strategy.cp_size, strategy.edp_size)
    # Match MetaModule.main_grad_element_size: accumulation can be BF16 even
    # when grad_reduce_in_bf16 is False.
    grad_element_size = (
        2 if getattr(strategy, 'grad_reduce_in_bf16', False)
        or not getattr(strategy, 'use_fp32_accum_grad', True) else 4
    )
    params = [p for info in chunk_model_infos for p in info.optimizer_params]
    states = [
        [sum(p[0] * p[2] for p in owned)
         for owned in ping_pong_owned(
             [p for p in params if p[1] == bool(expert) and p[2] == MUON_STATE_BYTES_PER_PARAM], size)]
        for expert, size in enumerate(sizes)
    ]
    groups = []
    padding = 0
    for index, info in enumerate(chunk_model_infos):
        if any(p[1] and p[2] != MUON_STATE_BYTES_PER_PARAM for p in info.optimizer_params):
            raise ValueError("adam_param_distopt currently supports dense Adam fallback only")
        adam = [(p[0], p[2]) for p in info.optimizer_params
                if not p[1] and p[2] != MUON_STATE_BYTES_PER_PARAM]
        bucket_size = (getattr(strategy, 'ddp_bucket_size', None)
                       if index == 0 and strategy.overlap_grad_reduce else None)
        pad = getattr(strategy, 'ddp_pad_buckets_for_high_nccl_busbw', False)
        padded, buckets = _distopt_buffer_layout(adam, sizes[0], bucket_size, pad)
        local = distopt_local_param_numels(adam, sizes[0], bucket_size, pad)
        for rank in range(sizes[0]):
            states[0][rank] += sum(local[rank]) * ADAM_STATE_BYTES_PER_PARAM
        raw = sum(p[0] for p in adam)
        padding += padded - raw
        groups.append(dict(chunk_index=index, raw_numel=raw, padded_numel=padded,
                           bucket_count=len(buckets), managed_by_layer_wise=False,
                           layout='distributed_optimizer_byte_sharded'))
    return dict(
        path='legacy_muon_adam_distributed_optimizer', chunk_count=len(chunk_model_infos),
        dense_state_by_rank=states[0], expert_state_by_rank=states[1], groups=groups,
        dense_weight_padding_bytes=padding * 2,
        dense_grad_padding_bytes=padding * grad_element_size,
        expert_weight_padding_bytes=0, expert_grad_padding_bytes=0,
    )


def legacy_param_allgather_workspace_bytes(
    strategy,
    *,
    dense_weight_bytes,
    moe_weight_bytes,
    optimizer_params=None,
):
    """Peak temporary bf16 parameter buffers in legacy LayerWise sync.

    ``LayerWiseDistributedOptimizer.allgather_params`` invokes its dense and
    expert helpers sequentially.  Each helper materializes one flattened
    source shard plus receive buffers for the other ranks, whose combined
    size is exactly the full local parameter set for that optimizer group.
    Equal owner shard lengths select the collective's flattened-output path,
    adding one full output buffer. Unequal lengths select grouped broadcasts
    into the receive buffers and do not allocate that second buffer.
    Ownership must use the original whole parameters, not NS split matrices.
    Dense and expert helpers are sequential: take their maximum, not sum.
    ``expert_dist_opt`` gathers expert params into their persistent BF16
    bucket instead: only the dense helper contributes temporary buffers.
    Without parameter metadata retain the historical one-buffer estimate and
    explicitly mark the collective path unknown; canonical callers supply it.
    """
    if not uses_layer_wise_sharding(strategy) or getattr(
        strategy, "use_layer_wise_param_layout", True
    ):
        return 0, None

    params = tuple(optimizer_params) if optimizer_params is not None else None
    if getattr(strategy, 'adam_param_distopt', False) and params is not None:
        # Byte-sharded Adam uses its persistent DDP buffer for all-gather.
        # It does not enter legacy LayerWise's temporary parameter buffers.
        params = tuple(p for p in params if p[2] == MUON_STATE_BYTES_PER_PARAM)
        dense_weight_bytes = sum(p[0] * 2 for p in params if not p[1])

    def group_workspace(weight_bytes, group_size, is_expert):
        buffers = int(weight_bytes) if group_size > 1 else 0
        if not buffers:
            return 0, dict(
                group_size=group_size,
                collective_path="disabled",
                shard_numels=[],
                param_buffers_bytes=0,
                collective_flatten_bytes=0,
            )
        if params is None:
            return buffers, dict(
                group_size=group_size,
                collective_path="unknown",
                shard_numels=None,
                param_buffers_bytes=buffers,
                collective_flatten_bytes=0,
            )
        owned = ping_pong_owned([p for p in params if p[1] == is_expert], group_size)
        sizes = [sum(p[0] for p in shard) for shard in owned]
        equal = len(set(sizes)) == 1
        extra = buffers if equal else 0
        if equal:
            collective_path = "equal_size_flattened_output"
        else:
            collective_path = "uneven_grouped_broadcast"
        return buffers + extra, dict(
            group_size=group_size,
            collective_path=collective_path,
            shard_numels=sizes,
            param_buffers_bytes=buffers,
            collective_flatten_bytes=extra,
        )

    dense_workspace, dense_detail = group_workspace(
        dense_weight_bytes, strategy.dp_size * strategy.cp_size, False
    )
    if getattr(strategy, "expert_dist_opt", False):
        # Expert params are views into the persistent DDP BF16 bucket. The
        # collective writes there directly; it still costs network time.
        expert_workspace = 0
        expert_detail = dict(
            group_size=strategy.edp_size,
            collective_path="persistent_expert_param_buffer",
            shard_numels=None,
            param_buffers_bytes=0,
            collective_flatten_bytes=0,
        )
    else:
        expert_workspace, expert_detail = group_workspace(
            moe_weight_bytes, strategy.edp_size, True
        )
    peak_workspace = max(dense_workspace, expert_workspace)
    detail = dict(
        path="legacy_layer_wise_allgather_params",
        dense_group=dense_detail,
        expert_group=expert_detail,
        dense_param_buffers_bytes=dense_detail["param_buffers_bytes"],
        dense_collective_flatten_bytes=dense_detail["collective_flatten_bytes"],
        expert_param_buffers_bytes=expert_detail["param_buffers_bytes"],
        expert_collective_flatten_bytes=expert_detail["collective_flatten_bytes"],
        dense_workspace_bytes=dense_workspace,
        expert_workspace_bytes=expert_workspace,
        peak_workspace_bytes=peak_workspace,
        overlap_semantics="dense_and_expert_helpers_are_sequential",
    )
    return peak_workspace, detail


def fully_reshardable_load_workspace_bytes(
    model_info, strategy, *, dp_cp_rank=None, edp_rank=None, owner_workspaces=None
):
    """One-time GPU source-state residency while loading a checkpoint.

    ``fully_reshardable`` stores Adam state in canonical, full parameter
    shapes.  The persistent fp32 master destination already belongs to
    ``model_mem``, but the canonical checkpoint source is a distinct tensor.
    The load state dict therefore carries ``fp32_param``, ``exp_avg`` and
    ``exp_avg_sq`` (12 bytes/element) until it is copied and released.

    The default precomputed layout routes Adam fallback parameters through a
    byte-sharded DistributedOptimizer, but every DP rank requests their full
    canonical tensors before trimming its local range.  The legacy layout
    keeps Adam fallback inside LayerWise, so source tensors follow the same
    whole-parameter ping-pong owner assignment as all other parameters.
    """
    if not getattr(strategy, "fully_reshardable", False):
        return 0, None

    optimizer_params = model_info.optimizer_params
    adam_source_state_bytes = ADAM_STATE_BYTES_PER_PARAM
    if uses_layer_wise_sharding(strategy) and not getattr(
        strategy, "use_layer_wise_param_layout", True
    ):
        def sources(is_expert):
            return [
                sum(
                    n * adam_source_state_bytes
                    for n, _, b in owned
                    if b == ADAM_STATE_BYTES_PER_PARAM
                )
                for owned in ping_pong_owned(
                    [p for p in optimizer_params if p[1] == is_expert],
                    optimizer_group_size(strategy, is_expert=is_expert),
                )
            ]

        dense_sources, expert_sources = sources(False), sources(True)
        pairs = _stage_owner_pairs(strategy)
        per_rank = [
            dense_sources[dense] + expert_sources[expert] for dense, expert in pairs
        ]
        if owner_workspaces is not None:
            owner_workspaces.update(zip(pairs, per_rank))
        max_rank = max(range(len(per_rank)), key=per_rank.__getitem__)
        selected, selected_expert = pairs[max_rank]
        if dp_cp_rank is not None:
            selected = dp_cp_rank
            selected_expert = expert_dp_rank(selected, strategy)
        if edp_rank is not None:
            selected_expert = edp_rank
        workspace = dense_sources[selected] + expert_sources[selected_expert]
        detail = dict(
            path="fully_reshardable_load_layer_wise_owner",
            checkpoint_format="fully_reshardable",
            max_workspace_dp_rank=pairs[max_rank][0],
            max_workspace_edp_rank=pairs[max_rank][1],
            selected_dp_cp_rank=selected,
            selected_edp_rank=selected_expert,
            peak_workspace_bytes=workspace,
            min_workspace_bytes=min(per_rank),
            mean_workspace_bytes=sum(per_rank) / len(per_rank),
            modeled_source_tensors="adam_fp32_param_exp_avg_and_exp_avg_sq",
        )
        return workspace, detail

    adam_numel = sum(
        numel
        for numel, _, state_bytes_per_param in optimizer_params
        if state_bytes_per_param == ADAM_STATE_BYTES_PER_PARAM
    )
    workspace = adam_numel * adam_source_state_bytes
    detail = dict(
        path="fully_reshardable_load_full_adam_fallback",
        checkpoint_format="fully_reshardable",
        peak_workspace_bytes=workspace,
        adam_fallback_numel=adam_numel,
        modeled_source_tensors="adam_fp32_param_exp_avg_and_exp_avg_sq",
    )
    return workspace, detail


def ping_pong_owned(params, group_size):
    """Megatron ``_shard_params_ping_pong`` for one group: params owned per rank.

    ``params`` items start with ``numel``; they are sorted by numel and dealt
    in a 0..N-1, N-1..0 loop.
    """
    loop = list(range(group_size)) + list(range(group_size))[::-1]
    owned = [[] for _ in range(group_size)]
    for idx, param in enumerate(sorted(params, key=lambda p: p[0])):
        owned[loop[idx % len(loop)]].append(param)
    return owned


def validate_expert_dist_opt_owners(chunk_model_infos, strategy):
    """Validate expert buffer shard lengths for --expert-dist-opt.

    Each chunk has its own owner-major expert bucket. Validate equal shard
    sizes independently, as required by the owner-major layout.
    Runtime checks against actual optimizer parameter identities are outside
    this aggregate model's parameter descriptors.
    """
    for chunk_index, info in enumerate(chunk_model_infos):
        expert = [p for p in info.optimizer_params if p[1]]
        owned = ping_pong_owned(expert, strategy.edp_size)
        sizes = {
            sum(p[0] for p in params) for params in owned
        }
        if expert and len(sizes) > 1:
            raise ValueError(
                "expert_dist_opt needs every expert-DP rank to own the "
                f"same number of expert elements in chunk {chunk_index}; "
                f"ping-pong gives {sorted(sizes)}."
            )


def expert_dp_rank(rank, strategy):
    """Expert-DP rank of a DP x CP rank (expert-parallel ranks are inner)."""
    dp_cp_size = strategy.dp_size * strategy.cp_size
    ranks_per_edp = max(1, dp_cp_size // strategy.edp_size)
    return min(rank // ranks_per_edp, strategy.edp_size - 1)


def layer_wise_owned_params(optimizer_params, strategy):
    """Per DP x CP rank: ``(dense_params, expert_params)`` it owns under LayerWise."""
    dp_cp_size = strategy.dp_size * strategy.cp_size
    dense = ping_pong_owned([p for p in optimizer_params if not p[1]], dp_cp_size)
    expert = ping_pong_owned([p for p in optimizer_params if p[1]], strategy.edp_size)
    return [
        (dense[rank], expert[expert_dp_rank(rank, strategy)])
        for rank in range(dp_cp_size)
    ]


def layer_wise_state_bytes_per_rank(optimizer_params, strategy):
    """Per DP x CP rank ``(dense_state_bytes, moe_state_bytes)`` of one stage."""
    return [
        (
            sum(numel * per_param for numel, _, per_param in dense),
            sum(numel * per_param for numel, _, per_param in expert),
        )
        for dense, expert in layer_wise_owned_params(optimizer_params, strategy)
    ]


def optimizer_owner_ranks(global_rank, strategy):
    """Dense TP-CP-DP-PP and expert EP-ETP-EDP-PP owner coordinates."""
    return (
        (global_rank // strategy.tp_size) % (strategy.dp_size * strategy.cp_size),
        (global_rank // (strategy.ep_size * strategy.etp_size)) % strategy.edp_size,
    )


def _stage_owner_pairs(strategy):
    if all(hasattr(strategy, key) for key in ("tp_size", "ep_size", "etp_size")):
        return [
            optimizer_owner_ranks(rank, strategy)
            for rank in range(strategy.tp_size * strategy.dp_size * strategy.cp_size)
        ]
    return [
        (rank, expert_dp_rank(rank, strategy))
        for rank in range(strategy.dp_size * strategy.cp_size)
    ]


def stage_state_bytes(
    model_info, strategy, chunk_model_infos=None, dp_cp_rank=None, edp_rank=None, *, owner_totals=None
):
    """State for a requested owner, or the largest coherent physical rank.

    Precomputed DDP ownership is per chunk; legacy ownership spans all chunks.
    Adam keeps its aggregated leaf values. Muon spread fields describe physical
    ranks, including TP lanes when dense and expert TP sizes differ.
    """
    if not uses_layer_wise_sharding(strategy):
        return model_info.dense_state_bytes, model_info.moe_state_bytes, None
    layout = precomputed_layout_memory_for_chunks(
        chunk_model_infos or [model_info], strategy
    )
    if layout is not None:
        dense_states = layout["dense_state_by_rank"]
        expert_states = layout["expert_state_by_rank"]
        sharding = layout['path'] if getattr(strategy, 'adam_param_distopt', False) else "precomputed_layout"
    else:
        dense_states = [
            sum(n * b for n, _, b in owned)
            for owned in ping_pong_owned(
                [p for p in model_info.optimizer_params if not p[1]],
                strategy.dp_size * strategy.cp_size,
            )
        ]
        expert_states = [
            sum(n * b for n, _, b in owned)
            for owned in ping_pong_owned(
                [p for p in model_info.optimizer_params if p[1]], strategy.edp_size
            )
        ]
        sharding = "layer_wise_ping_pong"
    pairs = _stage_owner_pairs(strategy)
    totals = [dense_states[dense] + expert_states[expert] for dense, expert in pairs]
    if owner_totals is not None:
        owner_totals.update(zip(pairs, totals))
    max_rank = max(range(len(totals)), key=totals.__getitem__)
    selected_dense, selected_expert = pairs[max_rank]
    if dp_cp_rank is not None:
        selected_dense = dp_cp_rank
        selected_expert = expert_dp_rank(dp_cp_rank, strategy)
    if edp_rank is not None:
        selected_expert = edp_rank
    detail = dict(
        optimizer="muon",
        sharding=sharding,
        selected_dp_cp_rank=selected_dense,
        selected_edp_rank=selected_expert,
        max_state_dp_rank=pairs[max_rank][0],
        max_state_edp_rank=pairs[max_rank][1],
        max_state_stage_local_rank=max_rank,
        max_state_bytes=totals[max_rank],
        min_state_bytes=min(totals),
        mean_state_bytes=sum(totals) / len(totals),
    )
    return dense_states[selected_dense], expert_states[selected_expert], detail


def stage_persistent_memory(
    chunk_model_infos, strategy, *, dp_cp_rank=None, edp_rank=None, owner_totals=None
):
    """Shared perf/replay persistent allocation, with one coherent owner.

    Precomputed DDP buffers are per chunk; legacy ownership spans all local
    chunks. TE dummy wgrad shapes are deduplicated by ModuleMemoryInfo.
    Omitting rank selects the largest total state owner for perf compatibility.
    """
    from simumax.core.model_struct import ModuleMemoryInfo

    combined = ModuleMemoryInfo()
    for info in chunk_model_infos:
        combined += info
    dense, expert, state_detail = stage_state_bytes(
        combined,
        strategy,
        chunk_model_infos=chunk_model_infos,
        owner_totals=owner_totals,
        dp_cp_rank=dp_cp_rank,
        edp_rank=edp_rank,
    )
    layout = precomputed_layout_memory_for_chunks(chunk_model_infos, strategy)
    details = {}
    for name, prefix, state in (("dense", "dense", dense), ("moe", "expert", expert)):
        fields = dict(
            weight_bytes=getattr(combined, name + "_weight_bytes"),
            grad_bytes=getattr(combined, name + "_grad_bytes"),
            state_bytes=state,
            weight_padding_bytes=layout[prefix + "_weight_padding_bytes"]
            if layout
            else 0,
            grad_padding_bytes=layout[prefix + "_grad_padding_bytes"] if layout else 0,
        )
        details[name] = dict(all_mem=sum(fields.values()), detail=fields)
    details["te_dummy_wgrad"] = dict(
        all_mem=combined.te_dummy_wgrad_bytes,
        detail=dict(
            dummy_wgrad_bytes=combined.te_dummy_wgrad_bytes,
            shape_count=len(combined.te_dummy_wgrad_shapes),
            shapes=sorted(combined.te_dummy_wgrad_shapes),
        ),
    )
    if state_detail is not None:
        details["optimizer_state"] = state_detail
    if layout is not None:
        details["param_layout"] = layout
    return (
        sum(details[key]["all_mem"] for key in ("dense", "moe", "te_dummy_wgrad")),
        details,
    )


# Momentum lerp, norm, transposes, scaling and the fp32 master update, as
# bytes per Muon-managed element.
MUON_ELEMENTWISE_BYTES_PER_PARAM = 80
# Calibrated bytes per Adam-fallback element for fused Adam plus its L2 norm,
# not a FLOP model.
ADAM_FALLBACK_BYTES_PER_PARAM = 52


def stage_owner_memory(infos, strategy):
    states = {}
    largest, _ = stage_persistent_memory(infos, strategy, owner_totals=states)
    maximum = max(states.values(), default=0)
    return largest, {pair: largest - maximum + size for pair, size in states.items()}


def muon_step_time(system, model_info, strategy, chunk_model_infos=None):
    """Optimizer step time (ms) of the slowest LayerWise owner of one stage.

    Every rank waits for the slowest owner in the following parameter sync,
    so the stage pays the maximum per-rank Newton-Schulz GEMM plus
    elementwise time.  Adam-fallback params (embedding, output layer, norms,
    biases) run no Newton-Schulz (``muon_ns_flops`` 0) and pay only the
    calibrated fused-Adam traffic.  The legacy layout deals all parameters of
    the stage with ping-pong, so a fallback param is whole on one owner.  The
    precomputed layout is per DDP model chunk (``chunk_model_infos``, one per
    VPP chunk): it LPT-packs the Muon matrices into buffer shards and
    byte-shards the fallback params like DistributedOptimizer.
    """
    def with_flops(info):
        return [p + (f,) for p, f in zip(info.optimizer_params, info.muon_ns_flops)]

    sizes = (strategy.dp_size * strategy.cp_size, strategy.edp_size)
    if not getattr(strategy, "use_layer_wise_param_layout", True):
        params = with_flops(model_info)
        if getattr(strategy, 'adam_param_distopt', False):
            params = [p for p in params if p[2] == MUON_STATE_BYTES_PER_PARAM]
        owned = [
            ping_pong_owned([p for p in params if p[1] == bool(is_expert)], size)
            for is_expert, size in enumerate(sizes)
        ]
        if getattr(strategy, 'adam_param_distopt', False):
            for info in chunk_model_infos or [model_info]:
                fallback = distopt_local_param_numels(
                    [p for p in with_flops(info) if p[2] != MUON_STATE_BYTES_PER_PARAM],
                    sizes[0], None,
                    getattr(strategy, 'ddp_pad_buckets_for_high_nccl_busbw', False),
                )
                for rank in range(sizes[0]):
                    owned[0][rank] += [(n, False, ADAM_STATE_BYTES_PER_PARAM, 0.0)
                                       for n in fallback[rank]]
    else:
        bucket_size = strategy.ddp_bucket_size
        pad = strategy.ddp_pad_buckets_for_high_nccl_busbw
        owned = [[[] for _ in range(size)] for size in sizes]
        for info in chunk_model_infos or [model_info]:
            params = with_flops(info)
            for is_expert, size in enumerate(sizes):
                group = [p for p in params if p[1] == bool(is_expert)]
                muon = _layer_wise_layout([p for p in group if p[3]], size, bucket_size, pad)[3]
                fallback = distopt_local_param_numels(
                    [p for p in group if not p[3]], size, bucket_size, pad
                )
                for rank in range(size):
                    owned[is_expert][rank] += muon[rank]
                    owned[is_expert][rank] += [(n, is_expert, 0, 0.0) for n in fallback[rank]]
    # Pair dense and expert owners by physical rank, as the memory model does.
    pairs = _stage_owner_pairs(strategy)
    owned_by_rank = [owned[0][d] + owned[1][e] for d, e in pairs]
    if not any(owned_by_rank):
        return 0.0, None
    per_rank = []
    for rank_params in owned_by_rank:
        ns_time = system.compute_op_accuracy_time(
            "muon_ns_matmul", sum(p[3] for p in rank_params), None
        )
        elementwise_bytes = sum(
            p[0] * (MUON_ELEMENTWISE_BYTES_PER_PARAM if p[3] else ADAM_FALLBACK_BYTES_PER_PARAM)
            for p in rank_params
        )
        elementwise_time = system.compute_mem_access_time("default", elementwise_bytes)
        per_rank.append((ns_time + elementwise_time, ns_time, elementwise_time))
    max_rank = max(range(len(per_rank)), key=lambda rank: per_rank[rank][0])
    total, ns_time, elementwise_time = per_rank[max_rank]
    return total, dict(
        max_stage_local_rank=max_rank,
        max_dp_cp_rank=pairs[max_rank][0],
        max_edp_rank=pairs[max_rank][1],
        ns_matmul_time=ns_time,
        elementwise_time=elementwise_time,
        mean_time=sum(t[0] for t in per_rank) / len(per_rank),
    )
