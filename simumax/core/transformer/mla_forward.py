"""Forward helpers for multi-latent attention."""

from simumax.core.tensor import cat
from simumax.core.tensor_cost import tensor_cost_modeling_enabled


def mla_qkv_start_module(module):
    if module.config.q_lora_rank is None and not module.recompute_up_proj:
        return module.linear_q_proj
    return (
        module.linear_q_down_proj
        if module.config.q_lora_rank is not None
        else module.linear_kv_down_proj
    )


def mla_qkv_source_cache_module(module):
    return (
        module.linear_q_down_proj
        if module.config.q_lora_rank is not None
        else module.linear_q_proj
    )


def _qkv_down_projection(module, hidden_states):
    if module.config.q_lora_rank is not None:
        q_compressed = module.linear_q_down_proj(hidden_states)
        # q_compressed = gather_from_tensor_model_parallel_region(q_compressed)
        # if module.config.sequence_parallel:
            # q_compressed = scatter_to_sequence_parallel_region(q_compressed)
    else:
        q_compressed = hidden_states
    # kv_combined: [s, b, 576]
    kv_combined = module.linear_kv_down_proj(hidden_states)
    # kv_combined = gather_from_tensor_model_parallel_region(kv_combined)
    return q_compressed, kv_combined


def _qkv_up_proj_and_rope_apply(
    module,
    q_compressed,
    kv_compressed,
    k_pos_emb,
    inputs_are_normalized=False,
):
    megatron_region_recompute = bool(
        module.recompute_up_proj and module.strategy.megatron_recompute
    )
    # Megatron core_attn checkpoints only FA. The Q/K assembly belongs to
    # mla_up_proj's captured region, never to core_attn on its own. Preserve
    # the pre-existing non-Megatron cost-model behavior separately.
    legacy_core_attn_recompute = bool(
        module.attention_recompute_conf.core_attn_recompute
        and not module.strategy.megatron_recompute
    )
    if module.config.q_lora_rank is not None:
        if not inputs_are_normalized:
            q_compressed = module.q_layernorm(q_compressed)
        q = module.linear_q_up_proj(q_compressed)
    else:
        # hidden_states:[s, b, 2048], q: [s, b, n * 192]
        q = module.linear_q_proj(q_compressed)

    q_len, bsz, _ = q.size()

    # q: [s, b, n, 192]
    query = q.view(q_len, bsz, module.num_attention_heads_per_partition, module.q_head_dim)
    if tensor_cost_modeling_enabled(module.strategy):
        if module.strategy.apply_rope_fusion:
            query = module.q_rotary_pos_emb(query)
        else:
            q_no_pe, q_pos_emb = query.split(
                [
                    module.config.qk_head_dim,
                    module.config.qk_pos_emb_head_dim,
                ],
                dim=-1,
                enable_recompute=(
                    legacy_core_attn_recompute
                    or megatron_region_recompute
                ),
                name="Q_Split",
            )
            q_pos_emb = module.q_rotary_pos_emb(q_pos_emb)
            query = cat(
                [q_no_pe, q_pos_emb],
                enable_recompute=(
                    legacy_core_attn_recompute
                    or megatron_region_recompute
                ),
                dim=-1,
                name="Q_pos_emb_Concat",
            )

    # if module.config.sequence_parallel:
    #     kv_compressed = scatter_to_sequence_parallel_region(kv_compressed)
    # kv: [s, b, 2048]
    if not inputs_are_normalized:
        kv_compressed = module.kv_layernorm(kv_compressed)
    kv = module.linear_kv_up_proj(kv_compressed)

    # kv: [s, b, n, 256]
    kv = kv.view(
        q_len,
        bsz,
        module.num_attention_heads_per_partition,
        module.config.qk_head_dim + module.config.v_head_dim,
    )

    # [s, b, 64] -> [s, b, 1, 64]
    k_pos_emb = k_pos_emb.unsqueeze(
        2,
        enable_recompute=(
            legacy_core_attn_recompute
            or megatron_region_recompute
        ),
        name="K_pos_emb_Unsqueeze",
    )

    if tensor_cost_modeling_enabled(module.strategy) and module.strategy.apply_rope_fusion:
        key, value = module.fused_mla_kv_rotary_pos_emb(kv, k_pos_emb)
    else:
        # k_no_pe: [s, b, n, 128], value: [s, b, n, 128]
        k_no_pe, value = kv.split(
            [module.config.qk_head_dim, module.config.v_head_dim],
            dim=-1,
            enable_recompute=(
                legacy_core_attn_recompute
                or megatron_region_recompute
            ),
            name='KV_Split',
        )

        k_pos_emb = module.rotary_pos_emb(k_pos_emb)

        # key: [s, b, n, 192]
        k_pos_emb = k_pos_emb.expand(-1, -1, module.num_attention_heads_per_partition, -1)
        key = cat(
            [k_no_pe, k_pos_emb],
            dim=-1,
            enable_recompute=(
                legacy_core_attn_recompute
                or megatron_region_recompute
            ),
            name='K_pos_emb_Concat',
        ) # There is storage overhead, cat is defined as Module to manage statistics

    return query, key, value


def _legacy_get_query_key_value_tensors(module, hidden_states):
    legacy_core_attn_recompute = bool(
        module.attention_recompute_conf.core_attn_recompute
        and not module.strategy.megatron_recompute
    )
    if module.config.q_lora_rank is not None:
        q_compressed = module.linear_q_down_proj(hidden_states)
        # q_compressed = gather_from_tensor_model_parallel_region(q_compressed)
        # if module.config.sequence_parallel:
            # q_compressed = scatter_to_sequence_parallel_region(q_compressed)
        q = module.linear_q_up_proj(module.q_layernorm(q_compressed))
    else:
        # hidden_states:[s, b, 2048], q: [s, b, n * 192]
        q_compressed = hidden_states
        q = module.linear_q_proj(hidden_states)

    q_len, bsz, _ = q.size()

    # q: [s, b, n, 192]
    query = q.view(q_len, bsz, module.num_attention_heads_per_partition, module.q_head_dim)
    if tensor_cost_modeling_enabled(module.strategy):
        if module.strategy.apply_rope_fusion:
            query = module.q_rotary_pos_emb(query)
        else:
            q_no_pe, q_pos_emb = query.split(
                [
                    module.config.qk_head_dim,
                    module.config.qk_pos_emb_head_dim,
                ],
                dim=-1,
                enable_recompute=legacy_core_attn_recompute,
                name="Q_Split",
            )
            q_pos_emb = module.q_rotary_pos_emb(q_pos_emb)
            query = cat(
                [q_no_pe, q_pos_emb],
                enable_recompute=legacy_core_attn_recompute,
                dim=-1,
                name="Q_pos_emb_Concat",
            )

    # kv_combined: [s, b, 576]
    kv_combined = module.linear_kv_down_proj(hidden_states)
    # kv_combined = gather_from_tensor_model_parallel_region(kv_combined)

    # kv_compressed:[s, b, 512], k_pos_emb: [s, b, 64]
    kv_compressed, k_pos_emb = kv_combined.split(
        [module.config.kv_lora_rank, module.config.qk_pos_emb_head_dim],
        dim=-1,
        enable_recompute=legacy_core_attn_recompute,
        name='kv_combined_Split',
    )

    # if module.config.sequence_parallel:
    #     kv_compressed = scatter_to_sequence_parallel_region(kv_compressed)
    # kv: [s, b, 2048]
    kv = module.linear_kv_up_proj(module.kv_layernorm(kv_compressed))

    # kv: [s, b, n, 256]
    kv = kv.view(
        q_len,
        bsz,
        module.num_attention_heads_per_partition,
        module.config.qk_head_dim + module.config.v_head_dim,
    )

    # [s, b, 64] -> [s, b, 1, 64]
    k_pos_emb = k_pos_emb.unsqueeze(
        2,
        enable_recompute=legacy_core_attn_recompute,
        name="K_pos_emb_Unsqueeze",
    )

    if tensor_cost_modeling_enabled(module.strategy) and module.strategy.apply_rope_fusion:
        key, value = module.fused_mla_kv_rotary_pos_emb(kv, k_pos_emb)
    else:
        # k_no_pe: [s, b, n, 128], value: [s, b, n, 128]
        k_no_pe, value = kv.split(
            [module.config.qk_head_dim, module.config.v_head_dim],
            dim=-1,
            enable_recompute=legacy_core_attn_recompute,
            name='KV_Split',
        )

        k_pos_emb = module.rotary_pos_emb(k_pos_emb)

        # key: [s, b, n, 192]
        k_pos_emb = k_pos_emb.expand(-1, -1, module.num_attention_heads_per_partition, -1)
        key = cat(
            [k_no_pe, k_pos_emb],
            dim=-1,
            enable_recompute=legacy_core_attn_recompute,
            name='K_pos_emb_Concat',
        ) # There is storage overhead, cat is defined as Module to manage statistics

    return query, key, value, q_compressed, kv_compressed


def get_mla_query_key_value_tensors(module, hidden_states):
    legacy_core_attn_recompute = bool(
        module.attention_recompute_conf.core_attn_recompute
        and not module.strategy.megatron_recompute
    )
    assert (
        hidden_states.ndim == 3
    ), f"hidden_states should be 3D, [s, b, n*h], got {hidden_states.ndim}D"
    if not module.recompute_up_proj:
        return _legacy_get_query_key_value_tensors(module, hidden_states)

    q_compressed, kv_combined = _qkv_down_projection(module, hidden_states)

    # kv_compressed:[s, b, 512], k_pos_emb: [s, b, 64]
    kv_compressed, k_pos_emb = kv_combined.split(
        [module.config.kv_lora_rank, module.config.qk_pos_emb_head_dim],
        dim=-1,
        enable_recompute=(
            legacy_core_attn_recompute
            and not module.recompute_up_proj
        ),
        name='kv_combined_Split',
    )

    inputs_are_normalized = False
    saved_input_tensors = [kv_combined]
    if module.recompute_up_proj and not module.strategy.megatron_mla_norm_inside_checkpoint:
        if module.config.q_lora_rank is not None:
            q_compressed = module.q_layernorm(q_compressed)
        kv_compressed = module.kv_layernorm(kv_compressed)
        inputs_are_normalized = True

    if module.recompute_up_proj:
        # Megatron's CheckpointWithoutOutput saves the Python function
        # arguments for qkv_up_proj_and_rope_apply.  That function is not a
        # single SimuMax module: depending on Megatron version it may include
        # q/kv layernorm plus q/kv up projection, rope, split, and cat ops.
        # Checkpoint scopes derive replay leaves from the actual module
        # calls in this block.  ``capture_body=True`` is kept here as a
        # readability hint that this is a function-shaped Megatron
        # checkpoint.  Region capture still only sees module calls and
        # automatically caches the first replay leaf input, so
        # ``kv_combined`` is a compact proxy for the extra KV-side
        # checkpoint inputs (kv_compressed + k_pos_emb).
        with module.activation_checkpoint.checkpoint(
            name="mla_up_proj",
            capture_body=True,
            saved_input_tensors=saved_input_tensors,
        ):
            query, key, value = _qkv_up_proj_and_rope_apply(
                module,
                q_compressed,
                kv_compressed,
                k_pos_emb,
                inputs_are_normalized=inputs_are_normalized,
            )
    else:
        query, key, value = _qkv_up_proj_and_rope_apply(
            module,
            q_compressed,
            kv_compressed,
            k_pos_emb,
        )
    return query, key, value, q_compressed, kv_compressed
