"""Forward helpers for dense attention composites."""

from simumax.core.tensor import TensorSize


def get_attention_query_key_value_tensors(module, qkv):
    batch_size, seq_len = qkv.shape[:2]
    q_head_num = module.config.head_num // module.strategy.tp_size
    kv_head_num = module.config.kv_head_num // module.strategy.tp_size
    head_size = module.config.head_size
    query = TensorSize(
        (batch_size, seq_len, q_head_num, head_size),
        dtype=qkv.dtype,
    )
    key = TensorSize(
        (batch_size, seq_len, kv_head_num, head_size),
        dtype=qkv.dtype,
    )
    value = TensorSize(
        (batch_size, seq_len, kv_head_num, head_size),
        dtype=qkv.dtype,
    )
    return query, key, value
