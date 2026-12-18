"""Torch-free shape, traffic and efficiency fitting for embedding calibration."""
import json
import math
from pathlib import Path
import statistics

from simumax.core.tensor import TensorSize
from simumax.core.tensor_cost import embedding_function_contract

DEFAULT_SHAPES = [dict(batch_size=1, seq_len=4096, hidden_size=8192, vocab_size=128256)]


def load_shapes(param_file):
    payload = json.loads(Path(param_file).read_text()) if param_file else {}
    shapes = payload.get('embedding_shapes', DEFAULT_SHAPES)
    if not shapes:
        raise ValueError('embedding_shapes must not be empty')
    result = []
    for shape in shapes:
        item = {key: shape[key] for key in DEFAULT_SHAPES[0]}
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in item.values()):
            raise ValueError(f'embedding dimensions must be positive integers: {shape}')
        if item not in result:
            result.append(item)
    return result


def traffic_bytes(shape, compact=False):
    batch, seq, hidden, vocab = (shape[k] for k in DEFAULT_SHAPES[0])
    contract = embedding_function_contract(
        TensorSize((batch, seq), dtype='int32'), output_shape=(batch, seq, hidden),
        vocab_size=vocab, hidden_size=hidden, dtype='bf16', use_accm_weight=True,
        compact_embedding_wgrad=compact)
    return {'embedding_fwd': contract.fwd_accessed_mem,
            'embedding_bwd_compact' if compact else 'embedding_bwd': contract.bwd_grad_w_accessed_mem}


def fit_operators(rows, gbps, latency_us=0.0):
    if not math.isfinite(gbps) or gbps <= 0 or not math.isfinite(latency_us) or latency_us < 0:
        raise ValueError('bandwidth must be positive and latency nonnegative')
    factors = {}
    for row in rows:
        elapsed_ms = row['median_ms'] - latency_us / 1000
        if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
            raise ValueError(f'latency exceeds measured {row["operator"]} time')
        factors.setdefault(row['operator'], []).append(
            row['traffic_bytes'] / (gbps * 1024**3) * 1000 / elapsed_ms)
    return {name: dict(gbps=gbps, efficient_factor=statistics.median(values),
                       latency_us=latency_us) for name, values in factors.items()}
