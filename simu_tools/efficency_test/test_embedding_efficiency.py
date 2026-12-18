#!/usr/bin/env python3
"""Calibrate embedding bandwidth operators, including local FP32 accumulation.

Compact backward follows megatron-lm-musa-patch PR !96 (ce321a0): unique IDs,
N-row BF16 embedding_dense_backward, then sparse index_add_ into main_grad.
No Megatron checkout, DDP process group or distributed communication is needed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from simu_tools.efficency_test.embedding_calibration_common import (
    fit_operators, load_shapes, traffic_bytes,
)

class CompactEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, indices):
        ctx.save_for_backward(indices)
        ctx.weight_shape = weight.shape
        return F.embedding(indices, weight)

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        rows, inverse = torch.unique(indices.reshape(-1), sorted=True, return_inverse=True)
        grad = torch.ops.aten.embedding_dense_backward(
            grad_output, inverse.reshape_as(indices), indices.numel(), -1, False)
        return torch.sparse_coo_tensor(
            rows.unsqueeze(0), grad[:rows.numel()], ctx.weight_shape,
            is_coalesced=True), None


def accumulate_main_grad(param, main_grad):
    """Local DDP accumulation without communication; release this microbatch's grad."""
    grad = param.grad
    with torch.no_grad():
        if grad.is_sparse:
            grad = grad.coalesce()
            main_grad.index_add_(0, grad.indices()[0], grad.values().float())
        else:
            main_grad.add_(grad)
    param.grad = None


def measure_shape(shape, device, warmup, samples, distribution='unique'):
    backend = getattr(torch, device)
    batch, seq, hidden, vocab = (shape[k] for k in DEFAULT_SHAPES[0])
    tokens = batch * seq
    if distribution == 'unique' and tokens > vocab:
        raise ValueError('all-distinct IDs require batch_size * seq_len <= vocab_size')
    # A random permutation prevents the all-distinct case from becoming a sorted-ID benchmark.
    ids = (torch.randperm(vocab, device=device)[:tokens] if distribution == 'unique'
           else torch.randint(vocab, (tokens,), device=device)).reshape(batch, seq)
    weight = torch.nn.Parameter(torch.randn(vocab, hidden, device=device, dtype=torch.bfloat16))
    main_grad = torch.zeros_like(weight, dtype=torch.float32)
    dy = torch.randn(batch, seq, hidden, device=device, dtype=torch.bfloat16)

    handle = weight.register_post_accumulate_grad_hook(
        lambda param: accumulate_main_grad(param, main_grad))

    def backward(output):
        output.backward(dy)

    def events(forward, backward_only=False):
        times = []
        for i in range(warmup + samples):
            # Reconstruct the autograd graph outside the measured BWD span.
            output = forward() if backward_only else None
            begin, end = backend.Event(enable_timing=True), backend.Event(enable_timing=True)
            begin.record()
            if backward_only:
                backward(output)
            else:
                output = forward()
            end.record()
            end.synchronize()
            if i >= warmup:
                times.append(begin.elapsed_time(end))
            del output
        return times

    native = lambda: F.embedding(ids, weight)
    compact = lambda: CompactEmbedding.apply(weight, ids)
    rows, skipped = [], []
    compact_supported = device == 'musa' and 3072 < tokens < vocab
    # Independently compare the complete local accumulation before timing.
    main_grad.zero_()
    backward(native())
    if compact_supported:
        reference = main_grad.clone()
        main_grad.zero_()
        backward(compact())
        if not torch.equal(main_grad, reference):
            raise AssertionError('compact/native FP32 main_grad mismatch')
        del reference
    else:
        skipped.append(dict(operator='embedding_bwd_compact', shape=shape,
                            reason='PR !96 requires MUSA BF16 and 3072 < tokens < vocab'))
    for name, forward, bwd in [('embedding_fwd', native, False),
                               ('embedding_bwd', native, True),
                               ('embedding_bwd_compact', compact, True)]:
        if name == 'embedding_bwd_compact' and not compact_supported:
            continue
        main_grad.zero_()
        values = events(forward, bwd)
        backend.synchronize()
        # Diagnostic allocated peak only: never written into system config.
        output = forward() if bwd else None
        backend.synchronize()
        baseline = backend.memory_allocated()
        backend.reset_peak_memory_stats()
        if bwd:
            backward(output)
        else:
            output = forward()
        backend.synchronize()
        extra = backend.max_memory_allocated() - baseline
        del output
        traffic = traffic_bytes(shape, compact=name == 'embedding_bwd_compact')[name]
        rows.append(dict(operator=name, shape=shape, traffic_bytes=traffic,
                         median_ms=statistics.median(values), samples_ms=values,
                         extra_allocated_bytes=extra))
    handle.remove()
    return rows, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--param-file', default=os.environ.get('PARAM_FILE'))
    default_system = Path(__file__).with_name(f'{os.environ.get("SYS_NAME", "my_system")}.json')
    parser.add_argument('--system-json', type=Path, default=default_system)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=['auto', 'musa', 'cuda'], default='auto')
    parser.add_argument('--mem-bw-gbps', type=float)
    parser.add_argument('--latency-us', type=float, default=0)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--distribution', choices=['unique', 'uniform'], default='unique')
    args = parser.parse_args()
    if args.warmup < 0 or args.samples <= 0:
        parser.error('warmup must be nonnegative; samples must be positive')
    try:
        import torch_musa  # noqa: F401
    except ImportError:
        pass
    device = args.device
    if device == 'auto':
        device = 'musa' if hasattr(torch, 'musa') and torch.musa.is_available() else 'cuda'
    if not hasattr(torch, device) or not getattr(torch, device).is_available():
        raise RuntimeError(f'{device} device is unavailable')
    backend = getattr(torch, device)
    backend.set_device(0)
    torch.manual_seed(20261126)
    payload = json.loads(args.system_json.read_text())
    bandwidth = payload['accelerator']['bandwidth']
    gbps = args.mem_bw_gbps if args.mem_bw_gbps is not None else bandwidth['default']['gbps']
    rows, skipped = [], []
    for shape in load_shapes(args.param_file):
        measured, unsupported = measure_shape(shape, device, args.warmup, args.samples, args.distribution)
        rows.extend(measured)
        skipped.extend(unsupported)
        for row in measured:
            print(f'{row["operator"]} {shape}: {row["median_ms"]:.6f} ms', flush=True)
    operators = fit_operators(rows, gbps, args.latency_us)
    # Do not retain an unmeasured compact factor from another backend/run.
    bandwidth.pop('embedding_bwd_compact', None)
    bandwidth.update(operators)
    report = dict(torch_version=torch.__version__, device=device,
                  device_name=backend.get_device_name(0), distribution=args.distribution,
                  warmup=args.warmup, samples=args.samples,
                  backward_scope='autograd + local FP32 main_grad accumulation; no communication',
                  compact_source='megatron-lm-musa-patch !96 ce321a0',
                  aggregation='median of per-shape efficiency factors',
                  measurements=rows, skipped=skipped, operators=operators)
    output = args.output or args.system_json.with_suffix('.embedding.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    args.system_json.write_text(json.dumps(payload, indent=4) + '\n')
    print(output)


if __name__ == '__main__':
    main()
