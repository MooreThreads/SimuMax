# Outputs and search

<p align="center">
  <a href="outputs_and_search.md">English</a>|
  <a href="outputs_and_search-zh.md">中文版本</a>
</p>


SimuMax produces iteration-time estimates, analytical throughput and MFU results, resource breakdowns, multi-stream traces, tensor memory snapshots, and strategy-search results.

## How to enable

- Summary: run `simulate()` for the event-simulated timing summary. Use `analysis_cost()` when analytical throughput or MFU results are needed.
- Trace and snapshot: pass these flags in the simulation call:

```python
perf.simulate(
    "tmp/training_trace",
    trace=True,
    memory_snapshot=True,
    memory_viz_snapshot=True,
)
```

- Search: run [`examples/search_strategy_llama3_8b.py`](../../examples/search_strategy_llama3_8b.py) while keeping model and system fixed.

## Modeling behavior

The timing summary reports event-simulated iteration time, pipeline work, communication, waits, optimizer work, and configured corrections. Analytical throughput and MFU are reported by `analysis_cost()`, rather than by the simulator timing summary.

A multi-stream trace shows operation order, stream ownership, and dependency edges. It distinguishes actual overlap from work that was merely moved earlier in a queue. Use it to inspect PP sends/receives, offload copies, expert communication, and delayed W work.

A tensor memory snapshot shows allocation, residency, prefetch, and release points over time. It can identify which module keeps tensors alive, why a peak occurs, and whether an overlap optimization trades exposed wait for longer residency. The snapshot complements the scalar peak estimate.
Static model bytes, cached tensor bytes, operation workspace, and allocated peak are different quantities. A trace explains ordering and overlap; a snapshot explains lifetime; the timing summary reports the critical path. Do not add a snapshot cache value directly to the global peak without checking whether their peak windows coincide.

## Search workflow and relative comparison

Validate the nearest shipped configuration first. Search micro-batch size and accumulation count under a fixed global batch, then sweep a small TP/PP or related strategy space. Rank candidates by the requested objective while retaining feasibility checks and the modeled memory limit.

For a comparison, keep model, system, calibration, global batch, parallel dimensions, and correction settings fixed. Change one feature at a time, then inspect summary, trace, and snapshot artifacts. Search ranks modeled candidates; it does not replace calibration or validation on a real training run.

## Feature details

### Timing summary

The timing summary reports the modeled critical path, including pipeline work, communication, waits, optimizer work, and configured corrections. Analytical throughput and MFU come from `analysis_cost()`. The timing summary is the primary output for an on/off timing comparison, but it does not explain which tensor or dependency caused a memory peak.

### Multi-stream trace

The trace records operation order, stream ownership, asynchronous communication, copy events, and dependency edges. It distinguishes actual overlap from work that was merely moved earlier in a queue. Trace generation does not itself optimize the schedule and therefore has no on/off performance gain; it is the evidence used to explain a gain.

### Tensor memory snapshot

The snapshot records allocation, residency, prefetch, reload, and release points. Static model bytes, cached tensors, operation workspace, and allocated peak are separate quantities, and their maxima may occur at different times. A snapshot cache value must not be added directly to global peak memory without checking the peak windows.

### Strategy search

Search ranks feasible modeled candidates over selected microbatch, accumulation, parallel, or strategy fields. It can find a relative improvement under a fixed objective, but it does not create a new runtime feature or replace calibration and real-run validation. Keep model, system, batch, and unrelated strategy fields fixed when interpreting the best candidate.

## Related documentation

- [Tutorial](../tutorial.md)
- [Examples](../../examples/README.md)
- [Strategy search](../../examples/search_strategy_llama3_8b.py)
