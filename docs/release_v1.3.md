# SimuMax v1.3 Release Notes

Python package `simumax 1.3.0` · [Quick start](../README.md#getting-started) · [Upgrade from v1.2](#tooling-and-migration) · [Validation results](#results)

## Summary

SimuMax v1.3 models how pipeline scheduling, activation offload, and optimizer
sharding affect both iteration time and peak memory.

**Upgrading from v1.2?** Interleaved virtual pipeline parallelism (VPP) now requires
asynchronous pipeline communication with Mooncake. Replace legacy recompute
settings with the Megatron interface. **Expert parallel communication
overlap (EP overlap) and context parallelism (CP) are in Preview.**

## Supported

The following features are available for modeling. The [results](#results)
identify which configurations have corresponding training measurements.

### Pipeline scheduling

- Assign embeddings, decoder layers, multi-token prediction (MTP) layers,
  and loss stages to [custom pipeline layouts](strategy.md#custom-pipeline-layout).
- Start backward pipeline communication before local weight-gradient
  computation with [PP Wgrad overlap](strategy.md#pp_overlap_wgrad). Combine it
  with [ZB-H1](strategy.md#pp_overlap_wgrad) to defer routed expert FC1
  weight gradients across microbatches.
- In async VPP, set `pp_defer_output_deallocation=True` to
  [delay the wait for a forward send](strategy.md#async-pipeline-communication).
  The output stays live longer, so check peak memory as well as step time.

To compare the combined schedule with a baseline, add these fields to an
eligible MoE strategy with EP overlap disabled. Keep the batch size, layout,
and offload settings fixed.

```json
{
  "pp_overlap_wgrad": true,
  "wgrad_delay_schedule": "zbh1",
  "wgrad_delay_modules": ["expert_fc1"]
}
```

### Memory and optimizer cost

- Configure [Megatron recompute](strategy.md#recompute-related)
  by stage or virtual chunk. Use [fine-grained activation offload](strategy.md#fine-grained-activation-offload-controls)
  to model which tensors move to host memory and when they return.
- The Muon time model accounts for
  Newton–Schulz updates and Adam fallback. The memory model
  tracks parameter placement, padding, and temporary buffers. For legacy
  LayerWise Muon, `expert_dist_opt` shards expert optimizer state and
  `adam_param_distopt` shards Adam fallback state for dense parameters.

### Strategy comparison and diagnostics

Use `run_estimate()` to compare strategies, then replay shortlisted cases
with `simulate()` to inspect communication waits and tensor lifetimes.
Disable `enable_straggler_model` when isolating scheduling differences.
For cluster estimates, tune [node-to-node variability](strategy.md#straggler_base_factor)
with `straggler_base_factor`.

## Preview

- **Expert parallel communication overlap (EP overlap).**
  Set `overlap_moe_expert_parallel_comm=True` to model combined 1F1B scheduling.
  This feature is off by default. Simulator tests cover selected DeepEP and
  All-to-All cases. Real GPU resource contention and end-to-end training
  speedups remain unverified.
- **[Context parallelism (CP)](strategy.md#context-parallelism-preview).**
  Set `cp_attention_impl` to match the training runtime. Transformer Engine
  is the default.
- **Experimental MTP layout.** Splitting the MTP loss from the main loss
  stage has limited coverage for cross-stage tied-weight communication and
  optimizer sharding.

## Tooling and migration

**Pipeline configuration.** The synchronous VPP preview has been retired.
Set `pp_comm_async=True` and `pp_backend="mooncake"` for [interleaved VPP](strategy.md#async-pipeline-communication),
including layouts that imply multiple virtual chunks. Check the system
profile’s `mooncake_pp` parameters. For synchronous PP, keep one virtual
chunk per stage.

**Recompute and search.** To enable recompute, set both `enable_recompute=True` and
`megatron_recompute=True`. The layer count in `recompute_layer_num` applies
locally to each stage or virtual chunk.

| Goal | Configuration |
|---|---|
| Reproduce the two removed `*_full_recompute.json` presets | Use the [TP2](../configs/strategy/tp2_pp1_dp4_mbs1_selective_recompute.json) or [EP4/PP2](../configs/strategy/ep4_pp2_dp4_mbs1_selective_recompute.json) replacement. Both old presets actually used selective recompute. |
| Recompute specific modules | Set `recompute_granularity="selective_recompute"`, list `megatron_recompute_modules`, and leave `recompute_method` unset. |
| Recompute complete layers | Set `recompute_granularity="full_block"` and choose `recompute_method="uniform"` or `"block"`. |

The [parallel strategy search](tutorial.md#8-search-batch-settings-or-parallel-strategies)
uses `recompute_search_type=["no_recompute"]`. Evaluate each Megatron
recompute candidate separately with `run_estimate()`.

**Trace and snapshot consumers.** Update scripts that expect an uncompressed
trace or automatically generated snapshots. See the [runnable example](../examples/simulator_trace_snapshot.py).

| Artifact | How to generate it |
|---|---|
| `simu_timing_summary.json` | Call `simulate()`. |
| `simu_memory_result.json` | Use a strategy with simulator memory tracking. |
| `tracing_logs.json.gz` | Pass `trace=True`. |
| `simu_memory_snapshot.json` | Pass `memory_snapshot=True`. |
| `simu_memory_viz_snapshot.pickle` | Pass `memory_viz_snapshot=True`. |

**Installation.** Package builds now read the version from `simumax/version.py`
and ignore `TAG_NAME`. The wheel includes runtime subpackages and public
profiles.

Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python examples/perf_llama3_8b_tp1_pp2.py
```

## Results

### 1T MoE training on 10,240 accelerators

![Normalized iteration time and peak allocated memory with estimation errors across six training configurations](../assets/training_estimation_errors_1t.png)

**Why does the timing gap narrow at the third point?** SimuMax estimates
iteration time for an idealized, optimized implementation. The first two
estimates were 14.9% and 18.8% below measured times. The gap narrowed to
6.5% at the third point (Expert RS), mainly because training runs from
that point onward incorporated several implementation improvements.
When a gap persists, compare the training trace with the simulated schedule.
Look for extra waits, serialized communication, or transfers that stall computation.

These historical comparisons use calibrated estimates. Each panel normalizes
both curves to the first measured value. The percentages show the error
relative to each configuration’s own measurement. Several settings changed
together, so the chart cannot isolate the contribution of Expert RS or
establish an accuracy guarantee for other workloads.

## Boundaries

- EP overlap requires `ep_size > 1`. Use one chunk for PP1 and async VPP for
  PP greater than one. EP overlap cannot be combined with PP Wgrad overlap,
  ZB-H1, deferred PP output deallocation, or `offload_deepep_no_overlap=True`.
- Deferred PP output deallocation requires async VPP and
  `pp_deallocate_pipeline_outputs=True`. Whole-MoE recompute conflicts with
  offloading internal FC1 inputs or MoE activations.
- The [published A100 and B200 benchmarks](FULL_RESULTS.md)
  retain their original validation scope. The [B200 32K and 128K CP results](b200/b200_release_v1.2_summary.md)
  cover dense Llama3 in v1.2. They do not establish performance for the
  v1.3 MoE scheduling combinations.

## Source Documents

- [v1.2 release notes](release_v1.2.md)
- [Tutorial](tutorial.md) and [strategy guide](strategy.md)
- [System configuration](system.md) and [strategy search example](../examples/search_strategy_llama3_8b.py)
