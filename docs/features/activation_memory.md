# Activation memory

<p align="center">
  <a href="activation_memory.md">English</a>|
  <a href="activation_memory-zh.md">中文版本</a>
</p>


SimuMax supports full recompute, selective recompute, and fine-grained activation offload. These policies change tensor residency, recompute work, and device-to-host transfer dependencies.

## How to enable

All controls belong in the **strategy JSON**.

Selective recompute:

```json
{
  "enable_recompute": true,
  "megatron_recompute": true,
  "recompute_granularity": "selective_recompute",
  "recompute_layer_num": 4,
  "megatron_recompute_modules": ["core_attn", "mlp"]
}
```

Fine-grained offload:

```json
{
  "enable_module_overlap": true,
  "overlap_scope": "module",
  "overlap_families": ["offload"],
  "fine_grained_activation_offloading": true,
  "offload_modules": ["expert_fc1", "moe_act"]
}
```

## Modeling behavior

Full recompute checkpoints blocks of layers and rebuilds their activations during backward. Selective recompute names semantic groups such as layernorm, mlp, mla_up_proj, moe_act, moe, or shared_experts; only selected groups are rebuilt. recompute_layer_num is local to a pipeline stage or virtual chunk.

Fine-grained offload moves selected saved activations to host storage and schedules a matching prefetch before the backward consumer. enable_module_overlap, overlap_scope="module", and the offload family enable the lowering path. min_offloaded_tensor_size filters eligible tensors; per-tensor no-offload preferences remain respected. The simulator exposes release, prefetch, reload, and consumer-wait order in snapshots and traces.
Eligibility is group-based: the selected module group, tensor-size threshold, and per-tensor opt-out determine whether a saved tensor enters the offload schedule. The memory model keeps static bytes, cached activations, transfer buffers, and operation workspace separate, so a cache-saved value is not itself the reported allocated peak.

When offload is combined with delayed W or PP Wgrad overlap, an activation can remain offloaded until the W-order consumer rather than the first Dgrad consumer. This changes host-transfer timing and the interval during which dY or saved input remains live.

## Relative effects and constraints

Recompute reduces retained device activation memory at extra compute cost. Offload reduces device residency at the cost of host copies, prefetch dependencies, and possible synchronization. The net result depends on tensor size, host bandwidth, copy overlap, pipeline schedule, and whether the saved activation is consumed by Dgrad or Wgrad.

Compare peak and time-series memory, copy time, and iteration time together. Whole-MoE checkpointing conflicts with routed expert FC1/activation offload. Full/layer recompute, FP8, and CP offload combinations remain outside the supported boundary; unsupported combinations are rejected.
In supported single-group validations, fine-grained offload reduced device-activation peak by several percent. The timing result can remain neutral or become slower when H2D/D2H copies are exposed, especially for larger tensors or lower transfer bandwidth.

## Feature details

### Full recompute

Full recompute checkpoints layer blocks and rebuilds their activations during backward. It reduces retained activation memory at the cost of additional compute. The result depends on checkpoint granularity, stage/chunk placement, and whether the extra compute is hidden by other work; no universal timing or memory percentage applies.

### Selective recompute

Selective recompute checkpoints named semantic groups such as attention, MLP, MoE activation, or shared experts. It gives finer control than full-block recompute and can be overridden per stage or virtual chunk. Compare the same module list with recompute enabled and disabled; changing the list changes both saved tensors and recompute work.

### Fine-grained activation offload

Fine-grained offload selects eligible activation groups, releases their device storage after the forward producer, and restores them before the backward consumer. Group eligibility, tensor-size threshold, per-tensor opt-out, D2H/H2D ordering, and consumer waits determine the actual schedule. The memory model distinguishes static bytes, cached activations, transfer buffers, operation workspace, and allocated peak.

Fine-grained offload can reduce device-activation peak, but this is not a guaranteed iteration-time gain: exposed H2D/D2H copies can make timing neutral or slower, especially for larger tensors or lower transfer bandwidth.

### Interactions with scheduling

With PP Wgrad overlap or ZB-H1, an offloaded activation may remain unavailable until the W-order consumer rather than the first Dgrad consumer. This can reduce device residency while extending the host-transfer dependency and dY/X lifetime. Use the trace and memory snapshot to verify release and restore points.

## Related documentation

- [Recompute settings](../strategy.md#recompute-related)
- [Fine-grained offload settings](../strategy.md#fine-grained-activation-offload-controls)
- [Memory optimization](../strategy.md#memory-optimization)
