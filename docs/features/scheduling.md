# Scheduling and pipeline optimizations

<p align="center">
  <a href="scheduling.md">English</a>|
  <a href="scheduling-zh.md">中文版本</a>
</p>


SimuMax models 1F1B, interleaved VPP, and custom stage/chunk layouts. It also models pipeline communication and backward-work optimizations that change operation order, communication dependencies, and tensor lifetimes while keeping the model and parallel layout fixed.

## Supported features

- **1F1B:** the baseline pipeline schedule with forward and backward work organized across pipeline stages.
- **Interleaved VPP:** divides a pipeline stage into virtual chunks and schedules their forward/backward work with asynchronous pipeline communication.
- **Custom stage/chunk layouts:** assigns layers and virtual chunks explicitly when the default layout does not match the intended run.
- **PP Wgrad overlap:** splits supported backward work into D and W, posts eligible PP communication before the local W tail, and exposes a communication/compute overlap window.
- **Routed expert FC1 Wgrad delay (ZB-H1):** moves routed expert FC1 W out of the ordinary backward queue and places it in delayed H1 slots. Dense/shared FC1, FC2, and router W remain in the normal queue.
- **Combined PP Wgrad overlap + ZB-H1:** models both queue changes together; the two options keep their own supported dependencies and compatibility checks.
- **Deferred PP output deallocation:** delays the forward-send completion join and source-output release until a later safe point, allowing following work to proceed while retaining the send tensor longer.

## How to enable

All scheduling controls belong in the **strategy JSON**. Start with a valid single-chunk 1F1B strategy and keep model, system, batch, and PP settings fixed for a comparison.

For asynchronous VPP:

```json
{
  "pp_comm_async": true,
  "pp_backend": "mooncake",
  "interleaving_size": 2
}
```

Enable PP Wgrad overlap:

```json
{
  "pp_overlap_wgrad": true
}
```

Enable routed expert FC1 H1:

```json
{
  "wgrad_delay_schedule": "zbh1",
  "wgrad_delay_modules": ["expert_fc1"]
}
```

Enable deferred PP output deallocation:

```json
{
  "pp_deallocate_pipeline_outputs": true,
  "pp_defer_output_deallocation": true
}
```

The combined configuration contains all selected fields. `wgrad_delay_schedule` and `wgrad_delay_modules` must be configured as a complete pair. The module name identifies the routed expert FC1 role, not a particular layer, microbatch, or virtual chunk.

## Execution and memory behavior

PP Wgrad overlap represents backward work as D and W. The PP send is posted after the producer work and before the local W tail; matching receive and send-work joins remain explicit. Communication is overlapped only where dependencies allow it.

ZB-H1 changes the order of backward work. Pending W and dY residency can grow while delayed FC1 work waits for its H1 slot. With fine-grained expert FC1 offload, the saved input can remain in host storage until its W-order reload and prefetch.

Deferred output deallocation changes schedule waits and tensor release order. It can reduce an exposed forward wait, but the send tensor remains resident until its safe release point. Transport staging-buffer memory and host submission overhead are outside this model.
The PP send/receive joins remain explicit: moving W earlier does not remove a required receive consumer or output-deallocation fence. H1 uses a separate routed-FC1 W queue and W-order prefetch; it does not delay dense/shared FC1, FC2, or router W. Deferred release retains the PP source token until the matching send Work completes.

## Feature details

### 1F1B

1F1B is the baseline schedule: each stage executes forward and backward microbatches in the standard warmup, steady-state, and cooldown order. It is the reference for isolating scheduling changes. SimuMax keeps the PP send/receive dependencies and completion joins visible, so a baseline wait is not automatically counted as an exposed bubble; it only affects the critical path when no independent work can cover it.

1F1B itself is the baseline and should be used as the reference schedule. Use it as the on/off baseline for VPP, PP Wgrad overlap, ZB-H1, and deferred output deallocation.

### Interleaved VPP

Interleaved VPP divides each physical PP stage into virtual chunks. Forward and backward work from different chunks are interleaved, and asynchronous PP communication uses independent send/receive endpoint ordering. The interleaving_size setting changes warmup, steady-state, cooldown, receive prefetch, and tensor lifetime, so it must be compared with the same chunk layout and microbatch count.

VPP does not have a fixed gain over 1F1B. Its benefit depends on stage imbalance, chunk count, communication cost, and whether the extra scheduling opportunities offset additional dependencies.

### Custom stage/chunk layouts

A custom layout changes which layers or virtual chunks are placed on each stage. It can rebalance compute, move an embedding or MTP producer/consumer, and change the critical stage without changing the model's total work. SimuMax propagates the layout into parameter ownership, PP payloads, recompute scope, and memory accounting.

The relative result is workload-specific: a better layout reduces the slowest-stage contribution and may reduce bubbles, while an uneven layout can make the critical stage longer. There is no general on/off percentage because the comparison is between two user-defined placements. Compare stage timelines and per-stage peaks, not only the global iteration time.

### PP Wgrad overlap

PP Wgrad overlap splits supported backward work into D and W. After the producer's D work is ready, the PP send and eligible receive are posted before local W runs. The W tail then executes on the same compute lane while the PP communication progresses. The send Work join and the receive consumer wait remain explicit; the feature does not remove required dependencies.

![Native 1F1B with PP Wgrad overlap](../assets/scheduling/04_native_1F1B_PP_overlap.gif)

*PP Wgrad overlap on native 1F1B.*



### Routed expert FC1 Wgrad delay (ZB-H1)

ZB-H1 removes routed expert FC1 W from the ordinary B queue and places it into delayed H1 slots. It keeps dense/shared FC1, FC2, router W, and other unsupported W work in the normal queue. Each delayed W retains its required X/dY readiness and uses W-order prefetch when fine-grained offload is enabled.

![ZB-H1: routed expert FC1 W delay](../assets/scheduling/01_H1_optimization.gif)

*ZB-H1 moves routed expert FC1 W into delayed H1 slots.*



### PP Wgrad overlap + ZB-H1

The combined mode applies both queue changes: PP-local W moves behind the PP send, while routed expert FC1 W remains in the H1 queue. The queues share the compute resource and retain separate readiness, prefetch, send, receive, and drain dependencies. The gains must therefore be evaluated as one schedule; the two standalone percentages cannot be added.

![ZB-H1 with PP Wgrad overlap](../assets/scheduling/02_H1_PP_overlap.gif)

*The combined schedule with D/W split and delayed expert FC1 W.*



### Deferred PP output deallocation

Deferred release can remove an exposed forward-send wait when independent work is ready. The retained output token increases its lifetime until the matching send Work completes.

![Deferred PP output deallocation](../assets/scheduling/03_DEFER_PP_DEALLOC.gif)

*Deferred release moves output release to a later safe point.*

With asynchronous VPP and pipeline-output deallocation enabled, deferred release posts the next forward communication before joining the previous send and releasing its source output. The matching send Work is still joined before the source is reused or freed; if backward arrives first, the schedule resolves that dependency before backward consumes the source.




## Relative effects and constraints

PP Wgrad overlap may reduce exposed pipeline communication wait and iteration time when the communication window overlaps useful backward work. ZB-H1 can fill otherwise exposed scheduling gaps, while deferred release can remove a forward wait. These benefits can be accompanied by longer tensor residency; inspect the trace and memory snapshot together.

The result depends on stage count, chunk count, communication cost, and tensor shapes. The simulator does not assume a fixed percentage gain.


VPP requires asynchronous pipeline communication and the Mooncake backend. Deferred output deallocation requires asynchronous VPP and `pp_deallocate_pipeline_outputs`. Unsupported FP8, serial grouped-GEMM, and incompatible module-compute-overlap cases are rejected. These scheduling fields are global and cannot be changed through stage/chunk overrides. EP overlap is currently incompatible with PP Wgrad overlap, ZB-H1, and deferred PP output deallocation.

## Related documentation

- [Strategy memory optimization](../strategy.md#memory-optimization)
- [Async pipeline communication](../strategy.md#async-pipeline-communication)
- [Custom pipeline layout](../strategy.md#custom-pipeline-layout)
- [Fine-grained activation offload](../strategy.md#fine-grained-activation-offload-controls)
