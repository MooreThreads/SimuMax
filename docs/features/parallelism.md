# Parallelism

<p align="center">
  <a href="parallelism.md">English</a>|
  <a href="parallelism-zh.md">中文版本</a>
</p>


SimuMax represents tensor, data, pipeline, expert, sequence, and ZeRO-1 parallelism through the strategy configuration. Context parallelism is available as a Preview feature.

## How to enable

Configure parallel dimensions in the **strategy JSON**, starting from [`configs/strategy`](../../configs/strategy):

```json
{
  "world_size": 8,
  "tp_size": 1,
  "pp_size": 2,
  "ep_size": 1,
  "etp_size": 1,
  "enable_sequence_parallel": false,
  "zero_state": 1
}
```

For VPP, add `interleaving_size` after single-chunk PP works. For custom stage placement, use `pipeline_model_parallel_layout` or the stage-layer fields in the same strategy file. Model architecture stays in the model JSON; hardware and links stay in the system JSON.

## Modeling behavior

The simulator derives DP, TP, PP, EP, ETP, and sequence-parallel groups from world_size and the declared dimensions. For a dense configuration, world_size must be divisible by tp * pp * cp; for MoE, expert and ETP divisibility must also be legal. Expert parallelism changes expert ownership, token dispatch, grouped computation, and dispatch/combine communication.

Tensor parallelism splits matrix and attention work. Sequence parallelism changes which activation dimensions remain local when TP is greater than one. Pipeline parallelism creates stage-to-stage transfers and warmup, steady-state, and cooldown work. micro_batch_num controls work items, so it changes bubble exposure, overlap opportunities, and activation retention.

num_layers_in_first_pipeline_stage and num_layers_in_last_pipeline_stage rebalance stage work. interleaving_size creates virtual chunks and changes schedule and communication order. Custom layouts can place layers, embeddings, and MTP components explicitly, but invalid or nonadjacent placements are rejected.

## ZeRO and context parallelism

zero_state currently models the supported ZeRO-0 and ZeRO-1 states. ZeRO changes parameter, gradient, and optimizer-state ownership; compare it together with the selected optimizer and shard layout.

For Context Parallelism Preview, configure cp_size, cp_comm_type, and the matching attention implementation. Transformer Engine A2A requires cp_comm_type="a2a" and cp_attention_impl="transformer_engine". The CP path checks saved-output lifetime and communication assumptions in addition to the attention implementation.

## Relative effects and constraints

Larger parallel dimensions may reduce per-rank compute or memory while adding collective, dispatch, or pipeline communication. More PP stages can increase bubbles; more virtual chunks can improve scheduling at the cost of additional ordering and communication constraints. EP can reduce local expert work but introduces token movement and expert imbalance.

Compare candidates with model, system, batch, and all unrelated strategy fields fixed. Check divisibility before tuning recompute or scheduling. Context parallelism remains Preview, and VPP requires a valid asynchronous PP configuration with the Mooncake backend.

## Feature details

### Tensor and sequence parallelism

TP splits matrix and attention work across ranks. Sequence parallelism changes which activation dimensions remain local when TP is greater than one. Enabling these features can reduce per-rank compute or activation memory while adding collectives. There is no universal on/off gain; the result depends on tensor shapes, network calibration, and the TP degree.

### Data and pipeline parallelism

DP replicates model work across data groups and determines gradient synchronization. PP moves layers across stages and introduces warmup, steady-state, cooldown, and stage-to-stage communication. Increasing PP can reduce per-rank model memory but may increase bubbles; stage balancing and microbatch count determine whether the end-to-end result improves.

### Expert and expert-tensor parallelism

EP and ETP change expert ownership, token dispatch/combine, grouped computation, and expert communication. They can reduce local expert work, but routing and imbalance may dominate. Compare dispatch traffic, expert work, and the slowest rank rather than using local FLOPs alone.

### ZeRO-1

ZeRO-1 shards supported optimizer state and changes parameter/gradient ownership without changing the model's forward/backward schedule. Its benefit is primarily per-rank optimizer-state memory; communication and optimizer timing depend on the selected optimizer and shard layout. The current strategy support is limited to the documented ZeRO states.

### Context parallelism Preview

CP partitions context-related work and storage under the selected attention implementation. The CP path focuses on saved-output lifetime, attention implementation, and communication consistency. Treat CP results as implementation- and sequence-length-specific, and validate memory lifetimes before relying on timing.

### Virtual pipeline and custom layouts

VPP creates virtual chunks and changes warmup, cooldown, receive prefetch, and tensor lifetime. Custom layouts rebalance stage work or place embedding/MTP producers and consumers explicitly. Neither has a fixed on/off gain because the comparison depends on the stage layout; inspect per-stage timelines and peaks.

## Related documentation

- [Distributed strategy](../strategy.md#distributed-strategy)
- [Custom pipeline layout](../strategy.md#custom-pipeline-layout)
- [Async pipeline communication](../strategy.md#async-pipeline-communication)
- [Context parallelism Preview](../strategy.md#context-parallelism-preview)
