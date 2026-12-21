<p align="center">
  <a href="strategy.md">English</a>| 
  <a href="strategy-zh.md">中文版本</a> 
</p>


# Strategy Config

SimuMax relies on three core input files: `system`, `strategy`, and `model`.
The `strategy` file defines training-side runtime choices such as TP / PP / EP, world size, batching, recompute, and VPP-related settings.

See also:

- [docs/README.md](./README.md)
- [model.md](./model.md)
- [system.md](./system.md)

The strategy file is where SimuMax most directly mirrors Megatron runtime choices.
If a real run and a strategy file disagree on PP / EP / TP, sequence parallelism, recompute, or VPP-related settings, both timing and memory can drift.

## Fastest way to start

Do not start from an empty file unless you have to.

Recommended path:

1. Copy the nearest existing JSON from [configs/strategy](../configs/strategy).
2. Keep `seq_len`, `micro_batch_size`, and `micro_batch_num` simple first.
3. Make the parallel sizes legal before touching recompute or VPP.
4. Only enable `interleaving_size > 1` after the non-VPP strategy is already working.

Examples:

- dense TP/PP baseline:
  [configs/strategy/tp1_pp2_dp4_mbs1.json](../configs/strategy/tp1_pp2_dp4_mbs1.json)
- MoE EP baseline:
  [configs/strategy/ep8_pp1_dp8_mbs1.json](../configs/strategy/ep8_pp1_dp8_mbs1.json)

## When to search instead of editing by hand

If you already have a reasonable starting strategy JSON, it is often easier to:

1. keep the parallel strategy fixed and search `micro_batch_size` / `micro_batch_num`
2. then search a small `tp/pp` space around the nearest existing config

Public references:

- [tutorial.md](./tutorial.md)
- [examples/search_strategy_llama3_8b.py](../examples/search_strategy_llama3_8b.py)

Search note:

- `gmi_error` is a simple per-rank memory margin in GiB for NCCL buffers and
  other runtime overheads that are not modeled explicitly
- start with a conservative value such as `10` on a new machine, then tighten
  it only after comparing against real memory usage

## Minimal viable strategy config

```json
{
    "seq_len": 4096,
    "micro_batch_size": 1,
    "micro_batch_num": 8,
    "dtype": "bf16",
    "world_size": 8,
    "tp_size": 1,
    "pp_size": 1,
    "ep_size": 1,
    "etp_size": 1,
    "enable_sequence_parallel": false,
    "interleaving_size": 1,
    "zero_state": 1,
    "enable_dropout": false,
    "use_flash_sdp": true,
    "enable_recompute": false,
    "mem_factor": 0.94
}
```

## First mental model for a single 8-GPU node

Start simple:

1. dense model, no VPP, no recompute
2. `world_size=8`, `tp=1`, `pp=1`, `ep=1`, `cp=1`
3. this means the remaining parallelism is pure data parallel

Then add complexity one step at a time:

1. increase `tp_size` if a single layer is too large
2. increase `pp_size` if the whole model is too large
3. use `ep_size` only for MoE models
4. use `interleaving_size > 1` only after ordinary PP works

## Custom pipeline layout

`pipeline_model_parallel_layout` models Megatron's
`--pipeline-model-parallel-layout` syntax. Use it when a model does not place
embedding, decoder blocks, MTP blocks, and loss in the default PP split.

Supported layout characters:

- `E`: embedding
- `t`: decoder transformer layer
- `m`: MTP layer
- `e`: MTP embedding lookup, a SimuMax modeling extension. Moves the lookup
  and its weight copy before the MTP transformer; see below.
- `L`: main LM head / loss stage. If `M` is absent, this stage also computes
  MTP auxiliary losses for backward compatibility.
- `M`: MTP auxiliary loss stage only. This is experimental initial support for
  splitting MTP loss from the main LM loss.

The layout is split by `|`. With VPP, stages are interpreted in Megatron's
virtual-stage-major order. For example, with `pp_size=4`, the string
`E|ttt|ttt||t|t|m|L` maps to two virtual stages across four PP ranks.

MTP layout follows Megatron constraints:

- the layout must contain exactly one `E` and one `L`
- `M` is optional, and at most one `M` is allowed
- the total number of `t` entries must match `model.layer_num`
- the total number of `m` entries must match `model.mtp_num_layers`
- decoder layers must appear before MTP layers in virtual-stage-major order
- all MTP layers must be placed in one virtual stage
- when `M` is present, it must appear after `m` and before `L`

When MTP is split from `L`, the MTP stage sends the main hidden state plus one
hidden state for each MTP depth. With `mtp_num_layers=D`, the modeled PP payload
from `m` to `L` is therefore `1 + D` hidden-state sequences. If MTP is enabled,
the final layernorm follows Megatron and is placed on the stage containing the
last decoder layer, not necessarily on the loss stage.

Experimental split-loss examples:

- `...|m|L`: MTP block is split from the loss stage; `L` computes both main LM
  loss and MTP auxiliary loss.
- `...|m|M|L`: MTP block, MTP auxiliary loss, and main LM loss are placed on
  separate stages.

The `M` form currently provides a simple first-pass performance/memory model.
It does not fully model additional cross-stage tied lm-head communication,
optimizer sharding changes, or all Megatron runtime edge cases yet.

To separate the MTP embedding from its transformer, place one optional `e`
after all decoder layers and immediately before the `m` stage, within the same
VPP round. It may also share the `m` stage. For PP32/VPP2:

```text
Et|(t|)*59te|m|M|L
```

This moves the MTP embedding to PP28/v1 and keeps the MTP transformer on
PP29/v1. `E` continues to mean the main input embedding. Omitting `e` keeps
the existing MTP embedding placement. The producer sends the main hidden
state plus one embedding activation per MTP depth; both FWD and BWD P2P costs
use the larger payload. MTP embedding normalization stays with the MTP layer.

Parameter, gradient, and optimizer accounting follow the embedding producer.
SimuMax recomputes sharding across the full stage layout. On PP0, another
virtual chunk reuses the existing input embedding weight. The embedding
gradient synchronization group follows the stages actually holding copies.
`e` is a SimuMax extension for evaluating this placement, not a Megatron
launcher layout token. Nonadjacent producer/consumer stages and crossing a VPP
round are currently rejected.

## Required fields and common defaults

Fields you will usually set explicitly:

- `seq_len`
- `micro_batch_size`
- `micro_batch_num`
- `world_size`
- `tp_size`
- `pp_size`
- `ep_size`
- `etp_size`
- `dtype`

Fields many users can leave at the shipped defaults at first:

- `zero_state`
- `enable_dropout`
- `mem_factor`
- most `use_fused_*` toggles
- most recompute sub-switches

## How the parallel sizes relate

The most common dense relation is:

- `dp = world_size / (tp * pp * cp)`

So for a legal dense config:

- `world_size` must be divisible by `tp * pp * cp`

For MoE, SimuMax also checks:

- `world_size % (ep * etp * pp) == 0`

So a practical rule is:

- get a legal dense `tp/pp/cp` split first
- then add `ep`
- then check model-specific expert divisibility such as `expert_num % ep == 0`

# Parameter Description
## Basic Training Parameters
### seq_len
Sequence length (number of tokens)
### micro_batch_size
Micro-batch size (number of samples processed per forward propagation pass)
### micro_batch_num
Number of micro-batches for gradient accumulation
### dtype
Computation data type (bf16 indicates half-precision floating-point), default is bf16
### fp8
Whether to use fp8 mixed precision training, default is false

## Distributed Strategy
### world_size
Total number of GPUs (default is 8)
### tp_size
Tensor Parallelism size, default is 1
### pp_size
Pipeline Parallelism size - vertically splits model layers, default is 1
### ep_size
Expert Parallelism size - used for MOE models, default is 1
### etp_size
Expert Tensor Parallelism size, default is 1
### moe_dispatcher_policy
Use `"all2all"` for MoE token dispatch.

### moe_router_dtype
Routing probability dtype. The default is `"fp32"`. Other choices are
`"fp16"` and `"bf16"`.

### enable_sequence_parallel
Whether to enable sequence parallelism, default is true, effective when tp_size > 1
### num_layers_in_first_pipeline_stage & num_layers_in_last_pipeline_stage
Controls the number of layers contained in the first and last Pipeline Parallel stages, default is None
### interleaving_size
Virtual pipeline size. Keep it at `1` for the first working strategy.
When `interleaving_size > 1`, `pp_size` must also be greater than `1`.
### zero_state
ZeRO optimization configuration, currently only supports zero0 and zero1, default is 1

## Context parallelism (Preview)

For Transformer Engine A2A, set `cp_comm_type="a2a"` and
`cp_attention_impl="transformer_engine"`. Set `cp_size` and `te_version`
to match the training run.

The [v1.2 B200 benchmark](b200/b200_release_v1.2_summary.md) provides dense
TE CP A2A reference results at 32K and 128K.

## Memory Optimization
### grad_reduce_in_bf16
Whether to use bf16 for gradient reduction, default is false
### use_accm_weight
Whether to use weight accumulation fusion (reduces temporary variables), default is true
### cache_groupgemm_col_fp8_inputs
Whether to cache FP8 inputs for groupgemm, default is false
### offload_groupgemm_col_inputs
Whether to offload groupgemm inputs to CPU, default is false

### split_gemm_backward
Default `false`. Split supported GEMM backward into adjacent dgrad (D) and
wgrad (W) operations in the simulator. D and W keep their separately modeled
costs and memory lifetimes. This is the control for validating work conservation;
it does not change pipeline order or enable FC1 deferral by itself.

### pp_overlap_wgrad

Boolean, default `false`. Split modeled weight backward and move W to a local tail after
the same backward's PP send posts, before the next compute/receive consumer.
Includes attention, dense/shared/routed expert FC1/FC2, router, LM/MTP
projections, and the existing separate norm/embedding W cost terms. This is
a model-side D/W split; real fused norm kernels may need implementation work
to expose that window. Enabling this flag uses async PP Work even for a blocking 1F1B
control; the public `pp_comm_async` field and local offload calibration stay
unchanged. Previous-send joins and forward output deallocation fences remain.

With `wgrad_delay_schedule="zbh1"`, selected routed FC1 W remains in the
independent H1 slots; other W drains after each B. Fine-grained offload retains
its original B reloads for local W, while H1 FC1 keeps W-order reload/prefetch.
BF16/FP16 eager GEMMs, 1F1B/VPP and recompute are supported. FP8, TP/module
compute overlap, serial grouped GEMM and legacy grouped-input offload are
rejected. This is a global flag, unavailable in stage/chunk overrides.

Perf adds one chunk's X+dY as a conservative memory allowance. Simulator
retains each local X/dY through W and adds a conservative borrowed-X allowance
for leaves whose saved-input ownership was deduplicated.

Select the controls independently:

| Mode | `pp_overlap_wgrad` | `wgrad_delay_schedule` | `wgrad_delay_modules` |
|---|---|---|---|
| Baseline | false | `none` | `[]` |
| Local W / PP overlap | true | `none` | `[]` |
| Routed FC1 H1 only | false | `zbh1` | `["expert_fc1"]` |
| Combined | true | `zbh1` | `["expert_fc1"]` |

`split_gemm_backward` may remain false: PP overlap splits its supported W
automatically, and H1 splits the selected FC1. Each W belongs to one queue;
local W never accumulates across microbatches. PP1 has no PP-overlap speedup.
The logical retained X+dY payload is not an additive GPU-peak prediction.

### wgrad_delay_schedule / wgrad_delay_modules
Defaults: `"none"` / `[]`. Select the W scheduling policy separately from the
semantic Linear module roles to delay. Supported policy: `"zbh1"`; supported
module list: `["expert_fc1"]`. Unknown names (including class names such as
`GroupLinearCol`), duplicates, and unsupported roles are rejected. The names
identify module types, without microbatch, layer or virtual-chunk indices;
`expert_fc1` matches routed experts, including those inside MTP, and excludes
dense/shared FC1. Stage/chunk overrides of either field are rejected.

Use `"none"` with `[]` to disable delay, or `"zbh1"` with a nonempty supported
list to enable it; incomplete pairs fail validation. Selected GEMMs are split
automatically. `split_gemm_backward=true` additionally splits other supported
GEMMs, whose D/W remain adjacent inside B; it does not select more W for delay.

Move selected routed expert FC1 W out of B using ZB-H1 for 1F1B or
cyclic VPP. Routed FC1 inside MTP is included. FC2, dense/shared experts and
router W remain in B. The option implicitly splits FC1 backward, so enabling
`split_gemm_backward` separately is unnecessary. There is no pending-W cap:
rank r retains r old W groups in steady state; a group owns one (microbatch,
virtual chunk), potentially containing several FC1 GEMMs.

With fine-grained `expert_fc1` offload, X stays on CPU until W-order reload.
The first W input stays on GPU; W_i prefetches the next FC1 input and waits
for its own matching reload.
Pending dY grows with delay; current/prefetched/retained X has constant
additional GPU residence. Without offload, both X and dY accumulate.

Supports non-FP8 eager GEMMs and existing recompute/offload combinations.
Serial grouped GEMM, TP/module compute overlap and legacy
`offload_groupgemm_col_inputs` are rejected. The GEMM scheduling controls
are global and cannot be changed through stage/chunk overrides. H1 posts
producer sends before W and preserves send Work joins: current forward send
before output pseudo-deallocation, previous backward send before W, and
outstanding Work at the tail. Receives are preposted from the H1 dependency
graph, before independent W, to avoid cyclic VPP waits and unnecessary peer
send stalls. This explicit-post protocol also applies
when `pp_comm_async=false` selects the conventional 1F1B control.

```json
{
    "wgrad_delay_schedule": "zbh1",
    "wgrad_delay_modules": ["expert_fc1"]
}
```

### defer_routed_expert_fc1_wgrad
Default `false`. Compatibility shorthand for `"zbh1"` + `["expert_fc1"]` when
the new fields retain their disabled defaults. A complete equivalent new
configuration may coexist with `true`; incomplete/conflicting combinations
fail validation. `false` does not override an enabled new configuration.
New configurations should use the schedule/list interface above.

### Fine-grained activation offload controls

| Parameter | Default | Meaning / supported boundary |
|---|---|---|
| `fine_grained_activation_offloading` | `false` | Enable supported saved-activation groups; requires module overlap and the `offload` family. |
| `enable_module_overlap` / `overlap_scope` / `overlap_families` | `false` / `"module"` / `[]` | Enable runtime lowering; for activation offload use `true`, `"module"`, `["offload"]`. |
| `offload_modules` | `[]` | Select supported group names such as `expert_fc1` and `moe_act`. This is a group type, not an MB/layer identity. |
| `min_offloaded_tensor_size` | `1048576` | Threshold in elements; equality is eligible. Per-tensor no-offload preferences are respected. |
| `enable_offload_timing_modeling` | `null` | Resolve automatically for supported schedules; explicit `true` requires timing support. `false` keeps the memory model with zero copy time. |
| `enable_offload_timing_modeling_auto` | `null` | Compatibility marker for automatic timing resolution; normally leave unset. |
| `export_offload_schedule_summary` | `false` | Export group/copy scheduling summaries during simulation. |
| `activation_offload_fraction` | `1.0` | Only `1.0` is supported; other values fail validation. |
| `delta_offload_bytes_across_pp_ranks` | `0` | Only `0` is supported; no discovery-based PP offload budget model. |
| `fine_grained_offloading_max_inflight_offloads` | `null` | Only `null` is supported; a per-name inflight cap is not modeled. |

Whole-MoE checkpointing conflicts with routed expert FC1/activation offload.
Full/layer recompute, FP8 and CP offload combinations remain unsupported.
## Recompute Related

Set `enable_recompute` and `megatron_recompute` to `true` to model Megatron
activation checkpointing. `recompute_layer_num` is a layer count local to
each pipeline stage or virtual chunk.

### Selective recompute

Set `recompute_granularity="selective_recompute"` and list the modules to
checkpoint in `megatron_recompute_modules`. Common choices include
`layernorm`, `mlp`, `mla_up_proj`, `moe_act`, `moe`, and
`shared_experts`. Leave `recompute_method` unset.

```json
{
  "enable_recompute": true,
  "megatron_recompute": true,
  "recompute_granularity": "selective_recompute",
  "recompute_layer_num": 4,
  "megatron_recompute_modules": ["layernorm", "mlp"]
}
```

### Full recompute

Set `recompute_granularity="full_block"` and choose a `recompute_method`.
With `uniform`, the layer count is the group size for each checkpoint.
With `block`, the first specified number of local layers are checkpointed
individually. Leave `megatron_recompute_modules` unset.

On a stage containing MTP, full `uniform` recompute requires
`recompute_layer_num=1`; larger values raise `ValueError`. Full `block`
recompute checkpoints only decoder layers and leaves MTP unrecomputed.
See the [MTP implementation](../simumax/core/transformer/mtp_module.py).
The example below uses groups of four layers on stages without MTP; use
`recompute_layer_num=1` on an MTP stage.

```json
{
  "enable_recompute": true,
  "megatron_recompute": true,
  "recompute_granularity": "full_block",
  "recompute_method": "uniform",
  "recompute_layer_num": 4
}
```

### Stage and chunk overrides

Use `stage_recompute_overrides` with `pp_stage_N` or `pp_stage_N.vK` to
change checkpointing for a stage or virtual chunk. For example,
`{"pp_stage_0": {"enable_recompute": false}}` disables it on the first
stage. `stage_strategy_overrides` accepts the same keys for supported local
strategy fields.

## Computation Optimization
### attention_sparse_ratio
Attention sparse ratio (0.0 indicates dense attention), default is 0.0
### use_flash_sdp
Use FlashAttention acceleration
### cross_entropy_loss_fusion
Whether to enable fused cross entropy in SimuMax, default is `false`.

Megatron mapping:

- SimuMax strategy field: `cross_entropy_loss_fusion=true`
- common shorthand in this repo: `ce_fusion`
- common case-name suffix in retained result tables: `_cef`

For Megatron real runs, this shorthand means enabling both:

- `--cross-entropy-loss-fusion`
- `--cross-entropy-fusion-impl te`

So `ce_fusion` / `_cef` in repo materials should be read as:

- `cross_entropy_loss_fusion=True`
- TE fused CE implementation
### use_fused_*
Various fused kernel optimizations
### enable_dropout
Whether to enable Dropout regularization, default is false

## Network Strategy
### tp_net, pp_net, dp_net, etc.

`pp_backend` selects the PP transport: `"nccl"` (default) or `"mooncake"`.
VPP requires `pp_backend="mooncake"` and `pp_comm_async=true`, including
when `pipeline_model_parallel_layout` defines multiple virtual chunks.

Cross-node PP uses `networks.inter_node.op.p2p` for NCCL and
`networks.inter_node.op.mooncake_pp` for Mooncake. The bundled system files
use efficiency factors **0.8** and **0.68**, respectively. Both use the same
per-rank NIC bandwidth calculation. Intra-node PP keeps the existing `p2p`
calibration for either backend. This choice changes the communication cost;
it does not emulate transport-specific host queues or alter the PP schedule.
Network fields such as `tp_net`, `pp_net`, and `dp_net` default to `"auto"`.
SimuMax infers a network from the topology and parallel sizes in that mode.
Set a name from `networks` in the system config to select it explicitly.

## Other

### DDP synchronization

| Parameter | Default | Meaning |
|---|---|---|
| `overlap_grad_reduce` | `true` | Use the gradient-reduction overlap policy. |
| `ddp_bucket_size` | `null` | DDP bucket size in parameter elements. `null` uses one bucket per buffer group. |
| `ddp_pad_buckets_for_high_nccl_busbw` | `false` | Apply the modeled DDP bucket alignment policy. |

### enable_straggler_model

Default `true`. Applies the same machine-level pipeline inflation in perf and
simulator. Compute, recompute, PP/layer communication, and offload transfers
are scaled; waits follow dependencies. DP synchronization and optimizer costs
are unchanged. Disable it for baseline timing comparisons. The simulator
records the ratio and E2E time in `simu_timing_summary.json`.
### straggler_base_factor

Default `0.09`, the native `STRAGGLER_BASE_FACTOR`. Set it in strategy JSON:

```json
{
  "enable_straggler_model": true,
  "straggler_base_factor": 0.038910060
}
```

This is coefficient `c`, not the final inflation ratio:
`r = 1 + c * log2(n)/(log2(n)+1) * sqrt(log2(n))`, where
`n = min(ceil(world_size/num_per_node), dp_size, edp_size)`.
At `n=40`, the default gives `1.174782`; the example gives about `1.075564`.
The value must be finite and non-negative. Zero, `n<=1`, or disabling
`enable_straggler_model` yields no inflation. The off-replay on-reference
uses the configured coefficient. Perf, simulator and search candidates share
this setting; omitted fields retain `0.09`. Python callers can set
`strategy.straggler_base_factor` without modifying a module-global constant.

### dispatch_probs
Megatron-LM-related parameter for the MoE probs ownership path.

- Megatron-LM 0.14 and later: use `dispatch_probs=true`
- Megatron-LM 0.12 and earlier: use `dispatch_probs=false`

For intermediate or locally patched runtimes, confirm the actual MoE path
before choosing the flag.
### mem_factor
Default `0.94`. SimuMax divides its peak allocated estimate by `mem_factor`
to report a rough reserved-memory estimate. Use measured allocator and runtime
overhead to check headroom on the target hardware.

## Async pipeline communication

VPP requires `pp_comm_async=True` and `pp_backend="mooncake"`, including
when an explicit pipeline layout implies multiple virtual chunks. Sync PP is
limited to a single virtual chunk. Async VPP supports fine-grained activation
offload on supported configurations. A single virtual chunk with async PP
remains outside offload timing support.

`pp_comm_async: true` (the existing default) enables asynchronous PP scheduling
in both `analysis_cost()` and `simulate()`, including VPP. Four independent
logical streams represent endpoint FIFO ordering: `pp_send_next`,
`pp_recv_prev`, `pp_send_prev`, and `pp_recv_next`. A send depends on its local
producer; a receive is posted ahead of consumption, and computation waits for receive Work and send Work at the same
join points as the Megatron VPP schedule. These are transport scheduling abstractions, not a
count of physical GPU streams in Mooncake.

Async VPP posts activation sends after forward. The perf path replays the
schedule with coarse stage costs and can export it through
`export_pp_schedule_trace()`. For event-level dependencies, call
`simulate(..., trace=True)`.

PP duration uses the configured `pp_net` P2P model. Independent PP queues do not
share bandwidth with each other or with TP/EP, and no SM interference, Mooncake
credit/chunk protocol, staging-buffer memory, or CPU submission overhead is
added. VPP follows Megatron's group contract: `pp_size <=
microbatch_group_size_per_vp_stage <= micro_batch_num`; the final group must
be empty or contain at least `pp_size` microbatches. Small legal batches,
including ranks with all forward microbatches in warmup, are supported.
Existing async activation-offload timing restrictions remain enforced.

VPP options (both default to `true`):

- `pp_overlap_p2p_comm_warmup_flush`: overlap warmup and cooldown P2P. When
  false, these phases use blocking P2P joins while steady state stays async.
- `pp_deallocate_pipeline_outputs`: match Megatron's immediate forward-send
  Work wait before pseudo-freeing outputs. When false, the previous send is
  joined after the next send is posted. This flag controls schedule waits;
  it does not add a model of transport staging-buffer memory.

`pp_defer_output_deallocation` defaults to `false`. Set it to `true` to
delay the forward-send wait and output release until the next local forward
posts its communication. If the matching backward arrives first, the schedule
joins the send and releases the output before backward. This requires async
VPP with Mooncake and `pp_deallocate_pipeline_outputs=True`. It can be
combined with FC1 H1 and PP W overlap. EP overlap is rejected.
