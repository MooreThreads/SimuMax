# Optimizers and sharding

<p align="center">
  <a href="optimizers_and_sharding.md">English</a>|
  <a href="optimizers_and_sharding-zh.md">中文版本</a>
</p>


SimuMax models Adam and Muon, including Muon expert distributed optimization and supported Adam/Muon shard layouts.

## How to enable

All optimizer and sharding controls belong in the **strategy JSON**:

Adam:

```json
{
  "optimizer": "adam",
  "zero_state": 1
}
```

Muon with the persistent layer-wise layout:

```json
{
  "optimizer": "muon",
  "megatron_version": "0.19",
  "zero_state": 1,
  "use_layer_wise_param_layout": true
}
```

Muon with expert distributed optimization:

```json
{
  "optimizer": "muon",
  "megatron_version": "0.19",
  "zero_state": 1,
  "use_layer_wise_param_layout": false,
  "fully_reshardable": true,
  "overlap_grad_reduce": false,
  "expert_dist_opt": true,
  "adam_param_distopt": true
}
```


Use the optimizer field to select Adam or Muon. Enable `expert_dist_opt` only with expert data parallelism. The two dist-opt options above use the legacy Muon layout, so keep `use_layer_wise_param_layout` disabled, set `zero_state` to at least 1, and disable gradient-reduction overlap. `fully_reshardable` selects the compatible checkpoint format. `adam_param_distopt` selects the supported byte-sharded Adam fallback under legacy Muon.

## Modeling behavior

The simulator models gradient reduction, optimizer update, and parameter gather as separate operations. Adam owns distributed optimizer-state shards and updates owned parameter data. Muon performs its matrix update for owned parameters and uses the supported Adam fallback for parameters that do not use the Muon update.

For expert parameters, expert distributed optimization reduces expert gradients into an owner-major layout, performs the update on the owning EDP rank, and gathers updated parameters back to participating ranks. The communication view therefore includes both RS for gradients and AG for parameters; it is not equivalent to replacing all expert communication with a single collective.

Legacy Muon can assign whole, discrete parameters with ping-pong ownership. The layer-wise persistent layout forms parameter buckets and balances whole parameters by size. With a persistent parameter buffer, parameter data and optimizer views can point into stable storage. A legacy gather-then-copy path may require a temporary contiguous buffer before writing updated values back to original discrete parameters. SimuMax keeps these layouts and temporary allocations distinct in timing and memory modeling.
The precomputed layer-wise layout assigns buckets once and lets optimizer and gather views use persistent parameter-buffer storage. The legacy path may instead gather into a contiguous temporary buffer and copy values back to the original discrete parameters. Expert gradient synchronization and parameter synchronization therefore remain separate RS and AG phases.

## Relative effects and constraints

Expert dist-opt can reduce redundant expert optimizer work and avoid a large temporary parameter workspace when the persistent layout is enabled. Size-balanced ownership can reduce the slowest-owner contribution compared with whole-parameter ping-pong assignment. The benefit depends on parameter sizes, expert count, EDP size, and optimizer mix; it is not a fixed percentage.

Inspect optimizer time, RS/AG time, owner balance, and memory snapshots together. Keep model, system, batch, and parallel settings fixed when comparing shard layouts. Unsupported optimizer/parallel combinations are rejected rather than silently approximated.

## Feature details

### Adam

Adam uses distributed optimizer-state shards and updates the owned parameter data. Its synchronization and optimizer phases are modeled separately from pipeline work. The expected benefit of sharding is lower per-rank optimizer-state storage; timing depends on bucket sizes, synchronization policy, and network calibration. The timing result depends on bucket sizes, synchronization policy, and network calibration.

### Muon

Muon performs the supported Newton-Schulz update for owned matrix parameters and uses an Adam fallback for parameters outside the Muon update. The simulator keeps gradient synchronization, Muon/Adam computation, and parameter all-gather as separate phases, so a comparison can identify whether movement comes from communication, optimizer work, or parameter synchronization.

### Expert distributed optimizer

Expert dist-opt reduces expert gradients into an owner-major RS, updates the owning EDP rank, and then performs parameter AG. It does not replace the full expert communication flow with one collective. Its benefit is reduced redundant expert optimizer work and more direct ownership; the result depends on expert size, EDP degree, and owner balance.

### Layer-wise parameter layout and shard algorithms

The persistent layer-wise layout precomputes parameter buckets and balances whole parameters by size. Legacy Muon can use whole-parameter ping-pong ownership, while the size-balanced layout reduces slow-owner sensitivity when parameter sizes are uneven. A persistent parameter buffer lets optimizer and gather views reuse stable storage; a legacy gather-then-copy path may need a temporary contiguous buffer.

### Adam fallback parameter dist-opt

The byte-sharded Adam fallback is a compatibility path for legacy Muon configurations. It changes the fallback parameter/optimizer ownership and memory accounting while preserving the surrounding FWD/BWD and offload schedule. Compare persistent and temporary-buffer residency as well as RS/AG and optimizer time.

Keep model, system, batch, and parallel dimensions fixed and compare optimizer time, RS/AG time, owner balance, and memory snapshots together.

## Related documentation

- [Strategy configuration](../strategy.md)
- [Optimizer memory model](../strategy.md#basic-training-parameters)
