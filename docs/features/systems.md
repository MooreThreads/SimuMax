# Systems and stragglers

<p align="center">
  <a href="systems.md">English</a>|
  <a href="systems-zh.md">中文版本</a>
</p>


A system configuration describes accelerator compute, memory behavior, operator efficiency, and communication links. SimuMax can use a shipped system or a custom description for a new platform. It also supports machine-level straggler modeling.

## How to enable

Configure hardware and calibration in the **system JSON**, starting from [`configs/system`](../../configs/system). Configure straggler correction in the **strategy JSON**:

```json
{
  "enable_straggler_model": true,
  "straggler_base_factor": 0.09
}
```

Use the [machine-measurement workflow](../../simu_tools/efficency_test/README.md) to fill missing operator and communication data, then write the calibrated values into the system JSON.

## Modeling behavior

The system file contains accelerator compute and memory behavior, operator efficiency, intra-node and inter-node network behavior, and named network choices for TP, PP, DP, and EP traffic. The selected pp_backend and network entries determine modeled PP communication cost. Missing entries can support schedule and memory checks, but timing results should identify which values were not calibrated.

Calibration changes the duration assigned to an operation; it does not change the schedule or dependency graph. The same model can therefore separate a scheduling change from a hardware-efficiency change.

## Straggler behavior

The straggler model applies a machine-level correction to supported compute, recompute, pipeline/layer communication, and activation-offload transfers. Dependency waits follow corrected durations. Optimizer work and DP synchronization are not independently multiplied, so this correction is not a universal slowdown factor.
The correction follows the resulting lane timestamps and dependency waits; it is not applied a second time to waits. Deferred copies and prefetched H2D transfers retain the corrected transfer cost, while DP synchronization and optimizer costs keep their original modeled cost.

straggler_base_factor is a coefficient used with effective machine count, DP size, and EDP size. Set it to zero, or disable enable_straggler_model, for a no-straggler baseline. The correction is shared by performance estimation, simulation, and strategy search when the same strategy is used.

## Relative effects and constraints

Better calibration improves absolute timing estimates and makes comparisons more meaningful. Straggler modeling can expose the long-tail cost of machine-level variation, but it does not reproduce every host, network, or runtime fault. It is most useful when the measurement window and machine population match the intended training run.

Use the same system JSON, calibration, and straggler settings when isolating a model or scheduling feature. Change system inputs only when comparing platforms or recalibrating the target environment.

## Feature details

### Shipped and custom system models

A system file maps compute, memory, operator efficiency, and network behavior to modeled operations. Switching from a shipped calibration to a custom system changes estimated durations and communication cost without changing the schedule. The difference is a platform estimate, not an optimization gain; keep the strategy fixed when comparing systems.

### Operator and communication calibration

Machine measurements fill missing efficiency entries for compute and communication. Better calibration improves the reliability of absolute estimates and comparisons, but it does not alter operation order. A memory-feasibility check can run with incomplete timing calibration; a timing claim should identify the calibrated scope.

### Straggler modeling

The straggler switch applies a machine-level correction to supported compute, recompute, PP/layer communication, and offload transfers. Waits follow the corrected lane timestamps; DP synchronization and optimizer costs are not independently multiplied. Turning it on can increase the critical-path estimate when the modeled machine population has a long tail, but there is no universal percentage because the result is controlled by the configured coefficient and effective machine count.

Use the same system, calibration, and straggler settings for feature comparisons. Do not combine a system change and a scheduling change and attribute the total movement to one feature.

## Related documentation

- [System configuration](../system.md)
- [Machine measurement](../../simu_tools/efficency_test/README.md)
- [Straggler setting](../strategy.md#enable_straggler_model)
