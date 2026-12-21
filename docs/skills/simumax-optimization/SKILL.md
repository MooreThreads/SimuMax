---
name: simumax-optimization

description: Extend SimuMax with public models for scheduling, communication, memory, optimizers, parallelism, and system effects.
---

# SimuMax optimization skill

This skill describes a public workflow for extending SimuMax with a new training
optimization. It keeps the extension focused on the modeled behavior: compute
order, communication dependencies, tensor lifetimes, memory movement, and the
reported outputs.

## When to use it

Use this skill when an optimization changes one or more of the following:

- pipeline or virtual-pipeline scheduling;
- communication placement or overlap;
- operator ordering, fusion, or delayed execution;
- activation, gradient, or parameter residency;
- optimizer, sharding, or collective behavior;
- system effects such as bandwidth limits or stragglers.

The same workflow applies to a single feature or a combination of features.

## Extension workflow

1. **Describe the baseline.** Record the schedule, model components, parallel
   layout, batch settings, and system assumptions before the change.
2. **Define the changed behavior.** State which compute, communication, or
   memory dependency is added, removed, reordered, or delayed.
3. **Add the model inputs.** Put user-facing switches in the appropriate model,
   system, or strategy configuration. Keep defaults compatible with the
   baseline.
4. **Model the timeline.** Add the new operation or dependency to the schedule,
   including its start condition, completion condition, and interactions with
   neighboring stages or streams.
5. **Model memory lifetime.** Mark tensors that are retained, released, moved,
   or prefetched. Report both peak and time-varying residency when the feature
   changes tensor lifetime.
6. **Compare outputs.** Run the baseline and the extended configuration with
   identical inputs, then compare iteration time, throughput, communication
   overlap, memory estimates, and traces.
7. **Document constraints.** List supported schedules, required backends,
   incompatible combinations, and any assumptions used by the estimate.

## Public extension contract

A feature description should provide:

```yaml
name: feature-name
category: scheduling | memory | optimizer | parallelism | system
baseline: short description of the unchanged behavior
enabled_by:
  - model: {}
  - system: {}
  - strategy: {}
changes:
  compute: short description
  communication: short description
  memory: short description
outputs:
  - iteration_time
  - memory_estimate
  - trace
constraints:
  - supported configuration or limitation
```

The exact configuration keys depend on the feature. Do not add a key only for a
visualization; every key should affect a modeled behavior or an emitted result.

## Validation checklist

- The baseline remains reproducible when the feature is disabled.
- The changed timeline preserves required data and collective dependencies.
- Communication overlap is represented by explicit readiness and completion
  events rather than by subtracting a fixed duration.
- Retained tensors are released at a modeled safe point.
- The feature can be combined with supported schedules without double-counting
  compute or communication.
- The documentation includes one minimal configuration and one limitation.

## Related release documentation

- [Scheduling and pipeline optimizations](../../features/scheduling.md)
- [Activation and memory modeling](../../features/activation_memory.md)
- [Optimizers and sharding](../../features/optimizers_and_sharding.md)
- [Outputs and search](../../features/outputs_and_search.md)
