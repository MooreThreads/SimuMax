---
name: simumax

description: Estimate LLM training time and memory with SimuMax, run event simulations, compare strategies, and search feasible parallel configurations.
---

# SimuMax: estimate, simulate, and search

Use this skill to turn a training configuration into a reproducible SimuMax
estimate, event simulation, or strategy search. Keep the model, system profile,
and strategy settings explicit so that comparisons remain meaningful. When a
strategy changes, update the corresponding public strategy or feature guide
with its parameter, default, prerequisites, supported combinations, and a
minimal example.

## Start with a configuration

1. Read the [tutorial](../../tutorial.md) for the input layout and command flow.
2. Choose the closest model, system, and strategy JSON files.
3. Use the simulator as the default execution path. Use `PerfLLM` for broad
   strategy-search screening, then validate the selected candidate with the
   simulator.
4. Keep `enable_straggler_model` enabled in the baseline strategy unless the
   comparison explicitly studies a no-straggler case.
5. Check that `dp_size`, `tp_size`, `pp_size`, `cp_size`, micro batch size, and
   global batch size are mutually consistent. In particular, verify
   `dp_size = world_size / (tp_size * pp_size * cp_size)` and
   `micro_batch_num = global_batch_size / (dp_size * micro_batch_size)`.
6. Keep precision, sequence length, dispatcher, optimizer, recompute, offload,
   and parallel settings fixed when comparing alternatives.

A minimal simulator run looks like:

```python
from simumax.core import PerfLLM

perf = PerfLLM()
perf.configure(
    model_config="configs/models/llama2-tiny.json",
    system_config="configs/system/a100_pcie.json",
    strategy_config="configs/strategy/tp2_pp1_dp4_mbs1.json",
)
perf.run_estimate()
perf.simulate("tmp/smoke")
```

The baseline strategy should include:

```json
{
  "enable_straggler_model": true
}
```

Use the repository's shipped entry points when available; they provide the
expected argument mapping and output structure for each model family.

## Choose the analysis mode

- **Simulate** with `simulate()` as the default path. Use it for operation order,
  communication overlap, pipeline bubbles, tensor lifetimes, and the baseline
  timing and memory result.
- **Search** with the strategy search entry point and the `PerfLLM` performance
  model when comparing many feasible layouts or policies.
- **Estimate** with `run_estimate()` only when a fast analytical screen is
  useful before simulation.

Use the simulator for the baseline and for the final candidate. Use Perf to
screen a large search space, then validate the selected result with the same
simulator settings and with straggler modeling enabled. Do not report a
Perf-only candidate as simulator-verified.

For conditional features, validate prerequisites after model and optimizer
construction. If a candidate is incompatible, record the effective flags and
fallback reason; do not silently change a user-required option. Keep independent
options unchanged and bound retries to the identified incompatibility.

## Compare configurations safely

For every comparison:

- start from one baseline and change one feature or one controlled combination;
- preserve the effective batch size and parallel layout unless the experiment
  explicitly studies those values;
- record the enabled flags and defaults in the result;
- compare iteration time, throughput, memory estimates, and traces together;
- distinguish an analytical estimate from an event-simulated result.

When a feature has prerequisites, validate them after model and optimizer
construction. Do not silently disable a user-requested option; report the
incompatible combination and the reason it cannot be modeled.

## Read the results

Check the reported step time, MFU, communication breakdown, allocated memory,
resource breakdown, multi-stream trace, and tensor memory snapshot. Treat peak
memory as an allocation estimate and leave runtime headroom. For MoE models,
state the routing-balance assumption when interpreting time or memory.

A search result is the best completed candidate in the searched space, not a
proof of a global optimum. Check calibration coverage and missing-efficiency
indicators before making absolute timing claims. For MoE workloads, state the
routing-balance assumption. Keep the input JSON, effective settings, and output
summary together so another user can reproduce the comparison.

## Keep outputs compact

Use compact timing and memory summaries by default. Enable detailed traces,
snapshots, and logs only when they answer a scheduling or tensor-lifetime
question. Treat peak memory as an estimate and leave runtime headroom.

## Extend the model

When a new optimization changes compute order, communication dependencies,
tensor lifetime, optimizer behavior, or system effects, follow the public
[optimization extension skill](../simumax-optimization/SKILL.md). It defines the
configuration contract, timeline and memory modeling steps, validation checks,
and documentation requirements for adding a new feature.

## Public references

- [Tutorial](../../tutorial.md)
- [Strategy configuration](../../strategy.md)
- [System configuration](../../system.md)
- [Feature guides](../../features/)
