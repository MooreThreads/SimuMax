# Guided Tutorial

SimuMax relies on three input files:

- a **system** config
- a **strategy** config
- a **model** config

See also:

- [system.md](./system.md)
- [strategy.md](./strategy.md)
- [model.md](./model.md)

Recommended first-time order:

1. Run a shipped `perf` example.
2. Try the minimal `PerfLLM` API.
3. Copy the nearest existing `model`, `strategy`, and `system` configs.
4. If needed, search feasible batch settings or parallel strategies.
5. Only then move to machine measurement or simulator deep dives.

## 1. Run perf with an existing config

If you only want a quick smoke test or rough OOM feasibility, start here. You do not need to measure a new machine first.

## 2. Minimal `PerfLLM` API

```python
from simumax.core.config import ModelConfig, StrategyConfig, SystemConfig
from simumax.core.perf_llm import PerfLLM

perf = PerfLLM()
perf.configure(
    strategy_config=StrategyConfig.init_from_config_file("configs/strategy/tp1_pp2_dp4_mbs1.json"),
    model_config=ModelConfig.init_from_config_file("configs/models/llama3-8b.json"),
    system_config=SystemConfig.init_from_config_file("configs/system/a100_pcie.json"),
)

perf.run_estimate()
mem_result = perf.analysis_mem()
cost_result = perf.analysis_cost()
```

`run_estimate()` builds the modeled training graph and prepares both cost and memory analysis.

## 3. Run a shipped example

Run from the repository root:

```bash
python examples/perf_llama3_8b_tp1_pp2.py
```

The script creates a result directory in the current working directory.
Typical files include:

- core outputs:
  - `compute_result.json`
  - `mem_result.json`
- helper files for understanding or reproduction:
  - `base_info.json`
  - `model_arch`
  - `model_config.json`
  - `strategy_config.json`
  - `system_config.json`
  - `net_info.json`

Practical reading:

- Start with `compute_result.json` and `mem_result.json`. In the SUMMARY, use
  the highest stage's `peak_alloc_mem` to screen allocated-memory budgets.
  `peak_alloc_mem_with_reserved` divides that estimate by `mem_factor`; use
  it as a rough headroom check. Confirm borderline cases with target hardware
  measurements of allocator and runtime overhead.
- use the `*_config.json` files when you want to reproduce or compare the exact run
- use `base_info.json` and `model_arch` when you want to inspect the modeled architecture

## 4. Know when shipped configs are enough

You can usually use shipped configs directly when:

- the target machine is close to a provided example machine
- the model uses already-covered dominant operator shapes
- the goal is quick exploration, not benchmark-grade timing

You should measure your own machine or your own missing shapes when:

- the hardware is new
- communication bandwidth/latency is unknown
- the target model uses shapes not covered by the current system config
- `system.miss_efficiency` is non-empty and you want to explain timing

Practical rule:

- for OOM feasibility, missing efficiency may still be acceptable
- for `perf vs simulator` or `perf vs real` timing interpretation, fill missing efficiency first

## 5. Add your own machine config

The shared measurement workflow lives under:

- [simu_tools/efficency_test/README.md](../simu_tools/efficency_test/README.md)

This path covers:

- operator-efficiency measurement
- communication fitting
- assembling a SimuMax-ready `system.json`

The final useful output of that workflow is a new `system.json` that contains:

- measured operator-efficiency entries
- fitted communication values written back into `networks`

If you only want smoke testing or OOM screening, do not start with this step. Reuse the nearest shipped system config first.

## 6. Add your own model config

Model config files live under:

- [configs/models](../configs/models)

See:

- [model.md](./model.md)

Recommended path:

1. copy the nearest existing JSON under `configs/models/`
2. change only the fields that are structurally different
3. pair it with a known-good strategy and system config first

## Configure pipeline or context parallelism

For VPP, set `pp_comm_async=True` and `pp_backend="mooncake"`, including
layouts that imply multiple virtual chunks. To try VPP2, add these lines
after `perf.configure(...)` in the minimal example above, before
`perf.run_estimate()`.

```python
perf.strategy.interleaving_size = 2
perf.strategy.pp_comm_async = True
perf.strategy.pp_backend = "mooncake"
```

The example uses PP2 with eight microbatches. For other layouts and batch sizes,
check the [VPP group-size requirements](./strategy.md#async-pipeline-communication).
For long-context workloads, choose the actual attention runtime using the
[CP Preview configuration](./strategy.md#context-parallelism-preview).

## 7. Generate simulator trace and optional memory artifacts

`simulate()` writes a timing summary by default. It also writes a compact
memory result for strategies that use simulator memory tracking.

```python
perf.simulate("tmp/llama3_8b_a100_trace")
```

The default path writes `simu_timing_summary.json` and, when the selected
strategy needs a memory timeline, `simu_memory_result.json`. To request a
Chrome trace and detailed memory snapshots, declare them at the call site:

```python
perf.simulate(
    "tmp/llama3_8b_a100_trace",
    trace=True,
    memory_snapshot=True,
    memory_viz_snapshot=True,
)
```

The diagnostic path additionally writes:

- `tracing_logs.json.gz`
- `simu_memory_snapshot.json`
- `simu_memory_viz_snapshot.pickle`

Diagnostic options are keyword-only and disabled by default:

| Option | Additional output |
| --- | --- |
| `trace=True` | `tracing_logs.json.gz` (gzip level 1) |
| `trace_detail=False` | With `trace=True`, omit flows, scope classification and display lane adjustments |
| `memory_snapshot=True` | `simu_memory_snapshot.json` |
| `memory_viz_snapshot=True` | `simu_memory_viz_snapshot.pickle` |
| `raw_log=True` | `log.log`, without converting it into a trace |
| `offload_schedule_summary=True` | `offload_schedule_summary.json`, without requiring a trace file |
| `offload_memory_summary=True` | Offload memory and iteration-state diagnostics, where applicable |
| `zbh1=True` | Zero-bubble planned/executed schedule diagnostics, where applicable |

`trace_detail` defaults to `True`; it controls presentation, not the final
simulated timing or memory calculation. Existing
`strategy.export_offload_schedule_summary=True` remains an explicit opt-in.
Memory snapshots retain the same strategy support as the simulator memory
result. When reusing an output directory, disabled simulator-owned artifact
files are removed so old traces cannot be mistaken for current results.

For a simple public example that usually includes the memory artifacts,
start from a shipped single-stage strategy such as
`configs/strategy/tp2_pp1_dp4_mbs1.json`:

```python
from simumax.core.config import ModelConfig, StrategyConfig, SystemConfig
from simumax.core.perf_llm import PerfLLM

perf = PerfLLM()
perf.configure(
    strategy_config=StrategyConfig.init_from_config_file("configs/strategy/tp2_pp1_dp4_mbs1.json"),
    model_config=ModelConfig.init_from_config_file("configs/models/llama3-8b.json"),
    system_config=SystemConfig.init_from_config_file("configs/system/a100_pcie.json"),
)
perf.run_estimate()
perf.simulate(
    "tmp/llama3_8b_a100_trace",
    trace=True,
    memory_snapshot=True,
    memory_viz_snapshot=True,
)
```

This example uses `pp_size == 1`, so its explicit options produce the trace and
memory artifacts. Without those options, the same simulation still computes
the final timing and memory result but skips the detailed files.

Use these when:

- comparing simulator behavior against real traces
- understanding where peak memory comes from
- debugging pipeline / VPP / recompute lifetime issues

## 8. Search batch settings or parallel strategies

Start with the lighter search first:

1. fix `global_batch_size`
2. search feasible `micro_batch_size` / `micro_batch_num`
3. only then search a small `tp/pp` space

Public runnable example:

- [examples/search_strategy_llama3_8b.py](../examples/search_strategy_llama3_8b.py)

### Search feasible batch settings under a fixed global batch size

```python
from simumax.core.config import ModelConfig, StrategyConfig, SystemConfig
from simumax.core.perf_llm import PerfLLM

perf = PerfLLM()
perf.configure(
    strategy_config=StrategyConfig.init_from_config_file("configs/strategy/tp1_pp2_dp4_mbs1.json"),
    model_config=ModelConfig.init_from_config_file("configs/models/llama3-8b.json"),
    system_config=SystemConfig.init_from_config_file("configs/system/a100_pcie.json"),
)

perf.model_config.padded_vocab_size = True
perf.model_config.make_vocab_size_divisible_by = 128
perf.strategy.enable_recompute = False
perf.strategy.recompute_granularity = None
perf.strategy.recompute_layer_num = 0

all_mbs, all_mbn, all_peak_mem, all_cost = perf.search_max_micro_batch_size_fixed_gbs(
    pp_size=perf.strategy.pp_size,
    dp_size=perf.strategy.dp_size,
    global_batch_size=32,
    gmi_error=10,
    use_reserved_memory=True,
    save_all=False,
    verbose=False,
)
```

This is the best first search for most users, because it only changes batching
and keeps the parallel strategy fixed.

### Search a small parallel-strategy space

```python
all_search_result = {}
best_strategy = perf.search_best_parallel_strategy(
    world_size=8,
    gmi_error=10,
    micro_batch_size=1,
    global_batch_size=32,
    all_search_result=all_search_result,
    tp_search_list=[1, 2],
    ep_search_list=[1],
    pp_search_list=[2],
    recompute_search_type=["no_recompute"],
    use_reserved_memory=True,
    dump_path=None,
    verbose=False,
)
```

`gmi_error` is a simple per-rank memory safety margin in GiB. Use it to leave
room for NCCL buffers, allocator/runtime overhead, and other components that
are not modeled explicitly in the strategy search. For a first search on a new
machine, `10` is a reasonable conservative starting point.

The parallel-strategy helper searches with `recompute_search_type=["no_recompute"]`.
To compare Megatron recompute configurations, run `run_estimate()` for each
candidate strategy.

Start from the nearest shipped strategy and keep `ep=1` for dense models.
When CP is set, choose PP candidates such that `world_size` is divisible by
`tp_size * cp_size * pp_size`.
