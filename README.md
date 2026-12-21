# SimuMax: a static analytical model for LLM distributed training

SimuMax is a simulator and analytical model for large-scale LLM training. It models compute, communication, and memory without launching a full training job, so users can estimate throughput, peak memory, traces, and pipeline behavior before running real workloads. To get started, follow the [Quick Start](#getting-started).

[SimuMax v1.3 release notes](docs/release_v1.3.md)

## What SimuMax can do

Explore pipeline schedules, inspect compute and communication overlap, and
track tensor memory over time before running a training job.

![SimuMax overview: configure, simulate, and understand](docs/assets/pipeline_optimization/simumax_overview.gif)

SimuMax helps guide optimization of **1T MoE training**.
The chart compares measured and estimated time and memory across selected optimization steps (sequence length 4,096).

![SimuMax estimated optimization trends for 1T MoE training](docs/assets/training_estimation_errors_1t.png)

**Why does the timing gap narrow at the third point?** SimuMax estimates iteration time for an idealized, optimized implementation. A large gap can reveal extra overhead in the training code and point to optimization opportunities. Here, estimates were 14.9% and 18.8% below measured times at the first two points. The gap narrowed to 6.5% at the third point (Expert RS), mainly because the training runs from that point onward incorporated implementation optimizations.

These historical estimates use calibrated parameters. Timing uses the minimum observed iteration and memory uses global max allocated, including Tensor Stats. Each step may combine multiple changes.

## Features and constraints

- **Models and operators:** [dense and MoE transformers, including MLA and MTP](docs/model.md).
  Models [FlashAttention and fused RMSNorm, SwiGLU, RoPE (including MLA KV)](docs/strategy.md#computation-optimization),
  gradient accumulation, [cross-entropy loss](docs/features/models_and_operators.md), and
  [MoE token permutation/unpermutation](docs/features/models_and_operators.md).
- **Parallelism:** [TP / DP / PP / EP / SP and ZeRO-1](docs/strategy.md#distributed-strategy). EP overlap and CP remain in
  **Preview**; see the [parallelism notes](docs/features/parallelism.md).
- **Systems:** shipped or custom [compute, memory, and network configurations](docs/system.md),
  configurable operator efficiency calibrated from [machine measurements](simu_tools/efficency_test/README.md),
  and [straggler modeling](docs/features/systems.md).
- **Scheduling:** [1F1B and interleaved VPP](docs/strategy.md#async-pipeline-communication),
  [custom stage/chunk layouts](docs/strategy.md#custom-pipeline-layout),
  [PP Wgrad overlap](docs/features/scheduling.md),
  [routed expert FC1 Wgrad delay (ZB-H1)](docs/features/scheduling.md), their supported
  combination, and [deferred PP output deallocation](docs/features/scheduling.md).
- **Optimizers and sharding:** Adam and [Muon](docs/features/optimizers_and_sharding.md) (Newton-Schulz updates with Adam
  fallback), including Muon expert distributed optimizer (`expert_dist_opt`).
  Models Adam's contiguous buffer sharding and Muon's whole-parameter sharding:
  legacy ping-pong assignment or bucket-wise, size-balanced LPT packing.
  Also supports byte-sharded Adam fallback under legacy Muon (`adam_param_distopt`).
  See the [optimizer memory model](docs/features/optimizers_and_sharding.md)
  for layouts, padding, and temporary buffers.
- **Activation memory:** [full/selective recompute](docs/strategy.md#recompute-related) and
  [fine-grained offload](docs/strategy.md#fine-grained-activation-offload-controls).
  Megatron-style selective recompute uses `megatron_recompute=true` with
  explicit `megatron_recompute_modules`.
- **Outputs and search:** [iteration time, throughput, MFU, memory breakdowns](docs/tutorial.md#2-minimal-perfllm-api),
  [multi-stream traces and tensor memory snapshots](docs/tutorial.md#7-generate-simulator-trace-and-optional-memory-artifacts),
  and [searches over micro-batch
  settings and parallel strategies](docs/tutorial.md#8-search-batch-settings-or-parallel-strategies).

VPP requires `pp_comm_async=True` and `pp_backend="mooncake"`; synchronous
PP requires a single virtual chunk. Deferred PP output deallocation requires
async VPP and `pp_deallocate_pipeline_outputs`. EP overlap cannot currently
combine with PP Wgrad overlap, ZB-H1, or deferred output deallocation.

## Training optimization examples

The example below illustrates PP Wgrad overlap: backward pipeline communication
starts before local weight-gradient computation, allowing the two to overlap.

<p align="center">
  <a href="docs/assets/pipeline_optimization/1f1b_pp_overlap.gif"><img src="docs/assets/pipeline_optimization/1f1b_pp_overlap.gif" width="85%" alt="Simulate pipeline schedules and PP Wgrad overlap"></a><br>
  <sub>Simulate pipeline schedules and PP Wgrad overlap</sub>
</p>

PP Wgrad overlap illustrates how SimuMax models changes to compute order,
communication dependencies, and tensor lifetimes to estimate their impact on
iteration time and memory. Pipeline schedules, multi-stream traces, and memory
snapshots help inspect the modeled behavior and understand the trade-off between
communication overlap and longer tensor residency.

The same approach can be extended to similar scheduling and overlap features,
allowing developers to compare proposed optimizations with a baseline before
large-scale training experiments. The [SimuMax usage skill](docs/skills/simumax/SKILL.md)
covers configuration, estimation, simulation, and search. The
[SimuMax optimization skill](docs/skills/simumax-optimization/SKILL.md)
describes how to model changes to compute order, communication
dependencies, tensor lifetimes, optimizer behavior, or system effects. See
[PP Wgrad overlap simulation and estimated benefits](docs/features/scheduling.md)
for configuration examples, scheduling details, and simulator comparisons.

Additional references: [ZB-H1](docs/features/scheduling.md),
[deferred output deallocation](docs/features/scheduling.md),
and [runnable trace and memory-snapshot examples](#usage-paths).

## Getting Started

### Installation

```bash
git clone git@github.com:MooreThreads/SimuMax.git
cd SimuMax
pip install -r requirements.txt
pip install -v -e .
```

### Run your first estimate

Start with a shipped example:

```bash
PYTHONPATH=. python examples/perf_llama3_8b_tp1_pp2.py
```

Then follow the [tutorial](docs/tutorial.md) to use the `PerfLLM` API and adapt
its `model`, `system`, and `strategy` inputs. Shipped configurations are a good
starting point for smoke tests and memory-feasibility checks; machine-specific
timing estimates may require calibration.

Documentation: [overview](docs/README.md), [examples](examples/README.md),
[model](docs/model.md), [system](docs/system.md), and [strategy](docs/strategy.md).

## Usage Paths

Start with an existing configuration, adapt it to your workload, inspect the
simulation, and then search for better training settings.

### 1. Run an existing configuration

Use the [shipped examples](examples/README.md) and [configurations](configs/)
to obtain an initial performance and memory estimate. The
[tutorial](docs/tutorial.md) explains how to configure `PerfLLM` and read its
results. Once the example runs, use the same workflow with your own inputs.

### 2. Adapt it to your workload

Copy a configuration from [configs/](configs/) and adjust the architecture,
hardware, or parallel strategy for your workload. The [model guide](docs/model.md)
and [system guide](docs/system.md) describe the fields.

For new hardware, different interconnects, or missing operator efficiency,
use the [machine-measurement tools](simu_tools/efficency_test/README.md).
Fill missing efficiency data before relying on timing comparisons; a rough
memory-feasibility check does not require the same calibration effort.

### 3. Inspect execution and memory

With the model and system configured, inspect the simulated execution to
understand where time and memory are spent. Request diagnostic artifacts
explicitly:

```python
perf.simulate(
    "tmp/training_trace",
    trace=True,
    memory_snapshot=True,
    memory_viz_snapshot=True,
)
```

`simulate()` writes `simu_timing_summary.json` by default, and
`simu_memory_result.json` when the strategy requires a memory timeline.
The options above additionally generate:

- `tracing_logs.json.gz`: multi-stream execution trace.
- `simu_memory_snapshot.json`: tensor memory snapshot.
- `simu_memory_viz_snapshot.pickle`: memory visualization artifact.

Detailed traces and snapshots are opt-in because they can be large and take
longer to generate. Use the [runnable example](examples/simulator_trace_snapshot.py)
and [artifact-reading notes](examples/README.md) to get started.

<p align="center">
  <a href="docs/assets/pipeline_optimization/trace_preview.png"><img src="docs/assets/pipeline_optimization/trace_preview.png" width="85%" alt="Multi-stream trace of a MoE model: compute and communication overlap"></a><br>
  <sub>Multi-stream trace of a MoE model: compute and communication overlap</sub>
</p>

<p align="center">
  <a href="docs/assets/pipeline_optimization/memory_snapshot.png"><img src="docs/assets/pipeline_optimization/memory_snapshot.png" width="85%" alt="Track tensor allocation, residency and release"></a><br>
  <sub>Track tensor allocation, residency and release</sub>
</p>

The previews illustrate a MoE execution trace and tensor memory residency;
see [preview provenance](docs/assets/pipeline_optimization/README.md).

### 4. Search for better training settings

After checking the baseline results, use the [strategy-search example](examples/search_strategy_llama3_8b.py) with
your model, system, and strategy inputs. Start by searching micro-batch size
and count under a fixed global batch size, then expand to a small TP/PP sweep.
More specialized examples are in [search examples](examples/search).

## Development and validation

### Tests and benchmarks

For a quick syntax and example check:

```bash
python -m compileall -q simumax examples
PYTHONPATH=. python examples/perf_llama3_8b_tp1_pp2.py
```

All Linear models currently assume gradient accumulation fusion. Keep user documentation under `docs/`.

## Citation and Acknowledgements

If SimuMax supports your research or engineering work, cite the public
[SimuMax repository](https://github.com/MooreThreads/SimuMax) and identify the
release version used.

Some aspects of the design and interfaces were inspired by [Calculon](https://github.com/calculon-ai/calculon). We appreciate the work done by the authors of that repository, which provided helpful references during development.

## Community

### Issue Reporting

If you find any problems in SimuMax, please open an issue.

### Contributions

Contributions of code, model implementations, and documents are welcome.

### Join Our Team

If you're passionate about:

- large-scale MoE / RL / multimodal systems
- GPU and GPU-cluster training and inference optimization

feel free to reach out to [hh2017@pku.edu.cn](mailto:hh2017@pku.edu.cn).
