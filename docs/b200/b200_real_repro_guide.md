# B200 Real Reproduction Guide

This guide captures the B200 v1.2 benchmark baseline used by the
public B200 result summary.

Use the [v1.2 SimuMax tag](https://github.com/MooreThreads/SimuMax/tree/v1.2)
to reproduce the [published result table](b200_release_v1.2_summary.md).
Run the shell commands below from the repository root.

## 1. Benchmark environment

The v1.2 B200 runs used:

- OS: `Ubuntu 24.04.3 LTS`
- Python: `3.12.3`
- Torch: `2.10.0a0+a36e1d39eb.nv26.01.42222806`
- TransformerEngine: `2.11.0+c188b533`
- CUDA path used by launchers: `/usr/local/cuda-13.1`

Important:
- SimuMax B200 helper scripts set `te_version=2.11.0` for perf replay. This
  enables regular/grouped dummy-wgrad memory and the TE >= v2.8 CP A2A policy:
  attention saves pre-PostA2A O independently from the following W_o input
  cache, and backward only all-to-alls dO for the O side.
- The torch build string strongly indicates the local container belongs to the
  NVIDIA PyTorch `26.01` family.
- If your environment is managed outside the container, record the exact image
  tag from the host side as well. A common match for this runtime family is
  `nvcr.io/nvidia/pytorch:26.01-py3`, but this guide only treats the observed
  runtime above as guaranteed fact.

## 2. External Source Baseline

### Megatron-LM

Megatron-LM revision used in the benchmark:
- repo: `https://github.com/NVIDIA/Megatron-LM.git`
- commit: `23e00ed0963c35382dfe8a5a94fb3cda4d21e133`

The [setup script](#9-recommended-setup-procedure) checks out this revision
and applies the memory-logging patch.

### TransformerEngine

Transformer Engine version used in the benchmark:
- version string: `2.11.0+c188b533`

This repo does not vendor a separate TE source checkout. For real benchmark
reproduction, the minimum requirement is:
- TE importable in Python;
- TE version string matching `2.11.0+c188b533`.

Quick verification:

```bash
python - <<'PY'
import transformer_engine
print(transformer_engine.__version__)
PY
```

## 3. Required Patch(es)

### 3.1 B200 memory logging patch

Patch file:
- `simu_tools/megatron_scripts/patches/megatron_b200_memory_logging.patch`

Purpose:
- enables the env-driven all-rank / every-iter memory logging used by the
  retained formal memory contract:
  - `MEGATRON_LOG_MEMORY_ALL_RANKS`
  - `MEGATRON_REPORT_MEMORY_EVERY_ITER`
  - `MEGATRON_REPORT_MEMORY_MIN_ITER`
- keeps the memory-log behavior as a tracked external-checkout delta instead of
  relying on an undocumented dirty local Megatron tree

Apply manually:

```bash
patch --quiet -p1 -d simu_tools/megatron_scripts/Megatron-LM \
  < simu_tools/megatron_scripts/patches/megatron_b200_memory_logging.patch
```

Revert manually:

```bash
patch --quiet -R -p1 -d simu_tools/megatron_scripts/Megatron-LM \
  < simu_tools/megatron_scripts/patches/megatron_b200_memory_logging.patch
```

### 3.2 Fake PP warmup patch

Patch file:
- `simu_tools/megatron_scripts/patches/megatron_fake_pp_warmup.patch`

Helper script:
- `simu_tools/megatron_scripts/scripts/fake_pp_warmup_patch.sh`

Purpose:
- enables `MEGATRON_FAKE_PP_SIZE_FOR_WARMUP` for memory-only fake pipeline
  warmup experiments;
- does not change real PP communication topology.

Apply manually:

```bash
patch --quiet -p1 -d simu_tools/megatron_scripts/Megatron-LM \
  < simu_tools/megatron_scripts/patches/megatron_fake_pp_warmup.patch
```

Revert manually:

```bash
patch --quiet -R -p1 -d simu_tools/megatron_scripts/Megatron-LM \
  < simu_tools/megatron_scripts/patches/megatron_fake_pp_warmup.patch
```

### 3.3 Historical benchmark scope

The v1.2 benchmark launchers disable communication overlap. The memory-logging
patch captures all-rank peaks. The optional fake-PP warmup patch is for
memory-only proxy experiments.

## 4. Required Environment

Canonical real-benchmark launchers now assume these CUDA/Triton settings:

- `CUDA_HOME=/usr/local/cuda-13.1`
- `TRITON_PTXAS_PATH=/usr/local/cuda-13.1/bin/ptxas`
- `CPATH=/usr/local/cuda-13.1/include`
- `C_INCLUDE_PATH=/usr/local/cuda-13.1/include`
- `CPLUS_INCLUDE_PATH=/usr/local/cuda-13.1/include`

These are already exported by the canonical launcher scripts:
- `simu_tools/megatron_scripts/scripts/run_pretrain_llama3.sh`
- `simu_tools/megatron_scripts/scripts/run_pretrain_deepseekv2.sh`

Why this matters:
- `TRITON_PTXAS_PATH` is required for TE Triton fused CE in this environment;
- CUDA include paths are required because Triton launcher compilation may fail
  with `cuda.h: No such file or directory` otherwise.

## 5. Canonical Entry Points

### Real/perf orchestration

Use these repo-side wrappers as the canonical entry points:

- `tools/b200/build_current_machine_system_config.py`
- `tools/b200/run_megatron_perf_real_pipeline.py`
- `tools/b200/run_megatron_perf_real_batch.py`

### Megatron launchers

Use these launcher scripts for real runs:

- `simu_tools/megatron_scripts/run_llama3.sh`
- `simu_tools/megatron_scripts/run_deepseekv2.sh`
- `simu_tools/megatron_scripts/scripts/run_pretrain_llama3.sh`
- `simu_tools/megatron_scripts/scripts/run_pretrain_deepseekv2.sh`

These launchers carry the retained B200 workflow behavior for:
- CP launch shape and `dp` derivation;
- VPP / VP arguments;
- long sequence length arguments;
- Triton/CUDA environment hardening.
- retained non-overlap launch behavior for the current formal release scope

For single-node fresh repro:
- the default `hostfile` entry `127.0.0.1` is treated as a local launch target
  and no longer requires localhost passwordless SSH;
- launcher wrappers now propagate per-host launch failures back to the caller
  instead of returning `0` after a failed background SSH launch.

### Public B200 system config baseline

B200 system configuration:

- `configs/system/b200_bf16_ceperm.json`

Parameters for regenerating it:

- `tools/b200/run_params/b200_bf16_ceperm_sweep.json`

Notes:

- `tools/b200/build_current_machine_system_config.py` is the public B200
  system-config generation helper:
  - it regenerates compute efficiency with the public B200 shape sweep
  - it runs NCCL communication fitting and fixed-latency calibration by default
  - it then applies the B200 CE/permute supplement
  - because the public B200 sweep includes DeepSeek/MLA FA shapes, the compute
    efficiency step needs a compatible Megatron-LM checkout for Megatron
    `TEDotProductAttention`; use the default
    `simu_tools/megatron_scripts/Megatron-LM` location or pass
    `--megatron-root`
  - by default the supplement is TE-only and refreshes `ce_fusion`,
    `permute_fwd`, and `permute_bwd`; use `--measure-nonfusion-ce` to also
    refresh Megatron nonfusion `ce`

Important:
- the canonical `ceperm` config is produced by the B200 helper as:
  - one-click compute-efficiency generation
  - plus NCCL communication fitting and fixed-latency calibration
  - plus TE-only CE/permute efficiency supplementation by default

## 6. Memory Measurement Contract

Current real memory results use the following contract:

- `real alloc` = maximum over all ranks of `torch.cuda.max_memory_allocated()`
- `real reserved` = maximum over all ranks of `torch.cuda.max_memory_reserved()`
- partial-rank memory logging is invalid for formal comparison

For memory refresh runs:
- use `2` steps;
- use `0` warmup steps;
- for the same topology, if only `mbc` changes, one representative real-memory
  run may be reused.

The parsing and defaults are implemented in:
- `tools/b200/run_megatron_perf_real_pipeline.py`

## 7. CP / VPP Scope Notes

### CP

CP is in **Preview** in the current simulator. The v1.2 B200 CP validation covers:
- dense models;
- `cp_comm_type=a2a`;
- long-sequence cases (`32k`, `128k`).

`DeepSeekV2 MLA + CP a2a` is not supported by the current TE runtime.
`DeepSeekV2 MLA + CP p2p` is exploratory only and not part of formal
`perf vs real` results.

### VPP

The v1.2 preview used sync VPP for the real/perf comparison. Reproduce that
row with the v1.2 SimuMax checkout. The sync-VPP config in
the [historical benchmark directory](../../tools/b200/run_params/historical)
is a fixture for the historical case definitions and compatibility tests.
SimuMax v1.3 models VPP with asynchronous PP and Mooncake.
See the [current strategy guide](../strategy.md#async-pipeline-communication)
for configuration and scheduling limits.

## 8. B200 FA Efficiency Note

For B200 attention-efficiency refresh, do not treat FlashAttention as a generic
standalone wall-time microbenchmark.

Current B200 note:

- retained B200 real training uses TransformerEngine-backed attention paths
- MLA-sensitive model families make the "measure the actual TE path" requirement
  more important than on older dense-only sweeps
- the public FA benchmark path therefore uses the restored
  `simu_tools/efficency_test/test_fa_efficiency.py` workflow with
  `FA_TIMING_MODE=trace_kernel`
- CE/attention efficiency refresh for the retained B200 path therefore follows
  the actual TE runtime route used by training, instead of assuming a generic
  raw-FA wall-time proxy is good enough

Why this matters:

- the old host wall-time FA microbenchmark is too easy to skew with launcher
  overhead and does not necessarily match the retained B200 training kernel path
- the current B200 FA workflow was adjusted so the measured efficiency follows
  the actual TE-side path used by retained training cases, instead of a looser
  "raw FA only" approximation
- this is especially important for MLA-sensitive B200 cases, where "measure a
  generic FA kernel" is weaker than "measure the TE attention path we actually
  train with"

For the shared/public path, prefer the default TE-oriented route in
`test_fa_efficiency.py` unless you are explicitly debugging another backend.

## 9. Recommended Setup Procedure

From the repository root of the v1.2 checkout, run:

```bash
bash simu_tools/megatron_scripts/scripts/setup_b200_real_env.sh
```

That script:
- prints the installed runtime versions for comparison with the benchmark environment;
- clones/checks out Megatron-LM at the retained commit;
- applies the B200 memory-logging patch by default;
- optionally applies the fake-PP warmup patch;
- prints the next canonical launcher commands.

## 10. Canonical Result Entry

Canonical formal summary:
- `docs/b200/b200_release_v1.2_summary.md`
