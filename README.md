# CPU–GPU AI Inference Scheduling for Edge AI

**Design and implementation of a CPU–GPU AI inference scheduling and resource-aware orchestration system for Edge AI (`edge-ai-scheduler`).**

## Problem Statement

An Edge AI system receives concurrent AI inference jobs, each of which can execute on either CPU or GPU. Routing every job to the GPU can saturate the GPU queue while the CPU stays idle, whereas naive offloading to the CPU can increase latency because inference time and data-transfer/preprocessing costs differ substantially across devices and models.

This project investigates CPU–GPU job scheduling to use heterogeneous resources more effectively. The focus is on **scheduling and resource management**, applying Operating Systems concepts including threads, producer–consumer queues, IPC/message passing, synchronization, single-owner job lifecycle management, telemetry, and graceful shutdown.

## Objectives

- Build a complete inference pipeline: job generation/replay → admission → scheduling → execution → metrics & resource telemetry → offline reporting.
- Run at least two pretrained ONNX models with distinct compute profiles (`mobilenetv2` and `resnet50`) on both CPU and GPU without silent GPU→CPU fallback.
- Compare four scheduling policies: `cpu-only`, `gpu-only`, `round-robin`, and `resource-aware`.
- Evaluate `low`, `medium`, `high`, `burst`, and `saturated` workloads using identical replayed manifests.
- Measure latency (mean/P50/P95/P99), throughput, queue waiting times, resource usage, scheduler overhead, and failure rate.
- Analyze when concurrent CPU/GPU execution improves performance and when it does not.

## System Architecture

The repository integrates the frozen `core/` contracts (T04), CPU/GPU ONNX backends (T06), thread-safe queues and single-owner `Controller` (T05/T07/T14), four scheduling policies (T07/T12/T13), background `ResourceMonitor` (T08), streaming `MetricsCollector` (T10), isolated T11 profiling, deterministic workload replay (T09), and offline reporting. Milestones T21–T33 add optional multi-worker GPU pools, bounded same-model GPU batching, parallel preprocessing, per-model queue telemetry, batch-aware `resource-aware` scheduling, opt-in adaptive batch collection wait, and Python 3.8 / Jetson Nano Tegra sysfs compatibility.

Benchmark conclusions are drawn strictly from repeated replay/audit runs—never from smoke tests.

```mermaid
flowchart TD
    G["Job Generator / Replay"] --> I["Incoming Queue"]
    I --> S["Scheduler / Controller"]
    S --> CQ["CPU Queue"]
    S --> GQ["GPU Queue"]
    CQ --> CW["CPU Worker"]
    GQ --> GW["GPU Worker(s)"]
    CW --> MC["Metrics Collector"]
    GW --> MC
    RM["Resource Monitor"] --> S
    RM --> MC
```

| Component | Responsibility |
|---|---|
| Job Generator / Replay | Generates or replays deterministic workload manifests |
| Incoming Queue | Holds admitted jobs awaiting dispatch |
| Scheduler / Controller | Selects target device, owns authoritative `Job` state, manages workers and graceful shutdown |
| CPU Queue / GPU Queue | Holds queued jobs per device (with bounded same-model batch collection on GPU) |
| CPU Worker / GPU Worker | Executes ONNX inference via dedicated sessions and emits `WorkerMessage` events |
| Resource Monitor | Samples CPU/RAM/RSS/GPU telemetry and exposes non-blocking `ResourceSnapshot` |
| Metrics Collector | Validates lifecycle events, streams `events.jsonl`/`jobs.csv`, and aggregates metrics |

See [docs/SPEC.md](docs/SPEC.md) for frozen contracts and invariants, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module responsibilities and dependency rules, and [PLAN.md](PLAN.md) for scope and milestone evidence.

## Scheduling Strategies

| Strategy | Policy |
|---|---|
| `cpu-only` | Dispatches all jobs to CPU (prepares CPU backend only) |
| `gpu-only` | Dispatches all jobs to GPU (prepares GPU backend only) |
| `round-robin` | Alternates jobs between CPU and GPU |
| `resource-aware` | Selects the eligible device with lower projected finish delay using calibrated service-time profiles, worker state, and queue/batch state |

`resource-aware` is the primary research strategy; it is not assumed to outperform every baseline under all workloads.

## Metrics

- **Queue waiting time:** dispatch wait (`dispatch - arrival`), device queue wait (`start - dispatch`), and total wait (`start - arrival`).
- **Execution time & end-to-end latency:** `finish - start` and `finish - arrival` (excluding prepare/warm-up).
- **P50 / P95 / P99 latency & throughput:** percentiles computed over completed jobs only; throughput divides completed jobs by `(last_terminal - first_arrival)`.
- **CPU/GPU job distribution:** assigned and completed counts per device.
- **Resource telemetry:** OS CPU%, RAM available/total/usage%, process RSS/CPU%, GPU VRAM, and GPU utilization when supported (missing metrics stay unavailable, never fabricated as `0`).
- **Scheduler overhead & failure rate:** overhead measured strictly around snapshot read + `choose_device()` + enqueue; failure rate reported separately.

Formal metric definitions and benchmark rules are documented in [docs/SPEC.md](docs/SPEC.md#6-metrics--benchmark-protocol) and [PLAN.md](PLAN.md#8-benchmark-plan).

## Technology Stack & Compatibility

- **Supported Python:** Python `==3.8.0` (`pyproject.toml`, Ruff `target-version = "py38"`).
- **Execution Providers:** ONNX Runtime `CPUExecutionProvider` and `CUDAExecutionProvider`.
- **Historical Benchmark Hardware:** Initial T06 validation ran on Ubuntu/WSL2, Python 3.10.12, ONNX Runtime GPU 1.23.2, and NVIDIA GTX 1650 4 GB. Primary T18–T33 hardware benchmarks ran on NVIDIA GeForce RTX 5060 Laptop GPU (WSL2) with `onnxruntime-gpu 1.23.2` / CUDA 12.8 / cuDNN 9.10.2.21.
- **Current Dependency Pins:** [`requirements.txt`](requirements.txt) pins the Python 3.8.0 x86_64 development/test stack (`onnxruntime-gpu==1.16.3`, `numpy==1.24.4`, `psutil==6.1.1`, `matplotlib==3.7.5`, `nvidia-ml-py==12.535.161`), and [`requirements-jetson.txt`](requirements-jetson.txt) pins dependencies for Jetson Nano (JetPack 4.6.x / Ubuntu 18.04 / CUDA 10.2 / `sm_53`, Python `3.8.0`, ONNX Runtime GPU `1.10.0`, using Tegra sysfs GPU load telemetry instead of NVML).
- **Recalibration Rule:** Never reuse a service-time profile calibrated on one GPU, precision mode, or runtime package stack on another environment without recalibrating.

## Project Scope

### Required Scope (MVP)
- Terminal interface; two pretrained ONNX models (`mobilenetv2`, `resnet50`) and real CPU/GPU backends.
- Incoming/CPU/GPU queues; at least one CPU worker and one GPU worker.
- Four scheduling strategies, `ResourceMonitor`, and `MetricsCollector`.
- Deterministic workload generation and manifest replay across load levels.
- Thread synchronization, error isolation, and graceful shutdown.
- Repeated benchmarks, offline charts/reports, and reproducible demo.

### Optional / Future Extensions
Priority/deadline-aware scheduling, multiple CPU workers, CPU affinity, TensorRT backend, memory/power-aware scheduling, Jetson Nano hardware validation, real-application arrival traces, CUPTI kernel profiling, and CPU/GPU/NPU extension.

Out of scope for the baseline release: training new models, custom CUDA kernels/drivers, hardware design, GUI, and automatic retries.

## Repository Structure

The package uses a `src/` layout. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for reading order, runtime flow, dependency rules, and debugging workflows.

```text
src/edge_scheduler/
├── __init__.py          # Public T04 contract re-exports
├── artifacts.py         # Run directories, latest.json pointers, package metadata
├── cli.py               # CLI arguments and validation
├── main.py              # Composition root and pipeline lifecycle
├── reporting.py         # Offline Markdown/PNG reports from saved run artifacts
├── core/                # Job/Device models, contracts, protocols, validators
├── workload/            # Seeded workload generation, manifests, deadline replay
├── inference/           # ONNX backends, preprocessing, precision, model registry, T11 profiling
├── monitoring/          # psutil/NVML/Tegra probes, ResourceMonitor, async CSV logger, WorkerRegistry
└── runtime/
    ├── adaptive_batching.py
    ├── backend_adapter.py
    ├── controller.py        # Authoritative Job lifecycle, dispatch, graceful shutdown
    ├── live_display.py      # Non-blocking terminal telemetry view
    ├── metrics_collector.py # Streaming events.jsonl/jobs.csv with bounded backpressure & fsync
    ├── phase.py             # Shared thread-safe lifecycle phase
    ├── queues.py            # Incoming/device queues and bounded same-model GPU batching
    ├── resource_aware.py    # CPU/GPU ETA and batch-aware scheduling policy
    ├── run_results.py       # Shared CSV schema and summary statistics
    ├── schedulers.py        # Basic policies and public compatibility re-exports
    ├── service_profiles.py  # Validated singleton and batch service-time profile loaders
    ├── shutdown.py          # Graceful drain/shutdown coordination
    └── worker_loop.py       # Backend execution loop; emits WorkerMessage only
```

Repository-level folders:
- `docs/` — [SPEC.md](docs/SPEC.md), [ARCHITECTURE.md](docs/ARCHITECTURE.md), [LEARNING_PATH.md](docs/LEARNING_PATH.md), [USER_GUIDE.md](docs/USER_GUIDE.md), and `specs/_TEMPLATE.md`.
- `tests/` — milestone-oriented unit, integration, and real-GPU acceptance tests.
- `scripts/` — repeatable benchmark, calibration, diagnostic, and raw-log audit scripts.
- `models/` and `inputs/` — external ONNX model weights and sample input image (excluded from built wheels; locate via `--root` or `EDGE_SCHEDULER_ROOT`).
- `reports/` — T14–T33 acceptance reports and consolidated course report draft.
- `logs/` — local run outputs and benchmark artifacts (ignored for new files by `.gitignore`).

Import implementation via its package path (e.g., `from edge_scheduler.runtime.controller import Controller`); public exports such as `from edge_scheduler import Job, Device` remain supported.

## Setup

### 1. Linux / WSL2 with NVIDIA GPU (x86_64)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e ".[dev]"
nvidia-smi
.venv/bin/python -m pip check
```

> **Important:** Install only **one** ONNX Runtime distribution per virtual environment (`onnxruntime` **or** `onnxruntime-gpu`, never both). You may also use `pip install -e ".[gpu,dev]"` instead of `-r requirements.txt`.

### 2. CPU-Only Environment

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[cpu,dev]"
```

### 3. Jetson Nano (JetPack 4.6.x / Ubuntu 18.04 / CUDA 10.2 / Maxwell `sm_53`)

Create an isolated CPython 3.8.0 virtual environment (never replace system Python):

```bash
python3.8 -m venv .venv
.venv/bin/python -m pip install -r requirements-jetson.txt
.venv/bin/python -m pip install --no-deps /path/to/onnxruntime_gpu-1.10.0-cp38-cp38-linux_aarch64.whl
.venv/bin/python -m pip install --no-deps -e .
```

See [`requirements-jetson.txt`](requirements-jetson.txt) for Jetson Nano installation notes (`onnxruntime-gpu 1.10.0` on CPython `3.8.0`). Do not install `nvidia-*-cu12` or `nvidia-ml-py` on JetPack 4; `GPUProbe` automatically falls back to Tegra sysfs (`/sys/devices/gpu.0/load`) for GPU load.

### CUDA Precision & Calibration Contract

- Default CUDA settings: `use_tf32=False` and `cudnn_conv_algo_search="EXHAUSTIVE"` (`src/edge_scheduler/inference/precision.py`). CPU/GPU parity tolerance is `rtol=1e-4, atol=1e-4` and must not be relaxed.
- `--cuda-tf32` is an explicit separate performance mode; never mix TF32-on and TF32-off measurements.
- `config.json` and T11 `profile.json` persist `cuda_tf32`, cuDNN algorithm search, and all runtime package versions. `ResourceAwareScheduler` rejects legacy, traced (`--verify-cuda`), or mismatched profiles.
- Confirm actual CUDA compute via ORT traces (`--profile` / `--verify-cuda`), not merely from the provider list.

## Running

Run commands from the project root (detailed guide in [docs/USER_GUIDE.md](docs/USER_GUIDE.md)). `Makefile` automatically uses `.venv/bin/python` and sets `PYTHONPATH=$(CURDIR)/src`:

```bash
make run
make run POLICY=gpu-only JOBS=1000 WINDOW=5 UPDATE=0.5
make run POLICY=cpu-only JOBS=100
make profile
make profile DEVICE=cpu RUNS=100 REPEATS=3
make report
make report RUN=logs/pipeline/<run_id>
make report RUN=logs/profiling/<run_id>
make help
```

Pass additional CLI flags through `ARGS`:

```bash
make run JOBS=20 ARGS="--profile --require-gpu-metrics"
make run POLICY=resource-aware JOBS=100 ARGS="--service-profile logs/profiling/<run_id>/profile.json"
make profile RUNS=5 REPEATS=1 ARGS="--verify-cuda --require-gpu-metrics"
PYTHONPATH=src .venv/bin/python -m edge_scheduler.main --help
```

Key runtime behaviors:
- `Controller` prepares only the devices required by the chosen scheduler (`cpu-only` does not load GPU models; `gpu-only` does not load CPU models).
- `--no-gpu-telemetry` disables NVML/Tegra sysfs probing without disabling GPU inference. If `CUDA_VISIBLE_DEVICES` is set, pass `--gpu-uuid` or `--no-gpu-telemetry`.
- Each run writes to a unique UTC directory `logs/pipeline/YYYYMMDDTHHMMSSZ_<uuid8>/` containing `config.json`, `events.jsonl`, `jobs.csv`, `resources.csv`, `summary.json`, and optional `profiles/`.
- `MetricsCollector` streams events asynchronously with bounded backpressure (250 ms) and `fsync` barriers on flush/close.
- Memory fields (`*_mb`) in schema v2 use **decimal MB** (`1 MB = 1,000,000 bytes`); `reporting.py` preserves original MiB units for historical schema v1 runs.
- Exit codes: `0` (pass), `1` (failure or failed jobs/logging), `2` (invalid CLI args), `130` (Ctrl+C after draining accepted jobs).

### T11 Calibration Profiling

`make profile` defaults to 2 models × CPU/GPU × 3 repeats × 100 timed inferences (5 warm-ups, 2 ORT intra-op threads), launching a **fresh isolated subprocess** per `(model, device, repeat)` pair and rotating pair order across repeats. Outputs are written to `logs/profiling/<run_id>/` (`config.json`, `measurements.csv`, `resources.csv`, `profile_summary.csv`, `profile.json`, `summary.json`, and `trials/`).

### Paired Scheduler Benchmarks (T15 / T30)

```bash
# T15 four-policy matrix (48 runs: 4 policies × 4 workloads × 3 repeats)
PYTHONPATH=src .venv/bin/python scripts/t15_benchmark.py \
  --profile logs/profiling/<profiling_run_id>/profile.json \
  --jobs 48 --repeats 3 --warmup 5

# Standalone T06 backend verification & T08 monitor acceptance
.venv/bin/python scripts/T06_worker_test.py --device both --require-gpu --profile
.venv/bin/python scripts/T08_monitor_test.py --workload both --runs 100 --require-gpu-metrics
```

## Testing & Verification

```bash
# CPU-safe suite (unit tests + real CPU backend; real-GPU tests are explicitly skipped)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v

# Real GPU/NVML acceptance suite (fails if CUDA/NVML initialization fails; never skips)
T06_TEST_GPU=1 T08_TEST_GPU=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v

# Static & hygiene checks
.venv/bin/python -m compileall -q src scripts tests
.venv/bin/python -m pip check
.venv/bin/python -m ruff check src
git diff --check
```

Current test suite discovers **263 tests** across 34 test modules (including Python 3.8 and Tegra sysfs probe coverage added on `feature/t33-jetson-python38`).

## Documentation Map

- **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)** — Complete setup, CLI/Makefile usage, troubleshooting, and practical workflows.
- **[docs/SPEC.md](docs/SPEC.md)** — Canonical team specification, contracts, invariants, and Definition of Done.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Code reading order, runtime dataflow, module boundaries, and debugging guide.
- **[docs/LEARNING_PATH.md](docs/LEARNING_PATH.md)** — Guided onboarding sequence for new contributors.
- **[PLAN.md](PLAN.md)** — Project requirements, benchmark design, and milestone checklists (T01–T33).

## Current Status & Evidence

**Status: Technical MVP and T15–T33 extensions complete; Python 3.8 / Jetson compatibility in progress.**

- **T15–T18:** 4-policy paired benchmarks, hardware stability audit (80 runs, 3,840 jobs), NVML/dmon monitoring, and zero-drop event logging.
- **T19–T21:** Stage latency breakdown, multi-image workloads (Oxford-IIIT Pet & local-only Caltech-101), optional GPU worker pool, and capacity-aware `resource-aware` ETA.
- **T22–T28:** Dynamic batching pilot, bounded same-model GPU batching, parallel preprocessing (`--gpu-preprocess-workers`), batch-wait tuning (1 ms fixed default), staggered/homogeneous arrival sweeps, and per-model queue telemetry.
- **T29–T32:** Batch-aware `resource-aware` scheduling and opt-in queue-aware adaptive batch wait. T30–T32 audited **270 benchmark trials**, **20,736 jobs**, and **33,627 resource samples** with zero dropped samples and zero audit errors.
- **T33:** Integrated `resource-aware` + adaptive batch-4 demo on a 48-job mixed burst workload: 48/48 completed, 0 failed, CPU/GPU split 12/36, 163.41 jobs/s throughput, 291.03 ms P95 end-to-end latency on RTX 5060 Laptop GPU / WSL2.

### Acceptance Reports
- [T14 precision acceptance](reports/20261112_T14_PRECISION_ACCEPTANCE.md)
- [T15–T17 acceptance](reports/20261112_T15_T16_T17_ACCEPTANCE.md)
- [T18 hardware audit](reports/20261112_T18_HARDWARE_AUDIT.md)
- [T19 diagnostics](reports/20261112_T19_DIAGNOSTICS_AND_LOGGING.md)
- [T20 multi-image & cache](reports/20261112_T20_MULTI_IMAGE_AND_CACHE.md)
- [T21 Caltech-101](reports/20261112_T21_CALTECH101_MULTI_IMAGE.md) · [T21 GPU worker pool](reports/20261113_T21_GPU_WORKER_POOL.md)
- [T23 bounded batching](reports/20261113_T23_BOUNDED_GPU_BATCHING.md) · [T24 preprocessing](reports/20261113_T24_PREPROCESSING_AND_IO_BINDING.md)
- [T25–T28 wait tuning & queue telemetry](reports/20261113_T28_PER_MODEL_QUEUE_TELEMETRY.md) · [T29 batch-aware integration](reports/20261113_BATCH_AWARE_INTEGRATION.md)
- [T32 adaptive batch-wait acceptance](reports/20261114_T32_ADAPTIVE_BATCHING_ACCEPTANCE.md)
- [T33 integrated demo](reports/20261114_T33_FINAL_DEMO_ACCEPTANCE.md)
- [Consolidated course report draft](reports/FINAL_COURSE_REPORT_DRAFT.md)

### Reproducing the Final T33 Demo
After calibrating local singleton (`make profile`) and batch-4 profiles (`scripts/t31_calibrate_batch4.py`) on your current hardware/environment:

```bash
PYTHONPATH=src .venv/bin/python -m edge_scheduler.main \
  --scheduler resource-aware \
  --service-profile <path/to/t11/profile.json> \
  --batch-service-profile <path/to/batch4_service_profile.json> \
  --gpu-workers 1 --gpu-batch-size 4 --gpu-batch-wait-ms 1 \
  --adaptive-gpu-batch-wait --gpu-preprocess-workers 4 \
  --manifest <path/to/mixed_burst_48_manifest.json> \
  --output-dir logs/t33_final_demo --warmup 5 \
  --monitor-interval 0.05 --max-sample-age 1 \
  --timeout 180 --shutdown-timeout 180 --require-gpu-metrics
```

## Limitations

- Primary benchmarks were collected on an RTX 5060 Laptop GPU (WSL2) and do not generalize to Jetson or other Edge AI platforms without hardware-specific recalibration and validation.
- Efficiency depends on model compute ratio, workload arrival pattern, data-transfer/preprocessing costs, and scheduler estimation accuracy; no single batch wait or scheduling policy is universally optimal across every workload.
- GPU utilization in WSL is best-effort and not an acceptance gate; on Jetson Nano, VRAM is unified memory and reported as `tegra_unified_memory`.
- Adaptive batch wait (`--adaptive-gpu-batch-wait`) remains opt-in pending real-application arrival trace validation and carries no hard real-time guarantees.
- Local Caltech-101 sample images remain local-only pending redistribution rights confirmation.
