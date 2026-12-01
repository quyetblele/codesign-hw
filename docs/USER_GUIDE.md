# User Guide — `edge-ai-scheduler`

This guide explains how to set up environments, run the CPU–GPU scheduling pipeline, calibrate model service times (T11), use advanced modes (`resource-aware`, manifest replay, bounded GPU batching, adaptive batch wait), generate offline reports, and troubleshoot common errors.

---

## 1. Quick Start

Open a Linux/WSL2 terminal at the repository root:

```bash
cd /home/yoo/HDH
```

| Goal | Make Shortcut | Direct Python Entry Point |
|---|---|---|
| Show Make shortcuts | `make help` | — |
| Run live scheduling pipeline | `make run` | `PYTHONPATH=src .venv/bin/python -m edge_scheduler.main --live ...` |
| Calibrate model/device service times (T11) | `make profile` | `PYTHONPATH=src .venv/bin/python -m edge_scheduler.inference.profiling ...` |
| Generate offline Markdown + PNG report | `make report` | `PYTHONPATH=src .venv/bin/python -m edge_scheduler.reporting ...` |
| Run default CPU-safe test suite | `make test` | `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v` |

`Makefile` automatically uses `.venv/bin/python` and sets `PYTHONPATH=$(CURDIR)/src`, so activating `.venv` manually is not required. From another directory, pass `-C`:

```bash
make -C /home/yoo/HDH help
```

---

## 2. Environment Setup

The codebase is locked to **Python `==3.8.0`** (supporting x86_64 Linux/WSL2 dev/laptop environments and Jetson Nano with ONNX Runtime GPU `1.10.0` + Tegra sysfs telemetry).

> **Important:** Install only **one** ONNX Runtime distribution per virtual environment (`onnxruntime` **or** `onnxruntime-gpu`, never both).

### 2.1 Linux / WSL2 with NVIDIA GPU (x86_64)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e ".[dev]"
```

Verify GPU access and dependency consistency:

```bash
nvidia-smi
.venv/bin/python -m pip check
```

### 2.2 CPU-Only Machine (No CUDA)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[cpu,dev]"
```

CPU-only mode supports `make run POLICY=cpu-only`, `make profile DEVICE=cpu`, `make report`, and the full CPU-safe unit test suite (`make test`).

### 2.3 Jetson Nano (JetPack 4.6.x / Ubuntu 18.04 / CUDA 10.2 / `sm_53`)

Create an isolated CPython 3.8.0 virtual environment (never replace system Python):

```bash
python3.8 -m venv .venv
.venv/bin/python -m pip install -r requirements-jetson.txt
.venv/bin/python -m pip install --no-deps /path/to/onnxruntime_gpu-1.10.0-cp38-cp38-linux_aarch64.whl
.venv/bin/python -m pip install --no-deps -e .
```

- Do **not** install `nvidia-ml-py` or `nvidia-*-cu12` wheels on JetPack 4. `GPUProbe` automatically falls back to Tegra sysfs (`/sys/devices/gpu.0/load` or `/sys/devices/platform/gpu.0/load`) for GPU utilization and marks discrete VRAM metrics as `tegra_unified_memory` (never fabricated as `0`).
- Install the Jetson Nano `onnxruntime-gpu 1.10.0` (`cp38` aarch64) wheel with `--no-deps` to preserve the pinned `numpy==1.24.4`.

### 2.4 Model & Sample Assets

By default, the application resolves the project root containing `models/` (`mobilenetv2-12.onnx`, `resnet50-v1-12.onnx`) and `inputs/` (`test.jpg`). When installed as a wheel outside the source tree, pass `--root /path/to/assets` or set `EDGE_SCHEDULER_ROOT`.

---

## 3. Running the Pipeline (`make run` / `edge_scheduler.main`)

### 3.1 Basic Runs & Scheduling Policies

`Controller` **prepares only the devices required by the chosen policy**:
- `cpu-only`: prepares CPU backend only (works without a GPU).
- `gpu-only`: prepares GPU backend only.
- `round-robin` and `resource-aware`: prepare both CPU and GPU backends.

```bash
# Default: round-robin, 1000 jobs, 5s recent window, 1s display refresh
make run

# CPU only (does not initialize GPU)
make run POLICY=cpu-only JOBS=100

# GPU only
make run POLICY=gpu-only JOBS=100

# Quick small batch
make run POLICY=round-robin JOBS=20 WINDOW=5 UPDATE=0.5
```

| Make Variable | `Makefile` Default | Direct CLI Default | Meaning |
|---|---|---|---|
| `POLICY` | `round-robin` | `round-robin` | `cpu-only`, `gpu-only`, `round-robin`, `resource-aware` |
| `JOBS` | `1000` | `20` | Total jobs in workload (ignored when `--manifest` is supplied) |
| `WINDOW` | `5` | `5.0` | Recent completion window in seconds |
| `UPDATE` | `1` | `1.0` | Live display refresh interval in seconds |
| `ARGS` | *(empty)* | — | Extra CLI flags inside quotes |

### 3.2 Running `resource-aware` (Requires Matching T11 Profile)

Step 1 — Generate a clean calibration profile (without `--verify-cuda`):

```bash
make profile RUNS=50 REPEATS=3
```

Step 2 — Pass the generated `profile.json` to `resource-aware`:

```bash
make run POLICY=resource-aware JOBS=100 ARGS="--service-profile logs/profiling/<run_id>/profile.json"
```

> **Calibration Guard:** `resource-aware` rejects profiles created with different `--cuda-tf32` settings, cuDNN algorithm search, runtime package versions, or `--verify-cuda` tracing. Recalibrate whenever hardware or runtime packages change.

### 3.3 Workload Patterns & Deterministic Manifest Replay (T09)

Supported `--workload-pattern` values: `batch` (default), `low`, `medium`, `high`, `burst`, or replay an existing `workload.json` via `--manifest`:

```bash
# Seeded Poisson arrivals (low/medium/high)
make run POLICY=round-robin JOBS=48 ARGS="--workload-pattern high --rate 40 --seed 42"

# Burst arrivals: 8 jobs every 0.12 s
make run POLICY=gpu-only JOBS=48 ARGS="--workload-pattern burst --burst-size 8 --burst-gap 0.12 --seed 42"

# Replay the exact same manifest across policies for fair comparison
make run POLICY=round-robin ARGS="--manifest /path/to/workload.json"
```

### 3.4 Advanced GPU Modes: Worker Pools, Bounded Batching & Adaptive Wait (T21–T32)

All GPU throughput optimizations are **opt-in**; defaults remain `--gpu-workers 1`, `--gpu-batch-size 1`, `--gpu-batch-wait-ms 1`, `--gpu-preprocess-workers 1`, and adaptive wait disabled.

```bash
# GPU-only with max batch 4, 1 ms collection wait, 4 parallel preprocessing threads
make run POLICY=gpu-only JOBS=96 ARGS="--gpu-batch-size 4 --gpu-batch-wait-ms 1 --gpu-preprocess-workers 4"

# Opt-in adaptive batch collection wait (uses per-model arrival EMA + queue depth/age)
make run POLICY=gpu-only JOBS=96 ARGS="--gpu-batch-size 4 --gpu-batch-wait-ms 1 --adaptive-gpu-batch-wait --gpu-preprocess-workers 4"

# Batch-aware resource-aware scheduling (requires matching singleton + batch profiles)
PYTHONPATH=src .venv/bin/python -m edge_scheduler.main \
  --scheduler resource-aware \
  --service-profile /path/to/t11/profile.json \
  --batch-service-profile /path/to/batch4_service_profile.json \
  --gpu-workers 1 --gpu-batch-size 4 --gpu-batch-wait-ms 1 \
  --adaptive-gpu-batch-wait --gpu-preprocess-workers 4 \
  --workload-pattern burst --jobs 48 --burst-size 8 --burst-gap 0.12 --seed 42
```

CLI validation rules:
- `--gpu-batch-size > 1` requires a GPU-enabled scheduler (not `cpu-only`).
- `--adaptive-gpu-batch-wait` requires `--gpu-batch-size >= 2`.
- `--gpu-preprocess-workers > 1` requires `--gpu-batch-size > 1`.
- `--batch-service-profile` is used only with `resource-aware` when `--gpu-batch-size > 1` (and must match `gpu_workers`, `preprocess_workers`, `batch_size`, `cuda_tf32`, runtime packages, and GPU UUID/model).

### 3.5 Complete Pipeline CLI Flag Reference (`ARGS="..."`)

| CLI Flag | Default | Description |
|---|---|---|
| `--models` | `mobilenetv2 resnet50` | Models included in generated workload |
| `--input` | `inputs/test.jpg` | Image path relative to `--root` |
| `--root` | Auto-detected root | Directory containing `models/` and `inputs/` |
| `--output-dir` | `logs/pipeline` | Parent directory for new run folders |
| `--warmup` | `5` | Warm-up inferences per model/device |
| `--threads` | `2` | ORT intra-op threads per CPU session |
| `--monitor-interval` | `0.2` | Hardware telemetry sampling interval (s) |
| `--max-sample-age` | `1.0` | Sample staleness threshold (s) |
| `--timeout` | `60.0` | Workload wait timeout before draining and failing (s) |
| `--shutdown-timeout` | `60.0` | Timeout per drain/shutdown attempt (s) |
| `--device-id` | `0` | CUDA device ordinal |
| `--gpu-workers` | `1` | Independent GPU worker/session count |
| `--gpu-batch-size` | `1` | Max same-model jobs per GPU batch (`1` disables batching) |
| `--gpu-batch-wait-ms` | `1.0` | Max collection wait in milliseconds (`0` disables waiting) |
| `--adaptive-gpu-batch-wait` | Off | Enable queue-aware adaptive batch wait per model |
| `--gpu-preprocess-workers` | `1` | CPU preprocessing threads per GPU worker when batching |
| `--cuda-tf32` | Off (`False`) | Enable reduced-precision TF32 on CUDA (never mix with off mode) |
| `--gpu-index` / `--gpu-uuid` | `0` / Unset | NVML GPU selector (`--gpu-uuid` required with `CUDA_VISIBLE_DEVICES` unless telemetry is disabled) |
| `--no-gpu-telemetry` | Off | Disables NVML and Tegra sysfs; GPU inference stays enabled |
| `--require-gpu-metrics` | Off | Require VRAM readings (conflicts with `--no-gpu-telemetry`) |
| `--profile` | Off | Save ORT traces and verify real CUDA compute (adds overhead; not for speed benchmarks) |
| `--live` | Off (enabled in `make run`) | Live terminal dashboard; automatically uses plain lines when redirected |

### 3.6 Live Display & Graceful Shutdown

- `WINDOW` and `UPDATE` are independent: `Recent` summarizes **successful jobs completed within the rolling window** with sample count `n`; `UPDATE` only controls screen redraw frequency, not `--monitor-interval`. Missing values display as `—`, never `0`.
- **Ctrl+C** stops admitting new jobs, drains accepted jobs, closes backends, and flushes/fsyncs all logs.
- Redirecting output automatically disables ANSI control codes:

```bash
make run JOBS=100 > terminal.log 2>&1
```

### 3.7 Pipeline Artifacts

```text
logs/pipeline/<run_id>/
├── config.json          # CLI args, prepared_devices, precision, package versions, memory_unit="MB"
├── events.jsonl         # Streaming JobEvent log (ACCEPTED, DISPATCHED, STARTED, COMPLETED, FAILED)
├── jobs.csv             # One row per terminal job (monotonic timestamps in s, waits/exec/latency, batch_size, top-1, error)
├── resources.csv        # Periodic CPU/RAM/RSS/VRAM/GPU%, worker states, queue lengths, model_queue_stats_json, errors_json
├── summary.json         # Reconciliation (accepted = completed + failed), P50/P95/P99 (ms), throughput, diagnostics
└── profiles/            # Only created when --profile is enabled
```

---

## 4. Model/Device Calibration Profiling (`make profile` — T11)

### 4.1 Running Profiling

```bash
# Default: 2 models × 2 devices × 100 runs × 3 repeats (12 isolated subprocesses)
make profile

# CPU only (no GPU required)
make profile DEVICE=cpu RUNS=50 REPEATS=3

# GPU only with mandatory VRAM readings
make profile DEVICE=gpu RUNS=100 REPEATS=3 ARGS="--require-gpu-metrics"

# Fast sanity check
make profile RUNS=5 REPEATS=1 ARGS="--warmup 1"
```

| Make Variable | Default | Meaning |
|---|---|---|
| `DEVICE` | `both` | `cpu`, `gpu`, or `both` |
| `RUNS` | `100` | Timed inferences per `(model, device)` per repeat |
| `REPEATS` | `3` | Repeats per pair (each pair/repeat runs in a fresh process with rotated order) |

Additional CLI options via `ARGS`: `--models`, `--warmup`, `--threads`, `--interval`, `--trial-timeout` (default `300` s), `--device-id`, `--cuda-tf32`, `--gpu-index`, `--gpu-uuid`, `--no-gpu-telemetry`, `--require-gpu-metrics`, `--input`, `--root`, `--output-dir`.

### 4.2 Calibration vs. CUDA Compute Verification (`--verify-cuda`)

- For scheduler calibration, run `make profile` **without** `--verify-cuda`.
- To capture ORT traces proving CUDA operator execution (adds timing overhead):

```bash
make profile DEVICE=gpu RUNS=5 REPEATS=1 ARGS="--verify-cuda --require-gpu-metrics"
```

Profiles generated with `--verify-cuda` are rejected by `ServiceTimeProfile.from_file()`; rerun without `--verify-cuda` for calibration.

### 4.3 Profiling Artifacts

```text
logs/profiling/<run_id>/
├── config.json
├── measurements.csv     # Per-inference rows: model, device, repeat, timestamps, execution ms, top-1
├── resources.csv        # Combined resource samples tagged by model/device/repeat/phase
├── profile_summary.csv  # Spreadsheet-ready summary table
├── profile.json         # Calibration file loaded by --service-profile
├── summary.json         # Overall status and per-trial details
└── trials/<model>_<device>_<repeat>/
    ├── config.json
    ├── measurements.csv
    ├── resources.csv
    ├── trial.json
    └── traces/          # Only when --verify-cuda is enabled
```

- Timed duration covers image load, T03 preprocessing, transfer (when needed), synchronous ONNX run, and output validation; prepare/warm-up and CSV writes are excluded.
- Schema v2 uses decimal **MB** (`1 MB = 1,000,000 bytes`). RSS covers the whole process; VRAM covers the whole GPU.

---

## 5. Offline Report Generation (`make report`)

`make report` reads saved run artifacts and generates `report.md` + PNG plots without re-running inference:

```bash
# Report for the latest pipeline or profiling run (via logs/latest.json)
make report

# Report for a specific run directory
make report RUN=logs/pipeline/<run_id>
make report RUN=logs/profiling/<run_id>

# Resolve latest.json inside a custom --output-dir
make report ARGS="--logs-dir logs/demo-profiling"
```

Generated under `<run_id>/report/`:
- **Pipeline:** `report.md` and `figures/` (`queues.png`, `latency.png`, `waiting_execution.png`, `resources.png`).
- **Profiling:** `report.md` and `figures/` (`execution.png`, `memory.png`).

`reporting.py` detects run type from `config.json.run_type` and preserves original memory units (`MB` for schema v2, `MiB` for legacy schema v1 runs).

---

## 6. Run IDs, Inspecting Logs & Running Tests

- **Run ID format:** `YYYYMMDDTHHMMSSZ_<8-char UUID>` (UTC timestamp when directory is created). Existing run folders are never overwritten.
- **Pretty-print JSON in terminal:**

```bash
.venv/bin/python -m json.tool logs/latest.json
.venv/bin/python -m json.tool logs/pipeline/<run_id>/summary.json
```

- **Reading CSV files:** Columns containing nested JSON (`workers_json`, `queue_lengths_json`, `model_queue_stats_json`, `errors_json`) contain commas; always use a proper CSV parser or spreadsheet tool, never `line.split(",")`.
- **Tests and static checks:**

```bash
# CPU-safe suite (unit tests + real CPU backend; GPU integration tests skip)
make test

# Real GPU/NVML acceptance suite (fails if GPU/NVML setup is broken)
T06_TEST_GPU=1 T08_TEST_GPU=1 make test

# Bytecode, dependency, and lint checks
.venv/bin/python -m compileall -q src scripts tests
.venv/bin/python -m pip check
.venv/bin/python -m ruff check src
```

View full CLI help for each tool:

```bash
make run ARGS="--help"
make profile ARGS="--help"
make report ARGS="--help"
```

---

## 7. Troubleshooting

| Symptom / Error | Cause & Fix |
|---|---|
| `POLICY=resource-aware` fails requiring `--service-profile` | Run `make profile` first, then pass `ARGS="--service-profile logs/profiling/<run_id>/profile.json"`. |
| Profile rejected (`cuda_tf32` / packages / hardware mismatch) | Do not reuse profiles across machines, Python/ORT/CUDA stacks, or TF32 modes; rerun `make profile` in the current environment. |
| Profile from `--verify-cuda` rejected | Traced runs include profiler overhead; rerun `make profile` without `--verify-cuda`. |
| `--batch-service-profile` rejected | Requires `POLICY=resource-aware`, `--gpu-batch-size > 1`, and exact match for `--gpu-workers`, `--gpu-preprocess-workers`, `--gpu-batch-size`, precision, packages, and GPU identity. |
| `CUDA_VISIBLE_DEVICES` requires `--gpu-uuid` | Pass `--gpu-uuid <UUID>` so NVML targets the same GPU, or pass `--no-gpu-telemetry`. |
| `--no-gpu-telemetry` conflicts with `--require-gpu-metrics` | Use only one of the two flags. |
| VRAM/GPU% shows `—` or empty CSV cells | Inspect `errors_json` (e.g., WSL GPU util unsupported or Jetson `tegra_unified_memory`); this does not indicate inference failure. |
| `make report` reports missing artifacts | Wait for the run to finish and pass a single `<run_id>` folder in `RUN=...` (not the parent `logs/pipeline` folder or a JSON file). |
| `dropped > 0` or log write errors | Check disk space, permissions, and `summary.json.diagnostics`; do not use runs with dropped logs as benchmark evidence. |
| Exit codes | Python CLI: `0` (success), `1` (runtime/job/log failure), `2` (invalid CLI args), `130` (Ctrl+C). Through `make`, any failing recipe typically exits `2` — always check stderr and `summary.json.status`. |

---

## 8. Recommended Practice Workflows

### 8.1 Machine with CPU + GPU

```bash
make profile RUNS=50 REPEATS=3
make report
make run POLICY=resource-aware JOBS=100 ARGS="--service-profile logs/profiling/<run_id>/profile.json"
make report
```

### 8.2 CPU-Only Machine

```bash
make profile DEVICE=cpu RUNS=20 REPEATS=1
make run POLICY=cpu-only JOBS=20
make report
```

For fair scheduler comparisons, always replay identical manifests with locked environment settings and at least 3 repeats (see `scripts/t15_benchmark.py` and `scripts/t30_batch_aware_benchmark.py`).

Related documentation: [README](../README.md) · [System Spec](SPEC.md) · [Architecture](ARCHITECTURE.md) · [Learning Path](LEARNING_PATH.md) · [Plan](../PLAN.md)
