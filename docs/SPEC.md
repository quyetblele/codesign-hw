# System Specification — CPU–GPU AI Inference Scheduler (`edge-ai-scheduler`)

**Status:** Living Source of Truth  
**Scope:** Core runtime, scheduling policies, ONNX backends, telemetry, workload replay, offline reporting, and cross-platform compatibility (x86_64 Linux/WSL2 + Jetson Nano / Python == 3.8.0).
**Related docs:** [Architecture Guide](ARCHITECTURE.md) · [Learning Path](LEARNING_PATH.md) · [User Guide](USER_GUIDE.md) · [Feature Spec Template](specs/_TEMPLATE.md)

---

## 1. Purpose, Scope & Non-Goals

### 1.1 Objective
Orchestrate concurrent AI inference jobs across heterogeneous CPU and GPU resources using Operating Systems primitives (threads, producer–consumer queues, synchronization, message passing, single-owner lifecycle state, telemetry, and graceful shutdown) to evaluate latency, throughput, queue behavior, and resource utilization.

### 1.2 Supported Scope
- **Core Pipeline (MVP):** Pretrained ONNX models (`mobilenetv2`, `resnet50`) on `CPUExecutionProvider` and `CUDAExecutionProvider`; incoming/CPU/GPU queues; `cpu-only`, `gpu-only`, `round-robin`, and `resource-aware` schedulers; background `ResourceMonitor`; streaming `MetricsCollector`; deterministic workload generator & manifest replay; graceful shutdown; T11 isolated profiling; offline Markdown/PNG reporting.
- **Opt-In Extensions (Implemented):**
  - Multi-worker GPU backend pool (`--gpu-workers > 1`) with per-worker telemetry and capacity-aware ETA.
  - Bounded same-model GPU batching (`--gpu-batch-size > 1`, `--gpu-batch-wait-ms`) with dedicated singleton and batch ONNX sessions.
  - Parallel CPU preprocessing per GPU worker (`--gpu-preprocess-workers > 1`, requires batching).
  - Batch-aware `resource-aware` scheduling (`--batch-service-profile`).
  - Per-model queue depth/oldest-age telemetry and queue-aware adaptive batch wait (`--adaptive-gpu-batch-wait`).
  - Python 3.8 & Jetson Nano / Tegra sysfs GPU load telemetry fallback.

### 1.3 Non-Goals (Out of Scope)
- Training new models, writing custom CUDA kernels/drivers/DL frameworks, or building a GUI.
- Automatic job retries (omitted to keep terminal accounting and duplicate prevention unambiguous).
- Hard real-time / deterministic SLA guarantees (configured `gpu-batch-wait-ms` is a bounded collection target, not a hard deadline).
- Cross-device reuse of service-time calibration profiles without recalibration.

---

## 2. Team Ownership & Architecture Boundaries

Divide work by package track so teammates can build and test in parallel against frozen contracts in `src/edge_scheduler/core/`:

| Track / Package | Owner Role | Owns | Forbidden Responsibilities |
|---|---|---|---|
| `src/edge_scheduler/core/` | **Shared (2-reviewer approval)** | `Job`, `Device`, `JobStatus`, `WorkerState`, `ResourceSnapshot`, `JobEvent`, `WorkerMessage`, Protocols, boundary validators | Importing `runtime/`, `inference/`, or `monitoring/` at runtime; threads; file I/O; ONNX calls |
| `src/edge_scheduler/runtime/` | **Track A — Orchestration & Scheduling** | `JobQueues`, `ModelBatchQueue`, `Controller`, `WorkerLoop`, `Schedulers`, `ResourceAwareScheduler`, `AdaptiveBatchWaitPolicy`, `ServiceTimeProfile`, `MetricsCollector`, `LiveDisplay`, `ShutdownController`, `Phase` | Model-specific preprocessing, direct ONNX session creation, hardware probing |
| `src/edge_scheduler/inference/` | **Track B — Inference & Hardware** | `OnnxBackend`, `CPUBackend`, `GPUBackend`, `preprocess`, `model_registry`, `precision`, `verification`, T11 `profiling` | Mutating `Job` state, owning queues, selecting CPU vs GPU, silently falling back GPU → CPU |
| `src/edge_scheduler/monitoring/` | **Track B/C — Telemetry** | `SystemProbe`, `GPUProbe` (NVML + Tegra sysfs), `ResourceMonitor`, `ResourceCSVLogger`, `WorkerRegistry` | Choosing scheduling policy, mutating `Job` lifecycle, fabricating `0` for unavailable metrics |
| `src/edge_scheduler/workload/`, `reporting.py`, `scripts/` | **Track C — Benchmarks & Reporting** | Seeded workload generation, manifests, replay, paired benchmark harnesses, independent raw-log audits, offline plots/reports | Importing live runtime objects into `reporting.py`; modifying historical run artifacts |
| `src/edge_scheduler/main.py`, `cli.py`, `artifacts.py` | **Shared Composition Root** | CLI validation, profile/environment verification, pipeline assembly, run directory lifecycle | Being imported by lower-level packages (`core/`, `runtime/`, `inference/`, `monitoring/`) |

### Dependency Rules
1. `core/` stays runtime-independent of all other subpackages (`TYPE_CHECKING`-only imports are acceptable only when unavoidable; prefer core-local protocols).
2. `monitoring/` depends only on `core/` and probe libraries (`psutil`, optional `pynvml`, Tegra sysfs).
3. `inference/` core backend modules depend only on `core/` and `onnxruntime`/`numpy`/`PIL` (standalone CLI `inference/profiling.py` may reuse shared `artifacts`, `runtime/phase.py`, `runtime/run_results.py`, and `monitoring/monitoring_models.py`).
4. Lower-level modules must never import `main.py`.
5. `reporting.py` reads saved disk artifacts only and must never depend on live `Controller`/`ResourceMonitor` instances.

---

## 3. Frozen Contracts & Schemas

The executable contracts live in [`src/edge_scheduler/core/`](../src/edge_scheduler/core/). Any breaking signature or semantic change requires a reviewed feature spec ([`docs/specs/_TEMPLATE.md`](specs/_TEMPLATE.md)) before implementation.

### 3.1 Core Data & Lifecycle Contract
- **Canonical Identifiers:**
  - `model_id`: `"mobilenetv2"` or `"resnet50"` (never raw `.onnx` filenames).
  - `device`: `Device.CPU` (`"cpu"`) or `Device.GPU` (`"gpu"`).
  - `input_ref`: non-empty, project-root-relative path (resolved symlink path must remain inside `--root`).
- **Job Lifecycle State Machine:**
  - Normal flow: `CREATED → WAITING → SCHEDULED → RUNNING → COMPLETED`.
  - Failure flow: any non-terminal state → `FAILED` (must include non-empty `error`).
  - Terminal states (`COMPLETED`, `FAILED`) are immutable.
- **Single-Owner Mutation Rule:** `Controller` is the sole authoritative owner of `Job` state transitions. `WorkerLoop` executes inference and emits `WorkerMessage(STARTED | COMPLETED | FAILED)`; `InferenceBackend` never receives or mutates `Job`.
- **Reconciliation Invariant:** On normal completion, `accepted_jobs == completed_jobs + failed_jobs`, with zero unfinished jobs and exactly one terminal outcome per `job_id`.
- **Timebase:** All intra-run timestamps and durations use `time.monotonic()` in seconds (`jobs.csv` stores seconds; `summary.json` reports latency statistics in milliseconds). Wall-clock UTC ISO-8601 is used only for run IDs and metadata.

### 3.2 Stable Public Import Surface
Callers, tests, and scripts rely on these stable entry points and must not be broken without a deprecation plan:
- `edge_scheduler` (`__init__.py`): exports `Device`, `Job`, `JobStatus`, `ResourceSnapshot`, `WorkerState`, `Scheduler`, `EventKind`, `JobEvent`, `WorkerMessage`, `InferenceBackend`, `ResourceMonitor`, `ResourceSampleSink`, `MetricsCollector`, `ControllerPort`.
- `edge_scheduler.runtime.schedulers`: exports `CpuOnlyScheduler`, `GpuOnlyScheduler`, `RoundRobinScheduler`, plus re-exports `ResourceAwareScheduler`, `ServiceTimeProfile`, and `BatchServiceTimeProfile`.
- Console entry points (`pyproject.toml`): `edge-scheduler`, `edge-scheduler-profile`, `edge-scheduler-report`.

### 3.3 Run Artifact Contracts (`schema_version = 2`)
Each run writes to a new UTC directory `<output_dir>/YYYYMMDDTHHMMSSZ_<uuid8>/` (never overwrites prior runs) and updates `latest.json` atomically:
- **Pipeline run (`run_type = "pipeline"`):**
  - `config.json` — CLI args, `prepared_devices`, `schema_version`, `memory_unit="MB"`, `cuda_tf32`, `cuda_cudnn_conv_algo_search`, `packages`, Python/platform metadata.
  - `events.jsonl` — append-only `JobEvent` stream (`ACCEPTED`, `DISPATCHED`, `STARTED`, `COMPLETED`, `FAILED`).
  - `jobs.csv` — one row per terminal job (device, status, monotonic timestamps, waiting/execution/latency, scheduler overhead, `batch_size`, `batch_collect_wait_s`, top-1 class, error).
  - `resources.csv` — periodic samples (CPU%, RAM, RSS, VRAM, GPU%, `workers_json`, `queue_lengths_json`, `model_queue_stats_json`, `phase`, `errors_json`).
  - `summary.json` — reconciliation counts, device distribution, mean/P50/P95/P99 (ms), throughput, resource summary, diagnostics, and `unfinished_job_ids` on timeout checkpoint.
  - `profiles/` — optional ORT traces when `--profile` is enabled.
- **Profiling run (`run_type = "profiling"`):**
  - `config.json`, `measurements.csv`, `resources.csv`, `profile_summary.csv`, `profile.json`, `summary.json`, and per-trial isolated subprocess logs under `trials/<model>_<device>_<repeat>/`.
- **Memory Unit Convention:** Schema v2 uses **decimal MB** (`1 MB = 1,000,000 bytes`, `1 GB = 1,000 MB`). Legacy schema v1 artifacts without `memory_unit` are interpreted as binary **MiB** (`1,048,576 bytes`) by `reporting.py`; never relabel historical MiB data as MB.

---

## 4. Non-Negotiable System Invariants

Every PR and code agent change must satisfy these invariants (`INV-1`..`INV-7`):

- **`INV-1` — No Silent GPU → CPU Fallback:** When GPU execution is required (`gpu-only`, `round-robin`, `resource-aware`, or `T06_TEST_GPU=1`), CUDA initialization or execution failure must fail explicitly. Never silently fall back to `CPUExecutionProvider` or skip GPU acceptance tests.
- **`INV-2` — No Fabricated Telemetry:** Missing hardware metrics (e.g., WSL GPU utilization or Tegra unified-memory VRAM) must remain `None` (empty CSV cell) with an explicit reason in `errors_json`, never `0`. Missing NVML/sysfs telemetry must never mark an inference backend unhealthy.
- **`INV-3` — Strict Precision & Calibration Integrity:**
  - Default CUDA settings: `use_tf32=False`, `cudnn_conv_algo_search="EXHAUSTIVE"`, CPU/GPU parity check `rtol=1e-4, atol=1e-4` (do not relax).
  - `--cuda-tf32` is a separate performance mode; never mix TF32-on and TF32-off measurements.
  - `ServiceTimeProfile` and `BatchServiceTimeProfile` must reject failed/incomplete runs, non-finite/non-positive times, ORT-traced profiles (`--verify-cuda`), mismatched `cuda_tf32`, mismatched cuDNN algo search, mismatched runtime packages, or mismatched GPU worker/preprocess/batch/hardware metadata.
- **`INV-4` — Non-Blocking Snapshots & Bounded Durable Logging:**
  - `ResourceMonitor.snapshot()` never performs hardware probing or disk I/O.
  - `MetricsCollector` uses bounded producer backpressure (250 ms wait) and `fsync` on flush/close; sustained queue overflow or disk sync failures must surface explicitly and mark the run failed rather than hanging or silently dropping events.
- **`INV-5` — Fail-Safe Scheduling Telemetry:** When per-worker telemetry is missing, stale, or reports a worker unavailable, `ResourceAwareScheduler` must never invent idle capacity.
- **`INV-6` — Safe Defaults & Opt-In Complexity:** Preserve defaults: `gpu_batch_size=1`, `gpu_workers=1`, `gpu_preprocess_workers=1`, `gpu_batch_wait_ms=1.0`, `adaptive_gpu_batch_wait=False`, `cuda_tf32=False`, preprocessing cache disabled, and only prepare devices required by the chosen scheduler.
- **`INV-7` — Path Containment & Asset Separation:** `input_ref` must resolve strictly inside `--root`. Model weights (`models/*.onnx`) and datasets stay outside the built Python wheel and are located via `--root` or `EDGE_SCHEDULER_ROOT`.

---

## 5. Target Environments & Compatibility Matrix

All source code in `src/` and `tests/` is locked to **Python `==3.8.0`** (`requires-python = "==3.8.0"`, `from __future__ import annotations`, Ruff `target-version = "py38"`).

| Environment | Python | ONNX Runtime / Telemetry | Requirements File | Notes |
|---|---|---|---|---|
| **x86_64 Linux / WSL2 + NVIDIA GPU** (dev/laptop) | `3.8.0` | `onnxruntime-gpu==1.16.3` + `nvidia-ml-py==12.535.161` (`pynvml`) | `requirements.txt` or editable `.[gpu,dev]` | Never install both `onnxruntime` and `onnxruntime-gpu` in one venv. Map `CUDA_VISIBLE_DEVICES` with `--gpu-uuid` or pass `--no-gpu-telemetry`. |
| **x86_64 CPU-only** (dev/laptop) | `3.8.0` | `onnxruntime==1.16.3` (`CPUExecutionProvider`) | `pip install -e ".[cpu,dev]"` | Supports `cpu-only` pipeline, CPU profiling (`DEVICE=cpu`), and full CPU-safe unit suite. |
| **Jetson Nano (JetPack 4.6.x / Ubuntu 18.04 / CUDA 10.2 / Maxwell `sm_53`)** | `3.8.0` (isolated venv) | `onnxruntime-gpu 1.10.0` (`cp38` aarch64 wheel, `--no-deps`); Tegra sysfs GPU load (`/sys/devices/gpu.0/load`) | `requirements-jetson.txt` | Never replace system Python; never install generic PyPI CUDA 12 wheels or `nvidia-ml-py`. Pass `--no-deps` to preserve pinned NumPy. |

---

## 6. Metrics & Benchmark Protocol

### 6.1 Canonical Metric Definitions
- **Dispatch wait:** `dispatch_time - arrival_time`
- **Device queue wait:** `start_time - dispatch_time`
- **Total queue wait:** `start_time - arrival_time`
- **Execution time:** `finish_time - start_time` (includes image load, T03 preprocessing, host/device transfer, synchronous ONNX run, and output validation; excludes prepare/warmup)
- **End-to-end latency:** `finish_time - arrival_time`
- **P50 / P95 / P99 latency:** Computed over **completed (successful)** jobs only; `failure_rate = failed_jobs / accepted_jobs` is reported separately.
- **Throughput:** `completed_jobs / (last_terminal_time - first_arrival_time)` (denominator includes terminal failed jobs).
- **Scheduler overhead:** Measured strictly around snapshot read + `choose_device()` + enqueue (excludes event logging and is distinct from dispatch wait).

### 6.2 Fair Comparison Rules
1. Replay the **exact same versioned manifest** (`WorkloadManifest`) across all compared policies.
2. Lock hardware, software packages, input assets, warmup count, thread count, and precision mode across the entire comparison.
3. Run at least **3 repeats** (5+ for high-variance workloads) with rotated/seeded policy ordering.
4. Report run-level medians and min–max ranges; do not claim statistical significance or cross-device generalization without formal proof.
5. Audit raw logs (`accepted == completed + failed`, zero dropped events/samples, manifest hash match) before citing results in reports.

---

## 7. Team Workflow & Definition of Done (DoD)

### 7.1 Collaboration Rules
1. **Spec before code:** For any new feature, hardware port, CLI flag, or `core/` change, create a short spec from [`docs/specs/_TEMPLATE.md`](specs/_TEMPLATE.md) and get review first.
2. **One concern per PR:** Do not mix structural refactoring with scheduler behavior changes or performance tuning.
3. **Protect historical evidence:** Do not delete or rewrite accepted reports in `reports/` or force-add raw `logs/` into Git. Never use `git add .`.
4. **No unverified claims:** Only check off checklist items or update status metrics after running the actual verification commands.

### 7.2 Mandatory Pre-Merge Verification Gate
Run from the repository root:

```bash
# 1. CPU-safe unit & integration suite (required on every PR)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v

# 2. Real GPU/NVML acceptance suite (required when touching inference/, monitoring/, or GPU runtime)
T06_TEST_GPU=1 T08_TEST_GPU=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v

# 3. Bytecode, dependency consistency, lint, and diff hygiene
.venv/bin/python -m compileall -q src scripts tests
.venv/bin/python -m pip check
.venv/bin/python -m ruff check src
git diff --check
```

---

## 8. Open Engineering Decisions
- **Jetson Nano ORT `1.10.0` validation:** Validate the Jetson Nano `onnxruntime-gpu 1.10.0` (`cp38`, CUDA 10.2 / `sm_53`) deployment on Python `3.8.0` and collect hardware-specific calibration/benchmark evidence.
- **Real application arrival trace:** Validate opt-in `--adaptive-gpu-batch-wait` against a recorded target-application trace before considering making it a default.
- **Dataset redistribution rights:** Keep the local Caltech-101 sample out of Git/submission archives until redistribution rights are confirmed; prefer licensed datasets with attribution.
- **Future extensions (separate specs required):** TensorRT execution provider, deadline/priority scheduling, GPU-resident preprocessing with H2D/D2H accounting, CUPTI kernel-level profiling, sustained power/thermal characterization.
