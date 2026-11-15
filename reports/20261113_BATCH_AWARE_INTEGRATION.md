# Batch-aware Resource-aware Scheduler Integration
**Date:** 2026-11-13  
**Status:** Functional integration PASS; preliminary real-GPU comparisons completed; final repeated benchmark remains open.  
**Hardware:** NVIDIA GeForce RTX 5060 Laptop GPU  
**Runtime:** ONNX Runtime 1.23.2, CUDAExecutionProvider  
**Branch:** `feature/t14-precision-baseline`  
**Repository state:** Local working-tree changes only. No commit, push or merge.

## 1. Objective

Integrate the existing T13 Resource-aware Scheduler with the T21 GPU Worker Pool and T23/T24/T25 GPU batching path without replacing the existing Controller, Job lifecycle, CPU/GPU backends or batch collector.

The scheduler must compare CPU singleton execution against calibrated GPU batch execution. It must not divide a measured batch duration by the batch size and treat that value as an individual Job's completion latency.

## 2. Implementation

### 2.1 Calibrated batch service-time profile

Added:

- `scripts/build_batch_service_profile.py`
- `logs/profiles/t27_batch_service_profile.json`
- `BatchServiceTimeProfile` in `src/edge_scheduler/runtime/schedulers.py`

The profile builder reads the five repeated homogeneous T27 runs for each model. It validates run status, 24/24 Job accounting, model identity, CUDA device assignment, batch size, precision settings, runtime packages and GPU identity before writing a profile.

| Model | Batch size | Full-batch observations | Median batch wall time |
|---|---:|---:|---:|
| MobileNetV2 | 8 | 15 | 30.09 ms |
| ResNet50 | 8 | 15 | 44.20 ms |

The measured duration is the shared STARTED-to-COMPLETED wall time for a full batch. It includes parallel preprocessing, transfer, inference and validation. It excludes batch collection wait. It must not be divided by eight when estimating the completion latency of a Job in that batch.

Calibration configuration:

- GPU workers: 1
- GPU batch size: 8
- CPU preprocessing workers: 4
- Calibration batch wait: 4 ms
- TF32: disabled
- cuDNN algorithm search: EXHAUSTIVE

The CLI validates the batch profile against runtime package versions, precision settings, GPU worker count, preprocessing worker count, batch size and selected GPU identity. This profile is therefore not a portable profile for another GPU or configuration.

### 2.2 Scheduler integration

Extended `ResourceAwareScheduler` with optional batch-profile support.

The GPU estimate now distinguishes:

- A full batch: measured model-specific batch service time.
- A partial collection: bounded collection wait plus sequential singleton service times.
- A batch already being collected: current collection count and remaining wait.
- A batch already executing: remaining service time based on its actual batch size.
- Queued compatible Jobs: same-model grouping consistent with the existing ModelBatchQueue behavior.

The scheduler also uses the known arrival offsets in replay manifests to estimate per-model arrival intervals. For unscheduled live Jobs it can use observed arrival timestamps. Simultaneous zero-offset manifest bursts are not misinterpreted as a continuous stream.

### 2.3 Queue and worker telemetry

Added or connected:

- Per-worker collecting model, collection start time and collected Job count.
- Running batch size in worker state.
- A collection-progress callback from ModelBatchQueue to Controller/MonitoredBackend.
- Incoming pending Jobs in the scheduler queue snapshot for one-step lookahead.
- T28 per-model queue depth and oldest-job age in ResourceSnapshot and scheduler decision logs.

The T28 queue telemetry is retained as decision-audit evidence. The current implementation does not yet use it to enable an adaptive per-model wait policy.

### 2.4 CLI

Added `--batch-service-profile`.

Example:

```bash
PYTHONPATH=src .venv/bin/python -m edge_scheduler.main \
  --scheduler resource-aware \
  --service-profile logs/profiling/20261112T131955Z_d108e3aa/profile.json \
  --batch-service-profile logs/profiles/t27_batch_service_profile.json \
  --gpu-workers 1 \
  --gpu-batch-size 8 \
  --gpu-batch-wait-ms 1 \
  --gpu-preprocess-workers 4 \
  --manifest logs/workloads/t23_saturated_192.json \
  --output-dir logs/t29_resource_aware_batch_saturated_r2 \
  --warmup 5 \
  --monitor-interval 0.05 \
  --max-sample-age 1 \
  --timeout 180 \
  --shutdown-timeout 180 \
  --require-gpu-metrics
```

Batch-aware Resource-aware scheduling is opt-in and requires a matching calibrated profile. The existing batch-size-1 path remains the default.

## 3. Functional validation

### 3.1 Mixed 48-Job real-GPU smoke test

Run: `logs/t29_resource_aware_batch_smoke_r5/20261113T151839Z_6938a9bf/`

- Accepted: 48
- Completed: 48
- Failed: 0
- Unfinished: 0
- GPU-assigned: 41
- CPU-assigned: 7
- CUDAExecutionProvider and CPUExecutionProvider verified.

This is a functional smoke test, not a repeated performance acceptance benchmark.

### 3.2 Saturated 192-Job real-GPU test

Run: `logs/t29_resource_aware_batch_saturated_r2/20261113T151126Z_850cc8ba/`

- Accepted: 192
- Completed: 192
- Failed: 0
- Unfinished: 0
- GPU-assigned: 150
- CPU-assigned: 42
- 144 Jobs completed in full batch-8 executions.
- 6 GPU singleton Jobs and 42 CPU singleton Jobs.

The run completed with full Job accounting and retained scheduler decisions, per-Job events and resource telemetry.

## 4. Preliminary same-manifest comparison

All four runs below used the same 192-Job saturated manifest, one GPU worker and batch size 8 where batching was enabled. Each row is a single diagnostic run, not a repeated benchmark result.

| Policy | Throughput (Jobs/s) | P50 latency (ms) | P95 latency (ms) | P99 latency (ms) |
|---|---:|---:|---:|---:|
| Round Robin + GPU batch 8 | 110.82 | 592.75 | 1,583.53 | 1,692.70 |
| Resource-aware, batch 1 | 117.76 | 737.29 | 1,489.47 | 1,591.68 |
| Resource-aware, batch 8 | 166.50 | 599.45 | 978.89 | 1,065.17 |
| GPU-only, batch 8 | 219.61 | 514.09 | 821.48 | 854.01 |

Interpretation:

1. In this diagnostic run, batch-aware Resource-aware scheduling improved throughput by about 50% and reduced P95 latency by about 38% compared with Round Robin + batching.
2. Compared with Resource-aware batch 1, batch-aware scheduling improved throughput by about 41% and reduced P95 latency by about 34%.
3. GPU-only batch 8 remained the fastest policy on this saturated workload. Resource-aware batch 8 was about 24% lower in throughput and had about 19% higher P95 latency than GPU-only.
4. This is a real trade-off, not a universal win. The current ETA-based scheduler sends some MobileNetV2 work to CPU when its estimated per-Job completion time is lower there. That can reduce GPU batch formation and aggregate throughput under a saturated stream.

Do not use this single-run table as a final statistical conclusion. The next benchmark must repeat every policy under identical manifests and conditions, then compare run-level medians and variability.

## 5. Test and static validation

Latest full repository validation:

- 219 tests run.
- 216 passed.
- 3 skipped because optional real-GPU integration test flags were not enabled in the unit-suite invocation.
- Separate real-GPU smoke runs completed 48/48 and 192/192 Jobs.
- `compileall`: PASS.
- `pip check`: no broken requirements.
- `git diff --check`: PASS.

New focused coverage is in `tests/test_t29_batch_aware.py`, including batch profile validation, full/partial batch ETA, pending arrivals, in-progress collection, running batch duration, T28 queue telemetry, CLI validation and worker-state transitions.

## 6. Limitations and remaining work

1. The current calibrated batch profile supports one GPU worker, batch size 8 and four preprocessing workers only. Do not reuse it for two GPU workers or a different preprocessing configuration.
2. The batch-aware scheduler has only preliminary single-run comparisons. It is not yet accepted as the final scheduling policy.
3. Run a paired 3–5 repeat benchmark for CPU-only, GPU-only batch 1/8, Round Robin, Resource-aware batch 1 and Resource-aware batch 8 across low, medium, high, burst and saturated workloads.
4. Calibrate and test two GPU workers with batching (including the T24 two-worker/two-preprocessing-thread configuration) before claiming multi-worker batch-aware scheduling.
5. Analyze the saturated-workload gap versus GPU-only. Only add a throughput-weighted objective or batch-reservation policy if repeated results show it is justified.
6. Evaluate adaptive per-model batch wait using T28 queue depth, oldest-job age and measured per-model arrival intervals, with an explicit latency budget.
7. Complete the final academic report, figures, reproducibility instructions and demo only after the repeated benchmark is accepted.

## 7. Repository safety

The active worktree remains on `feature/t14-precision-baseline`. Existing local modifications and untracked artifacts from T14–T28 were preserved. No files were staged, committed, pushed or merged.
