# T21 — Independent GPU session concurrency probe

**Date:** 2026-11-12  
**Branch:** feature/t14-precision-baseline  
**Status:** diagnostic only; no production Controller/backend changes, no commit/push/merge.

## 1. Why this probe exists

The current Controller creates one worker thread per active device and passes one backend instance to that worker. OnnxBackend explicitly documents serial use by its owning worker. Therefore, a valid two-worker experiment must not call one InferenceSession concurrently from two threads.

This probe gives each GPU worker its own OnnxBackend instance and its own ResNet50 ONNX Runtime session. Each backend is created, prepared, used and closed inside its own thread. No InferenceSession is shared.

## 2. Configuration

- Dataset: local Caltech-101 sample, 24 distinct images/categories.
- Workload: 24 images repeated four times = 96 Jobs per repeat.
- Model: ResNet50.
- Modes: one independent GPU session/worker versus two independent GPU sessions/workers.
- Repeats: 5 per mode.
- Warm-up: 5 inferences per session.
- Identical shuffled input sequence within each paired repeat.
- Session preparation/warm-up excluded from timed throughput.
- Every output compared against a single-session reference (atol=rtol=1e-5).

Raw run: logs/benchmark_t21/gpu_worker_probe_5rep/20261112T173151Z/

## 3. Results

| Metric | One GPU worker/session | Two GPU workers/sessions |
|---|---:|---:|
| Median throughput | 83.96 Jobs/s | 124.70 Jobs/s |
| Throughput speedup | 1.00× | **1.49×** |
| Median per-Job P95 | 15.05 ms | 20.60 ms |
| VRAM after session preparation | 757,174,272 bytes | 1,042,386,944 bytes |
| Additional VRAM | — | 285,212,672 bytes (~272 MiB) |
| Output equality | all match | all match |

Two independent sessions improved median throughput by approximately 48.5% in this isolated burst/reuse probe, but per-Job P95 increased by approximately 36.9%, and VRAM use rose by about 272 MiB.

## 4. Decision

- The result justifies a controlled **optional** two-GPU-worker Controller experiment; it does not justify changing the default from one worker yet.
- One worker remains the safe default for latency-sensitive workloads.
- Two workers may be useful for throughput-oriented high-load/burst workloads if the additional memory is acceptable.
- The probe is not a production Controller result. It excludes scheduler dispatch, shared queue behavior, event collection and resource-aware policy decisions.
- The test does not establish that two workers improve every workload or every GPU.
- Before production integration, the Controller needs a backend pool (one backend/session per worker) and a shared per-device queue. Resource-aware monitoring must be reviewed so a single GPU WorkerState does not misrepresent multiple concurrent workers.
- Keep session ownership explicit; do not concurrently call the same backend instance.

## 5. Next experiment

Implement an opt-in GPU backend pool behind --gpu-workers 1|2 in an isolated branch/worktree, keeping default 1. Add controller lifecycle, queue draining, worker-failure and shutdown tests before benchmarking. Compare full end-to-end CPU/GPU scheduler policies on the same manifests, and revert the feature if P95 or reliability degrades unacceptably.

No power limit, clock or fan setting was changed.
