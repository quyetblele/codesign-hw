# T33 — Final integrated CPU/GPU demonstration

**Date:** 2026-11-14  
**Status:** PASS  
**Hardware:** NVIDIA GeForce RTX 5060 Laptop GPU, WSL2 Ubuntu  
**Runtime:** ONNX Runtime GPU 1.23.2  
**Policy:** Resource-aware scheduler + opt-in adaptive GPU batch wait

## 1. Objective

Verify that the final integrated project can run a reproducible mixed workload across the CPU and GPU using both supported ONNX models, the calibrated batch service profile, the adaptive batch-wait policy, scheduler decision logging, per-Job lifecycle events and resource monitoring.

## 2. Run configuration

- Manifest: `logs/workloads/t23_mixed_burst_48.json`
- Models: MobileNetV2 and ResNet50
- Scheduler: Resource-aware
- CPU/GPU workers: one each
- GPU maximum batch size: 4
- GPU maximum collection wait: 1 ms
- Adaptive batch wait: enabled explicitly
- GPU preprocessing workers: 4
- TF32: disabled
- Warm-up: 5
- Resource sampling interval: 50 ms
- GPU memory telemetry: required

The run used the existing singleton service profile and calibrated batch-4 service profile. No model weights or inference precision were changed.

## 3. Acceptance results

| Metric | Result |
|---|---:|
| Accepted Jobs | 48 |
| Completed Jobs | 48 |
| Failed / unfinished Jobs | 0 / 0 |
| Reconciliation | PASS |
| CPU-assigned / completed | 12 / 12 |
| GPU-assigned / completed | 36 / 36 |
| Scheduler decisions | 48 |
| Adaptive batch-wait decisions | 9 |
| Lifecycle events written | 192 |
| Resource samples written | 124 |
| Dropped resource samples | 0 |
| Dropped lifecycle events | 0 |
| Stale resource samples | 0 |
| Throughput | 163.41 Jobs/s |
| End-to-end latency P50 / P95 | 181.36 / 291.03 ms |
| Scheduler overhead P95 | 0.30 ms |
| Observed maximum GPU memory | 1,291.95 MB |

Both models were prepared on CPU and CUDA-capable GPU sessions:
- CPU sessions reported `CPUExecutionProvider`.
- GPU sessions reported `CUDAExecutionProvider` with CPU fallback available.

The controller closed cleanly, all workers stopped, the monitor and logger shut down without errors, and the event/resource queues drained to zero.

## 4. Evidence

Run directory:

`logs/t33_final_demo/20261113T191208Z_18803c34/`

Retained artifacts:
- `config.json` — exact run configuration.
- `workload.json` and `replay.csv` — manifest and replay evidence.
- `jobs.csv` — per-Job outcome and metrics.
- `events.jsonl` — lifecycle events.
- `scheduler_decisions.jsonl` — CPU/GPU placement decisions.
- `batch_wait_decisions.jsonl` — adaptive wait decisions.
- `resources.csv` — resource telemetry.
- `summary.json` — final reconciliation and metrics.

## 5. Conclusion

The final mixed CPU/GPU demonstration passed end-to-end with both models, adaptive batching enabled, all 48 Jobs reconciled and no dropped logs. This validates the integrated execution path on the current RTX 5060 Laptop/WSL2 setup. It is a course-project demonstration, not evidence of hard real-time behavior or portability to other hardware.
