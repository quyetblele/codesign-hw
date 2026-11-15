# T21 — GPU worker pool and capacity-aware Resource-aware scheduling

**Date:** 2026-11-13  
**Branch:** feature/t14-precision-baseline  
**Publication status:** local worktree only. No commit, push or merge.

**Final validation:** 180/180 full regression tests passed with real GPU integration enabled; pip check, compileall and git diff --check passed.

## 1. Executive decision

The Controller supports an optional GPU backend pool through --gpu-workers N; the default remains **1**. Resource-aware scheduling now models the active per-worker slots rather than pretending that one aggregate device state represents an entire GPU pool.

On the RTX 5060 Laptop GPU, a paired three-repeat experiment with a saturated 96-Job / 24-image batch showed that Resource-aware with two GPU workers, compared with one, improved median throughput by **25.1%** and reduced total latency P95 by **20.9%**. The trade-off is a **43.1% increase in execution P95** and **45.5% higher peak GPU memory**. The queue P95 fell by 26.8%.

**Decision:** retain one worker as the default. Two workers are an opt-in throughput setting for sustained backlogs and sufficient VRAM. The measurements do not establish that two workers improve single-frame or live-camera response time.

## 2. Controller and telemetry changes

- Controller accepts an optional worker_backends pool per device. Existing callers without a pool retain one worker per device.
- Each worker thread owns a distinct backend instance; duplicate backend objects in a pool are rejected.
- GPU workers consume the same device queue, preserving the existing Job lifecycle and reconciliation model.
- MonitoredBackend carries a worker ID. WorkerRegistry stores per-worker health and publishes both the legacy aggregate device state and immutable per-worker pool state.
- If multiple workers are active, the legacy aggregate deliberately does not invent a single running model or a known remaining-time estimate.
- ResourceSample and ResourceSnapshot carry per-worker states and a separate worker-state timestamp. Stale hardware samples do not silently refresh worker-state freshness.
- ResourceAwareScheduler uses each healthy worker's remaining service estimate and assigns queued Jobs to the currently least-loaded slot. It then estimates the new Job's finish time.
- If per-worker telemetry is missing, a multi-worker scheduler falls back conservatively to one aggregate slot; if that aggregate is ambiguous, it does not invent idle capacity.
- Unavailable workers are excluded. If no healthy worker remains on a device, its estimated finish time is infinite.
- CpuOnlyScheduler, GpuOnlyScheduler, RoundRobinScheduler and ResourceAwareScheduler declare worker-pool compatibility.
- --gpu-workers defaults to 1; CPU remains one worker in this experiment.
- Shutdown drains accepted work and closes every backend/session.
- Failure-injection coverage confirms that one failed GPU worker does not mark its healthy sibling unavailable; the sibling continues processing queued work.

No production inference math, preprocessing, model files or scheduler policy formulas were changed. CUDA Graphs are not enabled by this implementation.

## 3. Real GPU functional validation

Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (8,151 MiB reported by nvidia-smi).

Integrated two-worker GPU-only run:
- Run: logs/pipeline_t21_gpu_workers/20261112T180241Z_41d904d7/
- Scheduler: GPU-only; 2 GPU workers; 48 Jobs; high arrival pattern.
- Result: 48/48 completed, 0 failed, reconciled.
- Both GPU workers exposed CUDAExecutionProvider first for MobileNetV2 and ResNet50.
- CUDA compute was verified in each worker's ONNX Runtime trace for both models.
- Peak observed GPU memory: 1,187.09 MB.
- No GPU clock, power-limit or fan settings were modified.

Each GPU worker owns its own backend and its own model sessions. The Controller prepares sessions before worker execution; a session is not shared between the two worker threads.

## 4. Paired test A — GPU-only, arrival-paced high-rate workload

Manifest: logs/pipeline_t21_gpu_workers/20261112T180241Z_41d904d7/workload.json  
SHA-256: dd23f62282a0f0d2f540553e3e037a47c4b59059ee7e802f386b0551eb66d579

- 48 Jobs per run, high-rate Poisson arrival (20 Jobs/s preset).
- Same manifest, model mix, input and arrival schedule for both configurations.
- Three runs per worker count; mode order alternated.
- All six run summaries passed with 48/48 Jobs completed and zero failures.
- This manifest uses the same input file for all Jobs; it is an arrival-rate control, not the multi-image test.

### Median run-level metrics

| Metric | 1 GPU worker | 2 GPU workers | Change |
|---|---:|---:|---:|
| Throughput | 17.588 Jobs/s | 17.604 Jobs/s | +0.09% |
| Total latency P95 | 26.55 ms | 21.27 ms | −19.9% |
| Execution P95 | 23.96 ms | 20.47 ms | −14.6% |
| Device queue wait P95 | 11.10 ms | 0.98 ms | −91.2% |
| Peak GPU memory | 822.19 MB | 1,189.19 MB | +44.6% |

The throughput is effectively unchanged because the offered arrival rate is about 20 Jobs/s. Two workers reduce the queue tail, but the offered load does not provide enough work to increase end-to-end throughput materially.

## 5. Paired test B — GPU-only, saturated multi-image batch

Manifest: logs/workloads/t21_caltech101_batch96.json  
SHA-256: ee613345d0499256fa9d6e845173a48e4a561360ae71d7407270a8ebc5c78bde

- 96 Jobs per run, all arriving at offset 0.
- 24 distinct Caltech-101 images from 24 object categories, each used four times.
- 48 MobileNetV2 Jobs and 48 ResNet50 Jobs.
- Identical manifest and input order for all six runs.
- Three repeats with one worker and three with two workers; mode order alternated.

### Median run-level metrics

| Metric | 1 GPU worker | 2 GPU workers | Change |
|---|---:|---:|---:|
| Throughput | 94.47 Jobs/s | 128.10 Jobs/s | **+35.6%** |
| Total latency P95 | 938.14 ms | 709.16 ms | **−24.4%** |
| Execution P95 | 13.64 ms | 29.46 ms | **+115.9%** |
| Device queue wait P95 | 905.45 ms | 684.98 ms | **−24.3%** |
| Peak GPU memory | 843.16 MB | 1,187.09 MB | **+40.8%** |
| Mean sampled GPU utilization | 8.75% | 7.18% | −1.57 pp |

The second session increases concurrency and contention. The queue drains faster, but each individual inference becomes slower. This is a throughput/queueing trade-off, not a universal latency improvement.

## 6. Paired test C — capacity-aware Resource-aware scheduling

The same 96-Job manifest and 24 images were replayed with the resource-aware policy. Each configuration was run three times with alternating execution order.

Audit: logs/pipeline_t21_resource_aware_pool_ab/paired_audit.json  
Raw runs:
- One GPU worker: logs/pipeline_t21_resource_aware_pool_ab/workers_1/
- Two GPU workers: logs/pipeline_t21_resource_aware_pool_ab/workers_2/

### Median run-level metrics

| Metric | 1 GPU worker | 2 GPU workers | Change |
|---|---:|---:|---:|
| Throughput | 115.06 Jobs/s | **143.99 Jobs/s** | **+25.1%** |
| Total latency P95 | 754.26 ms | **596.94 ms** | **−20.9%** |
| Execution P95 | **20.72 ms** | 29.66 ms | +43.1% |
| Device queue wait P95 | 720.04 ms | **526.96 ms** | −26.8% |
| Peak GPU memory | **843.16 MB** | 1,226.94 MB | +45.5% |
| CPU-completed Jobs | 46 | 29 | −17 |
| GPU-completed Jobs | 50 | 67 | +17 |

All six runs completed 96/96 Jobs with zero failures. The two-worker scheduler used two CUDA-backed GPU worker pools and one CPU worker.

### Cross-policy context

On the same batch manifest, the medians were:

| Policy | GPU workers | Throughput | Total latency P95 |
|---|---:|---:|---:|
| GPU-only | 1 | 94.47 Jobs/s | 938.14 ms |
| Resource-aware | 1 | 115.06 Jobs/s | 754.26 ms |
| GPU-only | 2 | 128.10 Jobs/s | 709.16 ms |
| Resource-aware | 2 | 143.99 Jobs/s | 596.94 ms |

Resource-aware assigned some Jobs to CPU rather than forcing all work onto GPU. In this experiment it improved throughput and P95 versus GPU-only at both worker counts. These are local pilot results for this hardware, profile and workload; they do not establish a universal scheduler ranking.

## 7. Independent evidence audit

GPU-only batch audit: logs/pipeline_t21_gpu_pool_batch96/paired_audit.json  
Resource-aware batch audit: logs/pipeline_t21_resource_aware_pool_ab/paired_audit.json

Across the six Resource-aware runs:
- 576 Job rows checked.
- 576 scheduler decisions checked and matched to the actual assigned device.
- 2,304 lifecycle events checked.
- Every Job had exactly one ACCEPTED → DISPATCHED → STARTED → COMPLETED sequence.
- Event timestamps were monotonic per Job.
- Job IDs, model IDs and input references matched the fixed manifest.
- Every Job completed; zero failed or unfinished Jobs.
- Each two-worker run exposed two distinct CUDA-backed backend pools, each with both models configured for CUDA.
- GPU memory telemetry was present in all six runs.

The GPU-only saturated batch was independently audited separately: 576 Jobs and 2,304 lifecycle events, with zero failures.

## 8. External technical references and implications

- ONNX Runtime CUDA Execution Provider documentation: https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html. It documents that when CUDA Graphs are enabled, Run() must not be invoked from multiple threads on the same InferenceSession; graph replay also requires stable input/output addresses and I/O Binding. The current worker pool uses distinct session ownership and does not enable CUDA Graphs. This restriction must be respected if CUDA Graphs are explored later.
- The same CUDA EP documentation says gpu_mem_limit limits the provider's memory arena, not total device memory. Therefore the benchmark records whole-device NVML memory rather than interpreting the arena setting as a hard total VRAM cap.
- ONNX Runtime recommends do_copy_in_default_stream=true; setting it false can introduce race conditions even if it may improve performance in some cases. Keep the safe default unless a dedicated transfer-stream experiment demonstrates a benefit.
- ONNX Runtime thread-management documentation: https://onnxruntime.ai/docs/performance/tune-performance/threading.html. Intra-op threads parallelize work within operators; inter-op threads parallelize graph nodes. Increasing GPU workers and CPU thread pools together can oversubscribe host CPU resources, so those dimensions should be tuned separately.

These references guide safe implementation and experiment design; they do not replace the paired hardware measurements.

## 9. Limits and interpretation

1. Three repeats per configuration are a controlled pilot, not a formal significance test.
2. The result is specific to this RTX 5060 Laptop GPU, ONNX Runtime build, models, preprocessing path and workload.
3. The batch uses 24 local Caltech-101 images, not a full dataset or a live camera stream.
4. The Caltech-101 sample remains local-only because original image redistribution rights are not fully established.
5. GPU memory figures are whole-device NVML observations, not an exact per-session allocation breakdown.
6. GPU utilization samples are coarse monitor snapshots; low averages do not prove the GPU was idle between samples.
7. The scheduler's ETA depends on the quality of the offline service-time profile and the assumption that FIFO queued work can be assigned to the least-loaded slot.
8. Jetson/edge deployment has not been tested.
9. No CUPTI kernel timeline or Nsight Systems trace was available in this environment.

## 10. Reproduction

From the project root:

    PYTHONPATH=src .venv/bin/python -m edge_scheduler.main \
      --scheduler resource-aware \
      --service-profile logs/profiling/20261112T131955Z_d108e3aa/profile.json \
      --gpu-workers 1 \
      --manifest logs/workloads/t21_caltech101_batch96.json \
      --models mobilenetv2 resnet50 --warmup 5 --threads 2 \
      --monitor-interval 0.05 --require-gpu-metrics \
      --output-dir logs/reproduce_t21_resource_aware_one

    PYTHONPATH=src .venv/bin/python -m edge_scheduler.main \
      --scheduler resource-aware \
      --service-profile logs/profiling/20261112T131955Z_d108e3aa/profile.json \
      --gpu-workers 2 \
      --manifest logs/workloads/t21_caltech101_batch96.json \
      --models mobilenetv2 resnet50 --warmup 5 --threads 2 \
      --monitor-interval 0.05 --require-gpu-metrics \
      --output-dir logs/reproduce_t21_resource_aware_two

The exact manifest and profile are retained locally. Re-run each mode multiple times and alternate execution order when comparing results.

## 11. Event-log backpressure and durability hardening

The MetricsCollector writer was hardened to handle bursts beyond its bounded queue without immediately failing when the writer can catch up:

- Producer backpressure is bounded to 250 ms by default. The record path does not hold the collector state lock while waiting for queue capacity; a separate record lock preserves lifecycle ordering across concurrent producers.
- If the writer cannot free queue space before the configured timeout, the collector raises an explicit overflow error. It does not block indefinitely or silently drop an event.
- Explicit flush barriers and close flush both events.jsonl and jobs.csv and call fsync on both file descriptors. Disk-sync failures are surfaced and stop the writer cleanly.
- Periodic batching still uses ordinary stream flushes; fsync is performed at explicit flush and final close, not for every batch of 64 events.

Stress evidence:
- 9,000 synthetic Jobs / 36,000 lifecycle events, exceeding the 32,768-event queue capacity.
- 36,000 JSONL events and 9,000 CSV rows persisted; zero drops and no writer error.
- Producer-side rate: approximately 12,142 events/s in this run.
- Four concurrent producers emitted 500 Jobs / 2,000 lifecycle events; every Job retained exactly one ordered ACCEPTED → DISPATCHED → STARTED → COMPLETED sequence.
- Tests cover bounded overflow, successful fsync, fsync failure, writer failure, concurrent producers and burst logging beyond queue capacity.

## 12. Next steps

- Keep --gpu-workers 1 as default; expose 2 as an experimental opt-in for sustained backlog throughput.
- Add a third scene-level dataset with clearly documented image licenses.
- Profile CPU scheduler decision, per-job queue stages and CUDA kernel timeline with CUPTI and a compatible ONNX Runtime build.
- Re-run the same paired protocol on Jetson/target edge hardware before making deployment claims.
- Reassess preprocessing cache only against measured duplicate-image rates; do not enable it by default for unique live frames.
- Continue dynamic batching and TensorRT as separately scoped experiments.
