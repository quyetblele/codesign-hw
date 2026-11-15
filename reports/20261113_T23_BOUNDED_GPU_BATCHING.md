# T23 — Bounded GPU batching and dedicated ONNX sessions

**Date:** 2026-11-13  
**Status:** Functional integration PASS; single-run performance pilot positive for medium, burst and saturated workloads. Repeated-trial acceptance remains open.  
**Hardware:** NVIDIA RTX 5060 Laptop GPU  
**Runtime:** ONNX Runtime 1.23.2, CUDAExecutionProvider  
**Branch:**   
**Repository state:** local changes only; no commit, push or merge.

## 1. Scope

T23 integrates same-model batching into the existing GPU Worker Pool without replacing the T21 Controller or Scheduler.

Implemented:

-  atomically collects compatible jobs while leaving other model IDs visible to sibling GPU workers.
- Configurable maximum batch size and collection deadline.
- Only a complete configured batch is sent to ; partial collections use the established single-job path.
- Every Job retains its own STARTED and terminal event, result, error and accounting.
- Invalid/missing input in a full batch triggers per-job retry to isolate the bad input. GPU/session runtime failure fails the whole batch and is not retried on a potentially unhealthy session.
- Batch collection wait and effective batch size are written to JobEvent, jobs.csv and summary metrics.
- CLI flags:
  -  (default 1; disables batching)
  -  (default 2 ms)
- The backend verifies that Controller batch size matches the backend's warmed batch capacity.

## 2. Dedicated sessions: shape-switch issue and correction

A first integration attempt used one ONNX Runtime session for both batch 1 and batch 8. Alternating between the two dynamic shapes caused severe shape-switch costs on MobileNetV2 (roughly 1.0–3.6 seconds in the diagnostic sequence). Warmup order alone did not make both paths stable.

The final design keeps two independent sessions per GPU worker and model when batching is enabled:

- Singleton session: batch size 1 only.
- Dedicated batch session: configured maximum batch size only.

This avoids switching dynamic batch shapes inside one session. Each session has independent provider verification and, when profiling is enabled, an independent CUDA trace. A direct GPU probe after this change measured MobileNetV2 singleton calls at about 7–19 ms and batch-8 calls at about 34–43 ms; ResNet50 singleton calls at about 10–13 ms and batch-8 calls at about 46–50 ms.

The trade-off is additional VRAM and startup warmup time, measured below.

## 3. End-to-end GPU workload results

Each baseline and batch-8 run used the same workload manifest for that load profile, one GPU worker, and the same RTX 5060 Laptop GPU. The local Caltech-101 sample contains 24 images and remains local-only pending independent rights confirmation. GPU memory peak comes from the resource monitor/NVML samples.

| Load profile | Jobs | Baseline throughput | Batch-8 throughput | Throughput ratio | Baseline P95 latency | Batch-8 P95 latency |
|---|---:|---:|---:|---:|---:|---:|
| Low, 100 ms spacing | 12 | 10.77 jobs/s | 10.76 jobs/s | 1.00× | 15.86 ms | 18.42 ms |
| Medium, short stagger | 48 | 88.12 jobs/s | 166.55 jobs/s | 1.89× | 487.91 ms | 277.12 ms |
| Burst, simultaneous | 48 | 96.92 jobs/s | 145.71 jobs/s | 1.50× | 450.32 ms | 325.55 ms |
| Saturated, simultaneous | 192 | 88.68 jobs/s | 155.40 jobs/s | 1.75× | 2,036.45 ms | 1,178.95 ms |

Additional measurements:

| Load profile | Batch-size distribution | Batch collection wait P95 | Baseline peak VRAM | Batch-8 peak VRAM | Baseline prepare | Batch-8 prepare |
|---|---|---:|---:|---:|---:|---:|
| Low | 12 × 1 | 2.188 ms | 845 MB | 1,665 MB | 4.47 s | 8.27 s |
| Medium | 48 × 8 | 0.028 ms | 812 MB | 1,693 MB | 4.10 s | 8.00 s |
| Burst | 48 × 8 | 5.754 ms | 852 MB | 1,672 MB | 3.54 s | 9.12 s |
| Saturated | 192 × 8 | 0.133 ms | 822 MB | 1,690 MB | 3.41 s | 7.85 s |

Interpretation:

- Low load does not benefit from batching: throughput is unchanged and P95 latency rises by about 2.6 ms. The collector wait is bounded by the configured deadline in normal operation, although scheduler/OS timing can produce a small wall-clock overshoot.
- Medium, burst and saturated runs show throughput gains of approximately 89%, 50% and 75%, respectively, with lower P95 latency in these single-run pilots.
- Batch-8 uses approximately 1.67–1.69 GB peak VRAM versus 0.81–0.85 GB for the singleton baseline. The additional dedicated sessions therefore cost roughly 0.85 GB on this device.
- Preparation rises from roughly 3.4–4.5 seconds to 7.9–9.1 seconds because each model now has a separately warmed batch session.
- Per-Job execution time in a batch represents the shared batch call duration, not isolated per-image compute time. Throughput and end-to-end latency are the more useful comparison metrics.

These are one run per load profile, not a statistically repeated benchmark. Do not generalize them beyond this hardware, runtime and workload.

## 4. Lifecycle, correctness and profiling

- Low load: 12/12 accepted and completed.
- Medium load: 48/48 accepted and completed.
- Burst load: 48/48 accepted and completed.
- Saturated load: 192/192 accepted and completed.
- No failed or unfinished Jobs in these four end-to-end runs.
- Dedicated singleton and batch sessions both reported CUDAExecutionProvider first.
- A profiled 8-Job batch run completed with no report errors. CUDA compute was verified independently for MobileNetV2 and ResNet50 in both singleton and dedicated batch sessions.
- Unit tests cover same-model grouping, preserving other model IDs in the shared queue, wait deadline, partial-batch fallback, per-Job completion, malformed input isolation, runtime failure without retry, batch-capacity mismatch and default batch-size-1 behavior.
- Full regression with GPU integration enabled: **197/197 tests PASS**.
- pygobject 3.42.1 requires pycairo, which is not installed.,  and : PASS.

## 5. Decision

- Keep batching opt-in. Default remains .
- Batch size 8 is promising for burst/saturated workloads on this GPU, but it costs about 0.85 GB extra VRAM and about 4–5 seconds additional startup.
- Do not enable it by default until repeated trials and memory headroom checks are complete.
- Keep partial groups on the single-job path; this avoids introducing un-warmed intermediate batch shapes into the production path.

## 6. Remaining work

- [ ] Repeat each load profile at least 3–5 times and aggregate median/P95, variance and confidence intervals.
- [ ] Test batch sizes 4 and 16 and tune collection wait under the same workload manifests.
- [ ] Test two GPU workers combined with batching; quantify throughput, tail latency and VRAM contention.
- [ ] Add sustained-duration and thermal/power-state tests.
- [ ] Evaluate the same design on Jetson/Edge hardware before claiming deployment readiness.
- [ ] Consider I/O Binding and preprocessing overlap as separate optimizations after batching is stable.

## 7. Reproduction

From the repository root:



The baseline is the same command with . The exact workload manifests and raw run directories are retained under  and .
