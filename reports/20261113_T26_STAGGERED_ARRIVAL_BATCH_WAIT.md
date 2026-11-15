# T26 — Batch wait under staggered multi-model arrivals

**Date:** 2026-11-13  
**Status:** PASS — 60 valid real-GPU runs, five repeats for each of 12 workload/wait combinations; 2,880/2,880 Jobs completed.  
**Hardware:** NVIDIA RTX 5060 Laptop GPU  
**Runtime:** ONNX Runtime 1.23.2, CUDAExecutionProvider  
**Configuration:** GPU-only scheduler, one GPU worker, batch size 8, four preprocessing threads.  
**Repository state:** local changes only; no commit, push or merge.

## 1. Objective

T25 showed that batch collection wait affects throughput and tail latency differently across low, medium, burst and saturated workloads. T26 adds a controlled staggered-arrival experiment to check whether the 1 ms default remains a reasonable compromise when requests arrive continuously rather than all at once.

## 2. Workload and method

Each manifest contains 48 Jobs: 24 MobileNetV2 and 24 ResNet50. Model IDs alternate between requests and each model receives a distinct 24-image subset from the existing Caltech101 sample. Jobs arrive at fixed intervals of 0.5, 2 or 5 ms, giving total arrival windows of 23.5, 94 or 235 ms respectively.

- Wait settings: 0, 1, 2 and 4 ms.
- Five repeats per arrival interval and wait setting: 3 × 4 × 5 = 60 valid runs.
- Identical model mix, image set, batch size, GPU worker count and preprocessing worker count.
- Run order was varied between repeats to reduce simple ordering bias.
- Each valid run accepted and completed all 48 Jobs with zero failures and zero unfinished Jobs.
- Total: 2,880 completed Jobs.

One initial manifest-generation attempt was rejected by schema validation before any Job was accepted. The manifest was corrected to the repository's version-1 schema and the affected run was repeated; the invalid attempt is not included in the 60-run dataset.

## 3. Results

Each row reports the median across five repeats. Throughput and P95 latency ranges show the minimum and maximum of the five per-run values. P50/P95 are end-to-end per-Job latency. Collection P95 is the per-Job time spent in batch collection.

| Arrival interval | Wait | Throughput (Jobs/s) | P50 latency (ms) | P95 latency (ms) | P95 collection wait (ms) |
|---|---:|---:|---:|---:|---:|
| 0.5 ms | 0 ms | 161.78 [141.02–175.80] | 152.44 | 248.65 [226.03–293.67] | 0.085 |
| 0.5 ms | 1 ms | 177.06 [108.72–210.84] | 150.35 | 226.80 [207.93–398.39] | 1.315 |
| 0.5 ms | 2 ms | 159.24 [108.05–181.00] | 200.44 | 260.00 [222.40–396.30] | 2.436 |
| 0.5 ms | 4 ms | 157.43 [119.65–159.81] | 198.81 | 262.11 [242.10–363.83] | 4.426 |
| 2 ms | 0 ms | 172.41 [136.20–189.32] | 122.72 | 174.61 [153.68–229.48] | 0.078 |
| 2 ms | 1 ms | 165.41 [150.21–177.13] | 132.32 | 190.16 [165.37–206.11] | 1.129 |
| 2 ms | 2 ms | 166.95 [131.83–180.72] | 121.22 | 183.81 [164.97–254.79] | 2.596 |
| 2 ms | 4 ms | 171.29 [142.91–182.73] | 124.71 | 180.64 [157.33–220.15] | 4.273 |
| 5 ms | 0 ms | 132.64 [111.52–147.36] | 87.00 | 124.51 [110.73–187.24] | 0.043 |
| 5 ms | 1 ms | 134.47 [113.96–147.18] | 81.20 | 121.67 [116.30–171.23] | 1.286 |
| 5 ms | 2 ms | 128.16 [115.67–137.86] | 92.07 | 136.33 [118.28–177.30] | 2.183 |
| 5 ms | 4 ms | 127.68 [123.32–140.58] | 78.21 | 139.84 [106.24–153.52] | 5.224 |

## 4. Actual batch-size behavior

Observed batches contained either 1 or 8 Jobs; intermediate sizes were not observed in this sweep.

- At 0.5 ms arrival spacing, most repeats produced 40 Jobs in batch-8 and 8 single Jobs. The 1 ms setting produced one repeat with all 48 Jobs in batch-8.
- At 2 ms spacing, most repeats also produced 40 Jobs in batch-8 and 8 single Jobs. A small number of repeats produced 32 Jobs in batch-8 and 16 singles.
- At 5 ms spacing, the scheduler produced 24–32 Jobs in batch-8 and 16–24 singles, depending on wait setting and repeat.

The batch-size distribution varies across repeats, especially at the 5 ms interval. This reinforces that configured collection wait alone does not determine batch formation: model-specific queues, worker availability and arrival timing also matter.

Per-model and per-run batch-size counts are retained in the raw CSV and aggregate JSON.

## 5. Interpretation

### 0.5 ms arrivals

The 1 ms wait had the highest median throughput (177.06 Jobs/s) and lowest median P95 (226.80 ms). Increasing the wait to 2 or 4 ms reduced throughput and worsened tail latency. A 4 ms wait is too long for this arrival pattern in this pilot.

### 2 ms arrivals

The 0 ms wait had the highest median throughput (172.41 Jobs/s) and lowest median P95 (174.61 ms). The 4 ms setting was close in throughput but did not improve P95. The initial three-repeat subset had suggested a stronger 4 ms advantage; after extending to five repeats, that apparent advantage was not sustained. This is why the five-repeat results are used for the final decision.

### 5 ms arrivals

The 1 ms wait gave the best median throughput (134.47 Jobs/s) and P95 (121.67 ms). A 4 ms wait produced the lowest P50 but the worst P95 and lowest median throughput. Optimizing only median latency would therefore give a misleading choice.

## 6. Decision

- Retain the 1 ms default introduced in T25. It is the best overall compromise in this mixed-arrival pilot: best throughput and P95 at 0.5 ms and 5 ms arrivals, and close to the best at 2 ms.
- Do not promote 4 ms to the global default. It can improve selected per-run measurements, but the benefit was not robust across five repeats and arrival patterns.
- Keep 0 ms available for deployments with strict latency budgets or known queue conditions where additional collection delay does not materially improve batching.
- Do not describe 1 ms as universally optimal. These tests are controlled synthetic arrivals, not traces captured from a deployed application.
- Keep batch size 1 as the system default; batching remains opt-in.

## 7. External design reference

NVIDIA Triton's dynamic batcher exposes a maximum queue delay to trade request latency against the opportunity to form larger batches. Its tuning guidance recommends measuring latency and throughput with the default configuration first, then increasing delay only while the latency budget allows it; preferred batch sizes are recommended only when they produce a significant performance difference. This supports using measured workload-specific results rather than assuming that a larger wait or batch is always better.

Reference: https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2560/user-guide/docs/user_guide/batcher.html

This is a design reference only. T26 runs the project's own ONNX Runtime CUDA backend and does not use Triton.

## 8. Validation and artifacts

- 60/60 valid GPU benchmark runs passed.
- 2,880/2,880 Jobs completed; zero failures and zero unfinished Jobs.
- Full repository test suite previously completed: 199/199 tests PASS.
- T25 CLI tests cover default 1 ms, explicit 0 ms and rejection of negative/non-finite values.
- Raw per-run data: logs/t26_repeats/staggered_arrival_per_run.csv.
- Aggregate data: logs/t26_repeats/staggered_arrival_aggregate.json.
- Workload manifests: logs/workloads/t26_stagger_0p5ms_48.json, logs/workloads/t26_stagger_2ms_48.json, logs/workloads/t26_stagger_5ms_48.json.

## 9. Remaining work

- [ ] Test homogeneous single-model arrivals as well as alternating multi-model arrivals.
- [ ] Replay a recorded arrival trace from the target application instead of relying only on synthetic fixed intervals.
- [ ] Add per-model queue-depth and oldest-job-age telemetry before considering adaptive wait.
- [ ] Only implement an adaptive wait policy if it improves P95/throughput across repeated workload classes without violating an explicit latency budget.
