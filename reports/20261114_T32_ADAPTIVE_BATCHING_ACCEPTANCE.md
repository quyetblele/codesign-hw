# T32 — Queue-aware Adaptive Batch-Wait Acceptance

**Date:** 2026-11-14  
**Status:** PASS — 75/75 benchmark trials audited  
**Hardware:** NVIDIA GeForce RTX 5060 Laptop GPU  
**Runtime:** ONNX Runtime GPU 1.23.2  
**Configuration:** one GPU worker, maximum GPU batch size 4, maximum collection wait 1 ms, four preprocessing workers  
**Repository state:** local working-tree changes only; no commit, push or merge.

## 1. Objective

T32 adds an opt-in, per-model adaptive batch collection policy. The worker waits only when a full calibrated batch is likely to form within the remaining collection budget. If a full batch is unlikely, it dispatches the available work without spending the entire fixed wait budget.

The policy is deterministic and interpretable. It does not introduce unprofiled batch shapes or change model weights, precision, or inference semantics.

## 2. Implementation

- `PerModelArrivalEstimator` maintains a thread-safe exponential moving average of inter-arrival intervals independently for each model.
- Replay workloads use manifest arrival offsets; live workloads use monotonic acceptance timestamps. Live intervals below 0.5 ms are ignored to avoid treating construction jitter as a real arrival rate.
- `AdaptiveBatchWaitPolicy` considers compatible same-model queue depth, missing jobs, the per-model arrival estimate, first-job age and the remaining wait budget.
- A full compatible queue is collected immediately. A predicted full batch is awaited only when its fill time fits the remaining budget. Unlikely fills use the singleton path. Warm-up waiting is bounded by the configured maximum.
- The callback is optional. The original fixed-wait path remains the default when `--adaptive-gpu-batch-wait` is not supplied.
- Only batch sizes 1 and 4 are executed. No uncalibrated batch-2 or batch-3 CUDA/cuDNN shapes are introduced.
- Policy decisions are logged with the predicted interval/fill, reason, selected wait budget, actual wait and effective batch size.

Primary implementation files:
- `src/edge_scheduler/runtime/adaptive_batching.py`
- `src/edge_scheduler/runtime/queues.py`
- `src/edge_scheduler/runtime/controller.py`
- `src/edge_scheduler/runtime/schedulers.py`
- `src/edge_scheduler/main.py`

## 3. Validation

### 3.1 Regression and static checks

- Full repository test suite: **239/239 PASS**.
- `compileall`: PASS.
- `pip check`: PASS; no broken requirements.
- `git diff --check`: PASS.

### 3.2 Real-GPU benchmark audit

| Workload set | Trials | Jobs | Resource-aware decisions | Resource samples | Adaptive-wait decisions | Dropped samples |
|---|---:|---:|---:|---:|---:|---:|
| High, Burst, Saturated | 45/45 | 4,320 | 1,440 | 6,255 | 943 | 0 |
| Low, Medium | 30/30 | 1,440 | 480 | 4,271 | 1,013 | 0 |
| **Total** | **75/75** | **5,760** | **1,920** | **10,526** | **1,956** | **0** |

Both independent audits returned PASS with no reconciliation errors. The maximum replay jitter was 17.417 ms in the High/Burst/Saturated set and 3.567 ms in the Low/Medium set.

Run artifacts:
- `logs/t32_adaptive/20261113T182223Z_c9521162/`
- `logs/t32_low_medium/20261113T190138Z_aa114a2f/`

### 3.3 Experimental design

Three policies were evaluated: GPU-only, Round Robin and Resource-aware. Each used batch-4 adaptive collection across Low, Medium, High, Burst and Saturated workloads, with five repeats per configuration.

The fixed-wait batch-4 baseline is taken from the T31 paired runs. Low and Medium have three paired baseline repeats; High, Burst and Saturated have five paired baseline repeats. Every compared repeat was checked for an identical manifest SHA256. The comparisons are run-level paired comparisons, not pooled per-Job percentiles.

## 4. Fixed-wait versus adaptive-wait results

Negative paired P95 change means adaptive waiting reduced tail latency. Throughput change is measured against the same scheduler's fixed-wait batch-4 baseline.

| Workload | Scheduler | Fixed P95 median (ms) | Adaptive P95 median (ms) | Paired P95 change | P95 wins | Throughput change |
|---|---|---:|---:|---:|---:|---:|
| Low | GPU-only | 69.0 | 53.6 | -22.3% | 3/3 | +0.1% |
| Low | Round Robin | 50.7 | 35.5 | -14.6% | 3/3 | -0.0% |
| Low | Resource-aware | 53.0 | 37.9 | -23.9% | 2/3 | +0.3% |
| Medium | GPU-only | 58.9 | 43.3 | -20.1% | 3/3 | +0.5% |
| Medium | Round Robin | 44.6 | 34.3 | -17.4% | 2/3 | +0.8% |
| Medium | Resource-aware | 41.9 | 35.5 | -15.4% | 3/3 | +0.8% |
| High | GPU-only | 83.0 | 77.0 | -11.7% | 4/5 | +8.7% |
| High | Round Robin | 145.2 | 115.2 | -20.7% | 4/5 | +8.4% |
| High | Resource-aware | 102.1 | 64.1 | -19.0% | 3/5 | +5.5% |
| Burst | GPU-only | 65.0 | 56.6 | -5.2% | 3/5 | +0.4% |
| Burst | Round Robin | 91.7 | 81.1 | -11.9% | 5/5 | +0.4% |
| Burst | Resource-aware | 77.6 | 70.5 | -9.1% | 3/5 | +1.6% |
| Saturated | GPU-only | 1,117.3 | 1,035.9 | -7.3% | 4/5 | +6.5% |
| Saturated | Round Robin | 1,907.7 | 1,611.4 | -16.1% | 5/5 | +18.0% |
| Saturated | Resource-aware | 1,174.4 | 1,071.7 | -8.1% | 5/5 | +18.1% |

The median paired P95 change was negative in all 15 scheduler/workload comparisons. Median throughput did not materially regress in any comparison. This is encouraging evidence for the adaptive wait rule, but it is not a formal significance claim: Low/Medium have three paired repeats, and some High/Burst ranges remain wide.

### 4.1 Why the Low/Medium result matters

For each scheduler, combining its Low and Medium adaptive runs (10 runs × 48 Jobs = 480 Jobs), every Job executed as a singleton; no batch-4 execution was formed. The adaptive policy therefore did not force a batch merely because the configured maximum was four. It avoided spending the full fixed collection delay when the arrival pattern did not support batch formation.

### 4.2 Scheduler selection remains workload-dependent

T32 compares adaptive and fixed waiting within each scheduler; it does not establish one scheduler as universally best. In the separate T32 adaptive-to-adaptive comparisons, Resource-aware remained competitive with Round Robin and was not consistently better than GPU-only under every workload. The system should preserve the policy trade-offs in the report rather than declaring a universal winner.

## 5. Decision

1. Keep adaptive batch waiting **opt-in**, not the default.
2. Retain 1 ms as the configured maximum collection-wait budget for this calibrated RTX 5060 / ONNX Runtime setup. OS scheduling can make observed wall-clock wait exceed the target; this is not a hard real-time deadline.
3. Keep the per-model queue and arrival telemetry; it is needed to explain when batching is useful.
4. Do not add DRL, additional batch shapes, multi-GPU workers or power control before the final project package is complete.
5. Do not claim hard real-time guarantees or generalization to other GPUs from this single-host replay study.

## 6. Limitations

- One RTX 5060 Laptop GPU and one GPU worker; results are not portable to another GPU or Jetson without recalibration.
- ONNX Runtime GPU 1.23.2 and the existing calibrated model/service profiles were held fixed.
- Workloads are deterministic replays. The High/Burst/Saturated input and manifest controls improve paired comparability but do not replace a live application trace.
- The benchmark is not a thermal/power endurance test.
- Run-level medians and paired ranges are reported; no formal statistical significance test is claimed.
- Low/Medium have three paired fixed-baseline repeats, while High/Burst/Saturated have five.

## 7. Reproducibility

The two benchmark plans, manifests, per-run CSVs, audit JSON/Markdown, aggregate tables, resource logs and scheduler decision logs are retained under the run-artifact paths in Section 3.2. The full regression output is retained at `logs/t32_adaptive/regression_final.log`.

No Git commit, push or merge was performed.

## 8. Research alignment

- NVIDIA Triton documents dynamic batching as a per-model policy with configurable preferred/max batch sizes and a maximum queue delay. Its recommended workflow is to measure latency and throughput, then tune batch size and delay against the latency budget. This supports the T32 choice to bound collection delay and measure both tail latency and throughput: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html
- ACBatch (IEEE INFOCOM 2025) studies adaptive temporal batching together with spatial task steering for edge inference. T32 deliberately implements a smaller deterministic single-host policy rather than claiming to reproduce ACBatch: https://doi.org/10.1109/INFOCOM55648.2025.11044583
- PRAS (Journal of Systems Architecture, December 2025) studies request-oriented adaptive scheduling for edge inference pipelines under variable and bursty arrivals. It is a relevant direction for later work, not a feature required for the current course-project acceptance: https://doi.org/10.1016/j.sysarc.2025.103597
