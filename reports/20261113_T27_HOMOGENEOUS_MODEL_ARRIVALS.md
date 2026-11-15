# T27 — Homogeneous per-model arrival and batch-wait validation

**Date:** 2026-11-13  
**Status:** PASS — 76 valid real-GPU runs, 1,824/1,824 Jobs completed.  
**Hardware:** NVIDIA RTX 5060 Laptop GPU  
**Runtime:** ONNX Runtime 1.23.2, CUDAExecutionProvider  
**Configuration:** GPU-only scheduler, one GPU worker, batch size 8, four preprocessing threads.  
**Repository state:** local changes only; no commit, push or merge.

## 1. Objective

T26 used alternating MobileNetV2 and ResNet50 requests. That means each model's queue receives requests less frequently than the overall stream. T27 isolates each model to determine whether the batch-wait setting should depend on the per-model arrival rate.

## 2. Workload and method

- Two independent homogeneous streams: all MobileNetV2 or all ResNet50.
- 24 unique input images per run; 24 Jobs per manifest.
- Fixed inter-arrival intervals: 0.5, 2 and 5 ms.
- Batch wait: 0, 1 and 4 ms for every model/interval combination.
- Additional 2 ms wait tested for both models at 0.5 ms arrival spacing.
- The 0.5 ms cases were extended to five repeats for each of 0/1/2/4 ms; 2 ms and 5 ms arrival cases have three repeats each.
- Total: 76 valid runs and 1,824 completed Jobs.
- Every valid run accepted and completed all 24 Jobs with zero failures and zero unfinished Jobs.

## 3. Results

Throughput and P95 latency ranges are min–max across repeats. P50/P95 are per-Job end-to-end latency. Batch distribution is expressed as Job count grouped by the batch size used (for example, 8×1 + 16×8 means eight single-Job inferences and two batches of eight).

| Model | Arrival interval | Wait | Repeats | Throughput (Jobs/s) | P50 (ms) | P95 (ms) | Batch distribution |
|---|---:|---:|---:|---:|---:|---:|---|
| MobileNetV2 | 0.5 ms | 0 ms | 5 | 146.01 [122.26–155.22] | 104.70 | 137.53 [131.28–168.10] | 8×1 + 16×8, 5/5 |
| MobileNetV2 | 0.5 ms | 1 ms | 5 | 145.23 [120.53–185.30] | 105.10 | 135.56 [117.23–172.21] | 8×1 + 16×8, 4/5; 24×8, 1/5 |
| MobileNetV2 | 0.5 ms | 2 ms | 5 | 166.66 [113.14–213.62] | 108.32 | 133.73 [103.19–192.58] | 8×1 + 16×8, 3/5; 24×8, 2/5 |
| MobileNetV2 | 0.5 ms | 4 ms | 5 | 199.23 [175.33–227.48] | 87.30 | 111.22 [95.98–126.94] | 24×8, 5/5 |
| MobileNetV2 | 2 ms | 0 ms | 3 | 131.52 [131.20–132.43] | 79.62 | 116.78 [111.38–124.72] | 8×1 + 16×8, 3/3 |
| MobileNetV2 | 2 ms | 1 ms | 3 | 124.20 [118.49–143.72] | 80.59 | 128.99 [107.78–139.59] | 8×1 + 16×8, 3/3 |
| MobileNetV2 | 2 ms | 4 ms | 3 | 131.75 [129.34–152.35] | 96.33 | 122.40 [98.79–129.10] | 8×1 + 16×8, 3/3 |
| MobileNetV2 | 5 ms | 0 ms | 3 | 128.48 [109.67–146.83] | 68.31 | 91.24 [78.65–97.83] | 8×1 + 16×8, 3/3 |
| MobileNetV2 | 5 ms | 1 ms | 3 | 147.87 [129.49–148.99] | 59.82 | 80.19 [77.77–84.23] | 8×1 + 16×8, 3/3 |
| MobileNetV2 | 5 ms | 4 ms | 3 | 130.86 [115.06–141.49] | 72.12 | 91.30 [87.75–95.10] | 8×1 + 16×8, 3/3 |
| ResNet50 | 0.5 ms | 0 ms | 5 | 109.41 [96.53–124.71] | 144.61 | 187.01 [159.49–211.59] | 8×1 + 16×8, 5/5 |
| ResNet50 | 0.5 ms | 1 ms | 5 | 119.32 [104.99–142.05] | 128.40 | 167.16 [160.01–189.35] | 8×1 + 16×8, 4/5; 24×8, 1/5 |
| ResNet50 | 0.5 ms | 2 ms | 5 | 121.97 [104.86–132.31] | 133.75 | 173.35 [168.06–197.54] | 8×1 + 16×8, 2/5; 24×8, 3/5 |
| ResNet50 | 0.5 ms | 4 ms | 5 | 149.98 [143.50–171.49] | 106.53 | 151.00 [130.56–157.76] | 24×8, 5/5 |
| ResNet50 | 2 ms | 0 ms | 3 | 105.76 [84.95–109.47] | 107.89 | 158.64 [149.55–212.43] | 8×1 + 16×8, 3/3 |
| ResNet50 | 2 ms | 1 ms | 3 | 102.09 [97.69–108.68] | 101.85 | 154.20 [149.19–168.68] | 8×1 + 16×8, 3/3 |
| ResNet50 | 2 ms | 4 ms | 3 | 112.25 [106.06–125.05] | 123.03 | 150.94 [128.22–155.56] | 8×1 + 16×8, 3/3 |
| ResNet50 | 5 ms | 0 ms | 3 | 114.47 [110.86–119.50] | 89.58 | 111.06 [102.54–114.05] | 8×1 + 16×8, 3/3 |
| ResNet50 | 5 ms | 1 ms | 3 | 113.99 [111.11–116.72] | 97.36 | 120.52 [109.21–125.09] | 8×1 + 16×8, 3/3 |
| ResNet50 | 5 ms | 4 ms | 3 | 107.91 [93.69–110.39] | 77.44 | 94.81 [90.12–115.54] | 8×1 + 16×8, 3/3 |

## 4. Main findings

### 0.5 ms per-model arrival

This is the clearest result. A 4 ms collection wait consistently formed three full batches of eight for both models in all five repeats.

- MobileNetV2: throughput rose from 146.01 to 199.23 Jobs/s (+36.4%); P95 fell from 137.53 to 111.22 ms (-19.1%).
- ResNet50: throughput rose from 109.41 to 149.98 Jobs/s (+37.1%); P95 fell from 187.01 to 151.00 ms (-19.3%).

The 0/1 ms settings consistently left eight Jobs as single inferences. The 2 ms setting improved batch formation in some, but not all, repeats. Four milliseconds was sufficient to collect all 24 requests into three full batches.

### 2 ms per-model arrival

All three wait settings produced the same batch-size pattern: eight single Jobs and two full batches of eight. Increasing wait to 4 ms did not create larger or more numerous batches. The measured throughput/P95 differences are comparatively small and should not justify a general 4 ms wait.

### 5 ms per-model arrival

Again, all wait settings produced the same batch-size pattern. MobileNetV2 favored 1 ms for throughput and P95, while ResNet50 favored 0 ms for throughput and 4 ms for P95. This is a direct example of a model-specific latency/throughput trade-off rather than one universal best wait.

## 5. Interpretation

T26 and T27 together show that the relevant rate is the arrival rate for a specific model queue, not the aggregate request rate across all models.

For example:
- T26 alternated two models at 0.5 ms overall, so each model received a new request about every 1 ms. A 1 ms wait was the best global compromise.
- T27 used one model at 0.5 ms, so that model received a request every 0.5 ms. A 4 ms wait allowed eight compatible requests to accumulate and consistently formed full batches.

This supports a future per-model adaptive wait based on observed arrival rate, queue depth and oldest-job age. It does not yet justify enabling such a policy: the experiments are synthetic and do not represent a captured production trace.

## 6. Decision

- Keep the global default at 1 ms for now.
- Do not globally increase wait to 4 ms.
- A 4 ms wait is a promising per-model option only when same-model requests arrive rapidly enough to fill the batch within the latency budget.
- When the same-model arrival interval is 2 or 5 ms, waiting 4 ms did not improve batch-size distribution.
- Batch size 1 remains the default; batch size 8 remains opt-in.
- Before implementing adaptive wait, add per-model arrival-rate, queue-depth and oldest-job-age telemetry, then replay a real target-application trace.

## 7. Validation and artifacts

- 76/76 valid real-GPU runs passed.
- 1,824/1,824 Jobs completed; zero failures and zero unfinished Jobs.
- 0.5 ms homogeneous cases: five repeats per model/wait setting.
- 2 ms and 5 ms homogeneous cases: three repeats per model/wait setting.
- Raw per-run data: logs/t27_repeats/homogeneous_per_run.csv.
- Aggregate data: logs/t27_repeats/homogeneous_aggregate.json.
- Workload manifests: logs/workloads/t27_homogeneous_*.json.

## 8. Remaining work

- [ ] Add per-model queue-depth and oldest-job-age telemetry.
- [ ] Replay a recorded target-application arrival trace.
- [ ] Evaluate batch sizes 2 and 4 against batch size 8 for slower per-model arrival rates.
- [ ] Only implement adaptive wait after repeated tests show improvement within an explicit latency budget.
