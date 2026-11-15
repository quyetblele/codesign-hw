# T25 — Bounded batch collection wait tuning

**Date:** 2026-11-13  
**Status:** PASS — 48 real-GPU runs, three repeats for each of four wait windows and four workload profiles.  
**Hardware:** NVIDIA RTX 5060 Laptop GPU  
**Runtime:** ONNX Runtime 1.23.2, CUDAExecutionProvider  
**Configuration:** gpu-only, one GPU worker, batch size 8, four preprocessing threads.  
**Repository state:** local changes only; no commit, push or merge.

## 1. Objective

T23 used a 2 ms batch collection deadline. T24 improved CPU preprocessing, so T25 checks whether the collection wait should remain 2 ms or be shortened. The wait is only used while the GPU worker is trying to collect compatible same-model jobs. A full batch already present in the queue starts immediately.

The CLI now accepts --gpu-batch-wait-ms 0 as an explicit no-wait mode. The controller already supports a zero deadline; the parser previously rejected it.

## 2. Method

- Workloads: low (12 Jobs, 100 ms spacing), medium (48 Jobs, 0.1 ms stagger), burst (48 simultaneous Jobs), saturated (192 simultaneous Jobs).
- Wait windows: 0, 1, 2 and 4 ms.
- Three repeats for every workload/wait combination: 48 total runs.
- Same manifests, one GPU worker, batch size 8 and preprocessing workers 4.
- The 2 ms control was rerun in the same T25 sweep with the same configuration to avoid comparing against the older T24 run set.
- All 48 runs completed every accepted Job with zero failures and zero unfinished work.

## 3. Results

Values are medians of three per-run measurements. P50/P95 are per-Job end-to-end latency; throughput is Jobs/s. Batch distribution counts Jobs, not batch calls.

| Workload | Wait | Throughput | P50 latency | P95 latency | Collection wait P95 | Batch-size distribution |
|---|---:|---:|---:|---:|---:|---|
| Low | 0 ms | 10.80 | 11.17 ms | 20.38 ms | 0.005 ms | 12 × 1 |
| Low | 1 ms | 10.78 | 12.35 ms | 18.73 ms | 1.153 ms | 12 × 1 |
| Low | 2 ms | 10.73 | 14.10 ms | 22.79 ms | 2.175 ms | 12 × 1 |
| Low | 4 ms | 10.73 | 16.68 ms | 21.30 ms | 4.168 ms | 12 × 1 |
| Medium | 0 ms | 217.88 | 133.99 ms | 210.78 ms | 0.019 ms | 48 × 8 |
| Medium | 1 ms | 199.98 | 147.20 ms | 220.68 ms | 0.021 ms | 48 × 8 |
| Medium | 2 ms | 204.00 | 148.82 ms | 217.85 ms | 0.024 ms | 48 × 8 |
| Medium | 4 ms | 211.88 | 138.45 ms | 216.63 ms | 0.024 ms | 48 × 8 |
| Burst | 0 ms | 208.54 | 142.37 ms | 228.21 ms | 0.053 ms | 48 × 8 |
| Burst | 1 ms | 221.28 | 137.13 ms | 214.76 ms | 0.058 ms | 48 × 8 |
| Burst | 2 ms | 202.62 | 150.60 ms | 234.59 ms | 5.669 ms | 48 × 8 |
| Burst | 4 ms | 208.98 | 152.13 ms | 227.08 ms | 0.086 ms | 48 × 8 |
| Saturated | 0 ms | 216.20 | 467.98 ms | 820.30 ms | 0.077 ms | 192 × 8 |
| Saturated | 1 ms | 225.88 | 458.85 ms | 786.33 ms | 0.084 ms | 8 × 1, 184 × 8 |
| Saturated | 2 ms | 204.17 | 520.25 ms | 880.49 ms | 0.160 ms | 8 × 1, 184 × 8 |
| Saturated | 4 ms | 227.65 | 463.90 ms | 799.22 ms | 0.088 ms | 192 × 8 |

Latency and throughput are noisy at three repeats; these are pilot medians, not formal confidence intervals.

## 4. Interpretation

- Low: no batches form (all 12 Jobs execute as singles). A 0 ms wait gives the lowest P50 and avoids adding an unnecessary collection delay. A 1 ms wait happened to give a lower P95 in this small sample, so the tail result should not be over-interpreted.
- Medium: all 48 Jobs formed six full batches at every wait setting. Zero wait gave the highest throughput and lowest P95; waiting did not improve batch formation.
- Burst: all 48 Jobs formed full batches at every wait setting. One millisecond gave the best observed throughput and P95. The 2 ms control showed a 5.669 ms collection-wait P95 despite a configured 2 ms deadline, illustrating that OS scheduling makes this a target, not a hard real-time bound.
- Saturated: 1 ms gave the lowest P95 (786 ms); 4 ms gave the highest throughput (227.65 jobs/s) with a slightly higher P95 (799 ms). The 2 ms control was consistently weaker in this pilot.

## 5. Decision

- Change the default batch collection wait from 2 ms to 1 ms. This is the best overall compromise across the tested workloads: low overhead at low load, good burst performance and the best saturated P95.
- Keep --gpu-batch-wait-ms 0 available. Use it when the arrival pattern is known to be low-rate or already fully queued (the medium test formed full batches without waiting).
- Keep 4 ms as an explicit saturated-throughput experiment, not the default; its throughput advantage over 1 ms was small and its P95 was higher.
- Do not claim the configured wait is a hard deadline. Actual wake-up and collection time can exceed the target due to OS scheduling.
- Batch size remains opt-in; default batch size is still 1. The 1 ms default only affects runs that enable batching.

## 6. Implementation and validation

- Added a finite, nonnegative CLI parser for the batch wait option; zero is accepted and negative/non-finite values are rejected.
- Changed CLI and Controller defaults from 2 ms to 1 ms.
- Added tests for default wait, explicit zero and negative rejection.
- T23 batching unit tests: 12/12 PASS.
- All 48 real-GPU workload runs: PASS, all Jobs completed.
- Static checks: compileall and git diff --check PASS.

Raw data:
- logs/t25_repeats/batch_wait_sweep_per_run.csv
- logs/t25_repeats/batch_wait_sweep_aggregate.json

## 7. Remaining work

- [ ] Extend the wait sweep to more arrival patterns and five repeats before claiming general optimality.
- [ ] Consider a runtime-adaptive wait only after collecting queue-age and arrival-rate telemetry.
- [ ] Keep resource-aware batching disabled until the scheduler can model batches as scheduling units rather than individual Jobs.
