# T18 — Hardware stability and repeatability audit (12/11/2026)

## 1. Scope

T18 extends the completed T15–T17 baseline with:
- Five repeats for every scheduler/workload pair (80 runs total).
- NVML hardware sampling at 100 ms and nvidia-smi dmon at 1 s.
- Per-run correlation of telemetry with the actual workload/drain phase; model preparation and warm-up are excluded from active-phase statistics.
- A separate sustained GPU-only ResNet50 run to sample clock-throttle reasons while the GPU is under continuous queued work.

No GPU clock, power limit, fan or driver setting was changed. No commit, push or merge was made.

## 2. Environment

- Host: DESKTOP-7MURFAA, WSL2 Ubuntu 22.04.
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU, 8,151 MiB reported VRAM.
- Driver: 582.05.
- Python 3.10.12; ONNX Runtime GPU 1.23.2; CUDA Runtime 12.8.90; cuBLAS 12.8.4.1; cuDNN 9.10.2.21.
- TF32=false; cuDNN convolution search EXHAUSTIVE.
- T11 profile: logs/profiling/20261112T131955Z_d108e3aa/profile.json.
- Same two ONNX models, input image and manifest-generation seed as T15.

## 3. T18 five-repeat scheduler benchmark

**PASS: 80/80 runs.** Four schedulers × four workloads × five repeats, with 48 jobs per run.

- 3,840 accepted/completed jobs; zero failed jobs.
- 15,360 lifecycle events.
- Independent raw-log audit: 80/80 runs validated; no duplicate/missing job lifecycle.
- 4,434 NVML samples at 100 ms; 439 dmon samples at 1 s.
- 1,026 NVML samples aligned to workload/drain; all 80 runs had at least two active-phase samples.
- Maximum replay jitter: 8.12 ms.
- dmon power samples above the 250 W sanity threshold: zero.
- Whole-capture NVML temperature: 42–58 °C; power: 5.291–29.752 W.
- Active-phase GPU utilization: mean 8.26% across all policies, with per-policy/workload medians shown below. CPU-only runs correctly report zero GPU utilization.

### Median P95 latency (ms) / throughput (jobs/s), five runs

| Workload | CPU-only | GPU-only | Round Robin | Resource-aware |
|---|---:|---:|---:|---:|
| Low | 393.58 / 22.10 | 27.34 / 26.73 | 28.16 / 26.74 | 30.34 / 26.70 |
| Medium | 1553.17 / 21.86 | 100.42 / 73.54 | 80.37 / 79.18 | 71.77 / 79.04 |
| High | 1813.91 / 21.04 | 217.56 / 81.39 | 142.66 / 97.93 | 102.11 / 106.11 |
| Burst | 1465.46 / 22.03 | 112.05 / 68.59 | 88.42 / 70.17 | 81.46 / 70.48 |

The two values in each cell are P95 latency then throughput. They are medians of per-run statistics, not pooled quantiles.

### Paired P95 comparison against Round Robin

| Workload | Resource-aware P95 change | Repeats with lower P95 | Throughput change |
|---|---:|---:|---:|
| Low | +7.7% | 2/5 | -0.2% |
| Medium | +4.4% | 2/5 | -0.2% |
| High | -25.8% | 5/5 | +8.6% |
| Burst | -7.9% | 4/5 | +1.3% |

A negative P95 change means lower latency. The comparison is paired by workload and repeat index. The median of paired percentage changes is not the same as the ratio of the two group medians; both statistics are retained in the output.

**Updated conclusion:** High-load is the strongest supported case for Resource-aware on this machine: P95 improved in all five paired repeats, with median paired throughput +8.6%. The earlier T15 three-repeat result suggested a Medium-load advantage, but T18 did not reproduce that consistently (only 2/5 paired repeats improved). Low-load still favours Round Robin, and Burst is a smaller/mixed benefit. Do not claim that Resource-aware wins at every workload.

### Repeat variability

Population coefficient of variation across the five repeats is descriptive, not a confidence interval:
- Resource-aware P95 CV: Low 9.41%, Medium 10.99%, High 21.33%, Burst 6.29%.
- Round Robin P95 CV: Low 19.19%, Medium 16.09%, High 13.72%, Burst 3.52%.
- At High, Resource-aware wins paired P95 in all five repeats, but its P95 variation is larger than Round Robin's. This is a trade-off worth further investigation.

### Active-phase GPU telemetry

Active-phase median GPU utilization by scheduler/workload:
- Low: CPU 0.0%, GPU-only 9.06%, Round Robin 7.42%, Resource-aware 8.79%.
- Medium: CPU 0.0%, GPU-only 22.00%, Round Robin 18.29%, Resource-aware 19.57%.
- High: CPU 0.0%, GPU-only 21.67%, Round Robin 24.20%, Resource-aware 23.80%.
- Burst: CPU 0.0%, GPU-only 19.62%, Round Robin 16.75%, Resource-aware 18.29%.

These are medians of per-run active-phase mean utilization. They are not process-specific; NVML reports whole-device utilization. They indicate that the benchmark does not saturate the GPU, but do not prove that kernels are idle between 100 ms samples.

## 4. Separate sustained GPU-only ResNet50 audit

Artifact directory: logs/demo_t18_sustained/

- Scheduler: GPU-only; workload: batch arrival; model: ResNet50.
- 2,000 accepted, 2,000 completed, zero failed; reconciled=true.
- Wall duration: 35.45 s; active workload/drain: 29.80 s.
- Throughput: 67.18 jobs/s.
- Latency: mean 14.95 ms; P50 14.87 ms; P95 28.16 ms; P99 29.34 ms.
- NVML: 352 samples overall, 297 in active phase.
- Active GPU utilization: mean 33.76%, max 39%.
- Temperature: 45–59 °C; active maximum 59 °C.
- Power: median 40.37 W; maximum 45.08 W.
- Enforced power limit reported by NVML: 75 W.
- GPU maximum temperature threshold reported by NVML: 89 °C; software slowdown threshold: 102 °C.

### Clock-throttle reason sampling

The sustained audit sampled NVML current clock-throttle reason masks at 100 ms:
- 226/297 active samples: 0x0 (no currently active reason reported).
- 71/297 active samples: 0x4.
- NVIDIA's NVML clock-event-reason definitions identify 0x4 as SW Power Cap. This is a software power-management clock cap, not a thermal slowdown reason.
- No thermal slowdown bit was present in these sampled masks.
- The maximum observed power was 45.08 W while NVML reported an enforced limit of 75 W. Therefore, the 0x4 samples do **not** prove that the reported 75 W limit itself was reached; the source of the software cap (e.g. platform/laptop power policy) is not isolated by this test.

The 59 °C maximum is below the reported GPU maximum temperature threshold of 89 °C. This supports the conclusion that the sustained test did not show a thermal-overtemperature condition. It does not prove that all thermal or power-management effects are absent.

### Counter discrepancy requiring follow-up

A paired 10-second idle probe on the Windows host showed both current SW Power Cap and SW Thermal Slowdown flags as Not Active, while the cumulative SW Power Capping and SW Thermal Slowdown counters advanced at roughly wall-clock rate and remained numerically identical. During the corrected 5,000-job test, the two counters again remained equal in the before/after snapshots. Treat these cumulative counters as unreliable on this driver/WSL stack; use the current event-reason bitmask as the primary evidence. The current-event mask is sampled, so short events between samples can still be missed.

### Corrected current-event API and 5,000-job retest (2026-11-12)

The initial 2,000-job test and the first 16-run probe used the deprecated NVML throttle-reason getter. NvmlSampler now prefers nvmlDeviceGetCurrentClocksEventReasons, records the legacy getter side-by-side for comparison, and records the supported event mask. NVIDIA marks the older getter deprecated in favour of the current clock-event API.

A corrected GPU-only ResNet50 run completed 5,000/5,000 jobs:
- 74.31 s wall time; 72.49 jobs/s; P95 end-to-end latency 65.06 s (batch queue wait dominates).
- 741 NVML samples overall; 689 samples aligned to workload/drain.
- Current event masks in the active phase: 0x0 = 601 samples; 0x4 = 88 samples. NVML defines 0x4 as SW Power Cap.
- Windows-host nvidia-smi.exe independently sampled 69 times during the active interval: SW Power Cap Active in 6 samples; SW Thermal Slowdown Active in 0; HW Thermal Slowdown Active in 0.
- GPU temperature 45–69 °C; NVML GPU maximum threshold 89 °C. Power peaked at 48.862 W; reported enforced power limit was 75 W.
- The intermittent SW Power Cap event is confirmed by two current-event interfaces. Its underlying source is not isolated; the measured peak below 75 W does not establish that the reported 75 W limit was reached.
- The event collector wrote all 20,000 lifecycle events with zero drops after its queue was raised from 8,192 to 32,768 and its writer changed to batch flushing (64 events or 250 ms). The 3,000-job/12,000-event unit stress test also passes.

Corrected run artifacts:
- logs/demo_t18_sustained_event_api_fixed/t18_sustained_report.md
- logs/demo_t18_sustained_event_api_fixed/t18_sustained_summary.json
- Pipeline run: logs/demo_t18_sustained_event_api_fixed/20261112T160934Z_57af0ebb/
- Windows-host cross-check: logs/benchmark/20261112_host_crosscheck_5000.json

## 5. Interpretation and next work

T18 shows:
1. The scheduling benchmark is reproducible enough to validate every run and compare five paired repeats.
2. Resource-aware's most consistent advantage is at high offered load, not at low or medium.
3. The GPU is not saturated by the current ResNet50 job pipeline (active utilization averaged 36.66% and peaked at 44% in the corrected 5,000-job run). The next engineering step should profile CPU preprocessing, worker dispatch and GPU enqueue gaps before adding dynamic batching.
4. The initial 2,000-job run used the deprecated NVML throttle-reason API. The corrected 5,000-job retest below uses nvmlDeviceGetCurrentClocksEventReasons and confirms intermittent SW Power Cap events (0x4). The exact source of the cap remains unknown.
5. Temperature did not approach the reported 89 °C GPU maximum during these tests; the corrected 5,000-job retest peaked at 69 °C.

### Proposed T19

Profile the GPU-only and Resource-aware paths by stage:
- Separate CPU preprocessing, scheduler decision, queue wait, H2D transfer, ONNX execution and D2H/postprocessing time.
- Check whether a single GPU worker/dispatch path leaves gaps between kernels.
- Compare one versus two GPU workers under the same manifest and NVML sampling.
- Keep dynamic batching as a later experiment; first establish whether dispatch or power management is the bottleneck.
- Re-run the same five-repeat manifest matrix after any change.

## 6. Reproduction and evidence

From /home/quyet/t04_github_upload/t14_precision_worktree:

    .venv/bin/python -m pip check
    T06_TEST_GPU=1 T08_TEST_GPU=1 make test
    PYTHONPATH=src .venv/bin/python scripts/t15_audit.py logs/benchmark/20261112T145615Z_27768f85
    PYTHONPATH=src .venv/bin/python scripts/t16_analyze.py logs/benchmark/20261112T145615Z_27768f85
    PYTHONPATH=src .venv/bin/python scripts/t18_summarize.py logs/benchmark/20261112T145615Z_27768f85

To repeat the 80-run hardware audit:

    PYTHONPATH=src .venv/bin/python scripts/t18_hardware_audit.py \
      --profile logs/profiling/20261112T131955Z_d108e3aa/profile.json \
      --output-dir logs/benchmark --jobs 48 --repeats 5 --warmup 5

To repeat the sustained GPU-only audit:

    PYTHONPATH=src .venv/bin/python scripts/t18_sustained_gpu_audit.py \
      --jobs 2000 --model resnet50 --warmup 5 --monitor-interval 0.1 \
      --timeout 300 --output-dir logs/demo_t18_sustained

Main benchmark artifacts: logs/benchmark/20261112T145615Z_27768f85/
Sustained audit artifacts: logs/demo_t18_sustained/
No GitHub push/merge or original-worktree changes were made.

## 7. Official references

- NVIDIA nvidia-smi documentation: clock event reasons and counters — https://docs.nvidia.com/deploy/nvidia-smi/
- NVIDIA NVML Clock Event Reasons — https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlClocksEventReasons.html
- ONNX Runtime Performance Tuning — https://onnxruntime.ai/docs/performance/tune-performance/
- ONNX Runtime Profiling Tools — https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html
