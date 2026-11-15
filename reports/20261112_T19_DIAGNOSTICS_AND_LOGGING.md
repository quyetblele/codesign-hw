# T19 — GPU diagnostics, Windows/WSL cross-check and reliable event logs

Date: 2026-11-12. Branch: feature/t14-precision-baseline. All changes are local, not pushed, committed or merged.

## 1. Acceptance summary

- PASS: 5,000/5,000 ResNet50 GPU-only Jobs; 0 failed.
- PASS: 20,000/20,000 lifecycle events written; 0 dropped; independent raw-log audit PASS.
- PASS: 152/152 regression tests, pip check, Python compilation, git diff --check.
- PASS: T19 stage timing on two models, 3 repeats of 100 measurements per stage.
- PARTIAL: SW Power Cap occurs intermittently; its causal effect on throughput is not established.

## 2. Initial 5,000-Job failure and fix

The initial 5,000-Job test completed all inference Jobs but was FAILED because Metrics Collector dropped 11,226 of 20,000 lifecycle events when its bounded queue (8,192 entries) filled. The previous raw log cannot be accepted as a complete trace.

Minimal changes to src/edge_scheduler/runtime/metrics_collector.py:
- Default queue capacity raised to 32,768.
- Batch flush of events/jobs every 64 records or 0.25 seconds, whichever comes first.
- Explicit flush barrier retained; data are flushed on shutdown.
- Queue-full errors are still visible; the collector remains bounded and does not promise arbitrarily large bursts are lossless.
- A synthetic 3,000-Job / 12,000-event regression test was added. Queue-full-fail tests still pass.

Corrected run:
logs/demo_t18_sustained_event_api_fixed/20261112T160934Z_57af0ebb

- Summary: passed; 5,000 accepted, completed and reconciled; 0 failed.
- Collector: written_events=20,000; dropped_events=0; no error.
- Independent audit: exactly 5,000 Jobs, 5,000 replay rows, 20,000 lifecycle events, correct model/input, expected IDs, and valid state transitions: PASS.
- Raw audit: t19_stress_raw_audit.json inside the corrected run.
- Throughput: 72.489 Jobs/s.
- Batch latency P95: 65,064 ms; device queue wait P95: 64,035 ms.
- Execution time per Job: mean 13.661 ms; P95 18.150 ms.

Do not confuse 65-second batch queueing latency with ONNX execution time. Do not claim an experimental speedup from comparing one corrected run to one failed run.

## 3. GPU clock event API and Windows-host validation

NVIDIA's supported nvmlDeviceGetCurrentClocksEventReasons API supersedes deprecated nvmlDeviceGetCurrentClocksThrottleReasons. In one live WSL comparison the old API returned 0x0 and the new API returned 0x4. The T18 sampler now collects the new mask and separately stores the legacy mask.

A 16-run benchmark with the new API passed and recorded 1,006 samples, of which 208 were active-phase; all showed 0x0. This does not rule out events under sustained workload.

On the corrected GPU-only 5,000-Job run:
- NVML 100-ms active samples: 88/689 showed 0x4; 601/689 showed 0x0.
- 0x4 means SW Power Cap, not a thermal slowdown reason.
- Windows-host nvidia-smi monitor: 10/104 samples had SW Power Cap Active; among the 74 samples overlapping the WSL run, 6 were Active.
- NVML temperature maximum 69 °C, measured power maximum 48.862 W, reported enforced limit 75 W. This does not demonstrate the 75 W limit itself being reached.
- No Windows SW Thermal Slowdown active-state samples were observed.
- Cumulative SW Thermal Slowdown and SW Power Capping counters sometimes rose together even while instantaneous flags were Not Active, including while GPU utilization was zero. The counter interpretation in this setup remains unresolved.

Evidence: logs/demo_t18_sustained_event_api_fixed/hardware/nvml_samples.jsonl and logs/benchmark/20261112_host_crosscheck_5000.json.

Interpretation: Power-cap events are intermittent and observed by both environments. The actual laptop power policy and any causal performance impact remain to be established. No clock, fan or power limit was modified.

## 4. Independent T19 stage measurements

Script: scripts/t19_stage_breakdown.py
Input: inputs/test.jpg; CUDAExecutionProvider; TF32=false; cuDNN EXHAUSTIVE.
Each stage: 3 repeats x 100 timed calls/model. Model session creation and warm-up excluded.
Preallocated GPU I/O result matched normal output within rtol=atol=1e-4.

| Stage, median milliseconds | MobileNetV2 | ResNet50 |
|---|---:|---:|
| Decode + resize + normalize | 5.077 | 4.718 |
| ONNX session.run with CPU input/output | 3.384 | 6.332 |
| ONNX with resident CUDA input/output | 3.302 | 6.269 |
| Full production backend.infer | 9.610 | 12.655 |
| Create CUDA OrtValue from numpy | 0.260 | 0.128 |

Raw: logs/profiling/t19_stages/t19_20261112T162323Z/t19_stage_breakdown.json

Image preprocessing is a material fraction of total per-Job time; resident GPU input/output barely changes median execution in this case. These separately timed distributions are not additive. CPU-input session.run includes copies and ORT overhead; GPU-resident I/O still includes ORT and synchronization, and OrtValue creation includes allocation, not pure H2D.

One repeated image does not establish real-data cache benefits, model accuracy, or multi-device generalization.

## 5. Remaining work (T20 proposals)

1. Use multiple diverse input images for fair evaluation; do not optimize exclusively for test.jpg caching.
2. Compare repeatable CPU preprocessing options and I/O methods under identical manifests, preserving exact preprocessing semantics.
3. Profile GPU kernel timeline and inter-Job idle gaps with ONNX Runtime operator traces; keep trace disabled in throughput comparisons.
4. Assess a second GPU worker only in an isolated branch/experiment: current backend assumes serial ownership of a session.
5. Evaluate low/medium/high/burst after any change. The five-repeat T18 evidence supports a consistent Resource-aware P95 win at high load, not at every load.
6. For bursts above collector capacity, design real backpressure/durable spooling if strict zero-event-loss is required.

## 6. Reproduction

Run from /home/quyet/t04_github_upload/t14_precision_worktree:

    .venv/bin/python -m pip check
    T06_TEST_GPU=1 T08_TEST_GPU=1 make test
    PYTHONPATH=src .venv/bin/python scripts/t19_stage_breakdown.py --models mobilenetv2 resnet50 --runs 100 --repeats 3 --warmup 5

Official technical references:
- https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlClocksEventReasons.html
- https://docs.nvidia.com/deploy/nvidia-smi/
- https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
- https://onnxruntime.ai/docs/api/python/api_summary.html


## 7. Cross-check against additional CPU/GPU stage profile

A separate diagnostic artifact also exists at:
logs/t19_stage_profile/20261112T162128Z/

It reports 300 measured ResNet50 runs/device and is directionally consistent with the independent T19 measurements above:

| Metric (median / P95, ms) | CPU | GPU |
|---|---:|---:|
| Preprocessing | 4.853 / 6.230 | 4.864 / 6.646 |
| ONNX session.run | 63.074 / 71.027 | 6.366 / 11.366 |
| End-to-end | 68.514 / 77.140 | 11.646 / 17.215 |

The profile recorded 3,722 ORT trace events, including 3,660 CUDA-provider Node events but zero Kernel-category events. CUDA operator placement is verified, yet the available trace cannot quantify individual CUDA kernel gaps or execution times. NVIDIA CUPTI and an ONNX Runtime build with CUDA profiling support would be needed to attach device-kernel timing; do not infer zero kernel activity from the absence of Kernel-category events.

The project worktree currently has only one image, inputs/test.jpg. Therefore a representative multi-image performance benchmark has not yet been performed.

Reference: https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html
