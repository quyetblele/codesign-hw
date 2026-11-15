# T24 — Parallel preprocessing and I/O Binding pilot

**Date:** 2026-11-13  
**Status:** Parallel preprocessing pilot integrated as an opt-in GPU batch option; medium, burst and saturated workload comparisons PASS (three repeats per condition). I/O Binding remains a microbenchmark only.  
**Hardware:** NVIDIA RTX 5060 Laptop GPU  
**Runtime:** ONNX Runtime 1.23.2, CUDAExecutionProvider  
**Branch:** feature/t14-precision-baseline  
**Repository state:** local changes only; no commit, push or merge.

## 1. Motivation

T23 established that batch-8 improves throughput on medium/burst/saturated workloads, but batch execution still includes CPU image decode, resize, center crop, normalization and tensor concatenation. A stage-level pilot showed that preprocessing eight images sequentially costs more time than the model inference itself for the tested MobileNetV2 workload.

T24 therefore measured I/O Binding and CPU preprocessing concurrency separately before changing the production path.

## 2. I/O Binding microbenchmark

The same warmed dedicated batch-8 session was used for both methods. The input tensor was preprocessed once and reused; I/O Binding used a CPU input binding and CPU output binding, with the binding reused across calls. Each method had warmup calls and three timed repeats.

| Model | session.run CPU→GPU→CPU | I/O Binding CPU input/CPU output | I/O Binding CPU input/CUDA output then CPU copy | I/O Binding resident CUDA input/CPU output | CUDA upload each call/CPU output |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | 6.877 ms | 5.389 ms | 5.799 ms | 5.441 ms | 6.877 ms |
| ResNet50 | 18.530 ms | 17.359 ms | 17.377 ms | 17.009 ms | 17.976 ms |

All methods matched the reference output exactly. The resident CUDA input path is only marginally faster than CPU input binding for ResNet50, and constructing/uploading a CUDA OrtValue on every call removes the benefit (MobileNetV2 returns to 6.877 ms; ResNet50 is 17.976 ms). This supports the conclusion that I/O Binding is most useful when preprocessing already produces device-resident tensors or when transfers can be overlapped, rather than merely wrapping the same CPU NumPy input.

These figures isolate the inference call with a preprocessed tensor; they do not include image decode/preprocessing or the cost of constructing a new binding for every request. They should not be interpreted as end-to-end pipeline gains.

I/O Binding with CPU input still requires the runtime to move the tensor to CUDA. The official ONNX Runtime documentation explains that CPU inputs are copied to the execution provider during Run, while binding inputs already resident on the target device avoids that transfer. It also recommends device-local input/output binding when using a user compute stream. See https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html and https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html.

A true zero-copy path would require preprocessing to produce a GPU-resident tensor or a carefully managed device buffer. The current image pipeline produces NumPy tensors on the CPU, so I/O Binding is not integrated into the production backend yet.

## 3. CPU preprocessing concurrency

Eight images were decoded and preprocessed with the existing preprocessing function. Each configuration used a persistent ThreadPoolExecutor and was measured over three repeats of 50 batches.

| CPU preprocessing workers | Median time per 8-image batch |
|---:|---:|
| 1 | 31.74 ms |
| 2 | 19.31 ms |
| 4 | 15.09 ms |
| 8 | 18.90 ms |

Four workers reduced preprocessing time by approximately 52.5% versus sequential processing. Eight workers were slower than four, indicating that more CPU threads do not continue to improve this workload.

## 4. End-to-end GPU validation

The existing saturated 192-Job workload was run three times with one GPU worker, batch size 8 and identical workload manifests. The only changed variable was the number of CPU preprocessing workers.

| Configuration | Throughput median | P95 latency median | Execution P95 median | Peak VRAM median | Prepare median |
|---|---:|---:|---:|---:|---:|
| Batch 8, preprocess 1 | 155.41 jobs/s | 1,163.36 ms | 70.72 ms | 1,690 MB | 7.50 s |
| Batch 8, preprocess 4 | 191.45 jobs/s | 945.63 ms | 45.70 ms | 1,693 MB | 8.80 s |

With four preprocessing workers:

- Throughput increased by approximately 23.1%.
- P95 latency decreased by approximately 18.7%.
- Execution P95 decreased by approximately 35.4%.
- Peak VRAM was effectively unchanged.
- Preparation time increased by about 1.3 seconds to create the persistent CPU worker pool.
- All three runs completed 192/192 Jobs with zero failures or unfinished work.

Raw per-run and aggregate metrics are retained in logs/t24_repeats/saturated_preprocess_workers_per_run.csv and logs/t24_repeats/saturated_preprocess_workers_aggregate.json.

## 5. Worker-count and preprocessing-thread interaction

The matrix below compares three-repeat medians. W1/P4 means one GPU worker with four CPU preprocessing threads; W2/P2 means two GPU workers, each with two preprocessing threads (four preprocessing threads in total).

| Load | Configuration | Throughput | P95 latency | Execution P95 | Peak VRAM | Process CPU mean / P95 |
|---|---|---:|---:|---:|---:|---:|
| Medium | W1/P1 | 154.81 jobs/s | 296.48 ms | 81.90 ms | 1,688 MB | 100.5% / 120.2% |
| Medium | W1/P4 | 213.09 jobs/s | 214.76 ms | 62.40 ms | 1,661 MB | 102.4% / 120.3% |
| Medium | W2/P1 | 204.92 jobs/s | 223.38 ms | 99.90 ms | 2,898 MB | 102.6% / 120.2% |
| Medium | W2/P2 | 208.69 jobs/s | 214.98 ms | 102.34 ms | 2,911 MB | 103.1% / 120.3% |
| Burst | W1/P1 | 148.44 jobs/s | 320.22 ms | 70.23 ms | 1,672 MB | 100.1% / 120.2% |
| Burst | W1/P4 | 209.78 jobs/s | 226.03 ms | 56.13 ms | 1,663 MB | 102.5% / 120.3% |
| Burst | W2/P1 | 213.89 jobs/s | 222.36 ms | 94.12 ms | 2,886 MB | 102.5% / 120.4% |
| Burst | W2/P2 | 214.25 jobs/s | 221.46 ms | 112.03 ms | 2,894 MB | 103.7% / 120.5% |
| Burst | W2/P4 | 195.68 jobs/s | 242.90 ms | 121.47 ms | 2,903 MB | 103.5% / 120.6% |
| Saturated | W1/P1 | 155.41 jobs/s | 1,163.36 ms | 70.72 ms | 1,690 MB | 101.0% / 120.6% |
| Saturated | W1/P4 | 191.45 jobs/s | 945.63 ms | 45.70 ms | 1,693 MB | 107.9% / 165.0% |
| Saturated | W2/P1 | 233.38 jobs/s | 765.01 ms | 139.36 ms | 2,879 MB | 105.8% / 139.3% |
| Saturated | W2/P2 | 241.97 jobs/s | 741.75 ms | 119.89 ms | 2,913 MB | 108.3% / 180.3% |
| Saturated | W2/P4 | 234.29 jobs/s | 734.58 ms | 88.93 ms | 2,890 MB | 108.4% / 164.8% |

Interpretation:

- Medium and burst: one GPU worker with four preprocessing threads is the best balanced result. It is faster than two GPU workers in the medium workload while using about 1.2 GB less VRAM. On burst, two GPU workers add only about 2% throughput over W1/P4 while nearly doubling VRAM.
- Saturated: two GPU workers with two preprocessing threads each gives the highest observed throughput (241.97 jobs/s), about 26.4% above W1/P4, and reduces P95 latency from 945.63 ms to 741.75 ms. It uses about 2.91 GB VRAM and raises process CPU P95 to 180.3%; use only when both CPU and VRAM headroom are available.
- Two GPU workers with four preprocessing threads each (eight CPU preprocessing threads total) is not recommended: burst throughput drops to 195.68 jobs/s and execution P95 rises to 121.47 ms. Do not scale CPU preprocessing threads linearly with GPU worker count.
- Process CPU percentage can exceed 100% because it is measured across multiple logical CPU cores. These values are workload telemetry, not a direct CPU saturation percentage.
- All 42 runs in this worker/preprocessing matrix completed every accepted Job with zero failures or unfinished work.

Raw per-run and aggregate matrix data is saved in logs/t24_repeats/gpu_workers_preprocess_matrix_per_run.csv and logs/t24_repeats/gpu_workers_preprocess_matrix_aggregate.json.

## 6. Production changes

Added an opt-in persistent CPU preprocessing executor to the GPU backend:

- Constructor option: preprocess_workers (default 1).
- CLI option: --gpu-preprocess-workers N.
- Worker pool is created during backend prepare and shut down during close.
- executor.map preserves the original image order.
- The existing preprocessing function and normalization remain unchanged.
- Parallel preprocessing requires batch_warmup_size greater than 1 and is GPU-only.
- The CLI rejects parallel preprocessing when batch size is 1.
- Resource-aware batching is explicitly rejected by the CLI until its service-time profile includes batch-size and preprocessing-worker configuration. Batch experiments currently use gpu-only scheduling.

Recommended experimental command for high-load testing:

~~~
PYTHONPATH=src .venv/bin/python -m edge_scheduler.main   --scheduler gpu-only --gpu-workers 1   --gpu-batch-size 8 --gpu-batch-wait-ms 2   --gpu-preprocess-workers 4   --manifest logs/workloads/t23_saturated_192.json   --root /home/quyet/t04_github_upload/t14_precision_worktree   --output-dir logs/t24_reproduction   --warmup 5 --monitor-interval 0.05   --max-sample-age 1 --timeout 60 --shutdown-timeout 60   --require-gpu-metrics
~~~

Default remains batch size 1 and preprocess workers 1.

## 7. Tests and decision

- Dedicated preprocessing executor lifecycle and shutdown: PASS.
- CPU backend rejects GPU-only parallel preprocessing: PASS.
- CLI validates the GPU batch/preprocessing configuration: PASS.
- Saturated 192-Job real-GPU workload: 3/3 runs PASS, 192/192 completed each.
- Full regression with real GPU integration enabled: **199/199 tests PASS**.
- pip check, compileall and git diff --check: PASS.

Decision:

- Keep preprocess_workers=1 as the default.
- For medium/burst batch-8 on this RTX 5060, use one GPU worker with four preprocessing threads as the best balanced pilot. For saturated load, two GPU workers with two preprocessing threads each gave the highest measured throughput, but needs about 2.91 GB VRAM and high CPU headroom.
- Medium and burst gains were confirmed across three repeats. Low-load behavior has not yet been measured with parallel preprocessing; retain the default of one preprocessing worker there.
- Keep I/O Binding as a follow-up experiment; CPU preprocessing was the larger end-to-end opportunity in this pipeline.

## 8. Remaining work

- [x] Repeat preprocessing-worker comparison on medium and burst workloads for three repeats each.
- [x] Test two GPU workers with 1/2/4 preprocessing threads per worker on medium/burst/saturated workloads; identify oversubscription.
- [ ] Evaluate I/O Binding with a GPU-resident preprocessing path and include transfer costs.
- [ ] Measure CPU utilization, power, temperature and sustained throughput.
- [ ] Validate on Jetson/Edge hardware before deployment claims.
