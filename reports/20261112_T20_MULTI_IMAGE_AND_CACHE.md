# T20 — Multi-image workload and preprocessing-cache investigation

**Date:** 2026-11-12  
**Branch:** feature/t14-precision-baseline  
**Publication status:** local worktree only; no commit, push, or merge.

## 1. Acceptance

- **PASS:** 24 real JPEG images from 24 distinct Oxford-IIIT Pet test-split breed labels downloaded and verified.
- **PASS:** 48/48 scheduler trials completed and passed (4 policies × 4 workload patterns × 3 repeats).
- **PASS:** all 48 trials used all 24 distinct input images, with the same per-pattern manifest reused across policies and repeats.
- **PASS:** independent raw-log audit validated 48 runs, 1,152 Jobs, 4,608 lifecycle events, and 993,407 bytes of resource logs; zero failed runs.
- **PASS:** preprocessing cache diagnostic verified output equality and bounded LRU behavior; no production backend/scheduler code changed.
- **PASS:** 159/159 full regression tests; pip check, Python compileall and git diff --check.
- **PASS:** seven T20-specific tests pass (multi-input manifest determinism, coverage, validation, report profile path, cache LRU/eviction and statistics).

## 2. Dataset preparation

Source: Oxford-IIIT Pet, test split, exposed through the timm/oxford-iiit-pet dataset viewer.

- Folder: data/external/oxford_iiit_pet_sample/
- Images: 24; distinct breed labels: 24.
- Resolution range: width 300–650 px; height 256–500 px.
- Selection: deterministic, one image per distinct label from the first 100 test rows; seed 20261113.
- Dataset manifest SHA-256: 543c1bb99945fd2a39e190631bb49eafb9951b88407a090a13f9fba0446c4eb0.
- Every image is verified as decodable and has a SHA-256 checksum, source image ID, breed label, dimensions and file size in manifest.json.
- The local Git common exclude ignores this sample folder; the images are not staged or pushed.

The Oxford VGG page describes 37 categories, roughly 200 images per class, and variation in scale, pose and lighting. It states CC BY-SA 4.0 and explicitly notes that photograph copyright remains with the original owners. This subset is a performance input set, not a claim of model accuracy or generalization.

Attribution: Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman and C. V. Jawahar, “Cats and Dogs,” CVPR 2012. See DATASET_CARD.md in the sample folder.

## 3. Multi-image scheduler benchmark

Run directory: logs/benchmark_t20/20261112T164641Z_5235d8aa/

Configuration:
- 24 Jobs per trial; each Job uses a distinct image.
- 12 MobileNetV2 and 12 ResNet50 Jobs per trial.
- Four policies: CPU-only, GPU-only, round-robin, resource-aware.
- Four arrival patterns: low, medium, high, burst.
- Three repeats per policy/pattern.
- Total: 48 trials and 1,152 Jobs.
- Identical manifest SHA-256 for all policies/repeats within each pattern.
- Timed runs have CUDA operator tracing disabled.

### Median of run-level metrics

| Workload | Policy | Valid repeats | Throughput jobs/s | Run P95 latency ms | Queue P95 ms |
|---|---|---:|---:|---:|---:|
| low | CPU-only | 3 | 20.22 | 342.96 | 318.57 |
| low | GPU-only | 3 | 23.76 | 60.88 | 45.00 |
| low | round-robin | 3 | 23.82 | 69.68 | 51.05 |
| low | resource-aware | 3 | 23.85 | 49.73 | 28.78 |
| medium | CPU-only | 3 | 20.19 | 727.29 | 679.22 |
| medium | GPU-only | 3 | 57.21 | 45.71 | 29.24 |
| medium | round-robin | 3 | 57.30 | 36.35 | 19.98 |
| medium | resource-aware | 3 | 57.51 | 40.70 | 17.97 |
| high | CPU-only | 3 | 22.43 | 802.07 | 777.54 |
| high | GPU-only | 3 | 81.85 | 103.87 | 91.55 |
| high | round-robin | 3 | 107.83 | 54.01 | 37.95 |
| high | resource-aware | 3 | 113.60 | 45.22 | 26.39 |
| burst | CPU-only | 3 | 21.85 | 646.70 | 621.72 |
| burst | GPU-only | 3 | 54.67 | 80.87 | 67.74 |
| burst | round-robin | 3 | 56.76 | 61.72 | 46.40 |
| burst | resource-aware | 3 | 57.75 | 56.26 | 44.35 |

### Paired resource-aware vs round-robin comparison

For each pattern, the same manifest and repeat index are paired:

| Workload | Median P95 delta (resource-aware − round-robin) | Resource-aware P95 wins |
|---|---:|---:|
| low | −11.35 ms | 2/3 |
| medium | −5.30 ms | 2/3 |
| high | −9.79 ms | 3/3 |
| burst | −5.45 ms | 3/3 |

Resource-aware had lower P95 in 10/12 paired trials and higher throughput in 10/12 paired trials. It was strongest at high load and burst. Round-robin had the lowest median P95 at medium load (36.35 ms versus 40.70 ms). Therefore, do not claim that resource-aware wins every workload; the result supports keeping multiple policies and reporting load-dependent trade-offs.

Independent audit:
- File: logs/benchmark_t20/20261112T164641Z_5235d8aa/independent_audit.json
- 48/48 raw runs passed.
- Each run's jobs.csv, replay.csv, events.jsonl and resources.csv were checked against its exact manifest and configured devices.
- Each Job had one ACCEPTED, DISPATCHED, STARTED and COMPLETED event; model/input refs and lifecycle timestamps matched the manifest.

## 4. Preprocessed-image cache A/B

Diagnostic script: scripts/t20_preprocess_cache_probe.py

This is an isolated experiment. It does not modify OnnxBackend or the scheduler. Both paths perform repository path resolution, provider checks, ONNX session.run and output validation. The cached path skips only preprocess_image on a cache hit. Cache key is resolved path + mtime_ns + file size; LRU is bounded at 64 MiB. All cached outputs were compared with reference outputs and matched.

### Reuse case

24 images, each reused four times (96 inference calls/repeat), three repeats:

| Model | Uncached median ms | Cached median ms | Observed speedup | Cache hits/repeat |
|---|---:|---:|---:|---:|
| MobileNetV2 | 9.030 | 3.593 | 2.51× | 72/96 |
| ResNet50 | 11.857 | 7.597 | 1.56× | 72/96 |

The 24 preprocessed tensors occupied 14,450,688 bytes; no eviction occurred. The 75% hit rate is why the cache helped.

### Unique-image case

24 images, each used once per measured repeat, three repeats:

| Model | Uncached median ms | Cached median ms | Observed ratio | Cache hits/repeat |
|---|---:|---:|---:|---:|
| MobileNetV2 | 8.702 | 9.557 | 0.91× | 0/24 |
| ResNet50 | 12.556 | 13.839 | 0.91× | 0/24 |

With no repeated image references, the cache had no hits and added roughly 9–10% overhead in this test. The ratio is descriptive, not a formal statistical claim.

### Decision

- Do **not** add an unconditional preprocessed-image cache to the production backend for unique live camera frames.
- Consider a bounded LRU only for workloads that demonstrably reuse immutable input files or retry the same image.
- If a production cache is later considered, instrument hit rate, memory cap, eviction and stale-file invalidation; retain a no-cache mode and compare with the same manifest.
- The cache experiment does not measure pure H2D/D2H transfer or CUDA kernel time.

## 5. Remaining limitations

1. This is a 24-image subset from one animal dataset, not a broad general-purpose image benchmark.
2. Breed classification accuracy was not evaluated; the repository models are existing ImageNet ONNX models.
3. Three repeats are useful for a pilot but are not a formal significance test.
4. The benchmark uses the current laptop/WSL environment and does not establish performance on Jetson or other hardware.
5. Kernel-level CUDA timing remains unavailable in the current ONNX Runtime build. Official ONNX Runtime documentation says CUDA kernel profiling requires CUPTI and a build enabled with --enable_cuda_profiling; the existing trace has CUDA provider Node events but no Kernel-category events.

## 6. Next steps

1. Add a second image set with non-pet object categories and a broader resolution range; retain dataset license/attribution metadata.
2. Profile scheduler decision and queue stages with lightweight timestamps, then validate instrumentation overhead.
3. Use the multi-image baseline to investigate high-load worker utilization and the intermittent SW Power Cap; do not change GPU power limits or clock settings.
4. Compare one versus two GPU workers in an isolated experiment only after verifying ONNX session ownership and worker concurrency safety.
5. Keep dynamic batching as a later controlled experiment.

## 7. Reproduction

From the project root:

    .venv/bin/python scripts/t20_prepare_pet_sample.py --count 24 --seed 20261113
    PYTHONPATH=src:scripts .venv/bin/python scripts/t20_multimage_benchmark.py \
      --profile logs/profiling/20261112T131955Z_d108e3aa/profile.json \
      --dataset-manifest data/external/oxford_iiit_pet_sample/manifest.json \
      --jobs 24 --repeats 3 --seed 20261113
    PYTHONPATH=src:scripts .venv/bin/python scripts/t20_preprocess_cache_probe.py \
      --dataset-manifest data/external/oxford_iiit_pet_sample/manifest.json \
      --models mobilenetv2 resnet50 --repeats-per-image 4 --repeats 3

Official references:
- Oxford-IIIT Pet: https://www.robots.ox.ac.uk/~vgg/data/pets/
- Dataset card: https://huggingface.co/datasets/timm/oxford-iiit-pet
- NVIDIA NVML clock event reasons: https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlClocksEventReasons.html
- ONNX Runtime profiling tools / CUPTI: https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html
