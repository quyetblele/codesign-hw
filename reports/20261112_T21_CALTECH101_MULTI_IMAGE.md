# T21 — Caltech-101 multi-image scheduler validation

**Date:** 2026-11-12  
**Branch:** feature/t14-precision-baseline  
**Publication status:** local worktree only; no commit, push or merge.

## 1. Acceptance

- **PASS:** 24 images from 24 distinct Caltech-101 object categories downloaded, decoded and SHA-256 verified.
- **PASS:** 48/48 trials completed (4 policies × 4 arrival patterns × 3 repeats).
- **PASS:** all 48 trials used all 24 distinct image inputs, with identical per-pattern manifests across policies and repeats.
- **PASS:** independent raw-log audit validated 48 runs, 1,152 Jobs and 4,608 lifecycle events; zero failed runs.
- **PASS:** T20/T21 multi-image manifest/report tests pass after making the runner dataset-agnostic.
- **PASS:** full GPU-enabled regression: 159/159 tests; pip check, compileall and git diff --check.
- **PARTIAL:** image-source licensing is not fully established in the retrieved CaltechDATA record; the sample is local-only and must not be redistributed pending confirmation.
- **OPEN:** CUPTI/kernel profiling and one-vs-two GPU worker concurrency remain future work.

## 2. Dataset and provenance

- Dataset viewer: bitmind/caltech-101, train split; 9,144 rows.
- Upstream dataset: Caltech 101, CaltechDATA record 20086.
- Sample: 24 images from 24 object categories; excludes BACKGROUND_Google.
- Resolution range: width 219–501 px; height 125–331 px.
- Total downloaded image bytes: 350,549.
- Manifest SHA-256: 99d0b6a8ad5cd293460673ff44cfd84b1e16e4cd619218b3ac798bfd6ad8b117.
- Folder: data/external/caltech101_sample/
- The dataset viewer mirror does not display a populated license field. The HuggingFaceM4 Caltech-101 loader/card declares CC BY 4.0, but the retrieved CaltechDATA record's Rights field is blank. The local sample therefore carries an explicit rights caveat and is excluded by the local Git common exclude. Do not redistribute these images until the original rights are confirmed.

Attribution: Li, F.-F., Andreeto, M., Ranzato, M., & Perona, P. (2022). Caltech 101 (1.0) [Data set]. CaltechDATA. https://doi.org/10.22002/D1.20086

## 3. Benchmark configuration

Run directory: logs/benchmark_t21/20261112T171825Z_f3dea032/

- 24 Jobs per trial, one distinct image per Job.
- 12 MobileNetV2 and 12 ResNet50 Jobs per trial.
- Policies: CPU-only, GPU-only, round-robin, resource-aware.
- Workloads: low, medium, high and burst.
- Three repeats per policy/pattern; 48 trials and 1,152 Jobs total.
- Identical input manifest per pattern across every policy/repeat.
- CUDA operator tracing disabled during timed trials.

### Median of run-level metrics

| Workload | Policy | Valid repeats | Throughput jobs/s | Run P95 latency ms | Queue P95 ms |
|---|---|---:|---:|---:|---:|
| low | CPU-only | 3 | 17.21 | 168.73 | 147.03 |
| low | GPU-only | 3 | 18.06 | 27.96 | 11.91 |
| low | round-robin | 3 | 18.03 | 35.83 | 1.74 |
| low | resource-aware | 3 | 18.08 | 24.90 | 5.48 |
| medium | CPU-only | 3 | 23.12 | 561.03 | 526.25 |
| medium | GPU-only | 3 | 53.57 | 30.02 | 18.32 |
| medium | round-robin | 3 | 53.71 | 40.51 | 7.99 |
| medium | resource-aware | 3 | 53.76 | 30.46 | 7.90 |
| high | CPU-only | 3 | 23.34 | 825.98 | 800.10 |
| high | GPU-only | 3 | 85.00 | 144.47 | 135.07 |
| high | round-robin | 3 | 105.41 | 98.67 | 81.22 |
| high | resource-aware | 3 | 113.16 | 80.98 | 64.83 |
| burst | CPU-only | 3 | 23.31 | 590.57 | 563.52 |
| burst | GPU-only | 3 | 56.64 | 68.55 | 59.88 |
| burst | round-robin | 3 | 56.05 | 66.85 | 50.34 |
| burst | resource-aware | 3 | 57.94 | 57.63 | 43.73 |

### Paired resource-aware vs round-robin

| Workload | Median paired P95 delta (resource-aware − round-robin) | Resource-aware P95 wins |
|---|---:|---:|
| low | −10.93 ms | 3/3 |
| medium | −13.60 ms | 2/3 |
| high | −24.00 ms | 2/3 |
| burst | −2.41 ms | 2/3 |

Resource-aware had lower P95 in 9/12 paired trials and higher throughput in 10/12. It led at low, high and burst in the median table, while GPU-only had slightly lower medium-load median P95 (30.02 ms vs 30.46 ms). This is evidence of load-dependent trade-offs, not a universal policy win.

Independent audit:
- File: logs/benchmark_t21/20261112T171825Z_f3dea032/independent_audit.json
- 48/48 raw runs passed.
- 1,152 Jobs and 4,608 lifecycle events checked against their manifests.
- Each Job had one ACCEPTED, DISPATCHED, STARTED and COMPLETED event; input/model IDs and lifecycle timestamps matched the workload manifest.

## 4. Interpretation

1. The scheduler's resource-aware policy retains a P95 advantage over round-robin in most paired tests on a second, non-pet dataset.
2. The large CPU-only latency at medium/high/burst is consistent with the current CPU backend's much slower ResNet50 execution on this host.
3. Absolute latency should not be compared directly with T20's Oxford Pet run as a causal image-content effect: system state, power-cap events, scheduling and workload timing can drift between runs.
4. These are performance/runtime tests only. ImageNet model accuracy on Caltech-101 categories was not evaluated.
5. The sample is small and covers 24 of 101 categories. It is not a complete Caltech-101 benchmark.

## 5. Reproduction

From the project root:

    .venv/bin/python scripts/t21_prepare_caltech101_sample.py --count 24 --seed 20261114
    PYTHONPATH=src:scripts .venv/bin/python scripts/t20_multimage_benchmark.py \
      --experiment-id T21 \
      --profile logs/profiling/20261112T131955Z_d108e3aa/profile.json \
      --dataset-manifest data/external/caltech101_sample/manifest.json \
      --jobs 24 --repeats 3 --seed 20261114

Raw evidence: plan.json, manifests/, run_index.jsonl, trials/, independent_audit.json.

## 6. Remaining work

- Confirm Caltech-101 image redistribution rights before publishing or moving this sample outside the local machine.
- Add a third dataset with a clearly documented license and more realistic scene-level images.
- Investigate CUPTI installation and build a compatible ONNX Runtime with CUDA profiling enabled; the current WSL environment has ORT 1.23.2 but no CUPTI, Nsight Systems, Nsight Compute or nvcc.
- Measure CPU scheduler stages and GPU kernel timeline separately.
- Compare one and two GPU workers only after validating ONNX session concurrency ownership.
- Keep all artifacts local; do not push or merge.
