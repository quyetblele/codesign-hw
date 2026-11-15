# T22 — Dynamic batching pilot

Date: 2026-11-13. Branch: feature/t14-precision-baseline. Local-only; no commit, push or merge.

## Scope

- Added OnnxBackend.infer_batch(model_id, input_refs) as an isolated backend API.
- Kept Controller, Job lifecycle, scheduler policies and default batch-size-1 path unchanged.
- Each batch contains one model and repository-relative image paths.
- Preprocessing semantics are unchanged: RGB, resize shortest side to 256, center crop 224, ImageNet normalization, NCHW float32.
- Output is split into one (1, 1000) float32 array per input and validated.
- The local Caltech-101 24-image sample remains local-only pending upstream image-rights verification.

## GPU pilot

Hardware/runtime: RTX 5060 Laptop GPU, ONNX Runtime 1.23.2, CUDAExecutionProvider. 24 diverse local images. Five warmup batch calls, 3 timed repeats × 20 batch calls for each size. Timing includes per-image decode/preprocessing, concatenation, synchronous session.run, and output validation. It excludes session creation and model warmup. These are exploratory measurements on one machine, not generalization claims.

| Model | Batch | Median batch ms | Images/s | ms/image | Max abs diff vs single |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | 1 | 9.611 | 104.0 | 9.611 | 0 |
| MobileNetV2 | 2 | 13.016 | 153.7 | 6.508 | 1.43e-6 |
| MobileNetV2 | 4 | 27.245 | 146.8 | 6.811 | 1.91e-6 |
| MobileNetV2 | 8 | 43.008 | 186.0 | 5.376 | 2.38e-6 |
| MobileNetV2 | 16 | 81.488 | 196.3 | 5.093 | 2.38e-6 |
| MobileNetV2 | 24 | 109.118 | 219.9 | 4.547 | 2.86e-6 |
| ResNet50 | 1 | 11.574 | 86.4 | 11.574 | 0 |
| ResNet50 | 2 | 16.279 | 122.9 | 8.139 | 7.15e-7 |
| ResNet50 | 4 | 28.650 | 139.6 | 7.163 | 1.91e-6 |
| ResNet50 | 8 | 52.421 | 152.6 | 6.553 | 1.91e-6 |
| ResNet50 | 16 | 90.413 | 177.0 | 5.651 | 3.62e-5 |
| ResNet50 | 24 | 135.805 | 176.7 | 5.659 | 3.43e-5 |

Interpretation: on this diverse-image pilot, batch 24 raised aggregate throughput about 2.11× for MobileNetV2 and 2.05× for ResNet50 compared with batch 1. Per-image service time fell, but an individual batch takes longer to finish; therefore batching trades per-request latency for aggregate throughput and adds queue-formation delay. Small-batch results are not monotonic, so do not assume larger batch is always faster.

Numerical comparison: all measured GPU batch outputs matched their corresponding single-image outputs within maximum absolute difference 3.44e-5. This is a pilot-level equivalence check, not a complete accuracy evaluation.

## CPU pilot status

CPU MobileNetV2 was measured through batch 24. Throughput rose from 62.5 images/s at batch 1 to 89.1 images/s at batch 24, with per-image service time declining from 16.00 ms to 11.22 ms. CPU ResNet50 only completed batch 1 and 2 (13.56 and 14.81 images/s respectively); the long batch-4 trial was stopped to avoid monopolizing the development machine. CPU ResNet50 batch-size conclusions are therefore incomplete.

## Tests

- tests.test_t06_backend_unit: 18/18 PASS, including batch shape/splitting, empty input rejection and malformed output rejection.
- compileall for the modified backend: PASS.
- Full project regression: 182/182 PASS with real GPU integration enabled; pip check, compileall and git diff --check: PASS.

## Decision

- Keep the new API experimental and do not wire it into Controller yet.
- Next step: build a bounded, deadline-aware per-model batch collector in the GPU worker, preserving per-Job lifecycle events and bounded wait time. Compare batch sizes 1/2/4/8 under low, medium, burst and saturated loads.
- Record queue-formation delay separately from backend service time. Do not report throughput improvement as an end-to-end latency improvement.
- Evaluate GPU memory peak and tail latency before enabling batching by default.
- TensorRT is a separate later experiment; dynamic shape profiles and engine caches are hardware/runtime-specific and must be validated independently.
