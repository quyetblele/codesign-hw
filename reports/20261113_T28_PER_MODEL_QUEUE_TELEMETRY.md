# T28 — Per-model GPU queue telemetry

**Date:** 2026-11-13  
**Status:** PASS — per-model queue depth/age captured in a real GPU run; 192/192 Jobs completed.  
**Hardware:** NVIDIA RTX 5060 Laptop GPU  
**Runtime:** ONNX Runtime 1.23.2, CUDAExecutionProvider  
**Repository state:** local changes only; no commit, push or merge.

## 1. Objective

T26/T27 show that batch-wait behavior depends on the arrival rate of each model, not only the aggregate arrival rate. The existing monitor recorded only total incoming/CPU/GPU queue lengths. T28 adds model-specific GPU queue depth and oldest queued-job age so later experiments can estimate whether a model queue is likely to fill a batch within its latency budget.

T28 is telemetry only. It does not change scheduler decisions, batch size, batch-wait policy or the current 1 ms default.

## 2. Implementation

- JobQueues now exposes model_queue_stats(), returning one entry per model observed by the pipeline.
- For each model it reports:
  - queue_depth: number of Jobs waiting in the GPU queue for that model;
  - oldest_age_ms: age of the oldest queued Job, measured from its GPU dispatch time.
- Running Jobs are excluded because they are no longer in the queue.
- The snapshot is taken under the existing queue mutex and copied into immutable nested mappings.
- ResourceMonitor accepts an optional model-queue statistics provider and validates model IDs, queue depths and ages. A failed provider is reported as a source error rather than fabricated zeros.
- ResourceCSVLogger adds model_queue_stats_json to resources.csv.
- LiveDisplay shows per-model GPU queue depth and oldest age.
- The main pipeline connects the provider to JobQueues.model_queue_stats().

The age definition is intentional: it measures time spent waiting after dispatch to the GPU queue, not time since the workload manifest was created or the Job was first accepted.

## 3. Real GPU smoke test

Command configuration:
- GPU-only scheduler, one GPU worker.
- Batch size 8, collection wait 1 ms, four preprocessing workers.
- Existing saturated 192-Job manifest.
- Resource sampling interval 20 ms.

Result:
- 192 accepted, 192 completed, zero failed, zero unfinished.
- 362 resource samples written.
- Per-model queue depth was nonzero in 42 samples for ResNet50 and 41 samples for MobileNetV2.
- Maximum observed queue depth: ResNet50 96, MobileNetV2 88.
- Maximum observed oldest queued-job age: ResNet50 815.47 ms, MobileNetV2 791.64 ms.
- The final sample showed both model queue depths returned to zero.

Example sample during backlog:
- ResNet50: queue depth 37, oldest age 21.17 ms.
- MobileNetV2: queue depth 30, oldest age 19.16 ms.

The values are observational samples from this single saturated smoke run, not general workload limits.

## 4. Validation

- New queue telemetry tests: grouping by model, oldest queued age and exclusion of dequeued/running Jobs.
- ResourceMonitor tests: immutable nested snapshots and rejection of invalid telemetry.
- Resource log test: model_queue_stats_json is serialized and read back correctly.
- Targeted telemetry/monitor/log tests: 20/20 PASS.
- Full repository suite with GPU integration enabled: 203/203 PASS.
- Real GPU smoke: 192/192 Jobs PASS.
- Static checks: compileall, pip check and git diff --check PASS.

## 5. Artifacts

- New test: tests/test_t28_model_queue_telemetry.py.
- Updated monitoring model, resource monitor, queue implementation, resource logger, live display and main pipeline.
- Real run: logs/t28_model_queue_smoke/20261113T064754Z_43a07f6f/.
- The resources.csv file in that run contains model_queue_stats_json.

## 6. Decision and next work

- Keep the existing 1 ms global batch-wait default.
- Do not enable adaptive wait yet; T28 only supplies telemetry for analysis.
- Next, collect the same telemetry across repeated low/medium/burst/saturated and homogeneous model workloads.
- Then evaluate a per-model wait policy using arrival-rate estimates, queue depth, oldest-job age and an explicit latency budget.
- Do not allow a larger wait to exceed the oldest Job's deadline.
