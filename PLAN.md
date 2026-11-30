# Implementation and Evaluation Plan — CPU/GPU Edge AI Scheduler

This document records project scope, functional/system requirements, evaluation methodology, acceptance criteria, and milestone evidence. For setup and usage see [README.md](README.md) and [docs/USER_GUIDE.md](docs/USER_GUIDE.md); for frozen team contracts and invariants see [docs/SPEC.md](docs/SPEC.md).

**Status update (2026-11-14):** All MVP criteria are implemented and verified through T15–T33; T30–T32 independently audited 270 benchmark trials, and T33 completed the 48/48 integrated demo. The consolidated course report draft is at [`reports/FINAL_COURSE_REPORT_DRAFT.md`](reports/FINAL_COURSE_REPORT_DRAFT.md). Remaining open items are optional research/deployment extensions (real application traces, CUPTI profiling, formal statistical tests, sustained power/thermal characterization, and Jetson Nano hardware validation); lecturer rubric review remains a separate submission step.

---

## 1. Scope

### Required Scope (MVP)
Terminal interface; at least two pretrained ONNX models; real CPU/GPU inference; incoming/CPU/GPU queues; at least one worker per device; four schedulers; Resource Monitor; Metrics Collector; workload generator/replay; synchronization, error handling, and graceful shutdown; benchmarks, report, and demo.

### Optional Scope
Priority/deadline-aware scheduling, multiple CPU workers, CPU affinity, dynamic batching, TensorRT, memory/power-aware scheduling, Jetson deployment, and CPU/GPU/NPU extension. Only pursued after MVP stabilization.

### Out of Scope
Training new models, writing custom CUDA kernels/GPU drivers/deep learning frameworks, hardware design, and GUI in the initial release. Automatic job retries are excluded from MVP to keep duplicate-execution prevention simple and deterministic.

---

## 2. Functional Requirements

- Every job has a unique ID, model ID, input reference, timestamps, assigned device, lifecycle status, and result/error.
- Job Generator produces and replays mixed workloads across `low`, `medium`, `high`, and `burst` profiles.
- Separate Incoming Queue, CPU Queue, GPU Queue, and independent device workers.
- Scheduler supports `cpu-only`, `gpu-only`, `round-robin`, and `resource-aware`.
- `resource-aware` accounts for per-model/device service times, running/queued work, resources, and worker availability.
- Monitor provides non-blocking resource snapshots; collector streams events and aggregates metrics.
- Thread-safe queues and locking protect shared state; integration tests verify race-condition and deadlock freedom.
- Errors include explicit root causes; tests verify zero lost or duplicate jobs under normal and fault-injection scenarios.
- Graceful shutdown stops accepting new jobs, drains already-accepted jobs, closes workers, and flushes/fsyncs logs. On fatal errors or drain timeouts, unfinished jobs are recorded explicitly.

---

## 3. System Requirements

| Area | Requirement / Verification Target |
|---|---|
| Hardware | x86-64 CPU, CUDA-capable NVIDIA GPU, SSD (initial target ~4 CPU cores, 16 GB RAM, 4 GB VRAM; adjusted to actual test hardware) |
| Environment | Linux or Windows 11 + WSL2 + Ubuntu (plus Python 3.8 / Jetson Nano JetPack 4.6.x compatibility branch) |
| Runtime | Python (`>= 3.8`) and ONNX Runtime |
| CUDA | Compatible CUDA/cuDNN dependencies matched to ONNX Runtime; pinned per target stack |
| CPU inference | Verified with `CPUExecutionProvider`; CPU thread settings recorded |
| GPU inference | Verified with `CUDAExecutionProvider`; actual CUDA compute proven via trace, not provider list alone |
| Benchmark models | At least two pretrained ONNX models with distinct compute profiles (`mobilenetv2`, `resnet50`), each runnable on both CPU and GPU |
| Monitoring | Collect CPU load, RAM, queue state, worker state, and GPU memory/load where supported; record unavailable metrics explicitly |

**GPU utilization % in WSL is not an acceptance prerequisite.** Unavailable metrics must be recorded as unavailable (`None` / empty CSV cell + error reason), never fabricated as `0`. GPU backend verification must rely on real inference and CUDA execution traces.

A live camera is not required; static/dataset images may be used. Models must be loaded and warmed up before measured workloads begin. Installing both CPU and GPU ONNX Runtime wheels in the same environment is prohibited.

---

## 4. Architecture Responsibilities

| Component | Input / Output | Responsibility |
|---|---|---|
| Job | `job_id`, `model_id`, `input_ref`, `priority`; timestamps, device, status, result/error | Holds job metadata and lifecycle timestamps (`deadline` reserved for future extension) |
| Scheduler | Job + queued jobs + resource/worker snapshot → `Device` | Chooses execution device without mutating queues/jobs; scheduler overhead measured separately |
| Worker | Assigned job(s) from device queue → `WorkerMessage` (`STARTED`, `COMPLETED`, `FAILED`) | Owns inference session, loads/warms models once, executes inference independently |
| Queue | Admitted/dispatched jobs and shutdown signal | Thread-safe producer–consumer buffering and bounded same-model GPU batching |
| Monitor | Hardware probes + worker/queue callbacks → `ResourceSnapshot` / CSV log | Supplies non-blocking snapshots, tracks sample staleness, logs unavailable metrics |
| Metrics Collector | `JobEvent` stream → `events.jsonl`, `jobs.csv`, live rolling stats, `summary.json` | Reconciles jobs, streams durable logs, computes consistent metrics |

Normal lifecycle: `CREATED → WAITING → SCHEDULED → RUNNING → COMPLETED`; failure transitions any non-terminal state to `FAILED` with an error reason. `Controller` is the single authoritative owner of `Job` state transitions.

### Resource-Aware Decision Model

With one worker per device, relative finish delay is estimated as:

```text
estimated_finish_delay(device, job)
    = estimated_remaining_time_of_running_job
    + sum(estimated_service_time_of_each_queued_job)
    + estimated_service_time(device, job)
```

For multi-worker pools and bounded GPU batching (T21/T29), this extends to least-loaded healthy worker slots and calibrated batch execution times plus separate collection-wait projection. T11 profiling measures per-model/device `estimated_service_time` (explicitly scoping preprocessing/transfer to avoid double counting). Worker health and memory availability are checked; deterministic tie-breaking applies when estimates are equal.

---

## 5. Milestones

| Milestone | Objective | Required Evidence | Target |
|---|---|---|---|
| M1 | CPU/GPU backends operational | CPU/CUDA smoke tests, CUDA execution proof, environment log | End of Week 1 |
| M2 | End-to-end job pipeline operational | Small workload from generator to logs; reconciled job counts | End of Week 2 |
| M3 | Basic schedulers operational | `cpu-only`, `gpu-only`, `round-robin` on shared manifest with metrics | End of Week 3 |
| M4 | `resource-aware` operational | Profile/snapshot-driven dispatch; fault-injection and shutdown checks | End of Week 4 |
| M5 | Benchmarks complete | All policies/workloads, ≥ 3 repeats each, full configs/logs | End of Week 5 |
| M6 | Report and demo complete | Technical report, charts, reproduction guide, live/recorded demo | End of Week 6 |

---

## 6. 6-Week Proposed Split

| Week | Member A Responsibilities | Member B Responsibilities | Deliverable |
|---|---|---|---|
| 1 | Scope freeze; `Job` & module contracts | Environment setup, smoke tests; select models/inputs | M1: frozen contracts & models |
| 2 | Queues, job lifecycle; `cpu-only`/`gpu-only` integration | CPU/GPU workers and basic logging | M2: end-to-end small pipeline |
| 3 | Workload generator/replay, `round-robin` | Resource Monitor, Metrics Collector, T11 profiling | M3: 3 baseline schedulers with metrics |
| 4 | `resource-aware`, error handling, graceful shutdown | Integration support; backend & metric verification | M4: 4 stable schedulers |
| 5 | Scheduling verification; design write-up | Full benchmarks and aggregation | M5: multi-load comparison data |
| 6 | Final report, usage guide, demo | Charts, analysis, reproducibility checks | M6: complete report & demo |

---

## 7. Work Breakdown (T01–T18 Core)

> Day-to-day task tracking (owners, priorities, branches) is maintained outside this document; `PLAN.md` tracks deliverables, dependencies, and technical acceptance evidence.

| Task | Description | Depends On | Deliverable / Completion Criteria |
|---|---|---|---|
| T01 | Freeze scope, hardware target, evaluation criteria | — | Agreed MVP and benchmark machine |
| T02 | Setup WSL/CUDA/ONNX Runtime; CPU/CUDA smoke test | T01 | Smoke-test runs on both providers; CUDA proof; environment saved |
| T03 | Select two benchmark models & shared preprocessing | T02 | `mobilenetv2` & `resnet50` ONNX models, sample input, shared preprocessing |
| T04 | Design cross-module interfaces | T01 | Frozen `Job`, event, worker, backend, monitor, and scheduler contracts |
| T05 | Queues and job lifecycle | T04 | Thread-safe admission/dispatch/reconciliation by `job_id` |
| T06 | CPU/GPU inference backends | T03, T04 | Reusable sessions, warmup, strict output validation, no silent fallback |
| T07 | Integrate `cpu-only` and `gpu-only` | T05, T06 | Full end-to-end execution per device |
| T08 | Resource Monitor | T02, T04 | Non-blocking snapshots, CSV logging, explicit unavailable metrics |
| T09 | Workload generator and manifest replay | T04 | `low`/`medium`/`high`/`burst` manifests replayed deterministically |
| T10 | Metrics Collector | T04, T07 | Streaming `events.jsonl`, `jobs.csv`, and aggregated summaries |
| T11 | Isolated model/device profiling | T06 | Per-model/device execution time and memory calibration (`profile.json`) |
| T12 | `round-robin` scheduler | T07 | Deterministic alternating device assignment |
| T13 | `resource-aware` scheduler | T08, T11, T12 | ETA-based device selection with decision logging |
| T14 | Error handling, synchronization, graceful shutdown | T07, T10 | Zero lost/duplicate jobs, fault isolation, clean drain & log flush |
| T15 | Four-scheduler benchmark matrix | T09, T10, T13, T14 | Identical manifests, ≥ 3 repeats per configuration |
| T16 | Analysis and charts | T15 | Comparison tables, variance analysis, technical interpretation |
| T17 | Course report and demo | T16 | Report, reproduction guide, and live demo |
| T18 | Hardware stability audit | T15–T17 | 5 repeats, 100 ms NVML, `dmon`, active-phase correlation, sustained GPU audit |

---

## 8. Benchmark Plan

### Workload & Experimental Controls
- Mixed workload using at least two models (`mobilenetv2`, `resnet50`) with recorded model ratios.
- Pre-generated versioned manifests (`job_id`, `model_id`, `input_ref`, relative `arrival_offset_s`) replayed identically across all schedulers.
- Arrival schedule is independent of completion speed so queue accumulation can be observed directly.
- `low`/`medium`/`high` arrival rates derived from T11 profiling capacity; `burst` uses explicit burst size and inter-burst gap.
- Identical hardware, software packages, models, inputs, preprocessing, CPU threads, and batch size across compared runs.

### Procedure
1. Record hardware/software configuration, models, input shapes, workload manifest, and seed.
2. Load models and run warm-ups; start timed workload only after workers are ready.
3. Run all compared schedulers against the exact same manifest.
4. Repeat at least 3 times per configuration (5+ for high-variance workloads), rotating scheduler order across repeats.
5. Save each run's config, logs, and summary in its own timestamped directory without overwriting prior runs.
6. Reconcile all jobs and report cross-repeat variance (medians and ranges).

Model loading, CUDA initialization, and warm-up are excluded from job latency. GPU finish time must reflect synchronized result availability. All durations use `time.monotonic()`.

### Metric Definitions

| Metric | Formula / Convention |
|---|---|
| Dispatch waiting time | `dispatch_time - arrival_time` |
| Device queue waiting time | `start_time - dispatch_time` |
| Total queue waiting time | `start_time - arrival_time` |
| Execution time | `finish_time - start_time` (includes preprocessing, transfer, ONNX run, validation) |
| End-to-end latency | `finish_time - arrival_time` |
| P50 / P95 / P99 latency | Percentiles over completed (successful) jobs only; failure rate reported separately |
| Throughput | `completed_jobs / (last_terminal_time - first_arrival_time)` |
| CPU/GPU job distribution | Assigned and completed counts per device |
| Resource usage | CPU%, RAM/VRAM, GPU% where supported; sampled mean & `observed_max`, missing metrics explicit |
| Scheduler overhead | Time around snapshot read + `choose_device()` + enqueue (distinct from dispatch wait) |
| Failure rate | `failed_jobs / accepted_jobs` |

`resource-aware` is not required to win every case; reports must analyze transfer overhead, CPU/GPU speed ratios, queue congestion, estimation error, and run-to-run consistency.

---

## 9. Acceptance Criteria (MVP)

- [x] At least two models run on both CPU and GPU (verified in T06 integration tests & T15–T33 audits).
- [x] `cpu-only`, `gpu-only`, `round-robin`, and `resource-aware` schedulers implemented.
- [x] `low`, `medium`, `high`, and `burst` workloads implemented.
- [x] Identical manifests replayed across all schedulers.
- [x] Unique `job_id` tracked to terminal state.
- [x] Normal runs satisfy `accepted_jobs == completed_jobs + failed_jobs`.
- [x] Each accepted job produces exactly one terminal outcome; no duplicate execution.
- [x] Invalid input, worker failure, and stop-while-queued scenarios tested.
- [x] Graceful shutdown drains accepted jobs, closes workers, and flushes/fsyncs logs.
- [x] Latency, throughput, waiting times, available resource metrics, and scheduler overhead recorded; monitoring limitations documented (WSL GPU util % not mandatory).
- [x] At least 3 repeats per benchmark configuration with saved configs, seeds, and logs.
- [x] Report documents favorable regimes, unfavorable regimes, and experimental limitations.

**Technical acceptance evidence (2026-11-12):** 48/48 benchmark trials passed, 2,304 jobs, 9,216 valid lifecycle events, 3 repeats/configuration, and 12/12 T17 demo jobs (see [`reports/20261112_T15_T16_T17_ACCEPTANCE.md`](reports/20261112_T15_T16_T17_ACCEPTANCE.md)). Lecturer rubric sign-off and cross-device generalization remain separate steps.

---

## 10. Risks and Mitigation

| Risk | Mitigation |
|---|---|
| CUDA/ONNX version incompatibility | Verify official compatibility matrix at setup; smoke-test before integration; record package versions in every run |
| WSL GPU monitoring limits | Record missing metrics as `None` + error reason; never require WSL GPU util % for acceptance |
| Silent GPU→CPU fallback | Validate active provider and CUDA compute traces; fail explicitly on GPU errors |
| Models too lightweight | Profile and choose two models with distinct compute profiles; measure preprocessing/transfer/scheduler overhead separately |
| Arrival rate too low to build queues | Calibrate Poisson rates from T11 throughput; include `high`, `burst`, and `saturated` workloads |
| CPU thread oversubscription | Cap ORT intra-op threads and document/lock thread counts in benchmark configs |
| Non-reproducible benchmarks | Replay fixed manifests, lock environment/inputs/seeds, and run ≥ 3 repeats |

---

## 11. Extended Milestones & Future Work (T18–T33)

### T18 — Hardware stability audit (completed 2026-11-12)
- [x] 80 runs: 4 schedulers × 4 workloads × 5 repeats.
- [x] 3,840 jobs and 15,360 lifecycle events audited.
- [x] NVML 100 ms / `dmon` 1 s; active-phase telemetry aligned to workload/drain.
- [x] Sustained GPU-only ResNet50 audit: 2,000-job initial run and corrected 5,000-job retest.
- [x] Used NVML current clock-event API; cross-checked Windows host current-event flags.
- [x] Confirmed intermittent SW Power Cap `0x4`; no SW/HW thermal slowdown in corrected host samples.
- [x] Fixed `MetricsCollector` batch flushing and queue capacity; passed 20,000-event stress run with zero drops.
- Report: [`reports/20261112_T18_HARDWARE_AUDIT.md`](reports/20261112_T18_HARDWARE_AUDIT.md).

### T19 — GPU pipeline diagnostics and event reliability (partial acceptance 2026-11-12)
- [x] Measured image decode/resize/normalize, CPU-I/O ONNX `session.run`, GPU-resident I/O Binding, and end-to-end `backend.infer` separately (3 × 100 per model).
- [x] Corrected GPU-only 5,000-job stress: 20,000/20,000 events, 0 drops; independent raw-log audit PASS.
- [x] Cross-checked intermittent SW Power Cap with Windows host and modern WSL NVML API; noted cumulative counter ambiguity.
- [x] Full GPU-enabled regression: 152/152 PASS.
- [ ] Measure exact GPU kernel gaps, CPU scheduler decision, and per-job queue stage timing under multiple distinct input images.
- [x] Compared one vs. two GPU workers in a controlled experiment with distinct session ownership (see T21 GPU worker pool paired audit).
- Report: [`reports/20261112_T19_DIAGNOSTICS_AND_LOGGING.md`](reports/20261112_T19_DIAGNOSTICS_AND_LOGGING.md).

### T20 — Multi-image benchmark and preprocessing-cache investigation (completed pilot 2026-11-12)
- [x] Prepared 24 attributed Oxford-IIIT Pet test images across 24 distinct breed labels; verified SHA-256 and image dimensions.
- [x] Ran 4 policies × 4 arrival patterns × 3 repeats = 48 trials, 1,152 jobs, each trial using all 24 images.
- [x] Independently audited 48 raw runs, 1,152 job records, and 4,608 lifecycle events; zero failures.
- [x] Paired comparison: `resource-aware` lower P95 than `round-robin` in 10/12 repeats; not a universal win at every workload.
- [x] A/B bounded preprocessed-tensor cache for reuse (75% hits) and unique-image stream (0 hits); kept disabled in production.
- [x] Added deterministic manifest/cache tests and preserved dataset/license metadata; dataset sample ignored by local Git exclude.
- [x] Full regression: 159/159 tests; `pip check`, `compileall`, and `git diff --check` PASS.
- Report: [`reports/20261112_T20_MULTI_IMAGE_AND_CACHE.md`](reports/20261112_T20_MULTI_IMAGE_AND_CACHE.md).

### T21 — Remaining performance and deployment validation
- [x] Inventoried profiling prerequisites: ONNX Runtime 1.23.2 Release wheel exposes TensorRT/CUDA/CPU providers, but no CUPTI library, Nsight Systems, Nsight Compute, or `nvcc` was found in WSL.
- [x] Prepared local-only Caltech-101 sample (24 images/24 categories) and ran 48/48 trials; audited 1,152 jobs and 4,608 lifecycle events. Source license caveat remains unresolved; do not redistribute.
- [x] Full regression after dataset-agnostic runner change: 159/159 tests PASS.
- [ ] Confirm original image rights before any redistribution or publication of the Caltech-101 sample.
- [ ] Add a third scene-level image dataset with clearly documented image licenses.
- [ ] Profile CPU scheduler decision, per-job queue stages, and CUDA kernel timeline with CUPTI and a CUDA-profiling-enabled ORT build.
- Report: [`reports/20261112_T21_CALTECH101_MULTI_IMAGE.md`](reports/20261112_T21_CALTECH101_MULTI_IMAGE.md).
- [x] Isolated ResNet50 probe (1 vs. 2 independent GPU sessions, 5 repeats): 1.49× median throughput, +36.9% per-job P95, +272 MiB VRAM.
- [x] Implemented optional `Controller` GPU backend pool with distinct session ownership, shared GPU queue, per-worker health aggregation, and graceful shutdown; default remains 1 worker.
- [x] Added failure-injection test proving one GPU worker can fail while its sibling continues processing.
- [x] Validated integrated 2-session CUDA execution and both models' CUDA traces on RTX 5060 Laptop GPU.
- [x] Paired end-to-end comparison (3 repeats each on 48-job arrival-paced and 96-job/24-image saturated batch); 6 runs / 576 jobs / 2,304 events audited with zero failures.
- [x] Added per-worker `WorkerState`/`ResourceSnapshot` telemetry and capacity-aware `resource-aware` ETA (fail-safe when telemetry is absent/ambiguous).
- [x] Paired `resource-aware` pool test (96-job/24-image): +25.1% throughput and -20.9% total P95 with 2 GPU workers (with execution-P95 and VRAM trade-offs).
- [x] Added bounded producer backpressure (250 ms) and dual-file `fsync` in `MetricsCollector`; stressed 9,000 jobs / 36,000 events with zero drops.
- [x] Reassessed preprocessing cache; kept disabled by default for unique live frames.
- [x] Completed dynamic-batching branch through T32; TensorRT and Jetson hardware validation remain separately scoped future work.
- Report: [`reports/20261113_T21_GPU_WORKER_POOL.md`](reports/20261113_T21_GPU_WORKER_POOL.md).

### T22 — Dynamic batching pilot
- [x] Confirmed both ONNX models expose a dynamic batch dimension.
- [x] Added isolated same-model `OnnxBackend.infer_batch()`; preserved default batch size 1.
- [x] Validated output splitting, shape checks, and invalid-batch rejection with unit tests.
- [x] GPU pilot on RTX 5060 Laptop GPU (batch 1/2/4/8/16/24, 3 repeats × 20 calls): batch-24 reached 2.11× MobileNetV2 and 2.05× ResNet50 images/s vs. batch-1 (max abs diff <= `3.44e-5`).
- [x] CPU MobileNetV2 pilot through batch-24; CPU ResNet50 pilot stopped after batch-2 (incomplete).
- [x] Full regression at T22 checkpoint: 182/182 tests PASS.
- Report: [`reports/20261113_T22_DYNAMIC_BATCHING_PILOT.md`](reports/20261113_T22_DYNAMIC_BATCHING_PILOT.md).

### T23 — Bounded GPU batching
- [x] Added `ModelBatchQueue` for same-model GPU batching while keeping other models available to sibling workers.
- [x] Added max batch size and collection deadline; single-item collections use the singleton path.
- [x] Preserved per-job `STARTED`/terminal events, error isolation, and reconciliation; logged `batch_size` and `batch_collect_wait_s` in `jobs.csv`.
- [x] Dedicated singleton and configured-batch ORT sessions per model to avoid dynamic-shape switching overhead.
- [x] Added CLI flags (default batch size remains 1) and verified CUDA traces for both session types.
- [x] Repeated 3-trial evaluations across low/medium/burst/saturated loads, batch sizes 4/8/16, and 2-worker batch-8.
- [ ] Extend older T23 batch-size sweeps to 5 repeats with formal confidence intervals.
- [ ] Extend 2-worker batching to `low` load and run sustained thermal/power tests and Jetson/Edge validation.
- Report: [`reports/20261113_T23_BOUNDED_GPU_BATCHING.md`](reports/20261113_T23_BOUNDED_GPU_BATCHING.md).

### T24 — Parallel preprocessing and I/O Binding
- [x] Benchmarked I/O Binding (CPU-in/CPU-out) vs. `session.run` (kept as microbenchmark only).
- [x] Benchmarked sequential preprocessing vs. persistent thread pools (2/4/8 workers) and added optional `--gpu-preprocess-workers` (default 1).
- [x] Verified 1 GPU worker + batch-8 + 4 preprocess workers: throughput improved +23.1% (saturated), +37.6% (medium), +41.3% (burst) with negligible peak VRAM change.
- [x] Tested 2 GPU workers × (1/2/4) preprocess workers/worker; identified CPU oversubscription at 2×4.
- [ ] Evaluate I/O Binding with GPU-resident preprocessing including H2D transfer costs.
- [ ] Measure sustained CPU/GPU power, temperature, and Jetson/Edge behavior.
- Report: [`reports/20261113_T24_PREPROCESSING_AND_IO_BINDING.md`](reports/20261113_T24_PREPROCESSING_AND_IO_BINDING.md).

### T25 — Batch collection wait tuning
- [x] Enabled `0 ms` explicit no-wait mode and swept `0/1/2/4 ms` across low, medium, burst, and saturated workloads (48 runs, 3 repeats each).
- [x] Set default fixed batch wait to `1 ms` as the best overall compromise; retained `0 ms` and `4 ms` as explicit workload-specific options.
- [x] Integrated calibrated batching into `resource-aware` scheduling in T29–T32.
- Report: [`reports/20261113_T25_BATCH_WAIT_TUNING.md`](reports/20261113_T25_BATCH_WAIT_TUNING.md).

### T26 — Staggered multi-model arrival and batch wait
- [x] Swept `0/1/2/4 ms` wait across alternating MobileNetV2/ResNet50 arrivals at `0.5/2/5 ms` intervals (5 repeats, 60 GPU runs, 2,880/2,880 jobs PASS).
- [x] Retained `1 ms` fixed default; extended to homogeneous single-model arrivals in T27.
- [ ] Replay a recorded arrival trace from a real target application.
- Report: [`reports/20261113_T26_STAGGERED_ARRIVAL_BATCH_WAIT.md`](reports/20261113_T26_STAGGERED_ARRIVAL_BATCH_WAIT.md).

### T27 — Homogeneous per-model arrivals
- [x] Isolated MobileNetV2 and ResNet50 arrivals at `0.5/2/5 ms` intervals across `0/1/2/4 ms` waits (76 GPU runs, 1,824/1,824 jobs PASS).
- [x] Confirmed `4 ms` fills batch-8 at `0.5 ms` homogeneous traffic (+36–37% throughput, -19% P95) but not at `2/5 ms`.
- [x] Added per-model queue telemetry in T28 and opt-in adaptive wait in T32.
- [ ] Validate adaptive wait against a recorded target-application trace before enabling by default.
- [ ] Evaluate batch sizes 2/4/8 for slower per-model arrival rates.
- Report: [`reports/20261113_T27_HOMOGENEOUS_MODEL_ARRIVALS.md`](reports/20261113_T27_HOMOGENEOUS_MODEL_ARRIVALS.md).

### T28 — Per-model GPU queue telemetry
- [x] Added per-model GPU `queue_depth` and `oldest_age_ms` (from GPU dispatch time), exposed via `ResourceMonitor`, `resources.csv` (`model_queue_stats_json`), and `LiveDisplay`.
- [x] Verified with unit tests and real-GPU 192-job saturated smoke run (203/203 tests PASS).
- [x] Collected repeated queue telemetry in T30–T32 and used it to drive opt-in adaptive wait in T32.
- [ ] Replay a real target-application trace.
- Report: [`reports/20261113_T28_PER_MODEL_QUEUE_TELEMETRY.md`](reports/20261113_T28_PER_MODEL_QUEUE_TELEMETRY.md).

### T29 — Batch-aware `resource-aware` scheduler integration (completed)
- [x] Built calibrated GPU batch service-time profile from T27 repeated runs.
- [x] Integrated measured batch execution time, partial collection wait, in-progress collection state, and running-batch remaining time into `ResourceAwareScheduler`.
- [x] Added strict CLI validation for batch profile, runtime packages, precision, GPU identity, worker count, preprocess workers, and batch size.
- [x] Audited in paired T30–T32 benchmarks.
- Report: [`reports/20261113_BATCH_AWARE_INTEGRATION.md`](reports/20261113_BATCH_AWARE_INTEGRATION.md).

### T30 — Paired batch-aware scheduler benchmark (completed)
- [x] Completed 105/105 paired runs (7 configs × 5 workloads × 3 repeats); audited 8,064 jobs and 12,296 resource samples with zero drops/errors.
- [x] Concluded not to force batch-8 at low/medium arrival rates; retained calibrated batching for dense workloads and evaluated adaptive wait in T32.
- Runner: [`scripts/t30_batch_aware_benchmark.py`](scripts/t30_batch_aware_benchmark.py).

### T31 — Critical-workload repeat extension and variance audit (completed)
- [x] Completed 90/90 paired runs across 6 fixed-batch configs × 5 workloads × 3 repeats; audited 6,912 jobs, 2,304 `resource-aware` decisions, and 10,805 resource samples.
- [x] Extended `high`, `burst`, and `saturated` to 5 repeats (and 10 repeats for `high` variance analysis), reporting replay jitter separately from scheduler effects.

### T32 — Queue-aware adaptive batching (completed)
- [x] Implemented thread-safe per-model inter-arrival EMA (25% new / 75% prior) and opt-in `AdaptiveBatchWaitPolicy` bounded by calibrated `1 ms` max wait and shapes `{1, 4}`.
- [x] Completed 75/75 real-GPU trials (5 workloads × 3 schedulers × 5 repeats); audited 5,760 jobs, 1,920 `resource-aware` decisions, 10,526 resource samples, and 1,956 adaptive-wait decisions with zero drops/errors.
- [x] Paired median P95 improved in all 15 scheduler/workload cells vs. fixed batch-4 without material throughput regression (no formal statistical significance claimed; kept opt-in).
- Report: [`reports/20261114_T32_ADAPTIVE_BATCHING_ACCEPTANCE.md`](reports/20261114_T32_ADAPTIVE_BATCHING_ACCEPTANCE.md).

### T33 — Final integrated acceptance, course report, and demo (technical draft complete)
- [x] Ran clean end-to-end 48-job mixed burst demo (`resource-aware` + adaptive batch-4): 48/48 completed, 0 failed, 192 lifecycle events, 124 resource samples, zero drops.
- [x] Consolidated architecture, methodology, T15–T32 evidence, and limitations into [`reports/FINAL_COURSE_REPORT_DRAFT.md`](reports/FINAL_COURSE_REPORT_DRAFT.md).
- [x] Froze MVP feature scope; DRL, TensorRT, Jetson hardware benchmarks, and extra scheduling policies remain future work.
- Report: [`reports/20261114_T33_FINAL_DEMO_ACCEPTANCE.md`](reports/20261114_T33_FINAL_DEMO_ACCEPTANCE.md).

### Other Future Work
- Deadline-aware and priority scheduling.
- TensorRT execution provider.
- Memory- and power-aware scheduling.
- Jetson Nano hardware validation (Python 3.8 compatibility and Tegra sysfs fallback implemented on `feature/t33-jetson-python38`; `sm_53` ORT wheel build and on-device benchmarks remain open).
- CPU/GPU/NPU extension, multiple CPU workers, and CPU affinity.
