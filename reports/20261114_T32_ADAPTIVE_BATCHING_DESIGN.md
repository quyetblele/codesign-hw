# T32 — Queue-aware adaptive batching design

## 1. Why this milestone exists

T31 completed 90/90 end-to-end runs across five arrival patterns and six configurations. The independent audit reconciled 6,912 Jobs and 2,304 resource-aware decisions, found 10,805 resource samples, and found zero dropped samples. The full regression suite passed 224/224 tests.

The T31 results show that a configured maximum batch size is not a universal winner:

- Low: Resource-aware B1 had the lowest median P95 (44.45 ms); B4 did not form full batches.
- Medium: Resource-aware B1 had the lowest median P95 (39.51 ms); B4 did not form full batches.
- High: Resource-aware B1 led the measured throughput (112.88 Jobs/s) and P95 (63.41 ms). GPU-only B4 was close in throughput (108.88 Jobs/s) with P95 77.98 ms.
- Burst: GPU-only B4 led throughput (73.76 Jobs/s) and P95 (64.97 ms); it formed full batches for 100% of GPU-assigned Jobs.
- Saturated: GPU-only B4 led throughput (159.66 Jobs/s) and P95 (1,140.51 ms). Resource-aware B4 was materially better than Round Robin B4 but did not exceed GPU-only B4.

These are three-repeat run-level medians, not pooled Job percentiles or formal significance tests. T31 replay jitter reached 39.85 ms in one run; report this as a replay limitation, not a hard real-time guarantee.

## 2. Research grounding

The next step should begin with a deterministic, interpretable policy rather than immediately introducing DRL:

- PRAS (Journal of Systems Architecture, December 2025) studies post-hoc, request-oriented adaptive scheduling for edge inference pipelines and adapts model/batch choices to actual accumulated requests: https://doi.org/10.1016/j.sysarc.2025.103597
- ACBatch (IEEE INFOCOM 2025) jointly considers temporal adaptive batching and spatial task steering: https://doi.org/10.1109/INFOCOM55648.2025.11044583
- Coinf (ACM Transactions on Embedded Computing Systems, January 2026) combines offline profiling, online state monitoring, latency prediction, QoS constraints and DRL batching. It identifies per-model queue length, active tasks and GPU memory as useful state signals: https://doi.org/10.1145/3777373

Our system is a single RTX 5060 host with one GPU worker and CPU/GPU scheduling, not a multi-tenant Triton server. We should borrow the measurable design principles, not copy their architecture or claim comparable results.

## 3. T32 objective

Implement and evaluate **queue-aware adaptive batch formation** with calibrated maximum batch size four.

The worker may execute:
- a full same-model batch of four when enough compatible requests are already queued or can plausibly arrive within the remaining collection budget;
- singleton inference immediately when waiting for a full batch is unlikely to pay off.

The policy must preserve the existing per-Job lifecycle, exact output-to-input mapping, failure isolation, and fixed-shape warmup. Do not create unprofiled batch-2 or batch-3 CUDA/cuDNN shapes.

## 4. Proposed deterministic policy

Inputs:
- maximum batch size: 4;
- maximum collection wait: 1 ms (same cap as T31);
- same-model queue depth after the first Job is dequeued;
- oldest queued Job age;
- per-model inter-arrival EMA and sample count;
- calibrated B1 and B4 service profiles.

Decision:
1. If three or more same-model Jobs are already queued behind the first, collect the full batch immediately (zero additional wait).
2. If the first Job has already waited longer than the remaining collection budget, do not wait.
3. If the per-model arrival estimate is not yet reliable, allow at most the configured 1 ms warm-up collection budget.
4. Otherwise estimate fill time as missing_jobs multiplied by EMA_interarrival.
5. Wait only when the predicted fill time is no greater than the remaining 1 ms budget; otherwise execute the available request(s) through the singleton path.
6. Never exceed the fixed maximum wait. Never split a model batch. Keep FIFO order within each model.
7. Log the chosen wait budget and actual collection wait so the policy can be audited.

The arrival estimator must prefer manifest arrival offsets for replay workloads. For live traffic, use observed monotonic arrival times and ignore sub-0.5 ms construction jitter. Use a lock around estimator state shared by submit and worker threads.

## 5. Architecture changes

- Add an optional wait-policy callback to ModelBatchQueue.get_batch; the default path remains unchanged.
- Add a controller-owned per-model arrival estimator updated on accepted Jobs.
- Add an opt-in adaptive_gpu_batch_wait setting to Controller and CLI. Existing fixed-wait behavior remains the default for backwards compatibility.
- Pass the wait-policy callback only when the opt-in flag is enabled.
- Record policy mode, estimated inter-arrival, predicted fill time, selected wait budget, and actual wait in structured telemetry.
- Keep ResourceAwareScheduler device selection independent in the first T32 experiment. This isolates the effect of adaptive batch formation from CPU/GPU steering.

## 6. Experimental matrix

Use the same T31 manifests, profiles, model inputs, precision, package versions, one GPU worker and four preprocessing workers.

Compare:
- GPU-only B1 (reference);
- GPU-only B4 fixed wait;
- GPU-only B4 adaptive wait;
- Round Robin B1 (reference);
- Round Robin B4 fixed wait;
- Round Robin B4 adaptive wait;
- Resource-aware B1 (reference);
- Resource-aware B4 fixed wait;
- Resource-aware B4 adaptive wait.

Run Low, Medium, High, Burst and Saturated with at least three repeats. Extend High, Burst and Saturated to five repeats if the initial paired ranges remain wide.

## 7. Acceptance criteria

- No regression in all existing tests.
- New deterministic tests for empty queue, already-full queue, insufficient arrivals, reliable fast arrivals, unreliable warm-up, expired age budget, multiple models, and concurrent submit/worker access.
- All Jobs accepted/completed/terminally reconciled; zero failed Jobs in benchmark trials.
- Zero dropped resource samples.
- Same manifest SHA256 across paired configurations.
- Same singleton/batch profile hashes and runtime package versions.
- Actual batch sizes only 1 or 4; no accidental batch-2/3 execution.
- Compare per-Job P50/P95/P99, throughput, GPU batch-fill ratio, collection wait, scheduler overhead, queue depth/age, CPU/GPU assignment and replay jitter.
- Report run-level medians and paired ranges; do not claim statistical significance from three repeats.
- The adaptive policy must improve at least one predeclared objective without causing an unacceptable regression in the other. Define the objective (P95 or throughput) before each workload-specific comparison.

## 8. Explicit non-goals

- No DRL yet; three repeats are not enough training data.
- No CUDA Graphs, model quantization, MPS, or concurrent GPU sessions in this milestone.
- No uncalibrated batch sizes.
- No changes to model weights or inference accuracy.
- No claims of hard real-time deadlines.
- No Git commit or push without a separate user request.

## 9. Immediate prerequisite

Finish the T31 critical-workload extension (High, Burst, Saturated) at five repeats and verify its manifests and profile hashes before implementing the adaptive policy. This separates evidence collection from code changes.
