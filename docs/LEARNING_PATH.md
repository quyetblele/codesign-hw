# Learning path

This guide is for a student or new contributor who wants to understand the
existing implementation before changing it. Follow the order below; do not
start by reading the largest file (main.py or resource_aware.py).

## 1. Understand the problem first

The application receives inference jobs. Each job identifies a model and an
input. The scheduler chooses CPU or GPU, a worker executes the inference, and
the controller records the final state and metrics.

Keep these concepts separate:

- **Job**: one requested inference, with an ID, model, input, timestamps and status.
- **Device**: the execution target (cpu or gpu).
- **Scheduler**: a policy that selects a device; it does not run inference.
- **Worker**: a thread that executes work assigned to one backend.
- **Queue**: stores jobs waiting for a device or for a compatible batch.
- **Backend**: owns the CPU or GPU ONNX Runtime session and performs inference.
- **Resource snapshot**: a read-only view of device/worker health and current load.
- **Service-time profile**: measured execution-time data used to estimate future work.

## 2. Read in small steps

| Step | Read | Questions to answer |
|---|---|---|
| 1 | core/models.py | What fields does a Job contain? Which statuses are terminal? |
| 2 | core/contracts.py, core/interfaces.py | How do components exchange messages and snapshots? |
| 3 | runtime/queues.py | Where does a job wait? How is same-model batching kept bounded? |
| 4 | runtime/service_profiles.py | Where do CPU/GPU and batch execution-time estimates come from? |
| 5 | runtime/schedulers.py | Which simple scheduling policies exist? What is the stable import API? |
| 6 | runtime/resource_aware.py | How are worker load, queue depth and service time converted into an ETA? |
| 7 | runtime/worker_loop.py | How does a worker execute one job or a batch and publish messages? |
| 8 | runtime/controller.py | Who owns Job state, dispatch, message reconciliation and shutdown? |
| 9 | inference/ | How are inputs preprocessed and passed to ONNX Runtime? |
| 10 | monitoring/ | How are CPU/GPU resources sampled and persisted? |
| 11 | main.py, then cli.py | How are the components assembled and exposed to the user? |
| 12 | inference/profiling.py, reporting.py | How are calibration runs made and results summarized? |

After each step, explain the module in your own words before moving on.

## 3. Follow one job through the application

1. main.py builds the backends, scheduler, controller and monitor.
2. A workload generator or replay source creates a Job.
3. Controller.submit() validates and accepts the job.
4. The scheduler estimates CPU and GPU finish delay and chooses an eligible device.
5. The controller places the job on the selected device queue.
6. WorkerLoop receives it. For a configured GPU batch, compatible jobs may be collected before inference.
7. The worker publishes STARTED, then COMPLETED or FAILED messages.
8. The controller applies those messages to the authoritative Job object.
9. Metrics and resource samples are persisted as run artifacts.
10. Reporting reads those saved artifacts after the run.

The important ownership rule is: **workers execute; the controller owns Job lifecycle state**.
Do not move Job state transitions into worker threads.

## 4. Understand the resource-aware decision

The scheduler compares estimated finish delays, not raw CPU utilization against raw
GPU utilization.

For a device with worker slots, it estimates the load already ahead of the candidate
job. Conceptually, for worker k:

    candidate_finish_delay = worker_load_k + candidate_service_time

The least-loaded eligible worker is considered. The estimate uses available
per-worker telemetry when present. If telemetry is missing, stale, or says that
a worker is unavailable, the scheduler must not invent idle capacity.

For a non-batched job, service time comes from ServiceTimeProfile. For a
calibrated GPU batch, execution time comes from BatchServiceTimeProfile; the
batch collection wait is modeled separately. This distinction matters because
collection delay is not part of the measured batch inference execution time.

Adaptive batch waiting estimates the arrival interval per model. It uses an
exponential moving average: the latest interval contributes 25% and the previous
estimate contributes 75%. Jobs for different models must not be counted as
compatible arrivals for the same batch.

These are estimates, not hard real-time guarantees. They depend on calibration
quality, hardware, runtime versions, input shapes and workload arrival patterns.

## 5. Where to debug

| Symptom | Start here | Then inspect |
|---|---|---|
| Job never leaves waiting | runtime/controller.py | runtime/queues.py, scheduler decision records |
| Wrong CPU/GPU choice | runtime/resource_aware.py | runtime/service_profiles.py, resource snapshot |
| GPU batch is too small or waits too long | runtime/queues.py | runtime/adaptive_batching.py, runtime/worker_loop.py |
| Worker reports failure | runtime/worker_loop.py | inference/onnx_backend.py, controller message handling |
| Output is wrong | inference/preprocess.py | model registry and backend output validation |
| CPU/GPU metrics are missing | monitoring/ | NVML availability and resource log |
| Summary differs from raw run | reporting.py | saved run artifacts and runtime/run_results.py |

When debugging, capture the Job ID, model ID, selected device, timestamps,
scheduler decision and worker message. Avoid changing several components before
reproducing the failure.

## 6. Safe change workflow

Run commands from the repository root.

CPU-safe regression:

    PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v

GPU hardware acceptance (requires the configured NVIDIA environment):

    T06_TEST_GPU=1 T08_TEST_GPU=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v

Static checks:

    .venv/bin/python -m compileall -q src scripts tests
    .venv/bin/python -m pip check
    git diff --check

For each change:

1. Read the public contract and existing tests.
2. Make one responsibility-sized change.
3. Run the smallest relevant test group.
4. Run the full suite.
5. Inspect git diff and confirm that benchmark outputs and acceptance reports
   were not unintentionally changed.
6. Do not commit or push until the maintainer has reviewed the diff.

## 7. Rules that keep the project teachable

- Keep one clear reason for a module to change.
- Prefer descriptive names and explicit types over clever abstractions.
- Keep shared domain contracts in core/; do not import the composition root
  from lower-level modules.
- Keep file I/O at the boundaries; keep scheduling decisions testable without
  a live GPU.
- Add comments to explain why a non-obvious rule exists, not to narrate every line.
- Do not split a module only because it is long. Split when the new module has
  a cohesive responsibility and a stable interface.
- Preserve the existing scheduler behavior and public imports during this
  cleanup phase unless a behavior change is explicitly approved.
