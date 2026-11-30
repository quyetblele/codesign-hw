# Architecture guide

This is the first reading guide for someone new to the project.

## 1. Read the code in this order

1. `core/models.py` — Job, Device and lifecycle data types.
2. `core/contracts.py` and `core/interfaces.py` — events and component contracts.
3. `runtime/queues.py` — pending jobs and compatible GPU batches.
4. `runtime/service_profiles.py` — measured CPU/GPU and batch execution-time profiles.
5. `runtime/schedulers.py` — basic policies and stable import surface.
6. `runtime/resource_aware.py` — CPU/GPU finish-time estimates and batch-aware decisions.
7. `runtime/worker_loop.py` — one backend worker, inference execution and result messages.
8. `runtime/controller.py` — job lifecycle, dispatch, message reconciliation, draining and shutdown.
9. `monitoring/` — resource sampling and worker telemetry.
10. `inference/` — preprocessing, ONNX sessions and output validation.
11. `main.py` — composition root that wires the components together.

Read `cli.py` before `main.py`; read `inference/profiling.py` for calibration and `reporting.py` for generated reports.

## 2. Runtime flow

```text
CLI arguments
    |
    v
main.py (composition root)
    |---- load calibration profiles
    |---- create CPU/GPU backend pools
    |---- create scheduler, controller and monitor
    |
    v
Workload manifest / generated jobs
    |
    v
Controller.submit()
    |
    v
JobQueues ---- scheduler chooses an eligible device
    |
    v
WorkerLoop ---- backend adapter ---- CPUBackend / GPUBackend
    |                                  |
    |                                  v
    |                             ONNX Runtime
    v
WorkerMessage
    |
    v
Controller reconciles Job state and emits JobEvent
    |---- MetricsCollector
    |---- ResourceMonitor / ResourceCSVLogger
    |---- scheduler and batch decision records
    |
    v
Run artifacts and reporting
```

The controller owns authoritative job state. Worker threads report results through messages; they do not independently finalize a job. This keeps job transitions, event recording and shutdown reconciliation in one place.

## 3. Package responsibilities

| Package/module | Responsibility | Should not own |
|---|---|---|
| `artifacts.py` | Timestamped run directories, `latest.json` pointers, runtime package metadata | Running inference or scheduling |
| `core/` | Domain types, protocols and validation contracts (`models`, `interfaces`, `contracts`, `contract_validation`) | Threads, ONNX sessions, file output |
| `workload/` | Workload generation, manifest validation and replay (`generator`, `manifest`, `replay`) | Device scheduling or inference |
| `runtime/queues.py` | Pending jobs and same-model batch collection | Selecting CPU versus GPU |
| `runtime/schedulers.py` | Basic policies and public compatibility exports | Worker lifecycle |
| `runtime/worker_loop.py` | Execute assigned jobs and publish worker messages | Mutating Job lifecycle state |
| `runtime/service_profiles.py` | Validated measured service-time profiles | Live queue mutation |
| `runtime/resource_aware.py` | CPU/GPU ETA and batch-aware policy | Starting or stopping workers |
| `runtime/adaptive_batching.py` | Per-model arrival EMA and opt-in adaptive batch wait | Direct queue/session mutation |
| `runtime/controller.py` | Dispatch, Job state, message reconciliation, worker lifecycle and drain | Model-specific tensor preprocessing |
| `runtime/backend_adapter.py` | Connect backend execution with worker telemetry | Scheduling policy |
| `runtime/shutdown.py`, `runtime/phase.py` | Shared graceful shutdown coordination and thread-safe lifecycle phase | Inference or disk I/O |
| `runtime/live_display.py` | Non-blocking terminal telemetry view | Hardware probing or writing job logs |
| `inference/` | Preprocessing, precision constants, ONNX sessions, CUDA trace verification and T11 profiling | Job queue ownership |
| `monitoring/` | System (`psutil`) and GPU (`pynvml` + Tegra sysfs fallback) probes, sampling, worker registry and resource CSV | Completing jobs |
| `runtime/metrics_collector.py`, `runtime/run_results.py` | Persist lifecycle events, job CSV schema and summary statistics | Hardware probing |
| `reporting.py` | Read run artifacts and render offline reports | Changing the run that produced them |
| `main.py` | Construct and coordinate application components | Reimplementing component internals |

## 4. Dependency rules

- `core/` must remain runtime-independent of `runtime/`, `monitoring/` and `inference/` (`contracts.py` keeps only a `TYPE_CHECKING` reference to `ResourceSample`).
- Core `inference/` backend modules may depend on `core/` contracts and model metadata, not on `main.py` or `controller.py` (standalone CLI `inference/profiling.py` reuses shared `artifacts.py`, `runtime/phase.py`, `runtime/run_results.py` and `monitoring/monitoring_models.py`).
- `monitoring/` publishes snapshots and telemetry; it must not choose scheduler policy or mutate job lifecycle.
- `runtime/` coordinates domain types, schedulers, queues and adapters.
- `main.py` is the composition root. Components must not import it to reuse utilities or shared state.
- `reporting.py` consumes saved artifacts; it must not import live runtime objects to reconstruct a run (it imports only `PROJECT_ROOT` from `inference/model_registry.py`).

`runtime/phase.py` is the shared thread-safe lifecycle phase. Profiling and pipeline code can both use it without importing each other.

## 5. Scheduler module split

`runtime/schedulers.py` remains the stable import location for existing callers. It re-exports `ServiceTimeProfile`, `BatchServiceTimeProfile` and `ResourceAwareScheduler`, preserving imports used by the CLI, tests and benchmark scripts.

- `service_profiles.py`: schema checks, runtime metadata and finite positive service-time validation.
- `resource_aware.py`: queue/worker ETA, batch projection, arrival interval estimation and device selection.
- `schedulers.py`: CPU-only, GPU-only, round-robin and compatibility exports.

## 6. Testing strategy

CPU-safe suite:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

GPU/NVML acceptance suite:

```bash
T06_TEST_GPU=1 T08_TEST_GPU=1 PYTHONPATH=src \
  .venv/bin/python -m unittest discover -s tests -v
```

The hardware acceptance path must fail if GPU initialization fails; it must not silently turn into a CPU-only pass.

Tests are currently grouped by milestone and subsystem naming (`test_t06_*`, `test_t08_*`, `test_t32_*`). Keep this convention while the suite is flat: it makes milestone regressions easy to invoke and avoids moving working tests during structural refactoring.

## 7. Where to debug

- CLI rejected an option: `cli.py` and argument-validation tests.
- Wrong device selected: `runtime/resource_aware.py` and scheduler tests.
- Job stuck in queued/running state: `runtime/controller.py`, then `runtime/queues.py`.
- Backend execution or worker messages fail: `runtime/worker_loop.py`, then `runtime/controller.py` message reconciliation.
- Batch is not formed: `runtime/queues.py`, `runtime/worker_loop.py`, `runtime/adaptive_batching.py`, and batch-aware scheduler tests.
- Wrong model output or slow inference: `inference/preprocess.py`, `inference/onnx_backend.py`, and backend integration tests.
- Missing/stale resource metrics: `monitoring/resource_monitor.py`, `monitoring/monitoring_models.py` and `monitoring/resource_log.py`.
- Run summary or plots are wrong: `runtime/run_results.py` and `reporting.py`.

## 8. Change discipline

Before changing a component, identify its contract and tests. Prefer one responsibility-sized change at a time. Keep the old public import surface when moving implementation files, run focused tests first, then the full suite, `compileall`, `pip check` and `git diff --check`.

Do not delete benchmark outputs or acceptance reports as part of source refactoring. Do not mix source restructuring with new scheduler behavior or performance tuning in the same change.
