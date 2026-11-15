"""Week 2 orchestration: single-owner Job lifecycle and graceful WorkerLoop exit."""
from __future__ import annotations

import queue
import threading
import time
import math
from typing import Any

from ..core.contracts import EventKind, JobEvent, WorkerMessage
from ..core.contract_validation import validate_job_request
from ..core.interfaces import Scheduler
from ..core.models import Device, Job, JobStatus
from .adaptive_batching import AdaptiveBatchWaitPolicy, PerModelArrivalEstimator
from .queues import JobQueues
from .worker_loop import WorkerLoop


class Controller:
    """Controller owns Job state; workers only emit WorkerMessage.

    request_shutdown() rejects new work but drains accepted jobs.
    close() joins workers and closes backends *after* terminal reconciliation.
    """

    def __init__(self, scheduler: Scheduler, backends: dict[Device, Any],
                 monitor: Any = None, collector: Any = None,
                 worker_backends: dict[Device, tuple[Any, ...] | list[Any]] | None = None,
                 gpu_batch_size: int = 1, gpu_batch_wait_s: float = 0.001,
                 adaptive_gpu_batch_wait: bool = False) -> None:
        """Validate backends and initialize queues, worker pools, lifecycle state and batch policies."""
        if set(backends) != {Device.CPU, Device.GPU}:
            raise ValueError("one primary backend per CPU/GPU required")
        if worker_backends is None:
            pools = {device: (backend,) for device, backend in backends.items()}
        else:
            if set(worker_backends) != set(backends):
                raise ValueError("worker_backends must define CPU and GPU pools")
            pools = {}
            for device, members in worker_backends.items():
                if not isinstance(members, (tuple, list)) or not members:
                    raise ValueError(f"{device.value} worker pool must be a non-empty tuple/list")
                pools[device] = tuple(members)
                if pools[device][0] is not backends[device]:
                    raise ValueError(f"{device.value} primary backend must be the first pool member")
        if type(gpu_batch_size) is not int or gpu_batch_size < 1:
            raise ValueError("gpu_batch_size must be an integer >= 1")
        if (not isinstance(gpu_batch_wait_s, (int, float))
                or not math.isfinite(gpu_batch_wait_s) or gpu_batch_wait_s < 0):
            raise ValueError("gpu_batch_wait_s must be finite and >= 0")
        if type(adaptive_gpu_batch_wait) is not bool:
            raise ValueError("adaptive_gpu_batch_wait must be bool")
        if adaptive_gpu_batch_wait and gpu_batch_size < 2:
            raise ValueError("adaptive GPU batch waiting requires gpu_batch_size >= 2")
        self.gpu_batch_size = gpu_batch_size
        self.gpu_batch_wait_s = float(gpu_batch_wait_s)
        self.adaptive_gpu_batch_wait = adaptive_gpu_batch_wait
        self._arrival_estimator = (
            PerModelArrivalEstimator() if adaptive_gpu_batch_wait else None
        )
        self._adaptive_wait_policy = (
            AdaptiveBatchWaitPolicy(self._arrival_estimator, gpu_batch_size)
            if self._arrival_estimator is not None else None
        )
        self._batch_wait_decisions: list[dict] = []
        self._batch_wait_decision_by_job: dict[str, dict] = {}
        self._batch_wait_lock = threading.Lock()
        for device, backend in backends.items():
            if backend.device != device:
                raise ValueError("backend assigned to wrong device")
        all_members = [member for members in pools.values() for member in members]
        if len({id(member) for member in all_members}) != len(all_members):
            raise ValueError("each worker must own a distinct backend instance")
        for device, members in pools.items():
            if any(member.device != device for member in members):
                raise ValueError(f"{device.value} worker pool contains a backend for another device")
        required_devices = getattr(scheduler, "required_devices", (Device.CPU, Device.GPU))
        if (not isinstance(required_devices, (tuple, list)) or not required_devices
                or len(set(required_devices)) != len(required_devices)
                or any(device not in backends for device in required_devices)):
            raise ValueError("scheduler required_devices must be a nonempty unique subset of available backends")
        if Device.GPU in required_devices and gpu_batch_size > 1:
            for member in pools[Device.GPU]:
                if not getattr(member, "supports_batch",
                               callable(getattr(member, "infer_batch", None))):
                    raise ValueError(
                        "GPU batching requires infer_batch() on every active GPU worker backend")
                capacity = getattr(
                    member, "batch_capacity", getattr(member, "batch_warmup_size", None))
                if capacity is not None and capacity != gpu_batch_size:
                    raise ValueError(
                        f"GPU worker batch warmup capacity {capacity} does not match "
                        f"Controller batch size {gpu_batch_size}")
        if (any(len(pools[device]) > 1 for device in required_devices)
                and not getattr(scheduler, "supports_worker_pools", False)):
            raise ValueError("scheduler does not support multi-worker device pools")
        self.scheduler = scheduler
        self.backends = backends
        self.backend_pools = pools
        self._active_devices = tuple(required_devices)
        self.monitor = monitor
        self.collector = collector
        self.queues = JobQueues()
        self.jobs: dict[str, Job] = {}
        self.messages: queue.Queue[WorkerMessage] = queue.Queue()
        self.events: list[JobEvent] = []
        self.collector_errors: list[Exception] = []
        self.worker_telemetry_errors: list[str] = []
        self._workers: list[threading.Thread] = []
        self._stop_accepting = threading.Event()
        self._workers_stop = threading.Event()
        self._started = False
        self._closed = False
        self._lock = threading.RLock()

    @property
    def accepting_jobs(self) -> bool:
        """Return whether the controller is started and still accepts new jobs."""
        with self._lock:
            return self._started and not self._stop_accepting.is_set() and not self._closed

    @property
    def diagnostics(self) -> dict:
        """Return a snapshot of controller and worker-pool health."""
        with self._lock:
            return {"started": self._started, "closed": self._closed,
                    "accepting_jobs": self.accepting_jobs,
                    "active_devices": [device.value for device in self._active_devices],
                    "running_workers": [worker.name for worker in self._workers
                                        if worker.is_alive()],
                    "worker_counts": {device.value: len(members)
                                      for device, members in self.backend_pools.items()},
                    "collector_errors": [str(exc) for exc in self.collector_errors],
                    "worker_telemetry_errors": list(self.worker_telemetry_errors),
                    "adaptive_gpu_batch_wait": self.adaptive_gpu_batch_wait,
                    "batch_wait_decisions": len(self._batch_wait_decisions)}

    def _emit(self, job: Job, kind: EventKind, timestamp: float,
              error: str | None = None) -> None:
        """Append a lifecycle event and best-effort persist it through the collector."""
        event = JobEvent(kind=kind, job_id=job.job_id, model_id=job.model_id,
                         timestamp_s=timestamp, device=job.assigned_device, error=error,
                         input_ref=job.input_ref,
                         top1_class=int(job.result[0].argmax())
                         if kind is EventKind.COMPLETED and hasattr(job.result, "shape") else None,
                         scheduler_overhead_s=job.scheduler_overhead_s,
                         batch_collect_wait_s=(job.batch_collect_wait_s
                                               if kind is EventKind.STARTED else None),
                         batch_size=(job.batch_size if kind is EventKind.STARTED else None))
        self.events.append(event)
        if self.collector is not None:
            try:
                self.collector.record(event)
            except Exception as exc:
                # A collector failure must not cause a Job to be lost.
                # We expose the error and fail close() after successful draining.
                self.collector_errors.append(exc)

    @property
    def batch_wait_decisions(self) -> list[dict]:
        """Return copies of adaptive batch-wait decision records."""
        with self._batch_wait_lock:
            return [dict(row) for row in self._batch_wait_decisions]

    def _adaptive_batch_wait_budget(
        self, first_job: Job, queued_jobs: tuple[Job, ...],
        collection_started_s: float, max_wait_s: float,
    ) -> float:
        """Choose a bounded collection wait and record why that budget was selected."""
        if self._adaptive_wait_policy is None:
            return max_wait_s
        decision = self._adaptive_wait_policy.decide(
            first_job, queued_jobs, collection_started_s, max_wait_s,
        )
        row = {
            "first_job_id": first_job.job_id,
            "model_id": first_job.model_id,
            "same_model_queued": decision.same_model_queued,
            "missing_jobs": decision.missing_jobs,
            "arrival_interval_ms": (
                decision.interval_s * 1000.0
                if decision.interval_s is not None else None
            ),
            "arrival_interval_samples": decision.interval_samples,
            "arrival_interval_source": decision.interval_source,
            "predicted_fill_ms": (
                decision.predicted_fill_s * 1000.0
                if decision.predicted_fill_s is not None else None
            ),
            "first_job_age_ms": decision.first_job_age_s * 1000.0,
            "max_wait_budget_ms": max_wait_s * 1000.0,
            "selected_wait_budget_ms": decision.wait_s * 1000.0,
            "reason": decision.reason,
            "actual_wait_ms": None,
            "collected_jobs": None,
            "effective_batch_size": None,
        }
        with self._batch_wait_lock:
            self._batch_wait_decisions.append(row)
            self._batch_wait_decision_by_job[first_job.job_id] = row
        return decision.wait_s

    def _finish_batch_wait_decision(
        self, first_job: Job, actual_wait_s: float, collected_jobs: int,
    ) -> None:
        """Complete the telemetry row after batch collection finishes."""
        with self._batch_wait_lock:
            row = self._batch_wait_decision_by_job.pop(first_job.job_id, None)
            if row is not None:
                row["actual_wait_ms"] = actual_wait_s * 1000.0
                row["collected_jobs"] = collected_jobs
                row["effective_batch_size"] = (
                    self.gpu_batch_size if collected_jobs == self.gpu_batch_size else 1
                )

    def _mark_collecting(self, backend: Any, model_id: str,
                         job_count: int, started_s: float) -> None:
        """Publish the current model collection state to the worker backend."""
        setter = getattr(backend, "set_collecting", None)
        if callable(setter):
            try:
                setter(model_id, started_s, job_count)
            except Exception as exc:
                self.worker_telemetry_errors.append(str(exc) or type(exc).__name__)

    def start(self) -> None:
        """Prepare all backends and start one worker thread per backend instance."""
        with self._lock:
            if self._closed or self._stop_accepting.is_set():
                raise RuntimeError("controller cannot start after shutdown")
            if self._started:
                return
            attempted = []
            try:
                for device in self._active_devices:
                    for backend in self.backend_pools[device]:
                        attempted.append(backend)
                        backend.prepare()
            except Exception:
                for backend in reversed(attempted):
                    try:
                        backend.close()
                    except Exception:
                        pass
                raise
            self._started = True
            for device in self._active_devices:
                for index, backend in enumerate(self.backend_pools[device]):
                    worker = threading.Thread(
                        target=self._worker_loop, args=(device, backend),
                        name=f"{device.value}-worker-{index}", daemon=False)
                    worker.start()
                    self._workers.append(worker)

    def submit(self, job: Job) -> None:
        """Validate and accept a new job before placing it in the incoming queue."""
        with self._lock:
            if not self.accepting_jobs:
                raise RuntimeError("controller not accepting jobs")
            if job.status is not JobStatus.CREATED:
                raise ValueError("only CREATED jobs can be submitted")
            validate_job_request(job)
            job.arrival_time = time.monotonic()
            self.queues.accept(job)
            if self._arrival_estimator is not None:
                self._arrival_estimator.observe(job)
            self.jobs[job.job_id] = job
            self._emit(job, EventKind.ACCEPTED, job.arrival_time)

    def dispatch_pending(self) -> int:
        """Schedule all incoming jobs and convert dispatch errors into terminal failures."""
        with self._lock:
            if not self._started or self._closed:
                raise RuntimeError("controller not running")
            count = 0
            while True:
                try:
                    job = self.queues.incoming.get_nowait()
                except queue.Empty:
                    break
                decision_started = time.monotonic()
                try:
                    snap = self.monitor.snapshot() if self.monitor is not None else None
                    device = self.scheduler.choose_device(
                        job, self.queues.queued_snapshot(include_incoming=True), snap)
                    if device not in self._active_devices:
                        raise ValueError("scheduler selected an inactive device")
                    if snap is not None and device in snap.workers:
                        state = snap.workers[device]
                        if not state.available and state.estimated_remaining_s <= 0:
                            raise RuntimeError(f"device {device.value} unavailable")
                    self.queues.dispatch(job, device)
                    job.scheduler_overhead_s = time.monotonic() - decision_started
                    self._emit(job, EventKind.DISPATCHED, job.dispatch_time)
                    count += 1
                except Exception as exc:
                    job.scheduler_overhead_s = time.monotonic() - decision_started
                    if not job.terminal:
                        job.mark_failed(f"dispatch: {exc}")
                        self.queues.record_terminal(job)
                        self._emit(job, EventKind.FAILED, job.finish_time, job.error)
                finally:
                    self.queues.incoming.task_done()
            return count

    def _worker_loop(self, device: Device, backend: Any) -> None:
        """Delegate execution to WorkerLoop while retaining the controller-owned lifecycle."""
        worker = WorkerLoop(
            device,
            backend,
            self.queues.device[device],
            self.messages,
            self._workers_stop,
            gpu_batch_size=self.gpu_batch_size,
            gpu_batch_wait_s=self.gpu_batch_wait_s,
            on_collect=lambda model_id, count, started_s: self._mark_collecting(
                backend, model_id, count, started_s,
            ),
            wait_policy=(
                self._adaptive_batch_wait_budget
                if self.adaptive_gpu_batch_wait else None
            ),
            on_batch_finished=(
                self._finish_batch_wait_decision
                if self.adaptive_gpu_batch_wait else None
            ),
        )
        worker.run()

    def handle_worker_message(self, message: WorkerMessage) -> None:
        """Apply one worker message to the authoritative Job state and emit its event."""
        with self._lock:
            job = self.jobs.get(message.job_id)
            if job is None:
                raise ValueError("unknown job")
            if job.assigned_device is not message.device:
                raise ValueError("message device mismatch")
            if job.terminal:
                raise ValueError("duplicate terminal/late worker message")
            if message.kind is EventKind.STARTED:
                if job.status is not JobStatus.SCHEDULED:
                    raise ValueError("unexpected STARTED")
                job.batch_collect_wait_s = message.batch_collect_wait_s
                job.batch_size = message.batch_size
                job.mark_running(message.timestamp_s)
                self._emit(job, EventKind.STARTED, message.timestamp_s)
            elif message.kind is EventKind.COMPLETED:
                if job.status is not JobStatus.RUNNING:
                    raise ValueError("unexpected COMPLETED")
                job.mark_completed(message.output, message.timestamp_s)
                self.queues.record_terminal(job)
                self._emit(job, EventKind.COMPLETED, message.timestamp_s)
            elif message.kind is EventKind.FAILED:
                if job.status not in (JobStatus.SCHEDULED, JobStatus.RUNNING):
                    raise ValueError("unexpected FAILED")
                job.mark_failed(message.error or "backend failed", message.timestamp_s)
                self.queues.record_terminal(job)
                self._emit(job, EventKind.FAILED, message.timestamp_s, job.error)
            else:
                raise ValueError("unsupported worker message")

    def drain_events(self) -> int:
        """Consume pending worker messages and reconcile their Job transitions."""
        count = 0
        while True:
            try:
                message = self.messages.get_nowait()
            except queue.Empty:
                return count
            try:
                self.handle_worker_message(message)
                count += 1
            finally:
                self.messages.task_done()

    def wait_all(self, timeout: float = 10.0) -> bool:
        """Dispatch and reconcile work until all accepted jobs finish or the timeout expires."""
        if timeout < 0:
            raise ValueError("timeout must be nonnegative")
        if not self._started:
            raise RuntimeError("controller not started")
        deadline = time.monotonic() + timeout
        while True:
            self.dispatch_pending()
            self.drain_events()
            if (self.queues.is_reconciled()
                    and self.queues.incoming.unfinished_tasks == 0
                    and self.messages.unfinished_tasks == 0
                    and all(q.unfinished_tasks == 0 for q in self.queues.device.values())):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(min(0.005, max(0.0, deadline - time.monotonic())))

    def request_shutdown(self) -> None:
        # Safe to call from producer threads: submit() and this operation use
        # the same lock, so acceptance has a deterministic cutoff.
        """Reject future submissions while allowing accepted jobs to drain."""
        with self._lock:
            self._stop_accepting.set()

    def close(self, timeout: float = 10.0) -> None:
        """Drain jobs, stop and join workers, close backends and flush collected events."""
        if timeout < 0:
            raise ValueError("timeout must be nonnegative")
        with self._lock:
            if self._closed:
                return
            self._stop_accepting.set()
        deadline = time.monotonic() + timeout
        if self._started and not self.wait_all(timeout):
            # Do NOT stop workers on timeout: caller can retry close().
            raise TimeoutError("unfinished jobs; call close() again to finish draining")
        self._workers_stop.set()
        for worker in self._workers:
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
        if any(worker.is_alive() for worker in self._workers):
            raise TimeoutError("workers did not stop; retry close()")
        self.drain_events()
        cleanup_errors: list[Exception] = []
        for members in self.backend_pools.values():
            for backend in members:
                try:
                    backend.close()
                except Exception as exc:
                    cleanup_errors.append(exc)
        if self.collector is not None:
            for action in (self.collector.flush, self.collector.close):
                try:
                    action()
                except Exception as exc:
                    cleanup_errors.append(exc)
        with self._lock:
            self._closed = True
        if self.collector_errors or cleanup_errors:
            raise RuntimeError(
                f"event collection errors={len(self.collector_errors)}, "
                f"cleanup errors={len(cleanup_errors)}"
            ) from (cleanup_errors or self.collector_errors)[0]
