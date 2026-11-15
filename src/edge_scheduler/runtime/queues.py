"""Thread-safe ownership and reconciliation of incoming/device Job queues."""
from __future__ import annotations

from queue import Empty, Queue
from threading import Lock
import math
import time
from typing import Callable, Dict

from ..core.models import Device, Job, JobStatus


class ModelBatchQueue(Queue):
    """Queue that atomically extracts same-model batches without hiding other jobs.

    Jobs of other models remain in the shared queue, so sibling GPU workers can
    consume them while this worker waits for a compatible batch.
    """

    def put(self, item, block=True, timeout=None):
        super().put(item, block=block, timeout=timeout)
        # Different workers may be waiting for different model IDs.
        with self.not_empty:
            self.not_empty.notify_all()

    def get_batch(self, max_size: int, max_wait_s: float,
                  timeout_s: float = 0.05,
                  on_collect: Callable[[str, int, float], None] | None = None,
                  wait_policy: Callable[
                      [Job, tuple[Job, ...], float, float], float
                  ] | None = None) -> tuple[list[Job], float]:
        if type(max_size) is not int or max_size < 1:
            raise ValueError("max_size must be an integer >= 1")
        for name, value in (("max_wait_s", max_wait_s), ("timeout_s", timeout_s)):
            if (not isinstance(value, (int, float)) or not math.isfinite(value)
                    or value < 0):
                raise ValueError(f"{name} must be finite and >= 0")

        wait_started = time.monotonic()
        with self.not_empty:
            while not self._qsize():
                remaining = timeout_s - (time.monotonic() - wait_started)
                if remaining <= 0:
                    raise Empty
                self.not_empty.wait(remaining)

            collection_started = time.monotonic()
            effective_wait_s = float(max_wait_s)
            if wait_policy is not None:
                first_pending = self.queue[0]
                compatible_snapshot = tuple(self.queue)[1:]
                selected_wait = wait_policy(
                    first_pending, compatible_snapshot,
                    collection_started, float(max_wait_s),
                )
                if (not isinstance(selected_wait, (int, float))
                        or isinstance(selected_wait, bool)
                        or not math.isfinite(selected_wait)
                        or selected_wait < 0
                        or selected_wait > max_wait_s + 1e-9):
                    raise ValueError(
                        "wait_policy must return a finite budget between zero and max_wait_s"
                    )
                effective_wait_s = min(float(selected_wait), float(max_wait_s))

            first = self._get()
            self.not_full.notify()
            batch = [first]
            if on_collect is not None:
                on_collect(first.model_id, len(batch), collection_started)
            deadline = collection_started + effective_wait_s

            while len(batch) < max_size:
                compatible = next(
                    (job for job in self.queue if job.model_id == first.model_id),
                    None,
                )
                if compatible is not None:
                    self.queue.remove(compatible)
                    batch.append(compatible)
                    if on_collect is not None:
                        on_collect(first.model_id, len(batch), collection_started)
                    self.not_full.notify()
                    continue

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.not_empty.wait(remaining)

            collection_wait_s = max(0.0, time.monotonic() - collection_started)
            return batch, collection_wait_s



class JobQueues:
    def __init__(self) -> None:
        self.incoming: Queue[Job] = Queue()
        self.device: Dict[Device, Queue[Job]] = {
            Device.CPU: Queue(),
            Device.GPU: ModelBatchQueue(),
        }
        self._accepted: set[str] = set()
        self._scheduled: set[str] = set()
        self._terminal: set[str] = set()
        self._known_models: set[str] = set()
        self._lock = Lock()

    def accept(self, job: Job) -> None:
        with self._lock:
            if job.status is not JobStatus.CREATED:
                raise ValueError(f"job {job.job_id} must be CREATED before acceptance")
            if job.job_id in self._accepted:
                raise ValueError(f"duplicate job_id: {job.job_id}")
            job.mark_waiting()
            self.incoming.put_nowait(job)
            self._accepted.add(job.job_id)
            self._known_models.add(job.model_id)

    def dispatch(self, job: Job, device: Device) -> None:
        with self._lock:
            if device not in self.device:
                raise ValueError(f"unknown device: {device!r}")
            if job.job_id not in self._accepted:
                raise ValueError(f"job {job.job_id} was not accepted")
            if job.job_id in self._scheduled:
                raise ValueError(f"job {job.job_id} was already scheduled")
            if job.status is not JobStatus.WAITING:
                raise ValueError(f"job {job.job_id} must be WAITING before dispatch")
            job.mark_scheduled(device)
            self.device[device].put_nowait(job)
            self._scheduled.add(job.job_id)

    def queued_snapshot(self, include_incoming: bool = False) -> dict[Device | str, tuple[Job, ...]]:
        """Immutable membership snapshots; excludes jobs currently being executed.

        Queue has no snapshot public method in Python 3.10; implementation
        details are encapsulated here rather than accessed by Controller.
        """
        result: dict[Device | str, tuple[Job, ...]] = {}
        for device, q in self.device.items():
            with q.mutex:
                result[device] = tuple(q.queue)
        if include_incoming:
            with self.incoming.mutex:
                result["incoming"] = tuple(self.incoming.queue)
        return result

    def queue_lengths(self) -> dict[str, int]:
        """Observational counts, not an atomic snapshot with worker state."""
        return {"incoming": self.incoming.qsize(),
                **{device.value: q.qsize() for device, q in self.device.items()}}

    def model_queue_stats(self) -> dict[str, dict[str, float | int]]:
        """Return per-model GPU queue depth and oldest queued-job age.

        Age starts when a Job is dispatched to the GPU queue, not when its
        workload was originally created or accepted.
        """
        now = time.monotonic()
        gpu_queue = self.device[Device.GPU]
        with self._lock:
            known_models = set(self._known_models)
            with gpu_queue.mutex:
                queued = tuple(gpu_queue.queue)

        grouped: dict[str, list[Job]] = {model_id: [] for model_id in known_models}
        for job in queued:
            grouped.setdefault(job.model_id, []).append(job)

        result: dict[str, dict[str, float | int]] = {}
        for model_id, jobs in grouped.items():
            dispatch_times = [job.dispatch_time for job in jobs
                              if job.dispatch_time is not None]
            oldest_age_ms = (
                max(0.0, now - min(dispatch_times)) * 1000.0
                if dispatch_times else 0.0
            )
            result[model_id] = {
                "queue_depth": len(jobs),
                "oldest_age_ms": oldest_age_ms,
            }
        return result

    def record_terminal(self, job: Job) -> None:
        with self._lock:
            if job.job_id not in self._accepted:
                raise ValueError(f"unknown accepted job: {job.job_id}")
            if not job.terminal:
                raise ValueError(f"job {job.job_id} is not terminal")
            if job.job_id in self._terminal:
                raise ValueError(f"job {job.job_id} already recorded terminal")
            self._terminal.add(job.job_id)

    def reconcile(self) -> tuple[int, int]:
        with self._lock:
            return len(self._accepted), len(self._terminal)

    def is_reconciled(self) -> bool:
        accepted, terminal = self.reconcile()
        return accepted == terminal
