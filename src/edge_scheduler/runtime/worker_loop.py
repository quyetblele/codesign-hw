"""Backend worker execution loop.

Workers execute assigned jobs and publish messages. They never mutate Job state;
the Controller remains the single owner of lifecycle transitions.
"""

from __future__ import annotations

import time
from queue import Empty, Queue
from threading import Event
from typing import Any, Callable, Tuple

from ..core.contracts import EventKind, WorkerMessage
from ..core.models import Device, Job


WaitPolicy = Callable[[Job, Tuple[Job, ...], float, float], float]
CollectCallback = Callable[[str, int, float], None]
BatchFinishedCallback = Callable[[Job, float, int], None]


class WorkerLoop:
    """Run one backend worker and publish lifecycle messages for its jobs."""

    def __init__(
        self,
        device: Device,
        backend: Any,
        device_queue: Any,
        messages: Queue[WorkerMessage],
        stop_event: Event,
        *,
        gpu_batch_size: int = 1,
        gpu_batch_wait_s: float = 0.001,
        on_collect: CollectCallback | None = None,
        wait_policy: WaitPolicy | None = None,
        on_batch_finished: BatchFinishedCallback | None = None,
    ) -> None:
        self.device = device
        self.backend = backend
        self.device_queue = device_queue
        self.messages = messages
        self.stop_event = stop_event
        self.gpu_batch_size = gpu_batch_size
        self.gpu_batch_wait_s = gpu_batch_wait_s
        self.on_collect = on_collect
        self.wait_policy = wait_policy
        self.on_batch_finished = on_batch_finished

    def run(self) -> None:
        """Consume assigned jobs until shutdown is requested and the queue drains."""
        batching = (
            self.device is Device.GPU
            and self.gpu_batch_size > 1
            and getattr(
                self.backend,
                "supports_batch",
                callable(getattr(self.backend, "infer_batch", None)),
            )
        )

        while True:
            try:
                if batching:
                    jobs, collect_wait_s = self.device_queue.get_batch(
                        self.gpu_batch_size,
                        self.gpu_batch_wait_s,
                        timeout_s=0.05,
                        on_collect=self.on_collect,
                        wait_policy=self.wait_policy,
                    )
                    if self.on_batch_finished is not None and jobs:
                        self.on_batch_finished(jobs[0], collect_wait_s, len(jobs))
                else:
                    jobs = [self.device_queue.get(timeout=0.05)]
                    collect_wait_s = 0.0
            except Empty:
                if self.stop_event.is_set():
                    return
                continue

            # Keep one warmed GPU batch shape. Partial groups use the proven
            # single-item path instead of triggering new cuDNN algorithm searches.
            full_batch = batching and len(jobs) == self.gpu_batch_size
            terminal_sent: set[str] = set()
            try:
                if full_batch:
                    batch_size = len(jobs)
                    for job in jobs:
                        self.messages.put(
                            WorkerMessage(
                                EventKind.STARTED,
                                job.job_id,
                                self.device,
                                time.monotonic(),
                                batch_collect_wait_s=collect_wait_s,
                                batch_size=batch_size,
                            )
                        )
                    try:
                        outputs = self.backend.infer_batch(
                            jobs[0].model_id,
                            [job.input_ref for job in jobs],
                        )
                        if not isinstance(outputs, (list, tuple)) or len(outputs) != batch_size:
                            actual = (
                                len(outputs)
                                if isinstance(outputs, (list, tuple))
                                else "non-sequence"
                            )
                            raise RuntimeError(
                                f"infer_batch returned {actual} outputs for {batch_size} jobs"
                            )
                        outcomes = [(True, output) for output in outputs]
                    except (ValueError, OSError):
                        # Isolate malformed/missing inputs; one bad image must
                        # not fail otherwise valid jobs in the same batch.
                        outcomes = []
                        for job in jobs:
                            try:
                                outcomes.append(
                                    (
                                        True,
                                        self.backend.infer(job.model_id, job.input_ref),
                                    )
                                )
                            except Exception as exc:
                                outcomes.append(
                                    (
                                        False,
                                        str(exc) or type(exc).__name__,
                                    )
                                )
                    except Exception as exc:
                        # Session/runtime failures affect the whole batch.
                        # Do not retry a failed GPU session item by item.
                        error = str(exc) or type(exc).__name__
                        outcomes = [(False, error) for _ in jobs]

                    for job, (succeeded, value) in zip(jobs, outcomes):
                        if succeeded:
                            self.messages.put(
                                WorkerMessage(
                                    EventKind.COMPLETED,
                                    job.job_id,
                                    self.device,
                                    time.monotonic(),
                                    output=value,
                                    batch_collect_wait_s=collect_wait_s,
                                    batch_size=batch_size,
                                )
                            )
                        else:
                            self.messages.put(
                                WorkerMessage(
                                    EventKind.FAILED,
                                    job.job_id,
                                    self.device,
                                    time.monotonic(),
                                    error=value,
                                    batch_collect_wait_s=collect_wait_s,
                                    batch_size=batch_size,
                                )
                            )
                        terminal_sent.add(job.job_id)
                else:
                    for job in jobs:
                        # Partial collections execute serially as individual jobs,
                        # keeping STARTED/COMPLETED timestamps truthful.
                        self.messages.put(
                            WorkerMessage(
                                EventKind.STARTED,
                                job.job_id,
                                self.device,
                                time.monotonic(),
                                batch_collect_wait_s=collect_wait_s,
                                batch_size=1,
                            )
                        )
                        try:
                            output = self.backend.infer(job.model_id, job.input_ref)
                            self.messages.put(
                                WorkerMessage(
                                    EventKind.COMPLETED,
                                    job.job_id,
                                    self.device,
                                    time.monotonic(),
                                    output=output,
                                    batch_collect_wait_s=collect_wait_s,
                                    batch_size=1,
                                )
                            )
                        except Exception as exc:
                            self.messages.put(
                                WorkerMessage(
                                    EventKind.FAILED,
                                    job.job_id,
                                    self.device,
                                    time.monotonic(),
                                    error=str(exc) or type(exc).__name__,
                                    batch_collect_wait_s=collect_wait_s,
                                    batch_size=1,
                                )
                            )
                        terminal_sent.add(job.job_id)
            except Exception as exc:
                # Unexpected worker errors still produce one terminal message
                # for every job that has not already received one.
                error = str(exc) or type(exc).__name__
                for job in jobs:
                    if job.job_id not in terminal_sent:
                        self.messages.put(
                            WorkerMessage(
                                EventKind.FAILED,
                                job.job_id,
                                self.device,
                                time.monotonic(),
                                error=error,
                                batch_collect_wait_s=collect_wait_s,
                                batch_size=(len(jobs) if full_batch else 1),
                            )
                        )
                        terminal_sent.add(job.job_id)
            finally:
                for _ in jobs:
                    self.device_queue.task_done()
