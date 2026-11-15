"""Resource-aware scheduling using measured service times and live telemetry."""

from __future__ import annotations

import math
import time
from typing import Mapping, Sequence

from ..core.interfaces import ResourceSnapshot, WorkerState
from ..core.models import Device, Job
from .service_profiles import BatchServiceTimeProfile, ServiceTimeProfile


class ResourceAwareScheduler:
    """Estimated-finish scheduler with optional calibrated GPU batch modelling."""

    supports_worker_pools = True
    required_devices = (Device.CPU, Device.GPU)

    def __init__(
        self,
        profile: ServiceTimeProfile,
        tie_breaker: Device = Device.CPU,
        max_snapshot_age_s: float = 1.0,
        worker_counts: Mapping[Device, int] | None = None,
        batch_profile: BatchServiceTimeProfile | None = None,
        gpu_batch_size: int = 1,
        gpu_batch_wait_s: float = 0.001,
        adaptive_batch_wait: bool = False,
    ) -> None:
        """Validate scheduler configuration and retain calibrated timing inputs."""
        if not isinstance(tie_breaker, Device):
            raise ValueError("tie_breaker must be a Device")
        if not math.isfinite(max_snapshot_age_s) or max_snapshot_age_s <= 0:
            raise ValueError("max_snapshot_age_s must be finite and > 0")
        if type(gpu_batch_size) is not int or gpu_batch_size < 1:
            raise ValueError("gpu_batch_size must be an integer >= 1")
        if (not isinstance(gpu_batch_wait_s, (int, float))
                or not math.isfinite(gpu_batch_wait_s) or gpu_batch_wait_s < 0):
            raise ValueError("gpu_batch_wait_s must be finite and >= 0")
        if type(adaptive_batch_wait) is not bool:
            raise ValueError("adaptive_batch_wait must be bool")
        if adaptive_batch_wait and gpu_batch_size < 2:
            raise ValueError("adaptive batch wait requires gpu_batch_size >= 2")
        counts = {Device.CPU: 1, Device.GPU: 1}
        if worker_counts is not None:
            if not isinstance(worker_counts, Mapping):
                raise ValueError("worker_counts must be a device-to-positive-int mapping")
            for device, count in worker_counts.items():
                if not isinstance(device, Device) or type(count) is not int or count < 1:
                    raise ValueError("worker_counts must map Device keys to positive integers")
                counts[device] = count
        if batch_profile is None and gpu_batch_size != 1:
            raise ValueError("GPU batch scheduling requires a calibrated batch profile")
        if batch_profile is not None:
            if gpu_batch_size != batch_profile.batch_size:
                raise ValueError("scheduler batch size does not match batch profile")
            if counts[Device.GPU] != batch_profile.gpu_workers:
                raise ValueError("GPU worker count does not match batch profile")
        self.profile = profile
        self.batch_profile = batch_profile
        self.gpu_batch_size = gpu_batch_size
        self.gpu_batch_wait_s = float(gpu_batch_wait_s)
        self.adaptive_batch_wait = adaptive_batch_wait
        self.tie_breaker = tie_breaker
        self.max_snapshot_age_s = max_snapshot_age_s
        self.worker_counts = counts
        self.decisions: list[dict] = []
        self._last_gpu_projected_batch_size = 1
        self._last_arrival_time_s: dict[str, float] = {}
        self._last_arrival_offset_s: dict[str, float] = {}
        self._arrival_interval_ema_s: dict[str, float] = {}
        self._arrival_interval_samples: dict[str, int] = {}
        self._arrival_interval_source: dict[str, str] = {}

    def _service_time(self, model_id: str, device: Device, batch_size: int = 1) -> float:
        """Return singleton or calibrated GPU-batch service time for a model."""
        if device is Device.GPU and batch_size > 1:
            if self.batch_profile is None:
                raise ValueError("missing calibrated GPU batch profile")
            return self.batch_profile.estimate(model_id, batch_size)
        return self.profile.estimate(model_id, device)

    def _remaining(self, state: WorkerState, device: Device, now: float) -> float:
        """Estimate remaining time from one worker's collecting or running state.

        A collecting GPU worker contributes its remaining collection window plus
        the expected execution time of jobs already collected. A running worker
        uses measured remaining time when known, otherwise profile time minus
        elapsed execution time.
        """
        if state.collecting_model_id is not None and device is Device.GPU:
            started = state.collecting_started_s if state.collecting_started_s is not None else now
            elapsed = max(0.0, now - started)
            wait_remaining = max(0.0, self.gpu_batch_wait_s - elapsed)
            count = max(1, state.collecting_job_count)
            return wait_remaining + count * self.profile.estimate(
                state.collecting_model_id, Device.GPU)
        if state.running_model_id is None:
            return 0.0
        if state.estimated_remaining_known:
            return max(0.0, state.estimated_remaining_s)
        batch_size = getattr(state, "running_batch_size", 1)
        service = self._service_time(state.running_model_id, device, batch_size)
        if state.running_started_s is not None:
            return max(0.0, service - max(0.0, now - state.running_started_s))
        return service

    def _record_arrival(self, job: Job) -> None:
        """Update the per-model inter-arrival EMA from manifest or observed timestamps."""
        arrival = float(job.arrival_time)
        offset = float(job.arrival_offset_s)
        previous_offset = self._last_arrival_offset_s.get(job.model_id)
        previous_arrival = self._last_arrival_time_s.get(job.model_id)
        interval = None
        source = None
        if job.arrival_schedule_provided:
            if (math.isfinite(offset) and offset >= 0 and previous_offset is not None
                    and offset > previous_offset):
                interval = offset - previous_offset
                source = "manifest"
        elif (math.isfinite(arrival) and previous_arrival is not None
              and arrival - previous_arrival >= 0.0005):
            # For live, unscheduled requests, ignore sub-0.5 ms object
            # construction jitter that resembles a synthetic burst.
            interval = arrival - previous_arrival
            source = "observed"

        if interval is not None and math.isfinite(interval) and interval > 0:
            old = self._arrival_interval_ema_s.get(job.model_id)
            self._arrival_interval_ema_s[job.model_id] = (
                interval if old is None else 0.25 * interval + 0.75 * old
            )
            self._arrival_interval_samples[job.model_id] = (
                self._arrival_interval_samples.get(job.model_id, 0) + 1
            )
            self._arrival_interval_source[job.model_id] = source

        if math.isfinite(arrival) and (
            previous_arrival is None or arrival > previous_arrival
        ):
            self._last_arrival_time_s[job.model_id] = arrival
        if math.isfinite(offset) and offset >= 0 and (
            previous_offset is None or offset > previous_offset
        ):
            self._last_arrival_offset_s[job.model_id] = offset

    def _project_batch(
        self,
        model_id: str,
        available_jobs: int,
        worker_start_s: float,
        wait_budget_s: float,
        incoming: Sequence[Job],
    ) -> tuple[int, float]:
        """Estimate how many compatible jobs can fill a batch within the wait budget."""
        observed = sum(1 for pending in incoming if pending.model_id == model_id)
        interval = self._arrival_interval_ema_s.get(model_id)
        samples = self._arrival_interval_samples.get(model_id, 0)
        if interval is None or samples < 2:
            count = min(self.gpu_batch_size, available_jobs + observed)
            return count, 0.0 if count >= self.gpu_batch_size else wait_budget_s

        arrivals_before_start = max(0, int(max(0.0, worker_start_s) / interval))
        count_at_start = min(
            self.gpu_batch_size, available_jobs + observed + arrivals_before_start)
        if count_at_start >= self.gpu_batch_size:
            return self.gpu_batch_size, 0.0

        needed = self.gpu_batch_size - count_at_start
        fill_wait = needed * interval
        if fill_wait <= wait_budget_s + 1e-9:
            return self.gpu_batch_size, min(fill_wait, wait_budget_s)

        arrivals_during_wait = max(0, int(wait_budget_s / interval))
        projected = min(self.gpu_batch_size, count_at_start + arrivals_during_wait)
        return projected, 0.0 if self.adaptive_batch_wait else wait_budget_s

    @staticmethod
    def _take_matching(queue_jobs: list[Job], model_id: str, limit: int) -> list[Job]:
        """Remove and return up to limit queued jobs for the selected model."""
        taken: list[Job] = []
        if limit <= 0:
            return taken
        index = 0
        while index < len(queue_jobs) and len(taken) < limit:
            if queue_jobs[index].model_id == model_id:
                taken.append(queue_jobs.pop(index))
            else:
                index += 1
        return taken

    def _estimated_gpu_batch_delay(
        self,
        job: Job,
        queued_jobs: Mapping[Device | str, Sequence[Job]],
        snapshot: ResourceSnapshot | None,
        now: float,
    ) -> tuple[float, int]:
        """Simulate GPU worker queues and return candidate ETA and batch size.

        First check whether the candidate can join a batch that is already being
        collected. Otherwise, group queued jobs by model and assign each group to
        the worker with the smallest predicted load. Queue inputs are copied so
        estimating a decision never removes or reorders real jobs.
        """
        batch_size = self.gpu_batch_size
        pending_queue = list(queued_jobs.get(Device.GPU, ()))
        incoming = list(queued_jobs.get("incoming", ()))
        candidate_handled = False
        candidate_eta = float("inf")
        projected_size = 1

        pool_states = (
            snapshot.worker_pools.get(Device.GPU)
            if snapshot is not None and snapshot.worker_pools is not None
            else None
        )
        loads: list[float] = []

        # Prefer per-worker telemetry: each worker has its own queueing horizon.
        # Ignore unavailable workers rather than treating them as idle capacity.
        if pool_states is not None:
            states = [state for state in pool_states if state.available]
            if not states:
                return float("inf"), 0
            for state in states:
                if state.collecting_model_id is not None:
                    # A collecting worker may accept only more jobs for the same model
                    # and only while its bounded collection window remains open.
                    model_id = state.collecting_model_id
                    started = state.collecting_started_s if state.collecting_started_s is not None else now
                    elapsed = max(0.0, now - started)
                    wait_remaining = max(0.0, self.gpu_batch_wait_s - elapsed)
                    collected = max(1, state.collecting_job_count)
                    capacity = max(0, batch_size - collected)
                    queued_same_model = self._take_matching(
                        pending_queue, model_id, capacity)
                    can_join = (
                        not candidate_handled
                        and job.model_id == model_id
                        and wait_remaining > 0
                        and len(queued_same_model) < capacity
                    )
                    available_in_collection = collected + len(queued_same_model)
                    collection_incoming = incoming if wait_remaining > 0 else ()
                    if can_join:
                        before_candidate = available_in_collection
                        expected_size, collection_wait = self._project_batch(
                            model_id, before_candidate + 1, 0.0,
                            wait_remaining, collection_incoming)
                        if expected_size == batch_size:
                            batch_service = self.batch_profile.estimate(model_id, batch_size)
                            candidate_eta = collection_wait + batch_service
                            group_duration = collection_wait + batch_service
                        else:
                            single = self.profile.estimate(model_id, Device.GPU)
                            candidate_eta = collection_wait + (before_candidate + 1) * single
                            group_duration = collection_wait + expected_size * single
                        candidate_handled = True
                        projected_size = expected_size
                        loads.append(group_duration)
                    else:
                        expected_size, collection_wait = self._project_batch(
                            model_id, available_in_collection, 0.0,
                            wait_remaining, collection_incoming)
                        if expected_size == batch_size:
                            group_duration = collection_wait + self.batch_profile.estimate(
                                model_id, batch_size)
                        else:
                            group_duration = collection_wait + expected_size * self.profile.estimate(
                                model_id, Device.GPU)
                        loads.append(group_duration)
                elif state.running_model_id is not None:
                    loads.append(self._remaining(state, Device.GPU, now))
                else:
                    loads.append(0.0)
        else:
            if snapshot is not None and self.worker_counts[Device.GPU] > 1:
                worker = snapshot.workers.get(Device.GPU)
                if worker is None or not worker.available:
                    return float("inf"), 0
                if worker.running_model_id is None and not worker.estimated_remaining_known:
                    return float("inf"), 0
                loads = [self._remaining(worker, Device.GPU, now)]
            else:
                loads = [0.0] * self.worker_counts[Device.GPU]
                if snapshot is not None:
                    worker = snapshot.workers.get(Device.GPU)
                    if worker is not None:
                        if not worker.available:
                            return float("inf"), 0
                        if worker.running_model_id is not None:
                            loads[0] = self._remaining(worker, Device.GPU, now)

        # If the candidate joined an in-progress collection, its ETA is known.
        # Otherwise simulate the remaining queued groups without touching live queues.
        if candidate_handled:
            return candidate_eta, projected_size

        pending = pending_queue + [job]
        while pending:
            first = pending.pop(0)
            group = [first]
            while len(group) < batch_size:
                match_index = next(
                    (index for index, queued in enumerate(pending)
                     if queued.model_id == first.model_id),
                    None,
                )
                if match_index is None:
                    break
                group.append(pending.pop(match_index))

            candidate_index = next(
                (index for index, member in enumerate(group) if member.job_id == job.job_id),
                None,
            )
            # Place the next compatible group on the worker predicted to finish first.
            worker_index = min(range(len(loads)), key=loads.__getitem__)
            worker_start = loads[worker_index]
            expected_size, collection_wait = self._project_batch(
                first.model_id, len(group), worker_start,
                self.gpu_batch_wait_s, incoming)
            if expected_size == batch_size:
                batch_service = self.batch_profile.estimate(first.model_id, batch_size)
                duration = collection_wait + batch_service
                candidate_offset = duration if candidate_index is not None else None
            else:
                single = self.profile.estimate(first.model_id, Device.GPU)
                duration = collection_wait + expected_size * single
                candidate_offset = (
                    collection_wait + (candidate_index + 1) * single
                    if candidate_index is not None else None
                )
            if candidate_index is not None:
                self._last_gpu_projected_batch_size = expected_size
                return worker_start + float(candidate_offset), expected_size
            loads[worker_index] += duration

        return float("inf"), projected_size

    def estimated_finish_delay(
        self,
        device: Device,
        job: Job,
        queued_jobs: Mapping[Device | str, Sequence[Job]],
        snapshot: ResourceSnapshot | None = None,
    ) -> float:
        """Estimate finish delay using worker telemetry and calibrated service times.

        GPU batch profiles use a separate simulation path. Other device workloads
        are assigned to the worker with the smallest accumulated estimated load.
        """
        now = time.monotonic()
        if device is Device.GPU and self.batch_profile is not None:
            delay, projected = self._estimated_gpu_batch_delay(
                job, queued_jobs, snapshot, now)
            self._last_gpu_projected_batch_size = projected
            return delay

        loads: list[float] = []
        pool_states = (
            snapshot.worker_pools.get(device)
            if snapshot is not None and snapshot.worker_pools is not None
            else None
        )
        if pool_states is not None:
            loads = [
                self._remaining(state, device, now)
                for state in pool_states if state.available
            ]
            if not loads:
                return float("inf")
        else:
            if snapshot is not None and self.worker_counts[device] > 1:
                # Without per-worker telemetry, aggregate state is one conservative slot.
                worker = snapshot.workers.get(device)
                if worker is None or not worker.available:
                    return float("inf")
                if worker.running_model_id is None and not worker.estimated_remaining_known:
                    return float("inf")
                loads = [self._remaining(worker, device, now)]
            else:
                loads = [0.0] * self.worker_counts[device]
                if snapshot is not None:
                    worker = snapshot.workers.get(device)
                    if worker is not None:
                        if not worker.available:
                            return float("inf")
                        if worker.running_model_id is not None:
                            loads[0] = self._remaining(worker, device, now)

        for queued in queued_jobs.get(device, ()):
            index = min(range(len(loads)), key=loads.__getitem__)
            loads[index] += self.profile.estimate(queued.model_id, device)
        own = self.profile.estimate(job.model_id, device)
        return min(loads) + own

    def choose_device(
        self,
        job: Job,
        queued_jobs: Mapping[Device | str, Sequence[Job]],
        snapshot: ResourceSnapshot | None = None,
    ) -> Device:
        """Choose the device with the lower estimated finish delay.

        Stale snapshots are discarded before estimating capacity. If both devices
        are ineligible, fail explicitly instead of silently selecting one.
        """
        self._record_arrival(job)
        if snapshot is not None:
            state_timestamp = (
                snapshot.state_timestamp_s
                if snapshot.state_timestamp_s is not None else snapshot.timestamp
            )
            if (not math.isfinite(state_timestamp)
                    or time.monotonic() - state_timestamp > self.max_snapshot_age_s):
                snapshot = None
        cpu = self.estimated_finish_delay(Device.CPU, job, queued_jobs, snapshot)
        gpu = self.estimated_finish_delay(Device.GPU, job, queued_jobs, snapshot)
        if not math.isfinite(cpu) and not math.isfinite(gpu):
            raise RuntimeError("no eligible device for scheduling")
        chosen = self.tie_breaker if cpu == gpu else Device.CPU if cpu < gpu else Device.GPU
        model_queue = (
            snapshot.model_queue_stats.get(job.model_id, {})
            if snapshot is not None and snapshot.model_queue_stats is not None else {}
        )
        self.decisions.append({
            "job_id": job.job_id,
            "model_id": job.model_id,
            "cpu_eta_s": cpu if math.isfinite(cpu) else None,
            "gpu_eta_s": gpu if math.isfinite(gpu) else None,
            "selected_device": chosen.value,
            "timestamp_s": time.monotonic(),
            "cpu_workers": self.worker_counts[Device.CPU],
            "gpu_workers": self.worker_counts[Device.GPU],
            "gpu_batch_profile_active": self.batch_profile is not None,
            "gpu_adaptive_batch_wait": self.adaptive_batch_wait,
            "gpu_batch_size": self.gpu_batch_size,
            "gpu_batch_wait_ms": self.gpu_batch_wait_s * 1000.0,
            "gpu_projected_batch_size": self._last_gpu_projected_batch_size,
            "gpu_model_queue_depth": model_queue.get("queue_depth"),
            "gpu_model_queue_oldest_age_ms": model_queue.get("oldest_age_ms"),
            "incoming_same_model_jobs": sum(
                1 for pending in queued_jobs.get("incoming", ())
                if pending.model_id == job.model_id
            ),
            "model_arrival_interval_ms": (
                self._arrival_interval_ema_s[job.model_id] * 1000.0
                if job.model_id in self._arrival_interval_ema_s else None
            ),
            "model_arrival_interval_samples": self._arrival_interval_samples.get(
                job.model_id, 0),
            "model_arrival_interval_source": self._arrival_interval_source.get(job.model_id),
        })
        return chosen
