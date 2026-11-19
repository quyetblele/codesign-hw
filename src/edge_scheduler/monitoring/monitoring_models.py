"""Immutable telemetry and a state adapter for device and worker-pool scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from threading import Lock
from types import MappingProxyType
from typing import Mapping

from ..core.interfaces import ResourceSnapshot, WorkerState
from ..core.models import Device

MIB = 1024**2
MB = 1_000_000
MEMORY_UNIT = "MB"
SYSTEM_METRICS = (
    "cpu_load_pct",
    "ram_total_mb",
    "ram_free_mb",
    "ram_used_pct",
    "process_rss_mb",
    "process_cpu_pct",
)
GPU_METRICS = (
    "gpu_memory_total_mb",
    "gpu_memory_used_mb",
    "gpu_memory_free_mb",
    "gpu_utilization_pct",
)
METRICS = SYSTEM_METRICS + GPU_METRICS


@dataclass(frozen=True)
class ProbeReading:
    values: Mapping[str, float | None]
    errors: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        object.__setattr__(self, "errors", MappingProxyType(dict(self.errors)))


@dataclass(frozen=True)
class ResourceSample:
    sequence: int
    timestamp_s: float
    sample_start_s: float
    sample_duration_s: float
    values: Mapping[str, float | None]
    errors: Mapping[str, str] = field(default_factory=dict)
    workers: Mapping[Device, WorkerState] = field(default_factory=dict)
    queue_lengths: Mapping[str, int] = field(default_factory=dict)
    state_timestamp_s: float | None = None
    age_s: float | None = None
    stale: bool = True
    phase: str | None = None
    worker_pools: Mapping[Device, tuple[WorkerState, ...]] = field(default_factory=dict)
    model_queue_stats: Mapping[str, Mapping[str, float | int]] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("values", "errors", "workers", "queue_lengths"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        pools = {device: tuple(states) for device, states in self.worker_pools.items()}
        object.__setattr__(self, "worker_pools", MappingProxyType(pools))
        model_stats = {
            model_id: MappingProxyType(dict(stats))
            for model_id, stats in self.model_queue_stats.items()
        }
        object.__setattr__(self, "model_queue_stats", MappingProxyType(model_stats))

    def snapshot(self) -> ResourceSnapshot:
        return ResourceSnapshot(
            self.timestamp_s,
            self.values.get("cpu_load_pct"),
            self.values.get("ram_free_mb"),
            self.values.get("gpu_memory_free_mb"),
            self.workers,
            self.worker_pools,
            self.state_timestamp_s if self.state_timestamp_s is not None else self.timestamp_s,
            self.model_queue_stats,
        )


class WorkerRegistry:
    """Track worker slots and publish aggregate and per-device snapshots."""

    def __init__(self):
        self._lock = Lock()
        self._states = {
            device: {"default": WorkerState(device, False, worker_id="default")}
            for device in Device
        }

    @staticmethod
    def _worker_key(worker_id: str) -> str:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string")
        return worker_id

    def set_ready(self, device: Device, worker_id: str = "default") -> None:
        key = self._worker_key(worker_id)
        with self._lock:
            self._states[device][key] = WorkerState(
                device, True, estimated_remaining_known=True, worker_id=key
            )

    def set_collecting(
        self,
        device: Device,
        model_id: str,
        started_s: float,
        job_count: int,
        worker_id: str = "default",
    ) -> None:
        key = self._worker_key(worker_id)
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("model_id must be non-empty")
        if not isinstance(started_s, (int, float)) or not math.isfinite(started_s):
            raise ValueError("started_s must be finite")
        if type(job_count) is not int or job_count < 1:
            raise ValueError("job_count must be an integer >= 1")
        with self._lock:
            state = self._states[device].get(key, WorkerState(device, False, worker_id=key))
            if not state.available:
                raise RuntimeError(f"worker {device.value}/{key} is not ready")
            self._states[device][key] = WorkerState(
                device,
                True,
                collecting_model_id=model_id,
                collecting_started_s=float(started_s),
                collecting_job_count=job_count,
                worker_id=key,
            )

    def set_running(
        self,
        device: Device,
        model_id: str,
        started_s: float,
        worker_id: str = "default",
        batch_size: int = 1,
    ) -> None:
        key = self._worker_key(worker_id)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be an integer >= 1")
        with self._lock:
            state = self._states[device].get(key, WorkerState(device, False, worker_id=key))
            if not state.available:
                raise RuntimeError(f"worker {device.value}/{key} is not ready")
            self._states[device][key] = WorkerState(
                device,
                True,
                running_model_id=model_id,
                running_started_s=started_s,
                worker_id=key,
                running_batch_size=batch_size,
            )

    def set_unavailable(self, device: Device, worker_id: str = "default") -> None:
        key = self._worker_key(worker_id)
        with self._lock:
            self._states[device][key] = WorkerState(device, False, worker_id=key)

    def snapshot(self) -> Mapping[Device, WorkerState]:
        """Aggregate worker slots to the existing one-state-per-device contract."""
        with self._lock:
            aggregate = {}
            for device, slots in self._states.items():
                states = tuple(slots.values())
                available = any(state.available for state in states)
                active = [
                    state
                    for state in states
                    if state.available and state.running_model_id is not None
                ]
                if len(active) == 1:
                    current = active[0]
                    aggregate[device] = WorkerState(
                        device,
                        available,
                        running_model_id=current.running_model_id,
                        estimated_remaining_s=current.estimated_remaining_s,
                        memory_free_mb=current.memory_free_mb,
                        running_started_s=current.running_started_s,
                        estimated_remaining_known=current.estimated_remaining_known,
                    )
                else:
                    aggregate[device] = WorkerState(
                        device, available, estimated_remaining_known=(len(active) == 0)
                    )
            return MappingProxyType(aggregate)

    def snapshot_pools(self) -> Mapping[Device, tuple[WorkerState, ...]]:
        """Return immutable per-worker slots for capacity-aware scheduling."""
        with self._lock:
            return MappingProxyType(
                {device: tuple(slots.values()) for device, slots in self._states.items()}
            )
