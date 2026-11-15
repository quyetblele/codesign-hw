from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

from .models import Device, Job


@dataclass(frozen=True, slots=True)
class WorkerState:
    """Read-only status snapshot for one backend worker."""

    device: Device
    available: bool
    running_model_id: str | None = None
    estimated_remaining_s: float = 0.0
    memory_free_mb: float | None = None  # Decimal MB (bytes / 1_000_000).
    # T08 additions: legacy 0.0 alone does not imply a known runtime estimate.
    running_started_s: float | None = None
    estimated_remaining_known: bool = False
    worker_id: str | None = None
    running_batch_size: int = 1
    collecting_model_id: str | None = None
    collecting_started_s: float | None = None
    collecting_job_count: int = 0


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    """Read-only resource and worker telemetry consumed by schedulers."""

    timestamp: float
    cpu_load_pct: float | None
    ram_free_mb: float | None
    gpu_memory_free_mb: float | None
    workers: Mapping[Device, WorkerState]
    worker_pools: Mapping[Device, tuple[WorkerState, ...]] | None = None
    state_timestamp_s: float | None = None
    model_queue_stats: Mapping[str, Mapping[str, float | int]] | None = None


class Scheduler(Protocol):
    def choose_device(
        self,
        job: Job,
        queued_jobs: Mapping[Device | str, Sequence[Job]],
        snapshot: ResourceSnapshot | None = None,
    ) -> Device:
        ...
