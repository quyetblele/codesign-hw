"""Scheduling policies.

The calibrated resource-aware implementation and profile models live in
separate modules. They are re-exported here to preserve the original import API.
"""

from __future__ import annotations

# Keep this module-level clock available for legacy scheduler test patch points.
import time as time

from ..core.models import Device, Job
# Explicit aliases preserve this module's original public import surface.
from .resource_aware import ResourceAwareScheduler as ResourceAwareScheduler
from .service_profiles import (
    BatchServiceTimeProfile as BatchServiceTimeProfile,
    ServiceTimeProfile as ServiceTimeProfile,
)


class CpuOnlyScheduler:
    required_devices = (Device.CPU,)
    supports_worker_pools = True

    def choose_device(self, job: Job, queued_jobs, snapshot=None) -> Device:
        return Device.CPU


class GpuOnlyScheduler:
    required_devices = (Device.GPU,)
    supports_worker_pools = True

    def choose_device(self, job: Job, queued_jobs, snapshot=None) -> Device:
        return Device.GPU


class RoundRobinScheduler:
    required_devices = (Device.CPU, Device.GPU)
    supports_worker_pools = True

    def __init__(self, first: Device = Device.CPU) -> None:
        self._next = first

    def choose_device(self, job: Job, queued_jobs, snapshot=None) -> Device:
        chosen = self._next
        self._next = Device.GPU if chosen is Device.CPU else Device.CPU
        return chosen
