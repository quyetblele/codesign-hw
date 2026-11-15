"""Publish backend lifecycle facts without taking ownership of Job state."""
from __future__ import annotations

import time

from ..core.contracts import InferenceBackend
from ..core.models import Device
from ..monitoring.monitoring_models import WorkerRegistry


class MonitoredBackend:
    def __init__(self, backend: InferenceBackend, registry: WorkerRegistry,
                 worker_id: str = "default"):
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string")
        self.backend = backend
        self.registry = registry
        self.worker_id = worker_id

    @property
    def device(self) -> Device:
        return self.backend.device

    @property
    def supports_batch(self) -> bool:
        return callable(getattr(self.backend, "infer_batch", None))

    @property
    def batch_capacity(self) -> int | None:
        return getattr(self.backend, "batch_warmup_size", None)

    def prepare(self) -> None:
        self.registry.set_unavailable(self.device, self.worker_id)
        self.backend.prepare()
        self.registry.set_ready(self.device, self.worker_id)

    def set_collecting(self, model_id: str, started_s: float, job_count: int) -> None:
        self.registry.set_collecting(
            self.device, model_id, started_s, job_count, self.worker_id)

    def infer(self, model_id: str, input_ref: str):
        self.registry.set_running(self.device, model_id, time.monotonic(), self.worker_id)
        try:
            output = self.backend.infer(model_id, input_ref)
        except (ValueError, OSError):
            # Invalid requests do not mean the inference device is unhealthy.
            self.registry.set_ready(self.device, self.worker_id)
            raise
        except BaseException:
            self.registry.set_unavailable(self.device, self.worker_id)
            raise
        self.registry.set_ready(self.device, self.worker_id)
        return output

    def infer_batch(self, model_id: str, input_refs: list[str] | tuple[str, ...]):
        batch_infer = getattr(self.backend, "infer_batch", None)
        if not callable(batch_infer):
            raise NotImplementedError("backend does not implement infer_batch()")
        self.registry.set_running(
            self.device, model_id, time.monotonic(), self.worker_id,
            batch_size=len(input_refs))
        try:
            outputs = batch_infer(model_id, input_refs)
        except (ValueError, OSError):
            # Input-specific failures do not mean the GPU worker is unhealthy.
            self.registry.set_ready(self.device, self.worker_id)
            raise
        except BaseException:
            self.registry.set_unavailable(self.device, self.worker_id)
            raise
        self.registry.set_ready(self.device, self.worker_id)
        return outputs

    def close(self) -> None:
        try:
            self.backend.close()
        finally:
            self.registry.set_unavailable(self.device, self.worker_id)
