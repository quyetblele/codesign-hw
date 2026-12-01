"""NVML telemetry is optional; missing metrics never imply backend failure."""

from __future__ import annotations

import math
from pathlib import Path

from .monitoring_models import GPU_METRICS, MB, ProbeReading


class GPUProbe:
    def __init__(
        self,
        *,
        device_index: int = 0,
        device_uuid: str | None = None,
        enabled: bool = True,
        api=None,
    ):
        if type(device_index) is not int or device_index < 0:
            raise ValueError("device_index must be an integer >= 0")
        self.index = device_index
        self.uuid = device_uuid
        self.enabled = enabled
        self.api = api
        self._api_injected = api is not None
        self._handle = None
        self._initialized = False
        self._unavailable = "not_started"
        self._tegra_load_path: Path | None = None
        self._tegra_memory_fallback = False
        self._tegra_util_fallback = False
        self.metadata = {}

    @staticmethod
    def _reason(exc: Exception) -> str:
        name = type(exc).__name__
        for token, reason in (
            ("NotSupported", "not_supported"),
            ("NoPermission", "permission_denied"),
            ("DriverNotLoaded", "driver_unavailable"),
            ("LibraryNotFound", "library_unavailable"),
            ("GpuIsLost", "device_lost"),
            ("NotFound", "device_not_found"),
        ):
            if token in name:
                return reason
        return f"nvml_error:{name}:{exc}"

    def _try_tegra_fallback(self) -> bool:
        for candidate in (
            "/sys/devices/gpu.0/load",
            "/sys/devices/platform/gpu.0/load",
        ):
            path = Path(candidate)
            if path.exists():
                self._tegra_load_path = path
                self.metadata.setdefault("name", "NVIDIA Tegra GPU (sysfs)")
                self.metadata["tegra_load_path"] = str(path)
                if self._handle is None:
                    self._unavailable = "tegra_sysfs_active"
                return True
        return False

    def start(self) -> None:
        if self._initialized or self._tegra_load_path is not None:
            return
        self.metadata = {
            "nvml_index": self.index,
            "requested_uuid": self.uuid,
            "memory_unit": "MB (bytes / 1000000)",
        }
        self._tegra_load_path = None
        self._tegra_memory_fallback = False
        self._tegra_util_fallback = False
        if not self.enabled:
            self._unavailable = "disabled"
            return
        try:
            if self.api is None:
                import pynvml

                self.api = pynvml
            self.api.nvmlInit()
            self._initialized = True
            self._handle = (
                self.api.nvmlDeviceGetHandleByUUID(self.uuid)
                if self.uuid
                else self.api.nvmlDeviceGetHandleByIndex(self.index)
            )
            for key, method in (("name", "nvmlDeviceGetName"), ("uuid", "nvmlDeviceGetUUID")):
                try:
                    value = getattr(self.api, method)(self._handle)
                    self.metadata[key] = value.decode() if isinstance(value, bytes) else value
                except Exception as exc:
                    self.metadata[key + "_error"] = self._reason(exc)
        except ImportError:
            self._unavailable = "library_unavailable"
            if not self._api_injected:
                self._try_tegra_fallback()
        except Exception as exc:
            self._unavailable = self._reason(exc)
            if not self._api_injected:
                self._try_tegra_fallback()

    def _read_tegra_utilization(self, values, errors) -> None:
        if self._tegra_load_path is None and not self._try_tegra_fallback():
            return
        try:
            value = int(self._tegra_load_path.read_text(encoding="ascii").strip()) / 10.0
            if math.isfinite(value) and 0.0 <= value <= 100.0:
                values["gpu_utilization_pct"] = value
                errors.pop("gpu_utilization_pct", None)
            else:
                errors["gpu_utilization_pct"] = "invalid_value"
        except (OSError, ValueError):
            errors["gpu_utilization_pct"] = "tegra_sysfs_read_error"

    def read(self) -> ProbeReading:
        values = dict.fromkeys(GPU_METRICS)
        if self._tegra_load_path is not None and self._handle is None:
            errors = {
                key: "tegra_unified_memory" for key in GPU_METRICS if key != "gpu_utilization_pct"
            }
            self._read_tegra_utilization(values, errors)
            return ProbeReading(values, errors)

        if self._handle is None:
            return ProbeReading(values, dict.fromkeys(GPU_METRICS, self._unavailable))
        errors = {}
        if self._tegra_memory_fallback:
            for key in GPU_METRICS[:-1]:
                errors[key] = "tegra_unified_memory"
        else:
            try:
                memory = self.api.nvmlDeviceGetMemoryInfo(self._handle)
                if not (
                    memory.total > 0
                    and 0 <= memory.free <= memory.total
                    and 0 <= memory.used <= memory.total
                ):
                    raise ValueError("invalid GPU memory metrics")
                values.update(
                    gpu_memory_total_mb=memory.total / MB,
                    gpu_memory_used_mb=memory.used / MB,
                    gpu_memory_free_mb=memory.free / MB,
                )
            except Exception as exc:
                reason = self._reason(exc)
                if (
                    reason == "not_supported"
                    and not self._api_injected
                    and self._try_tegra_fallback()
                ):
                    self._tegra_memory_fallback = True
                    for key in GPU_METRICS[:-1]:
                        errors[key] = "tegra_unified_memory"
                else:
                    for key in GPU_METRICS[:-1]:
                        errors[key] = reason

        if self._tegra_util_fallback:
            self._read_tegra_utilization(values, errors)
        else:
            try:
                value = float(self.api.nvmlDeviceGetUtilizationRates(self._handle).gpu)
                if math.isfinite(value) and 0 <= value <= 100:
                    values["gpu_utilization_pct"] = value
                else:
                    errors["gpu_utilization_pct"] = "invalid_value"
            except Exception as exc:
                reason = self._reason(exc)
                if (
                    reason == "not_supported"
                    and not self._api_injected
                    and self._try_tegra_fallback()
                ):
                    self._tegra_util_fallback = True
                    self._read_tegra_utilization(values, errors)
                else:
                    errors["gpu_utilization_pct"] = reason
        return ProbeReading(values, errors)

    def close(self) -> None:
        self._handle = None
        self._tegra_load_path = None
        self._tegra_memory_fallback = False
        self._tegra_util_fallback = False
        if self._initialized:
            self._initialized = False
            self.api.nvmlShutdown()
