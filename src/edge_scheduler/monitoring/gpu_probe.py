"""Jetson Nano Tegra sysfs GPU telemetry probe.

Discrete VRAM is unavailable on Jetson Nano unified memory and stays None with
reason ``tegra_unified_memory``. GPU load is read from Tegra sysfs and never
fabricated as zero when unavailable.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from .monitoring_models import GPU_METRICS, ProbeReading

DEFAULT_TEGRA_LOAD_PATHS: tuple[Path, ...] = (
    Path("/sys/devices/gpu.0/load"),
    Path("/sys/devices/platform/gpu.0/load"),
)


class GPUProbe:
    def __init__(
        self,
        *,
        enabled: bool = True,
        load_paths: Sequence[str | Path] | None = None,
    ):
        self.enabled = bool(enabled)
        if load_paths is None:
            self._load_paths = DEFAULT_TEGRA_LOAD_PATHS
        else:
            self._load_paths = tuple(Path(path) for path in load_paths)
        self._tegra_load_path: Path | None = None
        self._unavailable = "not_started"
        self.metadata: dict[str, object] = {}

    def _discover_tegra_load_path(self) -> Path | None:
        for path in self._load_paths:
            if path.exists():
                return path
        return None

    def start(self) -> None:
        if self._tegra_load_path is not None:
            return
        self.metadata = {
            "telemetry_backend": "tegra_sysfs",
            "memory_unit": "MB (bytes / 1000000)",
        }
        self._tegra_load_path = None
        if not self.enabled:
            self._unavailable = "disabled"
            return
        path = self._discover_tegra_load_path()
        if path is None:
            self._unavailable = "tegra_sysfs_unavailable"
            return
        self._tegra_load_path = path
        self._unavailable = "tegra_sysfs_active"
        self.metadata["name"] = "NVIDIA Tegra GPU (sysfs)"
        self.metadata["tegra_load_path"] = str(path)

    def read(self) -> ProbeReading:
        values = dict.fromkeys(GPU_METRICS)
        if self._tegra_load_path is None:
            return ProbeReading(values, dict.fromkeys(GPU_METRICS, self._unavailable))

        errors = {
            key: "tegra_unified_memory"
            for key in GPU_METRICS
            if key != "gpu_utilization_pct"
        }
        try:
            raw = self._tegra_load_path.read_text(encoding="ascii").strip()
            value = int(raw) / 10.0
            if math.isfinite(value) and 0.0 <= value <= 100.0:
                values["gpu_utilization_pct"] = value
            else:
                errors["gpu_utilization_pct"] = "invalid_value"
        except PermissionError:
            errors["gpu_utilization_pct"] = "permission_denied"
        except (OSError, ValueError):
            errors["gpu_utilization_pct"] = "tegra_sysfs_read_error"
        return ProbeReading(values, errors)

    def close(self) -> None:
        self._tegra_load_path = None
        self._unavailable = "not_started"
