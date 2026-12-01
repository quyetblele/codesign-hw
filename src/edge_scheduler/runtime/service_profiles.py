"""Validated singleton and batch service-time calibration profiles."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from ..core.models import Device


@dataclass
class ServiceTimeProfile:
    """Measured mean inference time for each model/device pair."""

    seconds: Mapping[tuple[str, Device], float]
    cuda_cudnn_conv_algo_search: str | None = None
    packages: Mapping[str, str | None] | None = None

    @classmethod
    def from_file(cls, path: str | Path) -> ServiceTimeProfile:
        """Load and validate a successful, untraced profiling result."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("run_type") != "profiling" or data.get("status") != "passed":
            raise ValueError("requires a successful profiling run")
        if data.get("trace_enabled"):
            raise ValueError("traced timings are for verification, not calibration")
        entries = {}
        for row in data["profiles"]:
            key = (row["model_id"], Device(row["device"]))
            if key in entries or row.get("status") != "passed":
                raise ValueError("duplicate or incomplete profile")
            entries[key] = row["mean_service_s"]
        if not entries:
            raise ValueError("empty service-time profile")
        cuda_tf32 = data.get("cuda_tf32")
        if cuda_tf32 is True:
            raise ValueError("TF32 profiles are unsupported on Jetson Nano")
        if cuda_tf32 is not None and type(cuda_tf32) is not bool:
            raise ValueError("invalid cuda_tf32 profile metadata")
        algo_search = data.get("cuda_cudnn_conv_algo_search")
        if algo_search is not None and algo_search not in {"EXHAUSTIVE", "HEURISTIC", "DEFAULT"}:
            raise ValueError("invalid cuda_cudnn_conv_algo_search profile metadata")
        packages = data.get("packages")
        if packages is not None and (
            not isinstance(packages, dict)
            or any(
                not isinstance(name, str) or (value is not None and not isinstance(value, str))
                for name, value in packages.items()
            )
        ):
            raise ValueError("invalid runtime package profile metadata")
        profile = cls(
            entries, cuda_cudnn_conv_algo_search=algo_search, packages=packages
        )
        for model, device in entries:
            profile.estimate(model, device)
        return profile

    def estimate(self, model_id: str, device: Device) -> float:
        """Return a finite positive mean service time in seconds."""
        try:
            value = float(self.seconds[(model_id, device)])
        except KeyError as exc:
            raise KeyError(f"missing service-time profile for {model_id}/{device.value}") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError("service time must be finite and > 0")
        return value


@dataclass
class BatchServiceTimeProfile:
    """Measured GPU batch execution times, excluding the queue collection wait."""

    seconds: Mapping[tuple[str, int], float]
    batch_size: int
    gpu_workers: int
    preprocess_workers: int
    cuda_cudnn_conv_algo_search: str
    packages: Mapping[str, str | None]
    hardware: Mapping[str, str | None] | None = None

    @classmethod
    def from_file(cls, path: str | Path) -> BatchServiceTimeProfile:
        """Load a successful batch calibration and validate its runtime metadata."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("run_type") != "batch_service_profile" or data.get("status") != "passed":
            raise ValueError("requires a successful batch service-time profile")
        if data.get("schema_version") != 1:
            raise ValueError("unsupported batch service-time profile schema")
        if data.get("batch_collection_wait_included") is not False:
            raise ValueError("batch profile must exclude collection wait from execution time")
        batch_size = data.get("gpu_batch_size")
        gpu_workers = data.get("gpu_workers")
        preprocess_workers = data.get("gpu_preprocess_workers")
        if type(batch_size) is not int or batch_size < 2:
            raise ValueError("invalid profiled GPU batch size")
        for name, value in (
            ("gpu_workers", gpu_workers),
            ("gpu_preprocess_workers", preprocess_workers),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"invalid {name} in batch profile")
        cuda_tf32 = data.get("cuda_tf32")
        if cuda_tf32 is True:
            raise ValueError("TF32 batch profiles are unsupported on Jetson Nano")
        if cuda_tf32 is not None and type(cuda_tf32) is not bool:
            raise ValueError("invalid cuda_tf32 metadata in batch profile")
        algo_search = data.get("cuda_cudnn_conv_algo_search")
        if algo_search not in {"EXHAUSTIVE", "HEURISTIC", "DEFAULT"}:
            raise ValueError("invalid batch profile cuDNN algorithm metadata")
        packages = data.get("packages")
        if not isinstance(packages, dict) or not packages:
            raise ValueError("batch profile requires runtime package metadata")
        entries: dict[tuple[str, int], float] = {}
        for row in data.get("profiles", []):
            model_id = row.get("model_id")
            row_batch = row.get("batch_size")
            if not isinstance(model_id, str) or not model_id:
                raise ValueError("invalid model in batch profile")
            if type(row_batch) is not int or row_batch != batch_size:
                raise ValueError("batch profile contains an unsupported batch size")
            if (
                row.get("status") != "passed"
                or type(row.get("samples")) is not int
                or row["samples"] < 3
            ):
                raise ValueError("batch profile has insufficient or incomplete measurements")
            key = (model_id, row_batch)
            if key in entries:
                raise ValueError("duplicate model/batch profile")
            entries[key] = row.get("median_service_s")
        if not entries:
            raise ValueError("empty batch service-time profile")
        hardware = data.get("hardware")
        if hardware is not None and not isinstance(hardware, dict):
            raise ValueError("invalid hardware metadata in batch profile")
        profile = cls(
            entries,
            batch_size,
            gpu_workers,
            preprocess_workers,
            algo_search,
            packages,
            hardware,
        )
        for model_id, size in entries:
            profile.estimate(model_id, size)
        return profile

    def estimate(self, model_id: str, batch_size: int) -> float:
        """Return the calibrated execution time for one supported batch."""
        try:
            value = float(self.seconds[(model_id, batch_size)])
        except KeyError as exc:
            raise KeyError(
                f"missing batch service-time profile for {model_id}/batch{batch_size}"
            ) from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError("batch service time must be finite and > 0")
        return value
