"""Run directories and discoverable metadata, independent of folder names."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

from .inference.model_registry import PROJECT_ROOT
from .runtime.run_results import write_json


def new_run(output_dir: Path) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    directory = output_dir.resolve() / run_id
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def mark_latest(directory: Path, run_type: str, status: str) -> None:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    pointer = {
        "run_id": directory.name,
        "path": str(directory.resolve()),
        "run_type": run_type,
        "status": status,
        "started_at": config.get("started_at", directory.name),
    }
    targets = [directory.parent / "latest.json"]
    if directory.parent in (
        PROJECT_ROOT / "logs" / "pipeline",
        PROJECT_ROOT / "logs" / "profiling",
    ):
        targets.append(PROJECT_ROOT / "logs" / "latest.json")
    for target in targets:
        with target.with_name(".latest.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists():
                previous = json.loads(target.read_text(encoding="utf-8"))
                if previous.get("started_at", "") > pointer["started_at"]:
                    continue
            write_json(target, pointer)


RUNTIME_PACKAGES = (
    "numpy",
    "Pillow",
    "onnxruntime-gpu",
    "psutil",
    "nvidia-ml-py",
    "matplotlib",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cuda-nvrtc-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cufft-cu12",
    "nvidia-curand-cu12",
    "nvidia-nvjitlink-cu12",
)


def runtime_packages() -> dict[str, str | None]:
    """Preserve GPU math-library versions; missing optional wheels stay explicit."""
    result = {}
    for name in RUNTIME_PACKAGES:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result
