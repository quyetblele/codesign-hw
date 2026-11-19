"""The two T03 models and repository-relative asset resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


def resolve_project_root(
    module_file: str | Path = __file__,
    working_directory: str | Path | None = None,
    configured_root: str | None = None,
) -> Path:
    """Find external model/input assets for source, editable and installed use.

    EDGE_SCHEDULER_ROOT takes precedence. In a source checkout, discover the
    repository by its models/ and inputs/ directories. In a regular install,
    use the caller's working directory so assets can remain outside the wheel.
    """
    if configured_root:
        root = Path(configured_root).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"EDGE_SCHEDULER_ROOT is not a directory: {root}")
        return root

    for candidate in Path(module_file).expanduser().resolve().parents:
        if (candidate / "models").is_dir() and (candidate / "inputs").is_dir():
            return candidate

    fallback = Path.cwd() if working_directory is None else Path(working_directory)
    return fallback.expanduser().resolve()


PROJECT_ROOT = resolve_project_root(configured_root=os.environ.get("EDGE_SCHEDULER_ROOT"))
INPUT_SHAPE = (1, 3, 224, 224)
OUTPUT_SHAPE = (1, 1000)


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    input_shape: tuple[int, ...] = INPUT_SHAPE
    output_shape: tuple[int, ...] = OUTPUT_SHAPE


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


MODEL_REGISTRY = MappingProxyType(
    {
        "mobilenetv2": ModelSpec("models/mobilenetv2-12.onnx"),
        "resnet50": ModelSpec("models/resnet50-v1-12.onnx"),
    }
)


def repository_file(root: Path, reference: str) -> Path:
    """Resolve an existing file under root, including symlink containment."""
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("file reference must be a non-empty repository-relative str")
    relative = Path(reference)
    if relative.is_absolute():
        raise ValueError("absolute file references are not allowed")
    root = root.resolve()
    resolved = (root / relative).resolve()
    if not _is_within_root(resolved, root):
        raise ValueError(f"file reference escapes project root: {reference!r}")
    if not resolved.is_file():
        raise FileNotFoundError(f"file not found: {reference!r} (root: {root})")
    return resolved
