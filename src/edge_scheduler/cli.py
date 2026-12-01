"""Command-line parsing and validation for the edge scheduler."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from .inference.model_registry import MODEL_REGISTRY, PROJECT_ROOT
from .inference.precision import CUDA_CUDNN_CONV_ALGO_SEARCH


CLI_DESCRIPTION = "Run a finite batch through the controller, real ONNX backends and monitor."


def _positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def _positive_seconds(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and > 0")
    return number


def _nonnegative_seconds(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and >= 0")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=CLI_DESCRIPTION)
    parser.add_argument(
        "--scheduler",
        choices=("cpu-only", "gpu-only", "round-robin", "resource-aware"),
        default="round-robin",
    )
    parser.add_argument(
        "--service-profile",
        type=Path,
        default=None,
        help="T11 CPU/GPU singleton service-time profile",
    )
    parser.add_argument(
        "--batch-service-profile",
        type=Path,
        default=None,
        help="calibrated GPU batch service-time profile for resource-aware batching",
    )
    parser.add_argument(
        "--jobs", type=_positive_integer, default=20, help="total jobs in one workload"
    )
    parser.add_argument(
        "--workload-pattern", choices=("batch", "low", "medium", "high", "burst"), default="batch"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--manifest", type=Path, default=None, help="replay an existing workload.json"
    )
    parser.add_argument(
        "--rate", type=_positive_seconds, default=None, help="Poisson arrival rate (jobs/second)"
    )
    parser.add_argument("--burst-size", type=_positive_integer, default=5)
    parser.add_argument("--burst-gap", type=_positive_seconds, default=0.25)
    parser.add_argument(
        "--models", nargs="+", choices=tuple(MODEL_REGISTRY), default=list(MODEL_REGISTRY)
    )
    parser.add_argument(
        "--input", default="inputs/test.jpg", help="image path relative to project root"
    )
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "logs" / "pipeline")
    parser.add_argument("--warmup", type=_positive_integer, default=5)
    parser.add_argument(
        "--threads", type=_positive_integer, default=2, help="ORT intra-op threads/session"
    )
    parser.add_argument("--monitor-interval", type=_positive_seconds, default=0.2)
    parser.add_argument("--max-sample-age", type=_positive_seconds, default=1.0)
    parser.add_argument(
        "--timeout", type=_positive_seconds, default=60.0, help="workload wait timeout"
    )
    parser.add_argument(
        "--shutdown-timeout",
        type=_positive_seconds,
        default=60.0,
        help="timeout per drain attempt; timed-out cleanup is retried without cancelling inference",
    )
    parser.add_argument("--device-id", type=int, default=0, help="CUDA device ordinal")
    parser.add_argument(
        "--gpu-workers",
        type=_positive_integer,
        default=1,
        help="independent GPU backend/session workers; resource-aware requires 1",
    )
    parser.add_argument(
        "--gpu-batch-size",
        type=_positive_integer,
        default=1,
        help="maximum same-model jobs per GPU inference batch; 1 disables batching",
    )
    parser.add_argument(
        "--gpu-batch-wait-ms",
        type=_nonnegative_seconds,
        default=1.0,
        help="maximum time to collect compatible GPU jobs, in milliseconds; 0 disables waiting",
    )
    parser.add_argument(
        "--adaptive-gpu-batch-wait",
        action="store_true",
        help="adapt the batch collection wait to per-model arrivals and queued compatible Jobs",
    )
    parser.add_argument(
        "--gpu-preprocess-workers",
        type=_positive_integer,
        default=1,
        help="CPU preprocessing threads per GPU worker for batch inference",
    )
    parser.add_argument(
        "--cuda-tf32",
        action="store_true",
        help="allow reduced-precision TF32 CUDA math; default is off for CPU/GPU comparison",
    )
    parser.add_argument(
        "--cudnn-conv-algo-search",
        choices=("EXHAUSTIVE", "HEURISTIC", "DEFAULT"),
        default=CUDA_CUDNN_CONV_ALGO_SEARCH,
        help="cuDNN convolution algorithm search mode for CUDAExecutionProvider",
    )
    parser.add_argument(
        "--gpu-mem-limit-mb",
        type=_positive_integer,
        default=None,
        help="optional CUDAExecutionProvider memory limit per GPU session in decimal MB (1 MB = 1,000,000 bytes)",
    )
    parser.add_argument(
        "--cuda-arena-extend-strategy",
        choices=("kNextPowerOfTwo", "kSameAsRequested"),
        default=None,
        help="optional CUDAExecutionProvider arena extend strategy",
    )
    parser.add_argument("--gpu-index", type=int, default=0, help="NVML device index")
    parser.add_argument("--gpu-uuid", help="explicit NVML UUID, overriding GPU index")
    parser.add_argument(
        "--no-gpu-telemetry",
        action="store_true",
        help="disable GPU telemetry (NVML and Tegra sysfs); GPU inference remains enabled",
    )
    parser.add_argument(
        "--require-gpu-metrics",
        action="store_true",
        help="require VRAM telemetry; utilization remains optional",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="save ORT traces; verify CUDA compute for both models when GPU is active",
    )
    parser.add_argument(
        "--window",
        type=_positive_seconds,
        default=5.0,
        help="recent successful-completion window, seconds",
    )
    parser.add_argument(
        "--update", type=_positive_seconds, default=1.0, help="display refresh interval, seconds"
    )
    parser.add_argument(
        "--live", action="store_true", help="show T10 metrics; plain log lines when redirected"
    )
    args = parser.parse_args(argv)
    if args.device_id < 0 or args.gpu_index < 0:
        parser.error("device-id and gpu-index must be >= 0")
    if not args.input.strip() or Path(args.input).is_absolute():
        parser.error("input must be a non-empty project-relative path")
    if args.no_gpu_telemetry and args.require_gpu_metrics:
        parser.error("no-gpu-telemetry conflicts with require-gpu-metrics")
    if args.scheduler == "cpu-only" and args.gpu_batch_size > 1:
        parser.error("gpu-batch-size requires a GPU-enabled scheduler")
    if args.adaptive_gpu_batch_wait and args.gpu_batch_size < 2:
        parser.error("adaptive-gpu-batch-wait requires gpu-batch-size >= 2")
    if (
        args.scheduler == "resource-aware"
        and args.gpu_batch_size > 1
        and args.batch_service_profile is None
    ):
        parser.error("resource-aware batching requires --batch-service-profile")
    if (
        args.scheduler == "resource-aware"
        and args.gpu_batch_size == 1
        and args.batch_service_profile is not None
    ):
        parser.error("--batch-service-profile requires --gpu-batch-size > 1")
    if args.scheduler != "resource-aware" and args.batch_service_profile is not None:
        parser.error("--batch-service-profile is only used by resource-aware scheduling")
    if args.gpu_preprocess_workers > 1 and args.gpu_batch_size == 1:
        parser.error("gpu-preprocess-workers > 1 requires gpu-batch-size > 1")
    if args.scheduler == "cpu-only" and (
        args.gpu_mem_limit_mb is not None or args.cuda_arena_extend_strategy is not None
    ):
        parser.error("CUDA memory options require a GPU-enabled scheduler")
    if os.environ.get("CUDA_VISIBLE_DEVICES") and not args.no_gpu_telemetry and not args.gpu_uuid:
        parser.error("set --gpu-uuid to map NVML to CUDA_VISIBLE_DEVICES, or disable GPU telemetry")
    args.root = args.root.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.scheduler == "resource-aware" and args.service_profile is None:
        parser.error("--service-profile is required for resource-aware")
    return args
