"""T11: isolated, repeatable model/device calibration with raw measurements."""

from __future__ import annotations

import argparse
import csv
import hashlib
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from ..artifacts import mark_latest, new_run, runtime_packages
from .precision import CUDA_CUDNN_CONV_ALGO_SEARCH
from ..monitoring.monitoring_models import MEMORY_UNIT
from .model_registry import MODEL_REGISTRY, PROJECT_ROOT, repository_file
from ..runtime.run_results import distribution, summarize_resources, write_json


def positive_int(value):
    """Parse a positive integer for an argparse option."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def positive_seconds(value):
    """Parse a finite positive duration in seconds for an argparse option."""
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and > 0")
    return number


def write_csv(path, rows, fields):
    """Write rows with a stable, explicit CSV column order."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fresh_sample(monitor, timeout=10.0):
    """Wait for a new non-stale resource sample or raise a diagnostic error."""
    previous = monitor.read_sample().sequence
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sample = monitor.read_sample()
        if sample.sequence > previous and not sample.stale:
            return sample
        if monitor.diagnostics["sampler_error"]:
            raise RuntimeError(monitor.diagnostics["sampler_error"])
        time.sleep(0.01)
    raise TimeoutError("no fresh resource sample")


def sha256_file(path: Path) -> str:
    """Hash a file in bounded chunks without loading model assets into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_fingerprint(root: Path, reference: str) -> dict:
    """Describe an external model/input asset without bundling it into the wheel."""
    try:
        path = repository_file(root, reference)
        return {
            "reference": reference,
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "error": None,
        }
    except (OSError, ValueError) as exc:
        return {
            "reference": reference,
            "sha256": None,
            "size_bytes": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def artifact_provenance(root: Path, input_ref: str, models: list[str]) -> dict:
    """Fingerprint the exact input image and ONNX model files used by calibration."""
    return {
        "input": artifact_fingerprint(root, input_ref),
        "models": {
            model: artifact_fingerprint(root, MODEL_REGISTRY[model].filename) for model in models
        },
    }


def worker_environment() -> dict[str, str]:
    """Preserve the imported package path when launching isolated profiling trials."""
    package_parent = str(Path(__file__).resolve().parents[2])
    existing = os.environ.get("PYTHONPATH")
    pythonpath = os.pathsep.join((package_parent, existing)) if existing else package_parent
    return dict(os.environ, PYTHONPATH=pythonpath)


def run_trial(config: dict, directory: Path) -> int:
    # Called only by a fresh subprocess: one selected model and one device.
    """Run one isolated model/device calibration trial in a worker subprocess."""
    from .cpu_backend import CPUBackend
    from .gpu_backend import GPUBackend
    from .verification import summarize_profile
    from ..runtime.phase import Phase
    from ..monitoring.gpu_probe import GPUProbe
    from ..monitoring.resource_log import ResourceCSVLogger
    from ..monitoring.resource_monitor import ResourceMonitor

    model, device = config["model_id"], config["device"]
    result = {
        "model_id": model,
        "device": device,
        "repeat": config["repeat"],
        "status": "running",
        "errors": [],
        "memory_unit": MEMORY_UNIT,
    }
    phase = Phase()
    logger = monitor = gpu_probe = backend = None
    try:
        logger = ResourceCSVLogger(directory / "resources.csv")
        gpu_probe = GPUProbe(
            enabled=device == "gpu" and not config["no_gpu_telemetry"],
            device_index=config["gpu_index"],
            device_uuid=config["gpu_uuid"],
        )
        monitor = ResourceMonitor(
            interval_s=config["interval"],
            sink=logger,
            phase_provider=phase.get,
            gpu_probe=gpu_probe,
        )
        phase.set("baseline")
        monitor.start()
        if not monitor.wait_for_sample(10):
            raise RuntimeError("monitor produced no baseline sample")
        baseline = fresh_sample(monitor)
        for key in ("process_rss_mb", "gpu_memory_used_mb"):
            result["baseline_" + key] = baseline.values[key]
        if (
            config["require_gpu_metrics"]
            and device == "gpu"
            and baseline.values["gpu_memory_used_mb"] is None
        ):
            raise RuntimeError(f"GPU memory required: {dict(baseline.errors)}")
        backend_type = CPUBackend if device == "cpu" else GPUBackend
        backend_kwargs = {
            "root": config["root"],
            "model_ids": (model,),
            "warmup_runs": config["warmup"],
            "intra_op_num_threads": config["threads"],
            "device_id": config["device_id"],
            "use_tf32": config["cuda_tf32"],
            "cudnn_conv_algo_search": config["cuda_cudnn_conv_algo_search"],
            "profile_dir": directory / "traces" if config["verify_cuda"] else None,
        }
        if device == "gpu":
            backend_kwargs["gpu_mem_limit_mb"] = config.get("gpu_mem_limit_mb")
            backend_kwargs["cuda_arena_extend_strategy"] = config.get(
                "cuda_arena_extend_strategy"
            )
        backend = backend_type(**backend_kwargs)
        phase.set("prepare_warmup")
        started = time.monotonic()
        backend.prepare()
        result["prepare_s"] = time.monotonic() - started
        result["session_providers"] = backend.session_providers
        phase.set("ready")
        ready = fresh_sample(monitor)
        for key in ("process_rss_mb", "gpu_memory_used_mb"):
            value, before = ready.values[key], baseline.values[key]
            result["ready_" + key] = value
            result["delta_" + key] = (
                value - before if value is not None and before is not None else None
            )
        phase.set("inference")
        with (directory / "measurements.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=MEASUREMENT_FIELDS)
            writer.writeheader()
            for index in range(config["runs"]):
                started = time.monotonic()
                output = backend.infer(model, config["input"])
                finished = time.monotonic()
                writer.writerow(
                    {
                        "model_id": model,
                        "device": device,
                        "repeat": config["repeat"],
                        "iteration": index,
                        "start_time_s": started,
                        "finish_time_s": finished,
                        "execution_ms": (finished - started) * 1000,
                        "top1_class": int(output[0].argmax()),
                    }
                )
            stream.flush()
        # Allow a final sampled observation, outside the timed inference calls.
        fresh_sample(monitor)
        result["status"] = "passed"
    except KeyboardInterrupt:
        result["status"] = "interrupted"
        result["errors"].append("KeyboardInterrupt")
    except Exception as exc:
        result["status"] = "failed"
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        phase.set("shutdown")
        for component in (backend, monitor):
            if component is not None:
                try:
                    component.close()
                except Exception as exc:
                    result["errors"].append(f"cleanup {type(exc).__name__}: {exc}")
        if monitor is None and gpu_probe is not None:
            try:
                gpu_probe.close()
            except Exception as exc:
                result["errors"].append(f"cleanup {type(exc).__name__}: {exc}")
        if logger is not None:
            try:
                logger.close()
            except Exception as exc:
                result["errors"].append(f"cleanup {type(exc).__name__}: {exc}")
        if backend is not None and config["verify_cuda"]:
            try:
                result["traces"] = {
                    name: summarize_profile(path) for name, path in backend.profile_paths.items()
                }
                if device == "gpu" and not result["traces"].get(model, {}).get(
                    "cuda_compute_verified"
                ):
                    raise RuntimeError("CUDA compute trace not verified")
            except Exception as exc:
                result["errors"].append(str(exc))
        monitor_diagnostics = (
            monitor.diagnostics
            if monitor is not None
            else {"running": False, "sampler_error": "monitor_not_created", "sink_error": None}
        )
        logger_stats = (
            logger.stats
            if logger is not None
            else {"running": False, "error": "logger_not_created", "dropped_samples": 0}
        )
        result["monitor"], result["logger"] = monitor_diagnostics, logger_stats
        result["resource_metadata"] = (
            {"system": monitor.system_probe.metadata, "gpu": monitor.gpu_probe.metadata}
            if monitor is not None
            else {}
        )
        try:
            result["resources"] = summarize_resources(directory / "resources.csv")
        except Exception as exc:
            result["resources"] = {"metrics": {}}
            result["errors"].append(f"resource summary {type(exc).__name__}: {exc}")
        if any(
            (
                monitor_diagnostics.get("sampler_error"),
                monitor_diagnostics.get("sink_error"),
                logger_stats.get("error"),
                logger_stats.get("dropped_samples"),
            )
        ):
            result["errors"].append("resource logging failed or dropped samples")
        if not result["resources"]["metrics"].get("process_rss_mb", {}).get("valid_samples"):
            result["errors"].append("no valid process RSS samples")
        if result["errors"] and result["status"] != "interrupted":
            result["status"] = "failed"
        write_json(directory / "trial.json", result)
    return 0 if result["status"] == "passed" else 130 if result["status"] == "interrupted" else 1


MEASUREMENT_FIELDS = (
    "model_id",
    "device",
    "repeat",
    "iteration",
    "start_time_s",
    "finish_time_s",
    "execution_ms",
    "top1_class",
)


def aggregate(directory: Path, config: dict, status: str, errors: list[str]) -> dict:
    """Merge trial artifacts and calculate model/device calibration summaries."""
    measurements, resources, trials = [], [], []
    resource_fields = None
    for trial_dir in sorted((directory / "trials").iterdir()):
        trial_config = json.loads((trial_dir / "config.json").read_text())
        if (trial_dir / "trial.json").exists():
            trials.append(json.loads((trial_dir / "trial.json").read_text()))
        for filename, destination in (
            ("measurements.csv", measurements),
            ("resources.csv", resources),
        ):
            path = trial_dir / filename
            if not path.exists():
                continue
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                if filename == "resources.csv":
                    resource_fields = ["model_id", "device", "repeat"] + list(
                        reader.fieldnames or []
                    )
                for row in reader:
                    if filename == "resources.csv":
                        row.update(
                            {key: trial_config[key] for key in ("model_id", "device", "repeat")}
                        )
                    destination.append(row)
    write_csv(directory / "measurements.csv", measurements, MEASUREMENT_FIELDS)
    if resource_fields:
        write_csv(directory / "resources.csv", resources, resource_fields)
    else:
        from ..monitoring.resource_log import FIELDS

        write_csv(directory / "resources.csv", [], ["model_id", "device", "repeat", *FIELDS])
    rows = []
    for model in config["models"]:
        for device in config["devices"]:
            matching = [
                trial
                for trial in trials
                if trial["model_id"] == model and trial["device"] == device
            ]
            passed = {trial["repeat"] for trial in matching if trial["status"] == "passed"}
            values = [
                float(row["execution_ms"])
                for row in measurements
                if row["model_id"] == model
                and row["device"] == device
                and int(row["repeat"]) in passed
            ]
            stats = distribution(values)
            means = [
                statistics.fmean(
                    float(row["execution_ms"])
                    for row in measurements
                    if row["model_id"] == model
                    and row["device"] == device
                    and int(row["repeat"]) == repeat
                )
                for repeat in sorted(passed)
            ]
            row = {
                "model_id": model,
                "device": device,
                "samples": len(values),
                "repeats": len(passed),
                "status": "passed"
                if len(passed) == config["repeats"]
                and len(values) == config["runs"] * config["repeats"]
                else "incomplete",
                "mean_ms": stats["mean"],
                "p50_ms": stats["p50"],
                "p95_ms": stats["p95"],
                "p99_ms": stats["p99"],
                "repeat_mean_std_ms": statistics.pstdev(means) if means else None,
                "mean_service_s": stats["mean"] / 1000 if stats["mean"] is not None else None,
            }
            for key in (
                "baseline_process_rss_mb",
                "ready_process_rss_mb",
                "delta_process_rss_mb",
                "baseline_gpu_memory_used_mb",
                "ready_gpu_memory_used_mb",
                "delta_gpu_memory_used_mb",
            ):
                observed = [
                    trial[key]
                    for trial in matching
                    if trial.get(key) is not None and trial["status"] == "passed"
                ]
                row[key] = statistics.median(observed) if observed else None
            for metric in ("process_rss_mb", "gpu_memory_used_mb"):
                observed = [
                    float(sample[metric])
                    for sample in resources
                    if sample["model_id"] == model
                    and sample["device"] == device
                    and int(sample["repeat"]) in passed
                    and sample["phase"] == "inference"
                    and sample[metric] != ""
                ]
                row["observed_max_" + metric] = max(observed) if observed else None
            rows.append(row)
    write_csv(directory / "profile_summary.csv", rows, list(rows[0]))
    if status == "passed" and any(row["status"] != "passed" for row in rows):
        status = "failed"
        errors.append("incomplete model/device measurements")
    report = {
        "schema_version": 2,
        "run_type": "profiling",
        "run_id": directory.name,
        "memory_unit": config["memory_unit"],
        "status": status,
        "errors": errors,
        "profiles": rows,
        "trials": trials,
        "timing_scope": config["timing_scope"],
        "memory_scope": config["memory_scope"],
        "trace_enabled": config["verify_cuda"],
        "cuda_tf32": config["cuda_tf32"],
        "cuda_cudnn_conv_algo_search": config["cuda_cudnn_conv_algo_search"],
        "packages": config["packages"],
        "artifacts": config.get("artifacts", {}),
    }
    write_json(
        directory / "profile.json", {key: value for key, value in report.items() if key != "trials"}
    )
    write_json(directory / "summary.json", report)
    mark_latest(directory, "profiling", status)
    return report


def main(argv=None):
    """Run the profiling CLI, launch isolated trials and write the calibration report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu", "both"), default="both")
    parser.add_argument(
        "--models", nargs="+", choices=tuple(MODEL_REGISTRY), default=list(MODEL_REGISTRY)
    )
    parser.add_argument("--runs", type=positive_int, default=100)
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--threads", type=positive_int, default=2)
    parser.add_argument("--interval", type=positive_seconds, default=0.2)
    parser.add_argument("--trial-timeout", type=positive_seconds, default=300)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument(
        "--cuda-tf32", action="store_true", help="allow TF32 math for GPU profiling; default is off"
    )
    parser.add_argument(
        "--cudnn-conv-algo-search",
        choices=("EXHAUSTIVE", "HEURISTIC", "DEFAULT"),
        default=CUDA_CUDNN_CONV_ALGO_SEARCH,
        help="cuDNN convolution algorithm search mode for CUDAExecutionProvider",
    )
    parser.add_argument(
        "--gpu-mem-limit-mb",
        type=positive_int,
        default=None,
        help="optional CUDAExecutionProvider memory limit per GPU session in decimal MB",
    )
    parser.add_argument(
        "--cuda-arena-extend-strategy",
        choices=("kNextPowerOfTwo", "kSameAsRequested"),
        default=None,
        help="optional CUDAExecutionProvider arena extend strategy",
    )
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--gpu-uuid")
    parser.add_argument(
        "--no-gpu-telemetry",
        action="store_true",
        help="disable GPU telemetry (NVML and Tegra sysfs)",
    )
    parser.add_argument("--require-gpu-metrics", action="store_true")
    parser.add_argument(
        "--verify-cuda", action="store_true", help="enable ORT traces; adds timing overhead"
    )
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--input", default="inputs/test.jpg")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "logs" / "profiling")
    parser.add_argument("--worker-config", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_config:
        return run_trial(json.loads(args.worker_config.read_text()), args.worker_config.parent)
    if args.device_id < 0 or args.gpu_index < 0:
        parser.error("device-id and gpu-index must be >= 0")
    if len(set(args.models)) != len(args.models):
        parser.error("models must be distinct")
    if Path(args.input).is_absolute() or not args.input.strip():
        parser.error("input must be a nonempty project-relative image path")
    if args.require_gpu_metrics and (args.device == "cpu" or args.no_gpu_telemetry):
        parser.error("require-gpu-metrics requires GPU with telemetry enabled")
    if args.device == "cpu" and (
        args.gpu_mem_limit_mb is not None or args.cuda_arena_extend_strategy is not None
    ):
        parser.error("CUDA memory options require GPU profiling")
    if (
        args.device != "cpu"
        and os.environ.get("CUDA_VISIBLE_DEVICES")
        and not args.gpu_uuid
        and not args.no_gpu_telemetry
    ):
        parser.error("set --gpu-uuid to map CUDA_VISIBLE_DEVICES, or disable GPU telemetry")
    config = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        run_type="profiling",
        schema_version=2,
        started_at=datetime.now(timezone.utc).isoformat(),
        devices=["cpu", "gpu"] if args.device == "both" else [args.device],
        timing_scope="image load + preprocessing + synchronous ONNX run + validation; excludes prepare/warmup, sampling waits and file I/O",
        memory_scope="one model/device per fresh process; RSS whole process; VRAM whole GPU; baseline deltas are signed estimates; maxima are sampled observations, not absolute peaks",
        memory_unit=MEMORY_UNIT,
        clock="time.monotonic",
        python=sys.version,
        platform=platform.platform(),
        cuda_cudnn_conv_algo_search=args.cudnn_conv_algo_search,
        cpu=platform.processor(),
        logical_cpus=os.cpu_count(),
        batch_size=1,
        packages=runtime_packages(),
    )
    config["artifacts"] = artifact_provenance(args.root, args.input, args.models)
    directory = new_run(args.output_dir)
    config["run_id"] = directory.name
    write_json(directory / "config.json", config)
    (directory / "trials").mkdir()
    mark_latest(directory, "profiling", "running")
    print(f"Profiling run: {directory}", flush=True)
    status, errors = "passed", []
    try:
        for repeat in range(args.repeats):
            # Alternate order across repeats to reduce fixed order effects.
            pairs = [(model, device) for model in args.models for device in config["devices"]]
            for model, device in pairs if repeat % 2 == 0 else reversed(pairs):
                trial_dir = directory / "trials" / f"{model}_{device}_{repeat + 1}"
                trial_dir.mkdir()
                trial_config = dict(config, model_id=model, device=device, repeat=repeat + 1)
                write_json(trial_dir / "config.json", trial_config)
                print(f"  {model}/{device}, repeat {repeat + 1}/{args.repeats}", flush=True)
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "edge_scheduler.inference.profiling",
                        "--worker-config",
                        str(trial_dir / "config.json"),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=args.trial_timeout,
                    env=worker_environment(),
                )
                if result.returncode:
                    status = "failed"
                    detail = result.stderr.strip() or result.stdout.strip()
                    if (trial_dir / "trial.json").exists():
                        detail = "; ".join(
                            json.loads((trial_dir / "trial.json").read_text())["errors"]
                        )
                    errors.append(
                        f"{model}/{device} repeat {repeat + 1}: {detail or 'worker failed'}"
                    )
    except KeyboardInterrupt:
        status = "interrupted"
        errors.append("KeyboardInterrupt: profiling stopped")
    except Exception as exc:
        status = "failed"
        errors.append(f"{type(exc).__name__}: {exc}")
    report = aggregate(directory, config, status, errors)
    print(
        f"Model        Device  Samples  Mean ms   P50 ms   P95 ms   RSS delta {MEMORY_UNIT}  VRAM delta {MEMORY_UNIT}"
    )
    for row in report["profiles"]:

        def show(key):
            return "—" if row[key] is None else f"{row[key]:.3f}"

        print(
            f"{row['model_id']:12} {row['device']:6} {row['samples']:7}  {show('mean_ms'):>7}  {show('p50_ms'):>7}  {show('p95_ms'):>7}  {show('delta_process_rss_mb'):>13}  {show('delta_gpu_memory_used_mb'):>14}"
        )
    print(f"{report['status'].upper()}: {directory}")
    for error in errors:
        print(error, file=sys.stderr)
    return 0 if report["status"] == "passed" else 130 if report["status"] == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
