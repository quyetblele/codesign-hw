from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("mobilenetv2", "resnet50")
DEFAULT_BATCH_SIZE = 8
DEFAULT_REPEATS = 5
DEFAULT_ARRIVAL = "0p5ms"
DEFAULT_WAIT_MS = 4.0
DEFAULT_PREPROCESS_WORKERS = 4
DEFAULT_GPU_WORKERS = 1
DEFAULT_JOBS_PER_RUN = 24


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def flatten_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from flatten_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from flatten_strings(item)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("logs/t27_repeats"))
    parser.add_argument(
        "--run-template",
        default="homogeneous_{model}_{arrival}_wait{wait}_r{repeat}",
        help="directory name under source-dir; fields: model, arrival, wait, repeat, batch",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--arrival", default=DEFAULT_ARRIVAL)
    parser.add_argument("--wait-ms", type=float, default=DEFAULT_WAIT_MS)
    parser.add_argument("--preprocess-workers", type=int, default=DEFAULT_PREPROCESS_WORKERS)
    parser.add_argument("--gpu-workers", type=int, default=DEFAULT_GPU_WORKERS)
    parser.add_argument("--jobs-per-run", type=int, default=DEFAULT_JOBS_PER_RUN)
    parser.add_argument("--source-milestone", default="T27")
    parser.add_argument("--output", type=Path, default=Path("logs/profiles/t27_batch_service_profile.json"))
    args = parser.parse_args(argv)

    require(args.batch_size >= 2 and args.batch_size <= 32,
            "batch size must be between 2 and 32")
    require(args.repeats >= 1 and args.jobs_per_run >= args.batch_size,
            "repeats/jobs-per-run must cover at least one full batch")
    require(args.jobs_per_run % args.batch_size == 0,
            "jobs-per-run must be divisible by batch size")
    require(args.wait_ms >= 0 and math.isfinite(args.wait_ms),
            "wait-ms must be finite and nonnegative")
    require(args.preprocess_workers >= 1 and args.gpu_workers >= 1,
            "worker counts must be positive")

    all_samples: dict[str, list[float]] = {model: [] for model in MODELS}
    source_runs: list[str] = []
    package_versions = None
    gpu_identity = None
    precision = None
    manifest_hashes: dict[str, set[str]] = {model: set() for model in MODELS}
    source_dir = (ROOT / args.source_dir).resolve()

    for model in MODELS:
        for repeat in range(1, args.repeats + 1):
            run_name = args.run_template.format(
                model=model, arrival=args.arrival, wait=int(args.wait_ms),
                repeat=repeat, batch=args.batch_size,
            )
            run_root = source_dir / run_name
            summaries = list(run_root.glob("*/summary.json"))
            require(len(summaries) == 1,
                    f"{run_root}: expected exactly one summary.json")
            run_dir = summaries[0].parent
            summary = json.loads(summaries[0].read_text(encoding="utf-8"))
            config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))

            require(summary.get("status") == "passed", f"{run_dir}: run did not pass")
            jobs_summary = summary.get("jobs", {})
            require(jobs_summary.get("accepted_jobs") == args.jobs_per_run,
                    f"{run_dir}: accepted count mismatch")
            require(jobs_summary.get("completed_jobs") == args.jobs_per_run,
                    f"{run_dir}: completed count mismatch")
            require(jobs_summary.get("terminal_jobs") == args.jobs_per_run,
                    f"{run_dir}: terminal count mismatch")
            require(jobs_summary.get("failed_jobs") == 0, f"{run_dir}: failed jobs present")
            require(jobs_summary.get("reconciled") is True, f"{run_dir}: jobs not reconciled")
            require(summary.get("replay", {}).get("submitted_jobs") == args.jobs_per_run,
                    f"{run_dir}: replay submission mismatch")
            require(config.get("scheduler") == "gpu-only", f"{run_dir}: wrong scheduler")
            require(config.get("gpu_workers") == args.gpu_workers,
                    f"{run_dir}: wrong GPU worker count")
            require(config.get("gpu_batch_size") == args.batch_size,
                    f"{run_dir}: wrong batch size")
            require(config.get("gpu_preprocess_workers") == args.preprocess_workers,
                    f"{run_dir}: wrong preprocessing worker count")
            require(config.get("gpu_batch_wait_ms") == args.wait_ms,
                    f"{run_dir}: wrong batch wait")
            require(config.get("cuda_tf32") is False, f"{run_dir}: TF32 mode mismatch")
            require(config.get("cuda_cudnn_conv_algo_search") == "EXHAUSTIVE",
                    f"{run_dir}: cuDNN algorithm mode mismatch")
            require(config.get("packages"), f"{run_dir}: missing runtime package versions")
            require(summary.get("logger", {}).get("dropped_samples") == 0,
                    f"{run_dir}: resource logger dropped samples")
            require(summary.get("resources", {}).get("samples", 0) > 0,
                    f"{run_dir}: missing resource samples")

            packages = config.get("packages")
            current_precision = {
                "cuda_tf32": config.get("cuda_tf32"),
                "cuda_cudnn_conv_algo_search": config.get("cuda_cudnn_conv_algo_search"),
            }
            if package_versions is None:
                package_versions = packages
                precision = current_precision
            else:
                require(packages == package_versions, f"{run_dir}: package versions differ")
                require(current_precision == precision, f"{run_dir}: precision settings differ")

            resource_gpu = summary.get("resource_metadata", {}).get("gpu", {})
            identity = {"name": resource_gpu.get("name"), "uuid": resource_gpu.get("uuid")}
            require(identity["name"] and identity["uuid"],
                    f"{run_dir}: missing GPU identity")
            if gpu_identity is None:
                gpu_identity = identity
            else:
                require(identity == gpu_identity, f"{run_dir}: GPU identity differs")

            provider_values = list(flatten_strings(summary.get("session_providers", {})))
            provider_values += list(flatten_strings(summary.get("batch_session_providers", {})))
            require("CUDAExecutionProvider" in provider_values,
                    f"{run_dir}: CUDAExecutionProvider not recorded")

            with (run_dir / "jobs.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            require(len(rows) == args.jobs_per_run,
                    f"{run_dir}: expected {args.jobs_per_run} job rows")
            require(all(row["model_id"] == model for row in rows),
                    f"{run_dir}: mixed models")
            require(all(row["device"] == "gpu" for row in rows),
                    f"{run_dir}: non-GPU jobs")
            require(all(row["status"] == "COMPLETED" for row in rows),
                    f"{run_dir}: incomplete job")
            require(all(int(row["batch_size"]) == args.batch_size for row in rows),
                    f"{run_dir}: not all jobs used full batches")
            require(all(not row["error"] for row in rows),
                    f"{run_dir}: job errors present")

            batch_stats = jobs_summary.get("batch_size_distribution", {})
            require(batch_stats.get("count") == args.jobs_per_run,
                    f"{run_dir}: batch-size statistics count mismatch")
            require(batch_stats.get("total") == args.jobs_per_run * args.batch_size,
                    f"{run_dir}: batch-size statistics total mismatch")

            # Each contiguous group must represent one full, simultaneous batch call.
            for start in range(0, len(rows), args.batch_size):
                group = rows[start:start + args.batch_size]
                starts = [float(row["start_time_s"]) for row in group]
                finishes = [float(row["finish_time_s"]) for row in group]
                require(max(starts) - min(starts) < 0.005,
                        f"{run_dir}: rows do not form one STARTED batch")
                require(max(finishes) - min(finishes) < 0.005,
                        f"{run_dir}: rows do not form one COMPLETED batch")
                durations = [float(row["execution_s"]) for row in group]
                require(all(math.isfinite(value) and value > 0 for value in durations),
                        f"{run_dir}: invalid execution duration")
                all_samples[model].append(statistics.median(durations))

            manifest_hashes[model].add(summary.get("manifest_sha256", ""))
            source_runs.append(str(run_dir.relative_to(ROOT)))

    require(package_versions is not None, "missing package metadata")
    profiles = []
    batches_per_run = args.jobs_per_run // args.batch_size
    for model, values in all_samples.items():
        expected_samples = args.repeats * batches_per_run
        require(len(values) == expected_samples,
                f"{model}: expected {expected_samples} batch observations")
        profiles.append({
            "model_id": model,
            "batch_size": args.batch_size,
            "samples": len(values),
            "median_service_s": statistics.median(values),
            "mean_service_s": statistics.fmean(values),
            "p95_service_s": percentile(values, 0.95),
            "min_service_s": min(values),
            "max_service_s": max(values),
            "status": "passed",
            "manifest_sha256_values": sorted(manifest_hashes[model]),
        })

    number_words = {
        1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
        6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    }
    repeat_label = number_words.get(args.repeats, str(args.repeats))
    batch_label = number_words.get(batches_per_run, str(batches_per_run))
    profile = {
        "schema_version": 1,
        "run_type": "batch_service_profile",
        "status": "passed",
        "source_milestone": args.source_milestone,
        "source_method": (
            f"{repeat_label} repeated homogeneous real-GPU runs per model; "
            f"{batch_label} full batches per run"
        ),
        "hardware": gpu_identity,
        "gpu_workers": args.gpu_workers,
        "gpu_batch_size": args.batch_size,
        "gpu_preprocess_workers": args.preprocess_workers,
        "calibration_batch_wait_ms": args.wait_ms,
        "cuda_tf32": precision["cuda_tf32"],
        "cuda_cudnn_conv_algo_search": precision["cuda_cudnn_conv_algo_search"],
        "packages": package_versions,
        "timing_scope": (
            "per-Job STARTED-to-COMPLETED elapsed time for a shared full-batch call; "
            "includes parallel preprocessing, transfer, inference and validation; "
            "do not divide by batch size"
        ),
        "batch_collection_wait_included": False,
        "samples_per_model": args.repeats * batches_per_run,
        "source_runs": source_runs,
        "profiles": profiles,
    }

    output = (ROOT / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)

    print(f"PASS: wrote {output}")
    for row in profiles:
        print(
            f"{row['model_id']}: batch={args.batch_size}, samples={row['samples']}, "
            f"median={row['median_service_s'] * 1000:.3f} ms, "
            f"p95={row['p95_service_s'] * 1000:.3f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
