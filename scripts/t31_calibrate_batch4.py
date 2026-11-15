"""Calibrate batch-4 service time from five homogeneous per-model GPU runs."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from edge_scheduler.artifacts import runtime_packages
from edge_scheduler.inference.precision import CUDA_CUDNN_CONV_ALGO_SEARCH
from edge_scheduler.workload.manifest import WorkloadManifest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("mobilenetv2", "resnet50")
BATCH_SIZE = 4
REPEATS = 5
ARRIVAL = "0p5ms"
WAIT_MS = 4.0
PREPROCESS_WORKERS = 4
GPU_WORKERS = 1
JOBS = 24


def read_summary(run_root: Path) -> tuple[Path, dict]:
    summaries = list(run_root.glob("*/summary.json"))
    if len(summaries) != 1:
        raise ValueError(f"{run_root}: expected one summary.json, got {len(summaries)}")
    path = summaries[0]
    return path.parent, json.loads(path.read_text(encoding="utf-8"))


def run_one(model: str, repeat: int, manifest_path: Path,
            output_root: Path, packages: dict) -> dict:
    run_name = f"homogeneous_batch4_{model}_{ARRIVAL}_wait4_r{repeat}"
    trial_root = output_root / run_name
    trial_root.mkdir(parents=True, exist_ok=False)
    manifest = WorkloadManifest.load(manifest_path)
    if len(manifest.items) != JOBS or any(item.model_id != model for item in manifest.items):
        raise ValueError(f"{manifest_path}: expected 24 homogeneous {model} Jobs")

    command = [
        sys.executable, "-m", "edge_scheduler.main",
        "--scheduler", "gpu-only",
        "--manifest", str(manifest_path),
        "--jobs", str(JOBS),
        "--warmup", "5",
        "--monitor-interval", "0.05",
        "--max-sample-age", "1",
        "--timeout", "110",
        "--shutdown-timeout", "110",
        "--gpu-workers", str(GPU_WORKERS),
        "--gpu-batch-size", str(BATCH_SIZE),
        "--gpu-batch-wait-ms", str(WAIT_MS),
        "--gpu-preprocess-workers", str(PREPROCESS_WORKERS),
        "--output-dir", str(trial_root),
        "--require-gpu-metrics",
    ]
    started = time.monotonic()
    proc = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, timeout=130,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    (trial_root / "stdout.log").write_text(proc.stdout, encoding="utf-8")
    (trial_root / "stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"{run_name}: exit={proc.returncode}, stderr={proc.stderr[-1000:]}")
    run_dir, summary = read_summary(trial_root)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    jobs = summary.get("jobs", {})
    checks = {
        "status": summary.get("status") == "passed",
        "accepted": jobs.get("accepted_jobs") == JOBS,
        "completed": jobs.get("completed_jobs") == JOBS,
        "terminal": jobs.get("terminal_jobs") == JOBS,
        "failed": jobs.get("failed_jobs") == 0,
        "reconciled": jobs.get("reconciled") is True,
        "submitted": summary.get("replay", {}).get("submitted_jobs") == JOBS,
        "manifest": summary.get("manifest_sha256") == manifest.sha256,
        "scheduler": config.get("scheduler") == "gpu-only",
        "devices": config.get("prepared_devices") == ["gpu"],
        "gpu_workers": config.get("gpu_workers") == GPU_WORKERS,
        "batch_size": config.get("gpu_batch_size") == BATCH_SIZE,
        "preprocess_workers": config.get("gpu_preprocess_workers") == PREPROCESS_WORKERS,
        "batch_wait": config.get("gpu_batch_wait_ms") == WAIT_MS,
        "tf32": config.get("cuda_tf32") is False,
        "cudnn": config.get("cuda_cudnn_conv_algo_search") == CUDA_CUDNN_CONV_ALGO_SEARCH,
        "packages": config.get("packages") == packages,
        "dropped_samples": summary.get("logger", {}).get("dropped_samples") == 0,
        "resource_samples": summary.get("resources", {}).get("samples", 0) > 0,
        "vram": summary.get("resources", {}).get("metrics", {}).get(
            "gpu_memory_used_mb", {}).get("observed_max") is not None,
    }
    if not all(checks.values()):
        failed = [key for key, passed in checks.items() if not passed]
        raise ValueError(f"{run_name}: validation failed: {failed}")

    with (run_dir / "jobs.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != JOBS:
        raise ValueError(f"{run_name}: jobs.csv row count mismatch")
    if not all(
        row["model_id"] == model and row["device"] == "gpu"
        and row["status"] == "COMPLETED" and int(row["batch_size"]) == BATCH_SIZE
        and not row["error"]
        for row in rows
    ):
        raise ValueError(f"{run_name}: not all Jobs completed in full batch-4 calls")

    durations = []
    for start in range(0, JOBS, BATCH_SIZE):
        group = rows[start:start + BATCH_SIZE]
        starts = [float(row["start_time_s"]) for row in group]
        finishes = [float(row["finish_time_s"]) for row in group]
        if max(starts) - min(starts) >= 0.005:
            raise ValueError(f"{run_name}: group is not one simultaneous batch")
        if max(finishes) - min(finishes) >= 0.005:
            raise ValueError(f"{run_name}: group completion is not synchronized")
        samples = [float(row["execution_s"]) for row in group]
        if not all(math.isfinite(value) and value > 0 for value in samples):
            raise ValueError(f"{run_name}: invalid batch service duration")
        durations.append(sorted(samples)[len(samples) // 2])

    batch_stats = jobs.get("batch_size_distribution", {})
    if batch_stats.get("count") != JOBS or batch_stats.get("total") != JOBS * BATCH_SIZE:
        raise ValueError(f"{run_name}: batch-size summary does not describe 24 batch-4 Jobs")

    return {
        "model": model, "repeat": repeat, "status": "passed",
        "jobs": JOBS, "batches": len(durations),
        "manifest_sha256": manifest.sha256,
        "batch_service_ms": [value * 1000.0 for value in durations],
        "batch_service_median_ms": sorted(durations)[len(durations) // 2] * 1000.0,
        "resource_samples": summary["resources"]["samples"],
        "gpu_memory_observed_max_mb": summary["resources"]["metrics"][
            "gpu_memory_used_mb"]["observed_max"],
        "elapsed_wall_s": round(time.monotonic() - started, 3),
        "run_dir": str(run_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("logs/t31_repeats"))
    args = parser.parse_args()
    output_root = (ROOT / args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    packages = runtime_packages()
    plan = {
        "status": "running", "source_milestone": "T31",
        "batch_size": BATCH_SIZE, "gpu_workers": GPU_WORKERS,
        "preprocess_workers": PREPROCESS_WORKERS, "wait_ms": WAIT_MS,
        "jobs_per_run": JOBS, "repeats": REPEATS,
        "arrival_interval": ARRIVAL, "models": MODELS,
        "packages": packages, "precision": {
            "cuda_tf32": False,
            "cuda_cudnn_conv_algo_search": CUDA_CUDNN_CONV_ALGO_SEARCH,
        },
        "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    plan_path = output_root / "calibration_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    index_path = output_root / "calibration_index.jsonl"
    rows = []
    for model in MODELS:
        manifest_path = ROOT / "logs" / "workloads" / (
            f"t27_homogeneous_{model}_{ARRIVAL}_24.json")
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        for repeat in range(1, REPEATS + 1):
            result = run_one(model, repeat, manifest_path, output_root, packages)
            rows.append(result)
            with index_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            print(
                f"[{len(rows)}/10] {model}/r{repeat}: PASS "
                f"batch4 median={result['batch_service_median_ms']:.3f} ms",
                flush=True,
            )
    plan["status"] = "passed" if len(rows) == 10 else "incomplete"
    plan["completed_runs"] = len(rows)
    plan["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    report = [
        "# T31 batch-4 calibration",
        "",
        f"**Status:** {plan['status'].upper()} ({len(rows)}/10 runs).",
        f"**Configuration:** GPU-only, batch=4, one GPU worker, four preprocessing workers, wait=4 ms.",
        "**Workload:** 24 homogeneous per-model Jobs at 0.5 ms arrival interval; six full batches per run.",
        "",
        "| Model | Repeat | Median batch service time | Batch observations |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        report.append(
            f"| {row['model']} | {row['repeat']} | "
            f"{row['batch_service_median_ms']:.3f} ms | {row['batches']} |"
        )
    (output_root / "calibration_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0 if plan["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
