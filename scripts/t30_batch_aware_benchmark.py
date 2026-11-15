"""Paired T30 benchmark for singleton and batch-aware CPU/GPU scheduling.

Run from the repository root:
PYTHONPATH=src .venv/bin/python scripts/t30_batch_aware_benchmark.py \\
  --profile logs/profiling/20261112T131955Z_d108e3aa/profile.json \\
  --batch-profile logs/profiles/t27_batch_service_profile.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time
from uuid import uuid4

from edge_scheduler.artifacts import runtime_packages
from edge_scheduler.core.models import Device
from edge_scheduler.inference.precision import CUDA_CUDNN_CONV_ALGO_SEARCH
from edge_scheduler.runtime.schedulers import (
    BatchServiceTimeProfile,
    ServiceTimeProfile,
)
from edge_scheduler.workload.generator import generate_workload
from edge_scheduler.workload.manifest import WorkloadManifest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("mobilenetv2", "resnet50")
PATTERNS = ("low", "medium", "high", "burst", "saturated")
LOAD_FRACTIONS = {"low": 0.20, "medium": 0.65, "high": 1.50}
BATCH_WAIT_MS = 1.0

CONFIGS = (
    {"name": "cpu_only", "scheduler": "cpu-only", "batch_size": 1,
     "preprocess_workers": 1, "devices": ["cpu"], "adaptive_wait": False},
    {"name": "gpu_only_b1", "scheduler": "gpu-only", "batch_size": 1,
     "preprocess_workers": 1, "devices": ["gpu"], "adaptive_wait": False},
    {"name": "gpu_only_b4", "scheduler": "gpu-only", "batch_size": 4,
     "preprocess_workers": 4, "devices": ["gpu"], "adaptive_wait": False},
    {"name": "gpu_only_b4_adaptive", "scheduler": "gpu-only", "batch_size": 4,
     "preprocess_workers": 4, "devices": ["gpu"], "adaptive_wait": True},
    {"name": "gpu_only_b8", "scheduler": "gpu-only", "batch_size": 8,
     "preprocess_workers": 4, "devices": ["gpu"], "adaptive_wait": False},
    {"name": "round_robin_b1", "scheduler": "round-robin", "batch_size": 1,
     "preprocess_workers": 1, "devices": ["cpu", "gpu"], "adaptive_wait": False},
    {"name": "round_robin_b4", "scheduler": "round-robin", "batch_size": 4,
     "preprocess_workers": 4, "devices": ["cpu", "gpu"], "adaptive_wait": False},
    {"name": "round_robin_b4_adaptive", "scheduler": "round-robin", "batch_size": 4,
     "preprocess_workers": 4, "devices": ["cpu", "gpu"], "adaptive_wait": True},
    {"name": "round_robin_b8", "scheduler": "round-robin", "batch_size": 8,
     "preprocess_workers": 4, "devices": ["cpu", "gpu"], "adaptive_wait": False},
    {"name": "resource_aware_b1", "scheduler": "resource-aware", "batch_size": 1,
     "preprocess_workers": 1, "devices": ["cpu", "gpu"], "adaptive_wait": False},
    {"name": "resource_aware_b4", "scheduler": "resource-aware", "batch_size": 4,
     "preprocess_workers": 4, "devices": ["cpu", "gpu"], "adaptive_wait": False},
    {"name": "resource_aware_b4_adaptive", "scheduler": "resource-aware", "batch_size": 4,
     "preprocess_workers": 4, "devices": ["cpu", "gpu"], "adaptive_wait": True},
    {"name": "resource_aware_b8", "scheduler": "resource-aware", "batch_size": 8,
     "preprocess_workers": 4, "devices": ["cpu", "gpu"], "adaptive_wait": False},
)
CONFIG_BY_NAME = {item["name"]: item for item in CONFIGS}
PAIRED_COMPARISONS = (
    ("gpu_only_b4_adaptive", "gpu_only_b4"),
    ("round_robin_b4_adaptive", "round_robin_b4"),
    ("resource_aware_b4_adaptive", "resource_aware_b4"),
    ("resource_aware_b4_adaptive", "gpu_only_b4_adaptive"),
    ("resource_aware_b4_adaptive", "round_robin_b4_adaptive"),
    ("gpu_only_b4_adaptive", "gpu_only_b1"),
    ("round_robin_b4_adaptive", "round_robin_b1"),
    ("resource_aware_b4_adaptive", "resource_aware_b1"),
    ("resource_aware_b4", "round_robin_b4"),
    ("resource_aware_b4", "gpu_only_b4"),
    ("resource_aware_b4", "gpu_only_b1"),
    ("resource_aware_b4", "resource_aware_b1"),
    ("gpu_only_b4", "gpu_only_b1"),
    ("round_robin_b4", "round_robin_b1"),
    ("resource_aware_b1", "round_robin_b1"),
    ("resource_aware_b1", "gpu_only_b1"),
    ("resource_aware_b8", "gpu_only_b8"),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_profiles(singleton_path: Path, batch_path: Path):
    singleton = ServiceTimeProfile.from_file(singleton_path)
    batch = BatchServiceTimeProfile.from_file(batch_path)
    installed = runtime_packages()
    if singleton.cuda_tf32 is not False or batch.cuda_tf32 is not False:
        raise ValueError("T30 requires TF32 disabled in both profiles")
    if (singleton.cuda_cudnn_conv_algo_search != CUDA_CUDNN_CONV_ALGO_SEARCH
            or batch.cuda_cudnn_conv_algo_search != CUDA_CUDNN_CONV_ALGO_SEARCH):
        raise ValueError("T30 cuDNN algorithm mismatch")
    if singleton.packages != installed or batch.packages != installed:
        raise ValueError("calibration profile runtime packages differ from this environment")
    if singleton.packages != batch.packages:
        raise ValueError("singleton and batch profiles use different runtime packages")
    if batch.batch_size not in (4, 8) or batch.gpu_workers != 1 or batch.preprocess_workers != 4:
        raise ValueError("benchmark configuration requires calibrated batch=4 or 8, GPU workers=1, preprocess workers=4")
    means = {
        model: {
            "cpu": singleton.estimate(model, Device.CPU),
            "gpu": singleton.estimate(model, Device.GPU),
        }
        for model in MODELS
    }
    capacity = sum(
        1.0 / statistics.fmean(means[model][device] for model in MODELS)
        for device in ("cpu", "gpu")
    )
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError("invalid calibrated combined capacity")
    return singleton, batch, means, capacity, installed


def create_manifests(directory: Path, *, jobs: int, saturated_jobs: int,
                     seed: int, capacity: float, burst_size: int,
                     burst_gap_s: float) -> dict[str, Path]:
    manifest_dir = directory / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=False)
    paths: dict[str, Path] = {}
    for index, pattern in enumerate(PATTERNS):
        if pattern in LOAD_FRACTIONS:
            manifest = generate_workload(
                count=jobs, models=MODELS, input_ref="inputs/test.jpg",
                pattern=pattern, seed=seed + index,
                rate_jobs_s=capacity * LOAD_FRACTIONS[pattern],
            )
        elif pattern == "burst":
            manifest = generate_workload(
                count=jobs, models=MODELS, input_ref="inputs/test.jpg",
                pattern="burst", seed=seed + index,
                burst_size=burst_size, burst_gap_s=burst_gap_s,
            )
        else:
            manifest = generate_workload(
                count=saturated_jobs, models=MODELS, input_ref="inputs/test.jpg",
                pattern="batch", seed=seed + index,
            )
        path = manifest_dir / f"{pattern}.json"
        manifest.save(path)
        paths[pattern] = path
    return paths


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def inspect_queue_telemetry(run_dir: Path) -> dict:
    result = {
        "max_model_queue_depth": 0,
        "max_model_queue_oldest_age_ms": 0.0,
        "model_queue_observed_samples": 0,
    }
    path = run_dir / "resources.csv"
    if not path.exists():
        return result
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            raw = row.get("model_queue_stats_json")
            if not raw:
                continue
            try:
                stats = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                continue
            if not stats:
                continue
            result["model_queue_observed_samples"] += 1
            for model_stats in stats.values():
                depth = model_stats.get("queue_depth")
                age = model_stats.get("oldest_age_ms")
                if isinstance(depth, (int, float)) and math.isfinite(depth):
                    result["max_model_queue_depth"] = max(
                        result["max_model_queue_depth"], int(depth))
                if isinstance(age, (int, float)) and math.isfinite(age):
                    result["max_model_queue_oldest_age_ms"] = max(
                        result["max_model_queue_oldest_age_ms"], float(age))
    return result


def validate_trial(summary: dict, run_config: dict, manifest: WorkloadManifest,
                   result_dir: Path, installed: dict, gpu_workers: int,
                   batch_wait_ms: float, config_spec: dict) -> dict:
    jobs_summary = summary.get("jobs", {})
    expected = len(manifest.items)
    if not (
        summary.get("status") == "passed"
        and jobs_summary.get("accepted_jobs") == expected
        and jobs_summary.get("completed_jobs") == expected
        and jobs_summary.get("terminal_jobs") == expected
        and jobs_summary.get("failed_jobs") == 0
        and jobs_summary.get("reconciled") is True
        and summary.get("manifest_sha256") == manifest.sha256
        and summary.get("replay", {}).get("submitted_jobs") == expected
    ):
        raise ValueError("Job lifecycle, replay or manifest validation failed")

    expected_config = CONFIG_BY_NAME[config_spec["name"]]
    if run_config.get("scheduler") != expected_config["scheduler"]:
        raise ValueError("scheduler identity mismatch")
    if run_config.get("prepared_devices") != expected_config["devices"]:
        raise ValueError("prepared device set mismatch")
    if run_config.get("adaptive_gpu_batch_wait", False) is not expected_config.get(
        "adaptive_wait", False
    ):
        raise ValueError("adaptive GPU batch-wait mode mismatch")
    if run_config.get("cuda_tf32") is not False:
        raise ValueError("TF32 must remain disabled")
    if run_config.get("cuda_cudnn_conv_algo_search") != CUDA_CUDNN_CONV_ALGO_SEARCH:
        raise ValueError("cuDNN algorithm mismatch")
    if run_config.get("packages") != installed:
        raise ValueError("runtime package versions changed during benchmark")
    for key, expected_value in (
        ("gpu_workers", gpu_workers),
        ("gpu_batch_size", expected_config["batch_size"]),
        ("gpu_preprocess_workers", expected_config["preprocess_workers"]),
    ):
        if run_config.get(key) != expected_value:
            raise ValueError(f"{key} mismatch: {run_config.get(key)!r} != {expected_value!r}")
    if abs(float(run_config.get("gpu_batch_wait_ms", -1)) - batch_wait_ms) > 1e-9:
        raise ValueError("batch wait differs from the T30 plan")

    adaptive_decisions = []
    if expected_config.get("adaptive_wait", False):
        adaptive_decisions = read_jsonl(result_dir / "batch_wait_decisions.jsonl")
        if not adaptive_decisions:
            raise ValueError("adaptive batch-wait run has no policy decisions")
        if summary.get("batch_wait_decisions") != len(adaptive_decisions):
            raise ValueError("adaptive batch-wait decision count mismatch")
        for decision in adaptive_decisions:
            if decision.get("actual_wait_ms") is None:
                raise ValueError("adaptive batch-wait decision was not finalized")
            if decision.get("effective_batch_size") not in (1, expected_config["batch_size"]):
                raise ValueError("adaptive policy executed an unsupported batch shape")
            if decision.get("selected_wait_budget_ms", batch_wait_ms + 1) > batch_wait_ms + 1e-6:
                raise ValueError("adaptive policy exceeded the configured wait cap")

    logger = summary.get("logger", {})
    if logger.get("dropped_samples") != 0:
        raise ValueError("resource logger dropped samples")

    jobs_path = result_dir / "jobs.csv"
    with jobs_path.open(newline="", encoding="utf-8") as stream:
        job_rows = list(csv.DictReader(stream))
    if len(job_rows) != expected:
        raise ValueError(f"jobs.csv has {len(job_rows)} rows; expected {expected}")
    job_ids = [row.get("job_id") for row in job_rows]
    if len(set(job_ids)) != expected:
        raise ValueError("duplicate or missing job IDs in jobs.csv")

    assignments = Counter(row.get("device") for row in job_rows)
    if config_spec["name"] == "cpu_only" and assignments.get("cpu", 0) != expected:
        raise ValueError("CPU-only run assigned work to a non-CPU device")
    if config_spec["name"].startswith("gpu_only") and assignments.get("gpu", 0) != expected:
        raise ValueError("GPU-only run assigned work to a non-GPU device")

    batch_distribution = Counter()
    gpu_batch_distribution = Counter()
    gpu_batch_wait_ms = []
    for row in job_rows:
        size = int(row.get("batch_size") or 1)
        if size < 1 or size > expected_config["batch_size"]:
            raise ValueError(f"invalid effective batch size {size}")
        if expected_config["batch_size"] == 1 and size != 1:
            raise ValueError("batch-size-1 configuration executed a larger batch")
        batch_distribution[str(size)] += 1
        if row.get("device") == "gpu":
            gpu_batch_distribution[str(size)] += 1
        wait_s = float(row.get("batch_collect_wait_s") or 0.0)
        if not math.isfinite(wait_s) or wait_s < 0:
            raise ValueError("invalid batch collection wait")
        if row.get("device") == "gpu":
            gpu_batch_wait_ms.append(wait_s * 1000.0)

    scheduler_decisions = []
    if expected_config["scheduler"] == "resource-aware":
        scheduler_decisions = read_jsonl(result_dir / "scheduler_decisions.jsonl")
        if len(scheduler_decisions) != expected:
            raise ValueError(
                f"resource-aware decisions {len(scheduler_decisions)}/{expected}")
        assignment_by_job = {row["job_id"]: row["device"] for row in job_rows}
        decision_by_job = {row.get("job_id"): row for row in scheduler_decisions}
        if len(decision_by_job) != expected or set(decision_by_job) != set(assignment_by_job):
            raise ValueError("scheduler decision IDs do not match completed Jobs")
        mismatches = [
            job_id for job_id, decision in decision_by_job.items()
            if decision.get("selected_device") != assignment_by_job[job_id]
        ]
        if mismatches:
            raise ValueError(f"{len(mismatches)} scheduler decisions disagree with actual assignments")

    metrics = jobs_summary["successful_job_metrics"]
    latency = metrics["latency_ms"]
    total_wait = metrics["total_wait_ms"]
    scheduler_overhead = jobs_summary.get("scheduler_overhead_ms", {})
    resources = summary.get("resources", {})
    resource_metrics = resources.get("metrics", {})
    memory_metric = resource_metrics.get("gpu_memory_used_mb", {})
    util_metric = resource_metrics.get("gpu_utilization_pct", {})
    cpu_metric = resource_metrics.get("cpu_load_pct", {})
    if "gpu" in expected_config["devices"] and memory_metric.get("observed_max") is None:
        raise ValueError("GPU-enabled run has no observed VRAM metric")

    queue_stats = inspect_queue_telemetry(result_dir)
    gpu_jobs = assignments.get("gpu", 0)
    batched_gpu_jobs = sum(
        count for size, count in gpu_batch_distribution.items() if int(size) > 1
    )
    return {
        "status": "passed",
        "jobs": expected,
        "manifest_sha256": manifest.sha256,
        "run_dir": str(result_dir),
        "throughput_jobs_s": float(jobs_summary["throughput_jobs_s"]),
        "latency_mean_ms": float(latency["mean"]),
        "latency_p50_ms": float(latency["p50"]),
        "latency_p95_ms": float(latency["p95"]),
        "latency_p99_ms": float(latency["p99"]),
        "total_wait_p95_ms": float(total_wait["p95"]),
        "scheduler_overhead_mean_ms": scheduler_overhead.get("mean"),
        "cpu_assigned": assignments.get("cpu", 0),
        "gpu_assigned": gpu_jobs,
        "batch_size_distribution": dict(batch_distribution),
        "gpu_batch_size_distribution": dict(gpu_batch_distribution),
        "gpu_batched_job_pct": 100.0 * batched_gpu_jobs / gpu_jobs if gpu_jobs else 0.0,
        "gpu_batch_collect_wait_p95_ms": percentile(gpu_batch_wait_ms, 0.95),
        "gpu_memory_observed_max_mb": memory_metric.get("observed_max"),
        "gpu_util_mean_pct": util_metric.get("mean"),
        "cpu_load_mean_pct": cpu_metric.get("mean"),
        "resource_samples": resources.get("samples"),
        "replay_max_jitter_ms": summary.get("replay", {}).get("max_jitter_ms"),
        "scheduler_decisions": len(scheduler_decisions),
        "adaptive_wait_decisions": len(adaptive_decisions),
        "adaptive_wait_ms_median": (
            statistics.median(
                [float(row["actual_wait_ms"]) for row in adaptive_decisions]
            ) if adaptive_decisions else None
        ),
        **queue_stats,
    }


def aggregate(rows: list[dict], patterns: list[str], configs: list[str],
              repeats: int) -> list[dict]:
    buckets = defaultdict(list)
    for row in rows:
        if row.get("status") == "passed":
            buckets[(row["pattern"], row["config"])].append(row)
    metrics = (
        "throughput_jobs_s", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
        "total_wait_p95_ms", "scheduler_overhead_mean_ms", "gpu_memory_observed_max_mb",
        "gpu_util_mean_pct", "cpu_load_mean_pct", "gpu_batched_job_pct",
        "gpu_batch_collect_wait_p95_ms", "replay_max_jitter_ms",
        "max_model_queue_depth", "max_model_queue_oldest_age_ms",
    )
    result = []
    for pattern in patterns:
        for config in configs:
            group = buckets[(pattern, config)]
            entry = {
                "pattern": pattern, "config": config,
                "valid_repeats": len(group), "expected_repeats": repeats,
                "cpu_assigned_median": statistics.median(
                    [r["cpu_assigned"] for r in group]) if group else None,
                "gpu_assigned_median": statistics.median(
                    [r["gpu_assigned"] for r in group]) if group else None,
            }
            for metric in metrics:
                values = [float(r[metric]) for r in group if r.get(metric) is not None]
                entry[metric + "_median"] = statistics.median(values) if values else None
                entry[metric + "_min"] = min(values) if values else None
                entry[metric + "_max"] = max(values) if values else None
            result.append(entry)
    return result


def paired_comparisons(rows: list[dict], patterns: list[str],
                       configs: list[str]) -> list[dict]:
    by_key = {
        (row["pattern"], row["config"], row["repeat"]): row
        for row in rows if row.get("status") == "passed"
    }
    result = []
    for pattern in patterns:
        for candidate, baseline in PAIRED_COMPARISONS:
            if candidate not in configs or baseline not in configs:
                continue
            common = sorted(
                repeat for repeat in range(1, 100)
                if (pattern, candidate, repeat) in by_key
                and (pattern, baseline, repeat) in by_key
            )
            p95_delta = []
            throughput_delta = []
            for repeat in common:
                left = by_key[(pattern, candidate, repeat)]
                right = by_key[(pattern, baseline, repeat)]
                if right["latency_p95_ms"] > 0 and right["throughput_jobs_s"] > 0:
                    p95_delta.append(
                        100.0 * (left["latency_p95_ms"] / right["latency_p95_ms"] - 1.0))
                    throughput_delta.append(
                        100.0 * (left["throughput_jobs_s"] / right["throughput_jobs_s"] - 1.0))
            result.append({
                "pattern": pattern, "candidate": candidate, "baseline": baseline,
                "paired_repeats": len(common),
                "p95_pct_change_median": statistics.median(p95_delta) if p95_delta else None,
                "p95_pct_change_min": min(p95_delta) if p95_delta else None,
                "p95_pct_change_max": max(p95_delta) if p95_delta else None,
                "p95_improved_repeats": sum(value < 0 for value in p95_delta),
                "throughput_pct_change_median": (
                    statistics.median(throughput_delta) if throughput_delta else None),
            })
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list))
                else value for key, value in row.items()
            })


def write_report(run_dir: Path, plan: dict, rows: list[dict]) -> None:
    patterns = plan["patterns"]
    configs = plan["configs"]
    groups = aggregate(rows, patterns, configs, plan["repeats"])
    comparisons = paired_comparisons(rows, patterns, configs)
    (run_dir / "aggregate.json").write_text(
        json.dumps(groups, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "paired_comparisons.json").write_text(
        json.dumps(comparisons, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(run_dir / "per_run.csv", rows)
    write_csv(run_dir / "aggregate.csv", groups)

    passed = sum(row.get("status") == "passed" for row in rows)
    expected = plan["expected_trials"]
    status = "PASS" if passed == expected else "INCOMPLETE"
    lines = [
        f"# {plan.get('milestone', 'T30')} — Paired batch-aware CPU/GPU scheduler benchmark",
        "",
        f"**Status:** {status} ({passed}/{expected} valid runs).",
        f"**Workload classes:** {', '.join(patterns)}.",
        f"**Configurations:** {', '.join(configs)}.",
        f"**Repeats:** {plan['repeats']}; seed: {plan['seed']}.",
        f"**Hardware:** {plan['batch_profile_hardware']}.",
        f"**Runtime packages:** ONNX Runtime GPU {plan['packages'].get('onnxruntime-gpu')}.",
        f"**Singleton profile SHA256:** {plan['singleton_profile_sha256']}.",
        f"**Batch profile SHA256:** {plan['batch_profile_sha256']}.",
        "",
        "Every configuration within a workload/repeat replays the exact same manifest SHA256. Configuration order is deterministically shuffled to reduce systematic order bias.",
        "",
        "## Run-level median results",
        "",
        "| Workload | Configuration | Valid repeats | Throughput Jobs/s | P50 ms | P95 ms | P99 ms | CPU/GPU assigned | GPU batched Jobs % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in groups:
        throughput = group["throughput_jobs_s_median"]
        p50 = group["latency_p50_ms_median"]
        p95 = group["latency_p95_ms_median"]
        p99 = group["latency_p99_ms_median"]
        fmt = lambda value: "n/a" if value is None else f"{value:.2f}"
        lines.append(
            f"| {group['pattern']} | {group['config']} | "
            f"{group['valid_repeats']}/{group['expected_repeats']} | "
            f"{fmt(throughput)} | {fmt(p50)} | {fmt(p95)} | {fmt(p99)} | "
            f"{fmt(group['cpu_assigned_median'])}/{fmt(group['gpu_assigned_median'])} | "
            f"{fmt(group['gpu_batched_job_pct_median'])} |"
        )
    lines += [
        "",
        "## Paired comparisons",
        "",
        "Negative P95 change means lower tail latency for the candidate. Positive throughput change means higher throughput. Comparisons are paired by workload and repeat index.",
        "",
        "| Workload | Candidate vs baseline | Paired repeats | P95 change median (range) | P95 wins | Throughput change median |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in comparisons:
        p95 = item["p95_pct_change_median"]
        low, high = item["p95_pct_change_min"], item["p95_pct_change_max"]
        throughput = item["throughput_pct_change_median"]
        fmt = lambda value: "n/a" if value is None else f"{value:+.1f}%"
        span = "n/a" if low is None else f"{low:+.1f}% to {high:+.1f}%"
        lines.append(
            f"| {item['pattern']} | {item['candidate']} vs {item['baseline']} | "
            f"{item['paired_repeats']} | {fmt(p95)} ({span}) | "
            f"{item['p95_improved_repeats']}/{item['paired_repeats']} | {fmt(throughput)} |"
        )
    lines += [
        "",
        "## Validation and interpretation rules",
        "",
        "- Every valid run must accept, complete and terminally account for all manifest Jobs, with zero failures and zero unfinished Jobs.",
        "- Resource logger dropped samples must equal zero; GPU-enabled runs must record observed VRAM telemetry.",
        "- Resource-aware decisions are audited one-to-one against actual Job-to-device assignments.",
        "- Batch size is read from per-Job records, not inferred from CLI configuration.",
        "- P50/P95/P99 are per-Job end-to-end latency; throughput is the pipeline's measured completed Jobs/s.",
        "- These are repeated run-level medians and paired ranges, not pooled job-level percentiles or a formal significance test.",
        "- All timed runs use the same ONNX models, repeated sample input, precision mode, package versions, one GPU worker and calibrated preprocessing configuration.",
        "- CUDA operator tracing is not enabled during timed trials; CUDA provider configuration is checked, while separate T06/T23 tests remain the compute-trace evidence.",
        "- The fixed input is intended to isolate scheduling and queueing behavior. Multi-image generalization remains a separate T20/T21 experiment.",
        "- A scheduler is not assumed to win every workload. Report trade-offs rather than selecting a winner from one metric.",
        "",
        "## Reproducibility",
        "",
        "See plan.json, manifests/, calibration_profile.json, batch_profile.json, run_index.jsonl, per_run.csv, aggregate.csv and paired_comparisons.json.",
        "",
        "No repository commit or push is performed by this benchmark runner.",
    ]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for metric, ylabel, filename in (
            ("latency_p95_ms_median", "Median run-level P95 latency (ms)", "latency_p95.png"),
            ("throughput_jobs_s_median", "Median throughput (Jobs/s)", "throughput.png"),
        ):
            fig, ax = plt.subplots(figsize=(12, 6))
            width = 0.11
            positions = list(range(len(patterns)))
            for index, config_name in enumerate(configs):
                values = [
                    next(group[metric] for group in groups
                         if group["pattern"] == pattern and group["config"] == config_name)
                    for pattern in patterns
                ]
                offset = (index - (len(configs) - 1) / 2) * width
                ax.bar([position + offset for position in positions],
                       [value if value is not None else 0 for value in values],
                       width, label=config_name)
            ax.set_xticks(positions, patterns)
            ax.set_ylabel(ylabel)
            ax.set_title("T30 paired scheduler benchmark")
            ax.legend(fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(run_dir / filename, dpi=160)
            plt.close(fig)
    except ImportError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--batch-profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs" / "t30_benchmark")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--jobs", type=int, default=48)
    parser.add_argument("--saturated-jobs", type=int, default=192)
    parser.add_argument("--burst-size", type=int, default=8)
    parser.add_argument("--burst-gap", type=float, default=0.12)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--monitor-interval", type=float, default=0.05)
    parser.add_argument("--max-sample-age", type=float, default=1.0)
    parser.add_argument("--trial-timeout", type=float, default=180)
    parser.add_argument("--batch-wait-ms", type=float, default=BATCH_WAIT_MS)
    parser.add_argument("--patterns", nargs="+", choices=PATTERNS, default=list(PATTERNS))
    parser.add_argument("--configs", nargs="+", choices=tuple(CONFIG_BY_NAME),
                        default=None)
    parser.add_argument("--max-trials", type=int, default=None,
                        help="debug-only limit; marks the run incomplete")
    parser.add_argument("--no-gpu-telemetry", action="store_true")
    args = parser.parse_args(argv)
    if not (
        1 <= args.repeats <= 20 and 0 <= args.seed < 2**64 - 10
        and args.jobs >= 4 and args.jobs % 2 == 0
        and args.saturated_jobs >= 8 and args.saturated_jobs % 8 == 0
        and args.burst_size >= 1 and args.burst_gap > 0
        and args.warmup >= 1 and args.monitor_interval > 0
        and args.max_sample_age > 0 and args.trial_timeout > 20
        and math.isfinite(args.batch_wait_ms) and args.batch_wait_ms >= 0
        and (args.max_trials is None or args.max_trials >= 1)
        and len(set(args.patterns)) == len(args.patterns)
        and len(set(args.configs)) == len(args.configs)
    ):
        parser.error("invalid T30 benchmark parameters")

    singleton_path = args.profile.resolve(strict=True)
    batch_path = args.batch_profile.resolve(strict=True)
    singleton, batch, means, capacity, installed = checked_profiles(
        singleton_path, batch_path)
    if not (ROOT / "inputs" / "test.jpg").is_file():
        raise FileNotFoundError("inputs/test.jpg is required for the fixed-input scheduler benchmark")

    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    run_dir.mkdir()
    singleton_copy = run_dir / "calibration_profile.json"
    batch_copy = run_dir / "batch_profile.json"
    shutil.copy2(singleton_path, singleton_copy)
    shutil.copy2(batch_path, batch_copy)
    manifests = create_manifests(
        run_dir, jobs=args.jobs, saturated_jobs=args.saturated_jobs,
        seed=args.seed, capacity=capacity, burst_size=args.burst_size,
        burst_gap_s=args.burst_gap)
    manifest_info = {}
    for name, path in manifests.items():
        manifest = WorkloadManifest.load(path)
        manifest_info[name] = {
            "path": str(path), "sha256": manifest.sha256, "jobs": len(manifest.items),
            "manifest_pattern": manifest.pattern,
        }

    selected_configs = (
        list(args.configs) if args.configs is not None else [
            item["name"] for item in CONFIGS
            if item["batch_size"] in (1, batch.batch_size)
        ]
    )
    selected_patterns = list(args.patterns)
    for name in selected_configs:
        requested_batch = CONFIG_BY_NAME[name]["batch_size"]
        if requested_batch > 1 and requested_batch != batch.batch_size:
            parser.error(
                f"{name} requires batch profile size {requested_batch}; "
                f"provided profile is size {batch.batch_size}"
            )
    total = len(selected_configs) * len(selected_patterns) * args.repeats
    plan = {
        "schema_version": 1,
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "jobs_per_poisson_and_burst_workload": args.jobs,
        "saturated_jobs": args.saturated_jobs,
        "repeats": args.repeats,
        "expected_trials": total,
        "patterns": selected_patterns,
        "milestone": (
            "T32" if any(CONFIG_BY_NAME[name].get("adaptive_wait", False)
                         for name in selected_configs) else "T30"
        ),
        "configs": selected_configs,
        "adaptive_wait_configs": [
            name for name in selected_configs
            if CONFIG_BY_NAME[name].get("adaptive_wait", False)
        ],
        "all_available_configs": [item["name"] for item in CONFIGS],
        "load_fractions": LOAD_FRACTIONS,
        "capacity_estimate_jobs_s": capacity,
        "singleton_service_means_s": means,
        "gpu_workers": batch.gpu_workers,
        "batch_size": batch.batch_size,
        "preprocess_workers": batch.preprocess_workers,
        "batch_wait_ms": args.batch_wait_ms,
        "burst_size": args.burst_size,
        "burst_gap_s": args.burst_gap,
        "warmup": args.warmup,
        "monitor_interval_s": args.monitor_interval,
        "max_sample_age_s": args.max_sample_age,
        "trial_timeout_s": args.trial_timeout,
        "gpu_telemetry": not args.no_gpu_telemetry,
        "singleton_profile_original": str(singleton_path),
        "batch_profile_original": str(batch_path),
        "singleton_profile_sha256": sha256(singleton_copy),
        "batch_profile_sha256": sha256(batch_copy),
        "batch_profile_hardware": batch.hardware,
        "packages": installed,
        "python": sys.version,
        "manifests": manifest_info,
        "trial_order": "deterministically shuffled by workload and repeat",
    }
    plan_path = run_dir / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    index_path = run_dir / "run_index.jsonl"
    rows: list[dict] = []
    interrupted = False
    print(f"T30 run directory: {run_dir}", flush=True)
    print(
        f"Plan: {total} trials = {len(selected_configs)} configs x "
        f"{len(selected_patterns)} workloads x {args.repeats} repeats",
        flush=True)
    print(f"Calibrated combined capacity estimate: {capacity:.2f} Jobs/s", flush=True)

    for repeat in range(1, args.repeats + 1):
        if interrupted:
            break
        for pattern in selected_patterns:
            if interrupted:
                break
            manifest_path = manifests[pattern]
            manifest = WorkloadManifest.load(manifest_path)
            order = [CONFIG_BY_NAME[name] for name in selected_configs]
            random.Random(f"{args.seed}-{pattern}-{repeat}").shuffle(order)
            for config_spec in order:
                if interrupted or (args.max_trials is not None and len(rows) >= args.max_trials):
                    interrupted = args.max_trials is None
                    break
                config_name = config_spec["name"]
                trial_dir = (
                    run_dir / "trials" / pattern / f"repeat-{repeat:02d}" / config_name)
                trial_dir.mkdir(parents=True)
                cmd = [
                    sys.executable, "-m", "edge_scheduler.main",
                    "--scheduler", config_spec["scheduler"],
                    "--manifest", str(manifest_path),
                    "--jobs", str(len(manifest.items)),
                    "--warmup", str(args.warmup),
                    "--monitor-interval", str(args.monitor_interval),
                    "--max-sample-age", str(args.max_sample_age),
                    "--timeout", str(args.trial_timeout - 10),
                    "--shutdown-timeout", str(args.trial_timeout - 10),
                    "--gpu-workers", str(batch.gpu_workers),
                    "--gpu-batch-size", str(config_spec["batch_size"]),
                    "--gpu-batch-wait-ms", str(args.batch_wait_ms),
                    "--gpu-preprocess-workers", str(config_spec["preprocess_workers"]),
                    "--output-dir", str(trial_dir),
                ]
                if config_spec.get("adaptive_wait", False):
                    cmd.append("--adaptive-gpu-batch-wait")
                if config_spec["scheduler"] == "resource-aware":
                    cmd += ["--service-profile", str(singleton_copy)]
                    if config_spec["batch_size"] > 1:
                        cmd += ["--batch-service-profile", str(batch_copy)]
                if args.no_gpu_telemetry:
                    cmd.append("--no-gpu-telemetry")

                started_at = datetime.now(timezone.utc)
                started_monotonic = time.monotonic()
                row = {
                    "pattern": pattern, "config": config_name, "scheduler": config_spec["scheduler"],
                    "repeat": repeat, "status": "failed", "manifest_sha256": manifest.sha256,
                }
                try:
                    proc = subprocess.run(
                        cmd, cwd=ROOT, capture_output=True, text=True,
                        timeout=args.trial_timeout,
                        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                    )
                    (trial_dir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
                    (trial_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")
                    summaries = list(trial_dir.glob("*/summary.json"))
                    if proc.returncode != 0 or len(summaries) != 1:
                        raise RuntimeError(
                            f"exit={proc.returncode}, summaries={len(summaries)}, "
                            f"stderr={proc.stderr[-500:]}")
                    result_dir = summaries[0].parent
                    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
                    config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
                    validated = validate_trial(
                        summary, config, manifest, result_dir, installed,
                        batch.gpu_workers, args.batch_wait_ms, config_spec)
                    row.update(validated)
                except KeyboardInterrupt:
                    row["error"] = "interrupted"
                    interrupted = True
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                finished_at = datetime.now(timezone.utc)
                row["started_at_utc"] = started_at.isoformat(timespec="milliseconds")
                row["finished_at_utc"] = finished_at.isoformat(timespec="milliseconds")
                row["elapsed_wall_s"] = round(time.monotonic() - started_monotonic, 3)
                rows.append(row)
                with index_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                if row["status"] == "passed":
                    message = (
                        f"throughput={row['throughput_jobs_s']:.2f} Jobs/s "
                        f"P95={row['latency_p95_ms']:.2f} ms "
                        f"CPU/GPU={row['cpu_assigned']}/{row['gpu_assigned']}")
                else:
                    message = row.get("error", "failed")[:160]
                print(
                    f"[{len(rows)}/{total}] {pattern}/{config_name}/r{repeat}: "
                    f"{row['status']} | {message}",
                    flush=True,
                )
            if args.max_trials is not None and len(rows) >= args.max_trials:
                break
        if args.max_trials is not None and len(rows) >= args.max_trials:
            break

    complete = (
        len(rows) == total
        and all(row.get("status") == "passed" for row in rows)
    )
    plan["status"] = "passed" if complete else "interrupted" if interrupted else "incomplete"
    plan["completed_trials"] = len(rows)
    plan["passed_trials"] = sum(row.get("status") == "passed" for row in rows)
    plan["failed_trials"] = sum(row.get("status") != "passed" for row in rows)
    plan["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(run_dir, plan, rows)
    print(f"T30 {plan['status'].upper()}: {run_dir / 'report.md'}", flush=True)
    return 0 if complete else 130 if interrupted else 1


if __name__ == "__main__":
    raise SystemExit(main())
