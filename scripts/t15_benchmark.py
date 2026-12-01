"""T15/T16 benchmark: four policies, four workloads, reproducible manifests.

Run: PYTHONPATH=src .venv/bin/python scripts/t15_benchmark.py --profile PATH
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
from edge_scheduler.runtime.schedulers import ServiceTimeProfile
from edge_scheduler.workload.generator import generate_workload
from edge_scheduler.workload.manifest import WorkloadManifest

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("cpu-only", "gpu-only", "round-robin", "resource-aware")
PATTERNS = ("low", "medium", "high", "burst")
MODELS = ("mobilenetv2", "resnet50")
LOAD_FRACTIONS = {"low": 0.20, "medium": 0.65, "high": 1.50}


def checked_profile(
    path: Path, expected_cudnn_algo: str = CUDA_CUDNN_CONV_ALGO_SEARCH
) -> tuple[ServiceTimeProfile, dict, float]:
    profile = ServiceTimeProfile.from_file(path)
    if profile.cuda_tf32 is not False:
        raise ValueError("T15 requires TF32 disabled")
    if profile.cuda_cudnn_conv_algo_search != expected_cudnn_algo:
        raise ValueError("T11 cuDNN algorithm mismatch")
    installed = runtime_packages()
    if profile.packages is None or any(profile.packages.get(k) != v for k, v in installed.items()):
        raise ValueError("T11 packages differ from currently installed packages")
    means = {device: statistics.fmean(profile.estimate(model, device) for model in MODELS)
             for device in (Device.CPU, Device.GPU)}
    capacity = sum(1.0 / mean for mean in means.values())
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError("invalid capacity estimate")
    return profile, {device.value: val for device, val in means.items()}, capacity


def generate_manifests(directory: Path, jobs: int, seed: int, capacity: float,
                       burst_size: int, burst_gap: float) -> dict[str, Path]:
    target = directory / "manifests"
    target.mkdir()
    paths = {}
    for index, pattern in enumerate(PATTERNS):
        rate = capacity * LOAD_FRACTIONS[pattern] if pattern in LOAD_FRACTIONS else None
        workload = generate_workload(
            count=jobs, models=MODELS, input_ref="inputs/test.jpg",
            pattern=pattern, seed=seed+index, rate_jobs_s=rate,
            burst_size=burst_size, burst_gap_s=burst_gap,
        )
        path = target / (pattern + ".json")
        workload.save(path)
        paths[pattern] = path
    return paths


def order_for(seed: int, pattern: str, repeat: int) -> list[str]:
    policies = list(POLICIES)
    random.Random(f"{seed}-{pattern}-{repeat}").shuffle(policies)
    return policies


def validate_trial(summary: dict, config: dict, manifest: WorkloadManifest,
                   policy: str, pattern: str, repeat: int, path: Path,
                   expected_cudnn_algo: str = CUDA_CUDNN_CONV_ALGO_SEARCH) -> dict:
    jobs = summary.get("jobs", {})
    expected = len(manifest.items)
    if not (summary.get("status") == "passed"
            and jobs.get("accepted_jobs") == expected
            and jobs.get("completed_jobs") == expected
            and jobs.get("terminal_jobs") == expected
            and jobs.get("failed_jobs") == 0
            and jobs.get("reconciled") is True
            and summary.get("manifest_sha256") == manifest.sha256
            and summary.get("replay", {}).get("submitted_jobs") == expected):
        raise ValueError("job, replay, or manifest validation failed")
    devices = ["cpu"] if policy == "cpu-only" else ["gpu"] if policy == "gpu-only" else ["cpu", "gpu"]
    if (config.get("prepared_devices") != devices
            or config.get("cuda_tf32") is not False
            or config.get("cuda_cudnn_conv_algo_search") != expected_cudnn_algo
            or config.get("packages") != runtime_packages()):
        raise ValueError("environment, precision, or device configuration mismatch")
    if summary.get("logger", {}).get("dropped_samples") != 0:
        raise ValueError("resource samples dropped")
    latency = jobs["successful_job_metrics"]["latency_ms"]
    waiting = jobs["successful_job_metrics"]["total_wait_ms"]
    resources = summary.get("resources", {}).get("metrics", {})
    return {
        "pattern": pattern, "policy": policy, "repeat": repeat, "jobs": expected,
        "run_dir": str(path), "status": "passed", "manifest_sha256": manifest.sha256,
        "throughput_jobs_s": jobs["throughput_jobs_s"],
        "latency_mean_ms": latency["mean"],
        "latency_p50_ms": latency["p50"],
        "latency_p95_ms": latency["p95"],
        "latency_p99_ms": latency["p99"],
        "queue_wait_p95_ms": waiting["p95"],
        "scheduler_overhead_mean_ms": jobs["scheduler_overhead_ms"]["mean"],
        "cpu_assigned": jobs["devices"]["cpu"]["assigned"],
        "gpu_assigned": jobs["devices"]["gpu"]["assigned"],
        "replay_max_jitter_ms": summary["replay"]["max_jitter_ms"],
        "gpu_memory_observed_max_mb": resources.get("gpu_memory_used_mb", {}).get("observed_max"),
        "cpu_load_mean_pct": resources.get("cpu_load_pct", {}).get("mean"),
        "gpu_util_mean_pct": resources.get("gpu_utilization_pct", {}).get("mean"),
    }


def aggregate(rows: list[dict]) -> list[dict]:
    buckets = defaultdict(list)
    for r in rows:
        if r["status"] == "passed":
            buckets[(r["pattern"], r["policy"])].append(r)
    summary = []
    for pattern in PATTERNS:
        for policy in POLICIES:
            group = buckets[pattern, policy]
            entry = {"pattern": pattern, "policy": policy, "repeats": len(group)}
            for key in ("latency_p95_ms", "latency_p99_ms", "latency_mean_ms",
                        "queue_wait_p95_ms", "throughput_jobs_s",
                        "scheduler_overhead_mean_ms", "replay_max_jitter_ms"):
                vals = [float(r[key]) for r in group if r.get(key) is not None]
                entry[key+"_median"] = statistics.median(vals) if vals else None
                entry[key+"_min"] = min(vals) if vals else None
                entry[key+"_max"] = max(vals) if vals else None
            summary.append(entry)
    return summary


def write_report(path: Path, plan: dict, rows: list[dict]) -> None:
    groups = aggregate(rows)
    (path / "aggregate.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
    n = sum(r["status"] == "passed" for r in rows)
    goal = len(PATTERNS) * len(POLICIES) * plan["repeats"]
    ok = n == goal
    def f(x):
        return "n/a" if x is None else f"{x:.2f}"
    report = [
        "# T15/T16 four-scheduler benchmark",
        "",
        f"Status: {'PASS' if ok else 'INCOMPLETE'} ({n}/{goal} valid runs).",
        f"Jobs per run: {plan['jobs']}; repeats: {plan['repeats']}.",
        "The same versioned manifest and input are replayed for every policy of each workload.",
        f"Calibrated estimated combined capacity: {plan['capacity_jobs_s']:.2f} jobs/s (not achieved throughput).",
        f"Poisson rates: low {plan['rates']['low']:.2f}, medium {plan['rates']['medium']:.2f}, high {plan['rates']['high']:.2f} jobs/s.",
        f"Burst: {plan['burst_size']} jobs every {plan['burst_gap_s']} s.",
        "",
        "| Workload | Scheduler | Valid runs | Median throughput jobs/s | Median run-level P95 ms | P95 range ms | Median queue P95 ms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        low, high = g["latency_p95_ms_min"], g["latency_p95_ms_max"]
        interval = "n/a" if low is None else f"{low:.2f}–{high:.2f}"
        report.append(
            f"| {g['pattern']} | {g['policy']} | {g['repeats']} | "
            f"{f(g['throughput_jobs_s_median'])} | {f(g['latency_p95_ms_median'])} | "
            f"{interval} | {f(g['queue_wait_p95_ms_median'])} |"
        )
    report += [
        "",
        "## Scope and caveats",
        "",
        "These are repeat-level medians, not pooled job-level P95 or formal significance tests.",
        "CUDA operator tracing was disabled for timed runs to avoid trace overhead.",
        "All successfully validated runs must reconcile every accepted job and match the workload manifest.",
        "This is a scheduler-system workload using repeated example images, not an image-classification accuracy benchmark.",
        "GPU VRAM is whole-device sampling; observed maxima are not true high-water marks.",
        "The order of schedulers is deterministically varied per workload and repetition.",
        f"{plan['repeats']} repeats offer limited inference about statistical variance; no scheduler is assumed to win.",
        "",
        "## Reproducibility",
        "",
        f"Calibration profile SHA256: {plan['profile_sha256']}.",
        "See plan.json, calibration_profile.json, manifests/, run_index.jsonl, and trials/.",
    ]
    (path / "report.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for key, label, filename in (
            ("latency_p95_ms_median", "Median of run P95 latency (ms)", "latency_p95.png"),
            ("throughput_jobs_s_median", "Median achieved throughput (jobs/s)", "throughput.png"),
        ):
            fig, ax = plt.subplots(figsize=(10, 5))
            width = 0.18
            for j, policy in enumerate(POLICIES):
                vals = [next(g[key] for g in groups if g["pattern"] == pat and g["policy"] == policy)
                        for pat in PATTERNS]
                ax.bar([i+(j-1.5)*width for i in range(4)], [val or 0 for val in vals],
                       width, label=policy)
            ax.set_xticks(range(4), PATTERNS)
            ax.set_ylabel(label)
            ax.legend(fontsize=8)
            ax.set_title("T15: medians across run-level measurements")
            fig.tight_layout()
            fig.savefig(path / filename, dpi=160)
            plt.close(fig)
    except ImportError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs" / "benchmark")
    parser.add_argument("--jobs", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--burst-size", type=int, default=8)
    parser.add_argument("--burst-gap", type=float, default=0.12)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--monitor-interval", type=float, default=0.1)
    parser.add_argument("--trial-timeout", type=float, default=120)
    parser.add_argument("--no-gpu-telemetry", action="store_true")
    parser.add_argument(
        "--cudnn-conv-algo-search",
        choices=("EXHAUSTIVE", "HEURISTIC", "DEFAULT"),
        default=CUDA_CUDNN_CONV_ALGO_SEARCH,
    )
    parser.add_argument("--gpu-mem-limit-mb", type=int, default=None)
    parser.add_argument(
        "--cuda-arena-extend-strategy",
        choices=("kNextPowerOfTwo", "kSameAsRequested"),
        default=None,
    )
    args = parser.parse_args(argv)
    if not (args.jobs >= 4 and args.jobs % 2 == 0 and 1 <= args.repeats <= 20
            and 0 <= args.seed < 2**64 - 4 and args.burst_size >= 1 and args.burst_gap > 0
            and args.warmup >= 1 and args.monitor_interval > 0 and args.trial_timeout > 10
            and (args.gpu_mem_limit_mb is None or args.gpu_mem_limit_mb >= 1)):
        parser.error("invalid benchmark parameters")
    original = args.profile.resolve(strict=True)
    _, service_means, capacity = checked_profile(
        original, expected_cudnn_algo=args.cudnn_conv_algo_search
    )
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    run.mkdir()
    profile_copy = run / "calibration_profile.json"
    shutil.copy2(original, profile_copy)
    profile_sha = hashlib.sha256(profile_copy.read_bytes()).hexdigest()
    manifests = generate_manifests(run, args.jobs, args.seed, capacity, args.burst_size, args.burst_gap)
    plan = {
        "status": "running", "jobs": args.jobs, "repeats": args.repeats,
        "seed": args.seed, "burst_size": args.burst_size, "burst_gap_s": args.burst_gap,
        "capacity_jobs_s": capacity, "service_means_s": service_means,
        "rates": {p: capacity * fraction for p, fraction in LOAD_FRACTIONS.items()},
        "profile_original": str(original), "profile_sha256": profile_sha,
        "packages": runtime_packages(), "python": sys.version,
        "policies": list(POLICIES), "patterns": list(PATTERNS),
        "warmup": args.warmup, "monitor_interval_s": args.monitor_interval,
        "trial_timeout_s": args.trial_timeout, "gpu_telemetry": not args.no_gpu_telemetry,
        "cuda_cudnn_conv_algo_search": args.cudnn_conv_algo_search,
        "gpu_mem_limit_mb": args.gpu_mem_limit_mb,
        "cuda_arena_extend_strategy": args.cuda_arena_extend_strategy,
    }
    plan_file = run / "plan.json"
    plan_file.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    index_file = run / "run_index.jsonl"
    rows = []
    interrupted = False
    total = len(POLICIES) * len(PATTERNS) * args.repeats
    print(f"T15 root: {run}", flush=True)
    print(f"Estimated capacity={capacity:.2f} jobs/s; {total} trials", flush=True)
    for repeat in range(1, args.repeats+1):
        if interrupted:
            break
        for pattern in PATTERNS:
            if interrupted:
                break
            manifest_path = manifests[pattern]
            manifest = WorkloadManifest.load(manifest_path)
            for policy in order_for(args.seed, pattern, repeat):
                trial = run / "trials" / pattern / f"repeat-{repeat:02d}" / policy
                trial.mkdir(parents=True)
                cmd = [
                    sys.executable, "-m", "edge_scheduler.main",
                    "--scheduler", policy, "--manifest", str(manifest_path),
                    "--jobs", str(args.jobs), "--warmup", str(args.warmup),
                    "--monitor-interval", str(args.monitor_interval),
                    "--timeout", str(args.trial_timeout-5), "--shutdown-timeout",
                    str(args.trial_timeout-5), "--output-dir", str(trial),
                    "--cudnn-conv-algo-search", args.cudnn_conv_algo_search,
                ]
                if policy != "cpu-only":
                    if args.gpu_mem_limit_mb is not None:
                        cmd += ["--gpu-mem-limit-mb", str(args.gpu_mem_limit_mb)]
                    if args.cuda_arena_extend_strategy is not None:
                        cmd += ["--cuda-arena-extend-strategy", args.cuda_arena_extend_strategy]
                if policy == "resource-aware":
                    cmd += ["--service-profile", str(profile_copy)]
                if args.no_gpu_telemetry:
                    cmd.append("--no-gpu-telemetry")
                row = {"pattern": pattern, "repeat": repeat, "policy": policy, "status": "failed"}
                started_at = datetime.now(timezone.utc)
                started_monotonic = time.monotonic()
                try:
                    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                                          timeout=args.trial_timeout,
                                          env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
                    (trial / "stdout.log").write_text(proc.stdout, encoding="utf-8")
                    (trial / "stderr.log").write_text(proc.stderr, encoding="utf-8")
                    summary_paths = list(trial.glob("*/summary.json"))
                    if proc.returncode or len(summary_paths) != 1:
                        raise RuntimeError(f"exit={proc.returncode}, summaries={len(summary_paths)}, stderr={proc.stderr[-400:]}")
                    result_path = summary_paths[0].parent
                    summary = json.loads(summary_paths[0].read_text())
                    config = json.loads((result_path/"config.json").read_text())
                    row = validate_trial(
                        summary, config, manifest, policy, pattern, repeat, result_path,
                        expected_cudnn_algo=args.cudnn_conv_algo_search,
                    )
                except KeyboardInterrupt:
                    row["error"] = "interrupted"
                    interrupted = True
                except Exception as exc:
                    row["error"] = str(exc)
                finished_at = datetime.now(timezone.utc)
                row["started_at_utc"] = started_at.isoformat(timespec="milliseconds")
                row["finished_at_utc"] = finished_at.isoformat(timespec="milliseconds")
                row["started_unix_s"] = started_at.timestamp()
                row["started_monotonic_s"] = started_monotonic
                row["elapsed_wall_s"] = round((finished_at-started_at).total_seconds(), 3)
                rows.append(row)
                with index_file.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row)+"\n")
                    stream.flush()
                msg = (f" P95={row['latency_p95_ms']:.2f}ms" if row["status"]=="passed"
                       else f" error={row.get('error','')[:120]}")
                print(f"[{len(rows)}/{total}] {pattern}/{policy}/r{repeat}: {row['status']}{msg}", flush=True)
                if interrupted:
                    break
    plan["status"] = ("interrupted" if interrupted else "passed" if
                      len(rows)==total and all(r["status"]=="passed" for r in rows) else "failed")
    plan_file.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    write_report(run, plan, rows)
    print(f"{plan['status'].upper()}: {run / 'report.md'}", flush=True)
    return 0 if plan["status"] == "passed" else 130 if interrupted else 1


if __name__ == "__main__":
    raise SystemExit(main())
