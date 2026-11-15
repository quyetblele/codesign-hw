"""T20: replay identical workloads across a deterministic multi-image dataset."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from uuid import uuid4

from edge_scheduler.artifacts import runtime_packages
from edge_scheduler.workload.generator import generate_workload
from edge_scheduler.workload.manifest import WorkloadItem, WorkloadManifest
from edge_scheduler.inference.model_registry import PROJECT_ROOT, repository_file
if __package__:
    from .t15_benchmark import (
        LOAD_FRACTIONS, MODELS, PATTERNS, POLICIES,
        aggregate, checked_profile, order_for, validate_trial,
    )
else:
    from t15_benchmark import (
        LOAD_FRACTIONS, MODELS, PATTERNS, POLICIES,
        aggregate, checked_profile, order_for, validate_trial,
    )

ROOT = PROJECT_ROOT.resolve()


def load_dataset_manifest(path: Path) -> tuple[dict, list[str], str]:
    path = path.resolve(strict=True)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    if not isinstance(data.get("dataset"), str) or not data["dataset"].strip():
        raise ValueError("dataset manifest must identify its source dataset")
    if not isinstance(data.get("split"), str) or not data["split"].strip():
        raise ValueError("dataset manifest must identify its source split")
    images = data.get("images")
    if not isinstance(images, list) or len(images) < 2:
        raise ValueError("dataset manifest must contain at least two images")
    refs = []
    labels = set()
    for record in images:
        ref = record.get("input_ref")
        if not isinstance(ref, str) or ref in refs:
            raise ValueError("dataset input references must be unique non-empty paths")
        image_path = repository_file(ROOT, ref)
        actual_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if actual_hash != record.get("sha256"):
            raise ValueError(f"image checksum mismatch: {ref}")
        from PIL import Image
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            if list(image.size) != [record.get("width"), record.get("height")]:
                raise ValueError(f"image dimensions mismatch: {ref}")
        refs.append(ref)
        labels.add(record.get("label_name"))
    if len(labels) != len(images):
        raise ValueError("expected one distinct label per sampled image")
    return data, refs, digest


def generate_multi_input_manifests(directory: Path, jobs: int, seed: int,
                                   capacity: float, burst_size: int,
                                   burst_gap: float, input_refs: list[str]) -> dict[str, Path]:
    if not input_refs or len(set(input_refs)) != len(input_refs):
        raise ValueError("input_refs must be a non-empty unique list")
    if jobs < len(input_refs):
        raise ValueError("jobs must be >= the number of selected images")
    target = directory / "manifests"
    target.mkdir()
    paths = {}
    for index, pattern in enumerate(PATTERNS):
        rate = capacity * LOAD_FRACTIONS[pattern] if pattern in LOAD_FRACTIONS else None
        base = generate_workload(
            count=jobs, models=MODELS, input_ref=input_refs[0],
            pattern=pattern, seed=seed + index, rate_jobs_s=rate,
            burst_size=burst_size, burst_gap_s=burst_gap,
        )
        # Keep input order deterministic and identical across every policy/repeat.
        import random
        ordered_refs = list(input_refs)
        random.Random(f"{seed}-{pattern}-t20-input-order").shuffle(ordered_refs)
        items = tuple(
            WorkloadItem(item.job_id, item.model_id,
                         ordered_refs[position % len(ordered_refs)],
                         item.arrival_offset_s)
            for position, item in enumerate(base.items)
        )
        manifest = WorkloadManifest(pattern, seed + index, items)
        path = target / (pattern + ".json")
        manifest.save(path)
        counts = Counter(item.input_ref for item in manifest.items)
        if set(counts) != set(input_refs):
            raise AssertionError(f"{pattern}: not all selected images are represented")
        paths[pattern] = path
    return paths


def write_t20_report(run: Path, plan: dict, rows: list[dict]) -> None:
    groups = aggregate(rows)
    (run / "aggregate.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
    expected = len(POLICIES) * len(PATTERNS) * plan["repeats"]
    passed = sum(row.get("status") == "passed" for row in rows)
    status = "PASS" if passed == expected else "INCOMPLETE"
    lines = [
        f"# {plan.get('experiment_id', 'T20')} — Multi-image scheduler benchmark",
        "",
        f"**Status:** {status} ({passed}/{expected} valid trials).",
        f"**Dataset:** {plan['dataset']} / {plan['split']}; {plan['image_count']} images, "
        f"{plan['distinct_labels']} distinct labels/categories.",
        f"**Jobs/run:** {plan['jobs']}; repeats: {plan['repeats']}; seed: {plan['seed']}.",
        f"**Dataset manifest SHA-256:** {plan['dataset_manifest_sha256']}.",
        "Every policy/repeat for a given pattern replays the exact same versioned multi-image manifest.",
        "",
        "| Workload | Policy | Valid repeats | Median throughput jobs/s | Median run P95 latency ms | P95 range ms | Median queue P95 ms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for group in groups:
        low, high = group["latency_p95_ms_min"], group["latency_p95_ms_max"]
        interval = "n/a" if low is None else f"{low:.2f}–{high:.2f}"
        def fmt(value):
            return "n/a" if value is None else f"{value:.2f}"
        lines.append(
            f"| {group['pattern']} | {group['policy']} | {group['repeats']} | "
            f"{fmt(group['throughput_jobs_s_median'])} | "
            f"{fmt(group['latency_p95_ms_median'])} | {interval} | "
            f"{fmt(group['queue_wait_p95_ms_median'])} |"
        )
    lines += [
        "",
        "## Dataset and interpretation",
        "",
        f"- License: {plan['license']}; see the included dataset card and source dataset page.",
        f"- This is a small, deterministic sample from {plan['dataset']} / {plan['split']}; it is not a full-dataset benchmark.",
        "- The models are the repository's existing ImageNet ONNX models; dataset-label accuracy is not evaluated.",
        "- This test measures scheduler/inference runtime with diverse source images. It is not a model-quality or generalization result.",
        "- Repeat-level medians are descriptive; this pilot is not a formal significance test.",
        "- CUDA operator tracing is disabled for timed trials to avoid profiling overhead.",
        "- Every trial must reconcile accepted/completed/terminal jobs and match the manifest SHA-256.",
        "",
        "## Reproduction",
        "",
        "Run from the project root:",
        "",
        "    PYTHONPATH=src:scripts .venv/bin/python scripts/t20_multimage_benchmark.py \\",
        "      --profile logs/profiling/latest.json --dataset-manifest data/external/oxford_iiit_pet_sample/manifest.json",
        "",
        "See plan.json, manifests/, run_index.jsonl and trials/ for raw evidence.",
    ]
    if plan.get("license_status_note"):
        lines.insert(lines.index("## Reproduction"), f"- License caveat: {plan['license_status_note']}")
    if plan.get("redistribution_status"):
        lines.insert(lines.index("## Reproduction"), f"- Redistribution: {plan['redistribution_status']}")
    lines[-3] = (
        f"      --experiment-id {plan.get('experiment_id', 'T20')} "
        f"--profile {plan['profile_original']} "
        f"--dataset-manifest {plan['dataset_manifest']}"
    )
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (run / "trials.csv").open("w", encoding="utf-8", newline="") as stream:
        import csv
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", choices=("T20", "T21"), default="T20")
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path,
                        default=ROOT / "data/external/oxford_iiit_pet_sample/manifest.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs" / "benchmark_t20")
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--burst-size", type=int, default=6)
    parser.add_argument("--burst-gap", type=float, default=0.12)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--monitor-interval", type=float, default=0.1)
    parser.add_argument("--trial-timeout", type=float, default=120)
    parser.add_argument("--no-gpu-telemetry", action="store_true")
    args = parser.parse_args(argv)
    if not (args.jobs >= 4 and args.jobs <= 50000 and args.repeats >= 1
            and args.repeats <= 20 and 0 <= args.seed < 2**64 - 4
            and args.burst_size >= 1 and args.burst_gap > 0
            and args.warmup >= 1 and args.monitor_interval > 0
            and args.trial_timeout > 10):
        parser.error("invalid benchmark parameters")

    dataset, input_refs, dataset_sha = load_dataset_manifest(args.dataset_manifest)
    _, service_means, capacity = checked_profile(args.profile.resolve(strict=True))
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    run.mkdir()
    profile_copy = run / "calibration_profile.json"
    shutil.copy2(args.profile.resolve(strict=True), profile_copy)
    manifests = generate_multi_input_manifests(
        run, args.jobs, args.seed, capacity, args.burst_size, args.burst_gap, input_refs)
    plan = {
        "status": "running", "experiment_id": args.experiment_id,
        "dataset": dataset["dataset"], "split": dataset["split"],
        "dataset_manifest": str(args.dataset_manifest.resolve()),
        "dataset_manifest_sha256": dataset_sha, "license": dataset.get("license"),
        "license_status_note": dataset.get("license_status_note"),
        "redistribution_status": dataset.get("redistribution_status"),
        "image_count": len(input_refs),
        "distinct_labels": len({record["label_name"] for record in dataset["images"]}),
        "input_refs": input_refs, "jobs": args.jobs, "repeats": args.repeats,
        "seed": args.seed, "burst_size": args.burst_size, "burst_gap_s": args.burst_gap,
        "capacity_jobs_s": capacity, "service_means_s": service_means,
        "rates": {pattern: capacity * fraction for pattern, fraction in LOAD_FRACTIONS.items()},
        "profile_original": str(args.profile.resolve()),
        "profile_sha256": hashlib.sha256(profile_copy.read_bytes()).hexdigest(),
        "packages": runtime_packages(), "python": sys.version,
        "policies": list(POLICIES), "patterns": list(PATTERNS),
        "warmup": args.warmup, "monitor_interval_s": args.monitor_interval,
        "trial_timeout_s": args.trial_timeout, "gpu_telemetry": not args.no_gpu_telemetry,
    }
    (run / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    index_file = run / "run_index.jsonl"
    rows = []
    total = len(POLICIES) * len(PATTERNS) * args.repeats
    print(f"{args.experiment_id} root: {run}", flush=True)
    print(f"Images={len(input_refs)}, jobs/trial={args.jobs}, trials={total}, capacity={capacity:.2f} jobs/s", flush=True)
    for repeat in range(1, args.repeats + 1):
        for pattern in PATTERNS:
            manifest_path = manifests[pattern]
            manifest = WorkloadManifest.load(manifest_path)
            for policy in order_for(args.seed, pattern, repeat):
                trial = run / "trials" / pattern / f"repeat-{repeat:02d}" / policy
                trial.mkdir(parents=True)
                command = [
                    sys.executable, "-m", "edge_scheduler.main",
                    "--scheduler", policy, "--manifest", str(manifest_path),
                    "--jobs", str(args.jobs), "--warmup", str(args.warmup),
                    "--monitor-interval", str(args.monitor_interval),
                    "--timeout", str(args.trial_timeout - 5),
                    "--shutdown-timeout", str(args.trial_timeout - 5),
                    "--output-dir", str(trial),
                ]
                if policy == "resource-aware":
                    command += ["--service-profile", str(profile_copy)]
                if args.no_gpu_telemetry:
                    command.append("--no-gpu-telemetry")
                row = {"pattern": pattern, "policy": policy, "repeat": repeat, "status": "failed"}
                started = datetime.now(timezone.utc)
                monotonic_start = time.monotonic()
                try:
                    proc = subprocess.run(
                        command, cwd=ROOT, capture_output=True, text=True,
                        timeout=args.trial_timeout,
                        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                    )
                    (trial / "stdout.log").write_text(proc.stdout, encoding="utf-8")
                    (trial / "stderr.log").write_text(proc.stderr, encoding="utf-8")
                    summary_paths = list(trial.glob("*/summary.json"))
                    if proc.returncode or len(summary_paths) != 1:
                        raise RuntimeError(
                            f"exit={proc.returncode}, summaries={len(summary_paths)}, "
                            f"stderr={proc.stderr[-500:]}"
                        )
                    result_path = summary_paths[0].parent
                    summary = json.loads(summary_paths[0].read_text())
                    config = json.loads((result_path / "config.json").read_text())
                    row = validate_trial(summary, config, manifest, policy, pattern, repeat, result_path)
                    row["distinct_images_used"] = len({item.input_ref for item in manifest.items})
                    row["input_refs"] = len(input_refs)
                except KeyboardInterrupt:
                    row["error"] = "interrupted"
                    raise
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                finished = datetime.now(timezone.utc)
                row["started_at_utc"] = started.isoformat(timespec="milliseconds")
                row["finished_at_utc"] = finished.isoformat(timespec="milliseconds")
                row["elapsed_wall_s"] = round((finished - started).total_seconds(), 3)
                row["elapsed_monotonic_s"] = round(time.monotonic() - monotonic_start, 3)
                rows.append(row)
                with index_file.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                suffix = (f" P95={row['latency_p95_ms']:.2f}ms"
                          if row["status"] == "passed" else f" error={row.get('error', '')[:140]}")
                print(f"[{len(rows)}/{total}] {pattern}/{policy}/r{repeat}: {row['status']}{suffix}", flush=True)
    plan["status"] = "passed" if len(rows) == total and all(x["status"] == "passed" for x in rows) else "incomplete"
    plan["completed_trials"] = len(rows)
    plan["passed_trials"] = sum(x["status"] == "passed" for x in rows)
    (run / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    write_t20_report(run, plan, rows)
    print(f"{args.experiment_id} {plan['status']}: {plan['passed_trials']}/{total}; report={run / 'report.md'}", flush=True)
    return 0 if plan["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
