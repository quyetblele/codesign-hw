"""Independent audit of a completed T30 benchmark run.

Run:
PYTHONPATH=src .venv/bin/python scripts/t30_audit.py logs/t30_benchmark/<run_id>
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import math

from edge_scheduler.inference.precision import CUDA_CUDNN_CONV_ALGO_SEARCH
from edge_scheduler.workload.manifest import WorkloadManifest
from t30_batch_aware_benchmark import CONFIG_BY_NAME, PATTERNS, CONFIGS


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def flatten_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from flatten_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from flatten_strings(item)


def audit(root: Path) -> dict:
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    index = read_jsonl(root / "run_index.jsonl")
    expected_configs = plan["configs"]
    patterns = plan["patterns"]
    repeats = int(plan["repeats"])
    expected_trials = len(expected_configs) * len(patterns) * repeats

    errors = []
    if plan.get("status") != "passed":
        errors.append(f"plan status is {plan.get('status')!r}")
    if len(index) != expected_trials:
        errors.append(f"run index contains {len(index)}/{expected_trials} rows")

    expected_keys = {
        (pattern, config, repeat)
        for pattern in patterns
        for config in expected_configs
        for repeat in range(1, repeats + 1)
    }
    observed_keys = [
        (row.get("pattern"), row.get("config"), row.get("repeat"))
        for row in index
    ]
    if len(set(observed_keys)) != len(observed_keys):
        errors.append("duplicate workload/config/repeat keys in run index")
    if set(observed_keys) != expected_keys:
        errors.append("run index keys do not cover the expected paired design")
    if any(row.get("status") != "passed" for row in index):
        errors.append("one or more run-index rows are not marked passed")

    manifest_digests = defaultdict(set)
    for row in index:
        manifest_digests[row.get("pattern")].add(row.get("manifest_sha256"))
    for pattern, digests in manifest_digests.items():
        if len(digests) != 1:
            errors.append(f"{pattern}: manifest SHA256 changed across paired trials")
        expected_digest = plan.get("manifests", {}).get(pattern, {}).get("sha256")
        if digests != {expected_digest}:
            errors.append(f"{pattern}: run-index SHA256 does not match plan manifest")

    singleton_copy = root / "calibration_profile.json"
    batch_copy = root / "batch_profile.json"
    if not singleton_copy.is_file() or not batch_copy.is_file():
        errors.append("calibration profile copies are missing")
    else:
        import hashlib
        if hashlib.sha256(singleton_copy.read_bytes()).hexdigest() != plan.get(
            "singleton_profile_sha256"
        ):
            errors.append("singleton calibration profile hash mismatch")
        if hashlib.sha256(batch_copy.read_bytes()).hexdigest() != plan.get(
            "batch_profile_sha256"
        ):
            errors.append("batch calibration profile hash mismatch")

    total_jobs = 0
    total_decisions = 0
    total_resource_samples = 0
    total_dropped_samples = 0
    total_adaptive_wait_decisions = 0
    batch_counts_by_config = defaultdict(Counter)
    assignment_counts_by_config = defaultdict(Counter)
    resource_status_counts = Counter()
    replay_jitters = []
    per_run_audit = []

    for row in index:
        pattern = row["pattern"]
        config_name = row["config"]
        repeat = row["repeat"]
        spec = CONFIG_BY_NAME[config_name]
        expected_jobs = int(plan["manifests"][pattern]["jobs"])
        run_dir = Path(row["run_dir"])
        if not run_dir.is_dir():
            errors.append(f"{pattern}/{config_name}/r{repeat}: run directory missing")
            continue

        summary_path = run_dir / "summary.json"
        config_path = run_dir / "config.json"
        jobs_path = run_dir / "jobs.csv"
        resources_path = run_dir / "resources.csv"
        if not all(path.is_file() for path in (summary_path, config_path, jobs_path, resources_path)):
            errors.append(f"{pattern}/{config_name}/r{repeat}: required artifact missing")
            continue

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        jobs = summary.get("jobs", {})
        if summary.get("status") != "passed":
            errors.append(f"{pattern}/{config_name}/r{repeat}: summary status not passed")
        for key, expected_value in (
            ("accepted_jobs", expected_jobs),
            ("completed_jobs", expected_jobs),
            ("terminal_jobs", expected_jobs),
            ("failed_jobs", 0),
            ("reconciled", True),
        ):
            if jobs.get(key) != expected_value:
                errors.append(
                    f"{pattern}/{config_name}/r{repeat}: jobs.{key}={jobs.get(key)!r}, "
                    f"expected {expected_value!r}"
                )
        if summary.get("manifest_sha256") != row.get("manifest_sha256"):
            errors.append(f"{pattern}/{config_name}/r{repeat}: summary manifest hash mismatch")
        if summary.get("replay", {}).get("submitted_jobs") != expected_jobs:
            errors.append(f"{pattern}/{config_name}/r{repeat}: replay submission count mismatch")
        if config.get("scheduler") != spec["scheduler"]:
            errors.append(f"{pattern}/{config_name}/r{repeat}: scheduler mismatch")
        if config.get("prepared_devices") != spec["devices"]:
            errors.append(f"{pattern}/{config_name}/r{repeat}: prepared devices mismatch")
        if config.get("adaptive_gpu_batch_wait", False) is not spec.get("adaptive_wait", False):
            errors.append(f"{pattern}/{config_name}/r{repeat}: adaptive batch-wait mode mismatch")
        if config.get("cuda_tf32") is not False:
            errors.append(f"{pattern}/{config_name}/r{repeat}: TF32 was enabled")
        if config.get("cuda_cudnn_conv_algo_search") != CUDA_CUDNN_CONV_ALGO_SEARCH:
            errors.append(f"{pattern}/{config_name}/r{repeat}: cuDNN algorithm mismatch")
        if config.get("packages") != plan["packages"]:
            errors.append(f"{pattern}/{config_name}/r{repeat}: package versions changed")
        if config.get("gpu_batch_size") != spec["batch_size"]:
            errors.append(f"{pattern}/{config_name}/r{repeat}: configured batch size mismatch")
        if config.get("gpu_preprocess_workers") != spec["preprocess_workers"]:
            errors.append(f"{pattern}/{config_name}/r{repeat}: preprocess worker mismatch")
        if config.get("gpu_workers") != plan["gpu_workers"]:
            errors.append(f"{pattern}/{config_name}/r{repeat}: GPU worker mismatch")
        if abs(float(config.get("gpu_batch_wait_ms", -1)) - plan["batch_wait_ms"]) > 1e-9:
            errors.append(f"{pattern}/{config_name}/r{repeat}: batch wait mismatch")

        dropped = summary.get("logger", {}).get("dropped_samples")
        if dropped != 0:
            errors.append(f"{pattern}/{config_name}/r{repeat}: dropped samples={dropped}")
        total_dropped_samples += int(dropped or 0)

        if spec.get("adaptive_wait", False):
            decision_path = run_dir / "batch_wait_decisions.jsonl"
            if not decision_path.is_file():
                errors.append(f"{pattern}/{config_name}/r{repeat}: adaptive wait decisions missing")
            else:
                wait_decisions = read_jsonl(decision_path)
                total_adaptive_wait_decisions += len(wait_decisions)
                if not wait_decisions:
                    errors.append(f"{pattern}/{config_name}/r{repeat}: no adaptive wait decisions")
                if summary.get("batch_wait_decisions") != len(wait_decisions):
                    errors.append(f"{pattern}/{config_name}/r{repeat}: adaptive wait decision count mismatch")
                for decision in wait_decisions:
                    if decision.get("actual_wait_ms") is None:
                        errors.append(f"{pattern}/{config_name}/r{repeat}: unfinished adaptive wait decision")
                    if decision.get("effective_batch_size") not in (1, spec["batch_size"]):
                        errors.append(f"{pattern}/{config_name}/r{repeat}: unsupported adaptive batch shape")
                    if decision.get("collected_jobs") not in range(1, spec["batch_size"] + 1):
                        errors.append(f"{pattern}/{config_name}/r{repeat}: invalid collected job count")
                    if decision.get("selected_wait_budget_ms", float("inf")) > plan["batch_wait_ms"] + 1e-6:
                        errors.append(f"{pattern}/{config_name}/r{repeat}: adaptive wait exceeded cap")

        with jobs_path.open(newline="", encoding="utf-8") as stream:
            job_rows = list(csv.DictReader(stream))
        if len(job_rows) != expected_jobs:
            errors.append(f"{pattern}/{config_name}/r{repeat}: jobs.csv row count mismatch")
        job_ids = [item.get("job_id") for item in job_rows]
        if len(set(job_ids)) != expected_jobs or any(not item for item in job_ids):
            errors.append(f"{pattern}/{config_name}/r{repeat}: duplicate/missing job IDs")

        assignments = Counter(item.get("device") for item in job_rows)
        if set(assignments) - {"cpu", "gpu"}:
            errors.append(f"{pattern}/{config_name}/r{repeat}: unknown device assignment")
        if config_name == "cpu_only" and assignments.get("cpu", 0) != expected_jobs:
            errors.append(f"{pattern}/{config_name}/r{repeat}: CPU-only assignment mismatch")
        if config_name.startswith("gpu_only") and assignments.get("gpu", 0) != expected_jobs:
            errors.append(f"{pattern}/{config_name}/r{repeat}: GPU-only assignment mismatch")

        actual_batches = Counter()
        for item in job_rows:
            try:
                batch_size = int(item.get("batch_size") or 1)
            except (TypeError, ValueError):
                batch_size = -1
            if batch_size < 1 or batch_size > spec["batch_size"]:
                errors.append(f"{pattern}/{config_name}/r{repeat}: invalid actual batch size")
            if spec["batch_size"] == 1 and batch_size != 1:
                errors.append(f"{pattern}/{config_name}/r{repeat}: batch-1 run used larger batch")
            actual_batches[str(batch_size)] += 1
        batch_stats = jobs.get("batch_size_distribution", {})
        actual_batch_total = sum(
            int(item.get("batch_size") or 1) for item in job_rows
        )
        if batch_stats.get("count") != expected_jobs:
            errors.append(f"{pattern}/{config_name}/r{repeat}: batch-size statistics count mismatch")
        if not math.isclose(float(batch_stats.get("total", -1)), actual_batch_total,
                            rel_tol=0.0, abs_tol=1e-9):
            errors.append(f"{pattern}/{config_name}/r{repeat}: batch-size statistics total mismatch")
        if not math.isclose(float(batch_stats.get("mean", -1)),
                            actual_batch_total / expected_jobs,
                            rel_tol=0.0, abs_tol=1e-9):
            errors.append(f"{pattern}/{config_name}/r{repeat}: batch-size statistics mean mismatch")
        batch_counts_by_config[config_name].update(actual_batches)
        assignment_counts_by_config[config_name].update(assignments)

        decisions_count = 0
        if spec["scheduler"] == "resource-aware":
            decisions = read_jsonl(run_dir / "scheduler_decisions.jsonl")
            decisions_count = len(decisions)
            total_decisions += decisions_count
            if decisions_count != expected_jobs:
                errors.append(f"{pattern}/{config_name}/r{repeat}: scheduler decision count mismatch")
            actual_by_job = {item["job_id"]: item["device"] for item in job_rows}
            decision_by_job = {item.get("job_id"): item for item in decisions}
            if len(decision_by_job) != expected_jobs or set(decision_by_job) != set(actual_by_job):
                errors.append(f"{pattern}/{config_name}/r{repeat}: decision IDs mismatch")
            else:
                if any(
                    decision.get("selected_device") != actual_by_job[job_id]
                    for job_id, decision in decision_by_job.items()
                ):
                    errors.append(f"{pattern}/{config_name}/r{repeat}: decision/device mismatch")

        resource_rows = []
        with resources_path.open(newline="", encoding="utf-8") as stream:
            resource_rows = list(csv.DictReader(stream))
        sample_count = summary.get("resources", {}).get("samples")
        if sample_count != len(resource_rows):
            errors.append(f"{pattern}/{config_name}/r{repeat}: resource sample count mismatch")
        if not resource_rows:
            errors.append(f"{pattern}/{config_name}/r{repeat}: no resource samples")
        total_resource_samples += len(resource_rows)

        if "gpu" in spec["devices"]:
            memory = summary.get("resources", {}).get("metrics", {}).get(
                "gpu_memory_used_mb", {}
            ).get("observed_max")
            if memory is None:
                errors.append(f"{pattern}/{config_name}/r{repeat}: missing VRAM telemetry")
            provider_strings = list(flatten_strings(summary.get("session_providers", {})))
            provider_strings += list(flatten_strings(summary.get("batch_session_providers", {})))
            if "CUDAExecutionProvider" not in provider_strings:
                errors.append(f"{pattern}/{config_name}/r{repeat}: CUDA provider not recorded")

        jitter = summary.get("replay", {}).get("max_jitter_ms")
        if isinstance(jitter, (int, float)) and math.isfinite(jitter):
            replay_jitters.append(float(jitter))
        total_jobs += expected_jobs
        per_run_audit.append({
            "pattern": pattern, "config": config_name, "repeat": repeat,
            "jobs": expected_jobs, "resource_samples": len(resource_rows),
            "scheduler_decisions": decisions_count,
            "batch_distribution": dict(actual_batches),
            "assignments": dict(assignments),
        })

    expected_total_jobs = sum(
        int(plan["manifests"][pattern]["jobs"])
        * len(expected_configs) * repeats
        for pattern in patterns
    )
    expected_decisions = sum(
        int(plan["manifests"][pattern]["jobs"]) * repeats
        for pattern in patterns
    ) * sum(1 for name in expected_configs
            if CONFIG_BY_NAME[name]["scheduler"] == "resource-aware")

    if total_jobs != expected_total_jobs:
        errors.append(f"total audited Jobs {total_jobs}/{expected_total_jobs}")
    if total_decisions != expected_decisions:
        errors.append(f"total scheduler decisions {total_decisions}/{expected_decisions}")

    result = {
        "status": "passed" if not errors else "failed",
        "run_directory": str(root),
        "expected_trials": expected_trials,
        "audited_trials": len(per_run_audit),
        "passed_trials": sum(row.get("status") == "passed" for row in index),
        "failed_trials": sum(row.get("status") != "passed" for row in index),
        "expected_total_jobs": expected_total_jobs,
        "audited_total_jobs": total_jobs,
        "expected_resource_aware_decisions": expected_decisions,
        "audited_resource_aware_decisions": total_decisions,
        "total_resource_samples": total_resource_samples,
        "total_dropped_samples": total_dropped_samples,
        "total_adaptive_wait_decisions": total_adaptive_wait_decisions,
        "max_replay_jitter_ms": max(replay_jitters) if replay_jitters else None,
        "batch_size_distribution_by_config": {
            key: dict(value) for key, value in batch_counts_by_config.items()
        },
        "device_assignments_by_config": {
            key: dict(value) for key, value in assignment_counts_by_config.items()
        },
        "errors": errors,
        "per_run": per_run_audit,
    }
    (root / "audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# T30 independent audit",
        "",
        f"**Status:** {result['status'].upper()}",
        f"- Trials: {result['audited_trials']}/{result['expected_trials']}",
        f"- Jobs: {result['audited_total_jobs']}/{result['expected_total_jobs']}",
        f"- Resource-aware decisions: {result['audited_resource_aware_decisions']}/{result['expected_resource_aware_decisions']}",
        f"- Resource samples: {result['total_resource_samples']}",
        f"- Dropped samples: {result['total_dropped_samples']}",
        f"- Adaptive wait decisions: {result['total_adaptive_wait_decisions']}",
        f"- Maximum replay jitter: {result['max_replay_jitter_ms']:.3f} ms" if result["max_replay_jitter_ms"] is not None else "- Maximum replay jitter: n/a",
        "",
        "## Checks",
        "",
        "- Run index coverage and uniqueness",
        "- Same manifest SHA256 for every scheduler within each workload/repeat",
        "- Profile-copy hashes, precision and runtime package consistency",
        "- Per-run Job lifecycle, device assignment and actual batch-size distribution",
        "- Resource logger drops and resource sample counts",
        "- Resource-aware decision-to-device assignment reconciliation",
        "- CUDA provider and VRAM telemetry for GPU-enabled configurations",
        "",
    ]
    if errors:
        lines += ["## Errors", ""] + [f"- {item}" for item in errors]
    else:
        lines.append("All independent audit checks passed.")
    (root / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_run", type=Path)
    args = parser.parse_args()
    root = args.benchmark_run.resolve(strict=True)
    result = audit(root)
    print(json.dumps({key: value for key, value in result.items() if key != "per_run"},
                     indent=2, ensure_ascii=False))
    print(f"Audit report: {root / 'audit.md'}")
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
