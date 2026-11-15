"""Merge T30's first three repeats with targeted repeats 4-5.

This combines independently executed, same-manifest high/burst runs without
rerunning or modifying the original 105-trial benchmark.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from t30_batch_aware_benchmark import (
    CONFIG_BY_NAME,
    aggregate,
    paired_comparisons,
    read_jsonl,
    write_csv,
)


def load_plan(root: Path) -> dict:
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    if plan.get("status") != "passed":
        raise ValueError(f"benchmark run is not passed: {root}")
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_run", type=Path)
    parser.add_argument("extension_run", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    base_root = args.base_run.resolve(strict=True)
    extension_root = args.extension_run.resolve(strict=True)
    base_plan = load_plan(base_root)
    extension_plan = load_plan(extension_root)
    patterns = ["high", "burst"]
    configs = base_plan["configs"]

    if base_plan["repeats"] != 3 or extension_plan["repeats"] != 2:
        raise ValueError("expected base repeats=3 and extension repeats=2")
    if extension_plan["patterns"] != patterns:
        raise ValueError("extension must contain exactly high and burst")
    if extension_plan["configs"] != configs:
        raise ValueError("base and extension configuration matrices differ")
    for key in (
        "singleton_profile_sha256", "batch_profile_sha256", "packages",
        "batch_wait_ms", "gpu_workers", "batch_size", "preprocess_workers",
    ):
        if base_plan.get(key) != extension_plan.get(key):
            raise ValueError(f"base and extension {key} mismatch")
    for pattern in patterns:
        if base_plan["manifests"][pattern]["sha256"] != extension_plan["manifests"][pattern]["sha256"]:
            raise ValueError(f"{pattern}: extension did not replay the original manifest")

    base_rows = [
        row for row in read_jsonl(base_root / "run_index.jsonl")
        if row.get("pattern") in patterns
    ]
    extension_rows = read_jsonl(extension_root / "run_index.jsonl")
    if len(base_rows) != 42 or len(extension_rows) != 28:
        raise ValueError(
            f"expected 42 base and 28 extension rows, got {len(base_rows)} and {len(extension_rows)}")
    merged = list(base_rows)
    for row in extension_rows:
        copied = dict(row)
        copied["repeat"] = int(copied["repeat"]) + 3
        copied["source_run"] = "extension"
        merged.append(copied)
    for row in base_rows:
        row["source_run"] = "base"

    expected_keys = {
        (pattern, config, repeat)
        for pattern in patterns for config in configs for repeat in range(1, 6)
    }
    actual_keys = {
        (row["pattern"], row["config"], row["repeat"]) for row in merged
    }
    if len(merged) != 70 or actual_keys != expected_keys:
        raise ValueError("merged repeat matrix is incomplete or contains duplicates")
    if any(row.get("status") != "passed" for row in merged):
        raise ValueError("one or more base/extension runs did not pass")

    output = (args.output.resolve() if args.output else base_root)
    output.mkdir(parents=True, exist_ok=True)
    groups = aggregate(merged, patterns, configs, repeats=5)
    comparisons = paired_comparisons(merged, patterns, configs)
    (output / "extended_high_burst_aggregate.json").write_text(
        json.dumps(groups, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "extended_high_burst_paired_comparisons.json").write_text(
        json.dumps(comparisons, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(output / "extended_high_burst_per_run.csv", merged)

    lines = [
        "# T30 extension — High and Burst at five repeats",
        "",
        "**Status:** PASS (70/70 valid paired runs across two workload classes).",
        "**Design:** 7 configurations × 2 workloads × 5 repeats.",
        f"**Base run:** {base_root}",
        f"**Extension run:** {extension_root}",
        "",
        "The first three repeats are reused from the original 105-trial benchmark. Two additional repeats use the same workload manifest SHA256, calibration profile hashes, runtime packages, GPU worker count, preprocessing configuration, precision and batch wait. Extension repeat 1/2 are mapped to combined repeat 4/5.",
        "",
        "## Five-repeat run-level medians",
        "",
        "| Workload | Configuration | Throughput Jobs/s | P50 ms | P95 ms | P99 ms | CPU/GPU assigned | GPU batched Jobs % |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    fmt = lambda value: "n/a" if value is None else f"{value:.2f}"
    for group in groups:
        lines.append(
            f"| {group['pattern']} | {group['config']} | "
            f"{fmt(group['throughput_jobs_s_median'])} | "
            f"{fmt(group['latency_p50_ms_median'])} | "
            f"{fmt(group['latency_p95_ms_median'])} | "
            f"{fmt(group['latency_p99_ms_median'])} | "
            f"{fmt(group['cpu_assigned_median'])}/{fmt(group['gpu_assigned_median'])} | "
            f"{fmt(group['gpu_batched_job_pct_median'])} |"
        )
    lines += [
        "",
        "## Paired comparisons",
        "",
        "Negative P95 change means lower tail latency for the candidate; positive throughput change means higher throughput. All comparisons use the same repeat index and same manifest.",
        "",
        "| Workload | Candidate vs baseline | Paired repeats | P95 change median (range) | P95 wins | Throughput change median |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in comparisons:
        p95 = item["p95_pct_change_median"]
        low, high = item["p95_pct_change_min"], item["p95_pct_change_max"]
        throughput = item["throughput_pct_change_median"]
        p95_text = "n/a" if p95 is None else f"{p95:+.1f}%"
        span = "n/a" if low is None else f"{low:+.1f}% to {high:+.1f}%"
        throughput_text = "n/a" if throughput is None else f"{throughput:+.1f}%"
        lines.append(
            f"| {item['pattern']} | {item['candidate']} vs {item['baseline']} | "
            f"{item['paired_repeats']} | {p95_text} ({span}) | "
            f"{item['p95_improved_repeats']}/{item['paired_repeats']} | {throughput_text} |"
        )
    lines += [
        "",
        "## Interpretation limits",
        "",
        "- These are medians of five run-level results and paired run-level changes, not pooled per-Job percentiles.",
        "- Five repeats improve stability assessment but do not by themselves establish formal statistical significance.",
        "- The fixed single-image input isolates scheduler/queueing behavior; multi-image generalization remains separate.",
        "- Use these results to decide whether batch size 1 or 8 should be selected by observed queue state and latency budget. Do not hard-code a winner for every workload.",
        "",
        "Reproducibility data: extended_high_burst_per_run.csv, extended_high_burst_aggregate.json and extended_high_burst_paired_comparisons.json.",
    ]
    report = output / "extended_high_burst_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"MERGE_PASS: 70 paired rows, 5 repeats, report={report}")
    print(json.dumps({
        "patterns": patterns, "configs": configs,
        "repeats": 5, "paired_rows": len(merged),
        "manifest_sha256": {
            pattern: base_plan["manifests"][pattern]["sha256"]
            for pattern in patterns
        },
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
