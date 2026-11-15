"""Merge T31 High workload across 3 + 2 + 5 independent repeats."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import t30_batch_aware_benchmark as bench


PATTERN = "high"
CONFIGS = [
    "gpu_only_b1", "gpu_only_b4",
    "round_robin_b1", "round_robin_b4",
    "resource_aware_b1", "resource_aware_b4",
]
COMPARISONS = (
    ("resource_aware_b1", "gpu_only_b1"),
    ("resource_aware_b1", "gpu_only_b4"),
    ("resource_aware_b1", "round_robin_b1"),
    ("resource_aware_b1", "round_robin_b4"),
    ("resource_aware_b4", "gpu_only_b4"),
    ("resource_aware_b4", "gpu_only_b1"),
    ("resource_aware_b4", "round_robin_b4"),
    ("resource_aware_b4", "resource_aware_b1"),
    ("gpu_only_b4", "gpu_only_b1"),
    ("gpu_only_b4", "round_robin_b4"),
    ("round_robin_b4", "round_robin_b1"),
)


def plan(root: Path) -> dict:
    result = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    if result.get("status") != "passed":
        raise ValueError(f"run is not passed: {root}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_run", type=Path)
    parser.add_argument("extension_two_repeat", type=Path)
    parser.add_argument("extension_five_repeat", type=Path)
    args = parser.parse_args()

    roots = [
        args.base_run.resolve(strict=True),
        args.extension_two_repeat.resolve(strict=True),
        args.extension_five_repeat.resolve(strict=True),
    ]
    plans = [plan(root) for root in roots]
    expected_repeats = [3, 2, 5]
    for root, data, repeats in zip(roots, plans, expected_repeats):
        if data.get("repeats") != repeats:
            raise ValueError(f"{root}: expected {repeats} repeats")
        if data.get("configs") != CONFIGS:
            raise ValueError(f"{root}: configuration matrix mismatch")
        if PATTERN not in data.get("patterns", []):
            raise ValueError(f"{root}: high workload is missing")
    for key in (
        "singleton_profile_sha256", "batch_profile_sha256", "packages",
        "batch_wait_ms", "gpu_workers", "batch_size", "preprocess_workers",
    ):
        values = [data.get(key) for data in plans]
        if not all(value == values[0] for value in values[1:]):
            raise ValueError(f"run sets have mismatched {key}")
    hashes = [data["manifests"][PATTERN]["sha256"] for data in plans]
    if len(set(hashes)) != 1:
        raise ValueError("High workload manifest SHA256 differs across run sets")

    merged = []
    for root, offset, expected_count in zip(roots, (0, 3, 5), (18, 12, 30)):
        rows = [
            row for row in bench.read_jsonl(root / "run_index.jsonl")
            if row.get("pattern") == PATTERN
        ]
        if len(rows) != expected_count:
            raise ValueError(f"{root}: expected {expected_count} rows, got {len(rows)}")
        for row in rows:
            copied = dict(row)
            copied["repeat"] = int(copied["repeat"]) + offset
            copied["source_run"] = root.name
            merged.append(copied)

    expected_keys = {
        (PATTERN, config, repeat)
        for config in CONFIGS for repeat in range(1, 11)
    }
    actual_keys = {
        (row["pattern"], row["config"], row["repeat"])
        for row in merged
    }
    if len(merged) != 60 or actual_keys != expected_keys:
        raise ValueError("ten-repeat matrix incomplete or duplicate")
    if any(row.get("status") != "passed" for row in merged):
        raise ValueError("one or more High trials failed")

    bench.PAIRED_COMPARISONS = COMPARISONS
    aggregate = bench.aggregate(merged, [PATTERN], CONFIGS, repeats=10)
    paired = bench.paired_comparisons(merged, [PATTERN], CONFIGS)
    output = roots[0] / "high_ten_repeat"
    output.mkdir(parents=True, exist_ok=True)
    (output / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2), encoding="utf-8")
    (output / "paired_comparisons.json").write_text(
        json.dumps(paired, indent=2), encoding="utf-8")
    bench.write_csv(output / "per_run.csv", merged)

    fmt = lambda value: "n/a" if value is None else f"{value:.2f}"
    lines = [
        "# T31 High workload — ten-repeat paired analysis",
        "",
        "**Status:** PASS (60/60 trials; 10 repeats for each of 6 configurations).",
        "**Workload:** High, identical manifest SHA256 across all ten repeats.",
        "",
        "The data combines the original three-repeat T31 run, the two-repeat critical extension and five additional repeats. Singleton/batch profile hashes, runtime package versions, GPU worker count, preprocessing configuration and precision were verified identical.",
        "",
        "## Ten-repeat run-level medians",
        "",
        "| Configuration | Throughput Jobs/s | P50 ms | P95 ms | P99 ms | GPU batched Jobs % | Replay jitter max ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        lines.append(
            f"| {row['config']} | {fmt(row['throughput_jobs_s_median'])} | "
            f"{fmt(row['latency_p50_ms_median'])} | "
            f"{fmt(row['latency_p95_ms_median'])} | "
            f"{fmt(row['latency_p99_ms_median'])} | "
            f"{fmt(row['gpu_batched_job_pct_median'])} | "
            f"{fmt(row['replay_max_jitter_ms_max'])} |"
        )
    lines += [
        "",
        "## Paired comparisons",
        "",
        "| Candidate vs baseline | P95 change median (range) | P95 wins | Throughput change median |",
        "|---|---:|---:|---:|",
    ]
    for row in paired:
        p95 = row["p95_pct_change_median"]
        low, high = row["p95_pct_change_min"], row["p95_pct_change_max"]
        tp = row["throughput_pct_change_median"]
        p95_text = "n/a" if p95 is None else f"{p95:+.1f}%"
        span = "n/a" if low is None else f"{low:+.1f}% to {high:+.1f}%"
        tp_text = "n/a" if tp is None else f"{tp:+.1f}%"
        lines.append(
            f"| {row['candidate']} vs {row['baseline']} | "
            f"{p95_text} ({span}) | {row['p95_improved_repeats']}/{row['paired_repeats']} | {tp_text} |"
        )
    lines += [
        "",
        "## Limits",
        "",
        "- Ten run-level repeats are more informative than three or five, but do not by themselves prove statistical significance.",
        "- Keep all runs, including high-jitter runs; do not remove outliers to favor a policy.",
        "- P95 is the median of each run's P95, not a pooled percentile across 480 Jobs.",
        "- Replay jitter remains a workload-driver limitation; no hard real-time guarantee is claimed.",
        "",
        "Artifacts: aggregate.json, paired_comparisons.json and per_run.csv.",
    ]
    report = output / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"T31_HIGH_TEN_REPEAT_PASS: 60 rows; report={report}")
    print(json.dumps({
        "repeats": 10, "rows": len(merged), "manifest_sha256": hashes[0],
        "output": str(output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
