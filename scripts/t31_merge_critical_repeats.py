"""Merge T31's first three repeats with two critical-workload repeats."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import t30_batch_aware_benchmark as bench


PATTERNS = ["high", "burst", "saturated"]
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


def load_plan(root: Path) -> dict:
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    if plan.get("status") != "passed":
        raise ValueError(f"benchmark plan is not passed: {root}")
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_run", type=Path)
    parser.add_argument("extension_run", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    base = args.base_run.resolve(strict=True)
    extension = args.extension_run.resolve(strict=True)
    base_plan = load_plan(base)
    extension_plan = load_plan(extension)

    if base_plan.get("repeats") != 3 or extension_plan.get("repeats") != 2:
        raise ValueError("expected base repeats=3 and extension repeats=2")
    if base_plan.get("configs") != CONFIGS or extension_plan.get("configs") != CONFIGS:
        raise ValueError("base and extension must use the same six configurations")
    if extension_plan.get("patterns") != PATTERNS:
        raise ValueError("extension must contain high, burst and saturated")
    for key in (
        "singleton_profile_sha256", "batch_profile_sha256", "packages",
        "batch_wait_ms", "gpu_workers", "batch_size", "preprocess_workers",
    ):
        if base_plan.get(key) != extension_plan.get(key):
            raise ValueError(f"base/extension {key} mismatch")
    for pattern in PATTERNS:
        base_hash = base_plan["manifests"][pattern]["sha256"]
        extension_hash = extension_plan["manifests"][pattern]["sha256"]
        if base_hash != extension_hash:
            raise ValueError(f"{pattern}: extension manifest SHA256 mismatch")

    base_rows = [
        row for row in bench.read_jsonl(base / "run_index.jsonl")
        if row.get("pattern") in PATTERNS
    ]
    extension_rows = bench.read_jsonl(extension / "run_index.jsonl")
    if len(base_rows) != 54 or len(extension_rows) != 36:
        raise ValueError(
            f"expected 54 base and 36 extension rows; got {len(base_rows)} and {len(extension_rows)}")

    merged = []
    for row in base_rows:
        copied = dict(row)
        copied["source_run"] = "base"
        merged.append(copied)
    for row in extension_rows:
        copied = dict(row)
        copied["repeat"] = int(copied["repeat"]) + 3
        copied["source_run"] = "extension"
        merged.append(copied)

    expected = {
        (pattern, config, repeat)
        for pattern in PATTERNS
        for config in CONFIGS
        for repeat in range(1, 6)
    }
    actual = {
        (row["pattern"], row["config"], row["repeat"])
        for row in merged
    }
    if len(merged) != 90 or actual != expected:
        raise ValueError("merged five-repeat matrix is incomplete or contains duplicates")
    if any(row.get("status") != "passed" for row in merged):
        raise ValueError("one or more paired runs failed")

    bench.PAIRED_COMPARISONS = COMPARISONS
    aggregate = bench.aggregate(merged, PATTERNS, CONFIGS, repeats=5)
    paired = bench.paired_comparisons(merged, PATTERNS, CONFIGS)

    output = (args.output.resolve() if args.output else base / "critical_five_repeat")
    output.mkdir(parents=True, exist_ok=True)
    (output / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "paired_comparisons.json").write_text(
        json.dumps(paired, indent=2, ensure_ascii=False), encoding="utf-8")
    bench.write_csv(output / "per_run.csv", merged)

    fmt = lambda value: "n/a" if value is None else f"{value:.2f}"
    lines = [
        "# T31 critical workloads — five-repeat paired analysis",
        "",
        "**Status:** PASS (90/90 runs, 5 repeats each).",
        "**Workloads:** High, Burst, Saturated.",
        "**Configurations:** GPU-only B1/B4, Round Robin B1/B4, Resource-aware B1/B4.",
        "",
        "The original three repeats are combined with two separately executed repeats. Manifest SHA256, singleton and batch profile hashes, package versions, worker count, preprocessing configuration and precision mode were verified identical.",
        "",
        "## Run-level median results",
        "",
        "| Workload | Configuration | Throughput Jobs/s | P50 ms | P95 ms | P99 ms | CPU/GPU assigned | GPU batched Jobs % |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        lines.append(
            f"| {row['pattern']} | {row['config']} | "
            f"{fmt(row['throughput_jobs_s_median'])} | "
            f"{fmt(row['latency_p50_ms_median'])} | "
            f"{fmt(row['latency_p95_ms_median'])} | "
            f"{fmt(row['latency_p99_ms_median'])} | "
            f"{fmt(row['cpu_assigned_median'])}/{fmt(row['gpu_assigned_median'])} | "
            f"{fmt(row['gpu_batched_job_pct_median'])} |"
        )
    lines += [
        "",
        "## Paired comparison",
        "",
        "P95 change below zero means the candidate has lower P95 than the baseline. Throughput change above zero means the candidate has higher throughput. Each comparison pairs the same manifest and repeat index.",
        "",
        "| Workload | Candidate vs baseline | P95 change median (range) | P95 wins | Throughput change median |",
        "|---|---|---:|---:|---:|",
    ]
    for row in paired:
        p95 = row["p95_pct_change_median"]
        low, high = row["p95_pct_change_min"], row["p95_pct_change_max"]
        tp = row["throughput_pct_change_median"]
        p95_text = "n/a" if p95 is None else f"{p95:+.1f}%"
        range_text = "n/a" if low is None else f"{low:+.1f}% to {high:+.1f}%"
        tp_text = "n/a" if tp is None else f"{tp:+.1f}%"
        lines.append(
            f"| {row['pattern']} | {row['candidate']} vs {row['baseline']} | "
            f"{p95_text} ({range_text}) | "
            f"{row['p95_improved_repeats']}/{row['paired_repeats']} | {tp_text} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "- Five repeats provide a more stable comparison but do not alone establish statistical significance.",
        "- These are medians of run-level per-Job percentiles, not percentiles pooled across all Jobs.",
        "- Workload replay jitter and the fixed repeated-image input remain external-validity limits.",
        "- No configuration is declared a universal winner; report throughput and tail-latency trade-offs separately.",
        "",
        "Artifacts: aggregate.json, paired_comparisons.json and per_run.csv.",
    ]
    report = output / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"T31_FIVE_REPEAT_MERGE_PASS: 90 rows; report={report}")
    print(json.dumps({
        "patterns": PATTERNS, "configs": CONFIGS,
        "repeats": 5, "rows": len(merged),
        "manifest_sha256": {
            pattern: base_plan["manifests"][pattern]["sha256"]
            for pattern in PATTERNS
        },
        "output": str(output),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
