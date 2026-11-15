"""T16 independent paired, repeat-aware interpretation of T15 raw results.

PYTHONPATH=src .venv/bin/python scripts/t16_analyze.py BENCHMARK_RUN_DIR
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

from t15_benchmark import PATTERNS, POLICIES


def rows_from_run(root: Path) -> tuple[dict, list[dict]]:
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "run_index.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    expected = len(PATTERNS) * len(POLICIES) * plan["repeats"]
    if len(rows) != expected or plan.get("status") != "passed":
        raise ValueError(f"benchmark incomplete: got {len(rows)}/{expected} runs")
    expected_keys = {(pattern, policy, rep) for pattern in PATTERNS for policy in POLICIES
                     for rep in range(1, plan["repeats"]+1)}
    observed_keys = {(r["pattern"], r["policy"], r["repeat"]) for r in rows}
    if expected_keys != observed_keys or any(r["status"] != "passed" for r in rows):
        raise ValueError("incomplete/duplicate or failing benchmark rows")
    digests = defaultdict(set)
    for r in rows:
        digests[r["pattern"]].add(r["manifest_sha256"])
    if any(len(set_of_digests) != 1 for set_of_digests in digests.values()):
        raise ValueError("manifest changed between scheduler runs")
    return plan, rows


def compare(rows: list[dict]) -> list[dict]:
    by_key = {(r["pattern"], r["policy"], r["repeat"]): r for r in rows}
    result = []
    for pattern in PATTERNS:
        reps = sorted({r["repeat"] for r in rows if r["pattern"] == pattern})
        for policy in POLICIES:
            if policy == "round-robin":
                continue
            deltas = []
            throughput_deltas = []
            for rep in reps:
                candidate = by_key[pattern, policy, rep]
                base = by_key[pattern, "round-robin", rep]
                ref = base["latency_p95_ms"]
                if ref <= 0:
                    raise ValueError("invalid baseline latency")
                deltas.append(100.0 * (candidate["latency_p95_ms"] / ref - 1.0))
                ref_throughput = base["throughput_jobs_s"]
                if ref_throughput <= 0:
                    raise ValueError("invalid baseline throughput")
                throughput_deltas.append(
                    100.0 * (candidate["throughput_jobs_s"] / ref_throughput - 1.0)
                )
            result.append({
                "pattern": pattern, "policy": policy,
                "paired_repeats": len(reps),
                "p95_pct_change_vs_round_robin_median": statistics.median(deltas),
                "p95_pct_change_min": min(deltas), "p95_pct_change_max": max(deltas),
                "p95_improved_repeats": sum(delta < 0 for delta in deltas),
                "throughput_pct_change_vs_round_robin_median": statistics.median(throughput_deltas),
            })
    return result


def write_analysis(root: Path, plan: dict, rows: list[dict]) -> None:
    comparisons = compare(rows)
    (root/"paired_comparisons.json").write_text(
        json.dumps(comparisons, indent=2, ensure_ascii=False), encoding="utf-8")
    max_jitter = max(float(row["replay_max_jitter_ms"]) for row in rows)
    lines = [
        "# T16: Paired benchmark interpretation",
        "",
        f"**Complete runs:** {len(rows)}. **Workload seed:** {plan['seed']}. "
        f"**Jobs per run:** {plan['jobs']}. **Repeats:** {plan['repeats']}.",
        f"**Maximum recorded replay jitter:** {max_jitter:.2f} ms across all runs.",
        "",
        "A negative P95 delta means lower latency than Round Robin under the same "
        "workload, repetition index and fixed manifest. A positive throughput delta "
        "means more completed jobs per second. The scheduler order varies, "
        "so comparisons are paired by workload/repeat but are not simultaneous.",
        "",
        "| Workload | Compared policy | Median P95 change vs RR | Per-run range | Repeats with lower P95 | Median throughput change vs RR |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for c in comparisons:
        lines.append(
            f"| {c['pattern']} | {c['policy']} | "
            f"{c['p95_pct_change_vs_round_robin_median']:+.1f}% | "
            f"{c['p95_pct_change_min']:+.1f}% to {c['p95_pct_change_max']:+.1f}% | "
            f"{c['p95_improved_repeats']}/{c['paired_repeats']} | "
            f"{c['throughput_pct_change_vs_round_robin_median']:+.1f}% |"
        )
    lines += [
        "", "## Limitations / acceptance",
        "",
        "- All policies must reconcile 100% of jobs; the runner enforces this before marking PASS.",
        f"- {plan['repeats']} repeated runs provide preliminary evidence only, not confidence intervals or a significance test.",
        "- Manifest input is one repeated sample image. This is a scheduling/queueing experiment, not a model accuracy benchmark.",
        "- Low, medium, high are rates chosen relative to a simple additive CPU+GPU calibrated capacity estimate. That estimate is not a guarantee of sustainable throughput.",
        "- Backend preparation is excluded from per-job latency and throughput by the pipeline timing contract.",
        "- Source logs contain full system resource samples and per-job events; the summaries do not establish exact kernel-level performance.",
        "- Whole-device GPU memory and sampled CPU utilization may include unrelated processes.",
        "",
        "## Sources for methodology",
        "",
        "- ONNX Runtime: Performance Tuning and Profiling Tools (official documentation).",
        "- NVIDIA TensorRT-RTX: Performance Benchmarking and Best Practices (official documentation).",
        "",
        "Raw results: run_index.jsonl; aggregate: aggregate.json; visual plots: latency_p95.png and throughput.png.",
    ]
    (root/"t16_analysis.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_run", type=Path)
    args = parser.parse_args()
    path = args.benchmark_run.resolve(strict=True)
    plan, rows = rows_from_run(path)
    write_analysis(path, plan, rows)
    print(f"T16 analysis written to {path/'t16_analysis.md'}")


if __name__ == "__main__":
    main()
