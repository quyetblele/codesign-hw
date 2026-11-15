"""Aggregate T18 repeated scheduler results and active-phase NVML telemetry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from t15_benchmark import PATTERNS, POLICIES
from t16_analyze import rows_from_run


def median(rows: list[dict], key: str):
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return statistics.median(values) if values else None


def cv_pct(rows: list[dict], key: str):
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    if len(values) < 2 or statistics.fmean(values) == 0:
        return None
    return statistics.pstdev(values) / statistics.fmean(values) * 100.0


def summarize(root: Path) -> tuple[dict, list[dict]]:
    plan, rows = rows_from_run(root)
    if not all("nvml_active_telemetry" in row for row in rows):
        raise ValueError("T18 active-phase NVML telemetry is missing")
    groups = {}
    for pattern in PATTERNS:
        for policy in POLICIES:
            group = [row for row in rows
                     if row["pattern"] == pattern and row["policy"] == policy]
            active_util = [r["nvml_active_telemetry"]["gpu_util_pct_mean"]
                           for r in group
                           if r["nvml_active_telemetry"]["gpu_util_pct_mean"] is not None]
            active_power = [r["nvml_active_telemetry"]["power_w_median"]
                            for r in group
                            if r["nvml_active_telemetry"]["power_w_median"] is not None]
            active_temp = [r["nvml_active_telemetry"]["temperature_c_max"]
                           for r in group
                           if r["nvml_active_telemetry"]["temperature_c_max"] is not None]
            active_samples = [r["nvml_active_telemetry"]["samples"] for r in group]
            groups[(pattern, policy)] = {
                "pattern": pattern, "policy": policy, "repeats": len(group),
                "latency_p95_ms_median": median(group, "latency_p95_ms"),
                "latency_p95_cv_pct": cv_pct(group, "latency_p95_ms"),
                "throughput_jobs_s_median": median(group, "throughput_jobs_s"),
                "throughput_cv_pct": cv_pct(group, "throughput_jobs_s"),
                "active_gpu_util_pct_median": statistics.median(active_util) if active_util else None,
                "active_gpu_util_pct_min": min(active_util) if active_util else None,
                "active_gpu_util_pct_max": max(active_util) if active_util else None,
                "active_power_w_median": statistics.median(active_power) if active_power else None,
                "active_temperature_c_max": max(active_temp) if active_temp else None,
                "active_nvml_samples_median": statistics.median(active_samples) if active_samples else 0,
                "active_runs_with_two_samples": sum(x >= 2 for x in active_samples),
            }
    return plan, list(groups.values())


def write_report(root: Path, plan: dict, groups: list[dict]) -> None:
    summary = json.loads((root / "hardware_summary.json").read_text(encoding="utf-8"))
    (root / "t18_grouped_summary.json").write_text(
        json.dumps(groups, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# T18 — Repeated benchmark and active-phase hardware summary",
        "",
        f"**Status:** T15 {plan['status']}; {len(groups)} workload/policy groups; "
        f"{plan['repeats']} repeats/group; {plan['jobs']} jobs/run.",
        f"**Hardware capture:** {summary['nvml_samples']} NVML samples at 100 ms; "
        f"{summary['dmon_samples']} dmon samples at {summary['dmon_interval_s']} s.",
        f"**Temperature across capture:** {summary['nvml']['temperature_c']['min']}–"
        f"{summary['nvml']['temperature_c']['max']} °C.",
        f"**Power across capture (NVML):** {summary['nvml']['power_w']['median']} W median, "
        f"{summary['nvml']['power_w']['max']} W maximum.",
        f"**Active-phase NVML coverage:** {summary['nvml_active_samples']} samples; "
        f"{summary['runs_with_at_least_two_active_nvml_samples']}/{summary['runs']} runs "
        "had at least two active-phase samples.",
        "",
        "P95 CV and throughput CV are descriptive population coefficients of variation "
        "across repeated runs; with five repeats they are stability indicators, not "
        "formal confidence intervals.",
        "",
        "| Workload | Scheduler | n | P95 median ms | P95 CV % | Throughput median jobs/s | Throughput CV % | Active GPU util median % (range) | Active power median W | Active max temp °C |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def f(value):
        return "—" if value is None else f"{value:.2f}"
    for row in groups:
        util_range = "—" if row["active_gpu_util_pct_min"] is None else (
            f"{row['active_gpu_util_pct_min']:.1f}–{row['active_gpu_util_pct_max']:.1f}"
        )
        lines.append(
            f"| {row['pattern']} | {row['policy']} | {row['repeats']} | "
            f"{f(row['latency_p95_ms_median'])} | {f(row['latency_p95_cv_pct'])} | "
            f"{f(row['throughput_jobs_s_median'])} | {f(row['throughput_cv_pct'])} | "
            f"{f(row['active_gpu_util_pct_median'])} ({util_range}) | "
            f"{f(row['active_power_w_median'])} | {f(row['active_temperature_c_max'])} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "- Compare scheduling latency and throughput only within the same workload and same manifest.",
        "- Active-phase telemetry is aligned to workload and drain rows in resources.csv; model preparation and warm-up are excluded.",
        "- NVML telemetry is whole-device and sampled at 100 ms. It does not attribute watts or utilization to an individual model/process.",
        "- A low utilization sample does not prove the GPU is idle between samples; short kernels can be missed.",
        "- Do not claim thermal throttling from temperature alone. Check clocks and throttle reasons in hardware/nvidia_smi_before.txt and hardware/nvidia_smi_after.txt.",
        "- No clock, power limit or fan setting was modified.",
        "- The input is a repeated sample image; this evaluates scheduling, not classification accuracy.",
        "",
        "## Raw evidence",
        "",
        "See run_index.jsonl, hardware/nvml_samples.jsonl, hardware/gpu_dmon.txt, "
        "hardware/nvidia_smi_before.txt, hardware/nvidia_smi_after.txt, and trials/.",
    ]
    (root / "t18_grouped_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for metric, ylabel, filename in (
            ("active_gpu_util_pct_median", "Active-phase GPU utilization (%)", "t18_active_gpu_util.png"),
            ("latency_p95_cv_pct", "P95 latency coefficient of variation (%)", "t18_latency_cv.png"),
        ):
            fig, ax = plt.subplots(figsize=(10, 5))
            width = 0.18
            for index, policy in enumerate(POLICIES):
                values = [next(r[metric] for r in groups
                               if r["pattern"] == pattern and r["policy"] == policy)
                          for pattern in PATTERNS]
                ax.bar([i + (index - 1.5) * width for i in range(len(PATTERNS))],
                       [value or 0 for value in values], width, label=policy)
            ax.set_xticks(range(len(PATTERNS)), PATTERNS)
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8)
            ax.set_title("T18: five-repeat scheduler and hardware audit")
            fig.tight_layout()
            fig.savefig(root / filename, dpi=160)
            plt.close(fig)
        nvml_path = root / "hardware" / "nvml_samples.jsonl"
        points = [json.loads(line) for line in nvml_path.read_text().splitlines() if line]
        if points:
            x = list(range(len(points)))
            y = [point["temperature_c"] for point in points]
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(x, y, linewidth=1)
            ax.set_xlabel("NVML sample index (100 ms nominal interval)")
            ax.set_ylabel("GPU temperature (°C)")
            ax.set_title("T18: GPU temperature over the complete benchmark")
            fig.tight_layout()
            fig.savefig(root / "t18_temperature_timeline.png", dpi=160)
            plt.close(fig)
    except ImportError:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_run", type=Path)
    args = parser.parse_args()
    root = args.benchmark_run.resolve(strict=True)
    plan, groups = summarize(root)
    write_report(root, plan, groups)
    print(f"T18 grouped report written to {root/'t18_grouped_report.md'}")


if __name__ == "__main__":
    main()
