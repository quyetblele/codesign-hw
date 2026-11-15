"""T18 sustained GPU-only stress audit with 100 ms NVML clock-event sampling."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

from t18_hardware_audit import NvmlSampler

ROOT = Path(__file__).resolve().parents[1]


def run_capture(command: list[str], path: Path) -> None:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    path.write_text(result.stdout + ("\n[stderr]\n" + result.stderr if result.stderr else ""),
                    encoding="utf-8")


def summarize(values: list[float]) -> dict:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "median": statistics.median(values) if values else None,
        "max": max(values) if values else None,
        "mean": statistics.fmean(values) if values else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2000)
    parser.add_argument("--model", choices=("mobilenetv2", "resnet50"), default="resnet50")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs" / "demo_t18_sustained")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--monitor-interval", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args(argv)
    if args.jobs < 100 or args.warmup < 1 or args.monitor_interval <= 0 or args.timeout <= 30:
        parser.error("invalid sustained test parameters")
    if shutil.which("nvidia-smi") is None:
        parser.error("nvidia-smi is required")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    hardware = output / "hardware"
    hardware.mkdir(exist_ok=True)
    run_capture(["nvidia-smi", "-q"], hardware / "nvidia_smi_before.txt")
    start_utc = datetime.now(timezone.utc)
    start_unix = start_utc.timestamp()
    start_monotonic = time.monotonic()
    sampler = NvmlSampler(interval_s=0.1)
    sampler.start()
    command = [
        sys.executable, "-m", "edge_scheduler.main",
        "--scheduler", "gpu-only",
        "--jobs", str(args.jobs),
        "--workload-pattern", "batch",
        "--models", args.model,
        "--input", "inputs/test.jpg",
        "--warmup", str(args.warmup),
        "--monitor-interval", str(args.monitor_interval),
        "--timeout", str(args.timeout),
        "--shutdown-timeout", str(args.timeout),
        "--require-gpu-metrics",
        "--output-dir", str(output),
    ]
    process = None
    try:
        process = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        )
        (hardware / "stdout.log").write_text(process.stdout, encoding="utf-8")
        (hardware / "stderr.log").write_text(process.stderr, encoding="utf-8")
    finally:
        sampler.close()
    end_utc = datetime.now(timezone.utc)
    run_capture(["nvidia-smi", "-q"], hardware / "nvidia_smi_after.txt")
    if process is None:
        raise RuntimeError("pipeline process did not start")
    match = re.search(r"^Pipeline run: (.+)$", process.stdout, re.MULTILINE)
    if not match:
        raise RuntimeError("pipeline run directory not found in stdout")
    run_dir = Path(match.group(1).strip()).resolve(strict=True)
    pipeline_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    resources = []
    with (run_dir / "resources.csv").open(encoding="utf-8", newline="") as stream:
        import csv
        resources = list(csv.DictReader(stream))
    active_times = []
    for row in resources:
        if row.get("phase") in {"workload", "drain"}:
            try:
                active_times.append(float(row["timestamp_s"]))
            except (KeyError, ValueError):
                pass
    active_start = active_end = None
    active_samples = []
    if active_times:
        offset = start_unix - start_monotonic
        active_start = datetime.fromtimestamp(offset + min(active_times), timezone.utc)
        active_end = datetime.fromtimestamp(offset + max(active_times), timezone.utc)
        active_samples = [
            sample for sample in sampler.samples
            if active_start <= datetime.fromisoformat(sample["timestamp_utc"]) <= active_end
        ]
    samples_path = hardware / "nvml_samples.jsonl"
    samples_path.write_text("".join(json.dumps(s) + "\n" for s in sampler.samples), encoding="utf-8")
    active_path = hardware / "nvml_active_samples.jsonl"
    active_path.write_text("".join(json.dumps(s) + "\n" for s in active_samples), encoding="utf-8")

    def vals(items, key):
        return [float(item[key]) for item in items if item.get(key) is not None]
    reasons = Counter(s.get("clock_event_reasons_hex", "unknown") for s in sampler.samples)
    active_reasons = Counter(s.get("clock_event_reasons_hex", "unknown") for s in active_samples)
    event_api_names = sorted({s.get("clock_event_api", "unknown") for s in sampler.samples})
    supported_event_masks = sorted({s.get("supported_clock_event_reasons_hex")
                                    for s in sampler.samples if s.get("supported_clock_event_reasons_hex")})
    nonzero = lambda counter: sum(count for reason, count in counter.items()
                                  if reason not in {"0x0", "0x0000000000000000"})
    summary = {
        "status": "passed" if process.returncode == 0 and pipeline_summary.get("status") == "passed" else "failed",
        "started_at_utc": start_utc.isoformat(),
        "finished_at_utc": end_utc.isoformat(),
        "wall_duration_s": (end_utc-start_utc).total_seconds(),
        "pipeline_run_dir": str(run_dir),
        "model": args.model,
        "jobs_requested": args.jobs,
        "accepted_jobs": pipeline_summary["jobs"]["accepted_jobs"],
        "completed_jobs": pipeline_summary["jobs"]["completed_jobs"],
        "failed_jobs": pipeline_summary["jobs"]["failed_jobs"],
        "reconciled": pipeline_summary["jobs"]["reconciled"],
        "throughput_jobs_s": pipeline_summary["jobs"]["throughput_jobs_s"],
        "latency_ms": pipeline_summary["jobs"]["successful_job_metrics"]["latency_ms"],
        "nvml_samples": len(sampler.samples),
        "active_nvml_samples": len(active_samples),
        "active_window_duration_s": (active_end-active_start).total_seconds() if active_start else None,
        "nvml_sampling_errors": sampler.errors,
        "temperature_c": summarize(vals(sampler.samples, "temperature_c")),
        "active_temperature_c": summarize(vals(active_samples, "temperature_c")),
        "power_w": summarize(vals(sampler.samples, "power_w")),
        "active_power_w": summarize(vals(active_samples, "power_w")),
        "gpu_util_pct": summarize(vals(sampler.samples, "gpu_util_pct")),
        "active_gpu_util_pct": summarize(vals(active_samples, "gpu_util_pct")),
        "graphics_clock_mhz": summarize(vals(sampler.samples, "graphics_clock_mhz")),
        "active_graphics_clock_mhz": summarize(vals(active_samples, "graphics_clock_mhz")),
        "enforced_power_limit_w": summarize(vals(sampler.samples, "enforced_power_limit_w")),
        "temperature_slowdown_threshold_c": sorted(set(vals(sampler.samples, "temperature_slowdown_threshold_c"))),
        "temperature_gpu_max_c": sorted(set(vals(sampler.samples, "temperature_gpu_max_c"))),
        "clock_event_reason_samples": dict(reasons),
        "active_clock_event_reason_samples": dict(active_reasons),
        "clock_event_api_names": event_api_names,
        "supported_clock_event_masks": supported_event_masks,
        "samples_with_any_clock_event_reason": nonzero(reasons),
        "active_samples_with_any_clock_event_reason": nonzero(active_reasons),
        "pipeline_exit_code": process.returncode,
    }
    (output / "t18_sustained_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# T18 — Sustained GPU-only audit",
        "",
        f"Status: **{summary['status'].upper()}**; model {args.model}; "
        f"{summary['completed_jobs']}/{summary['jobs_requested']} jobs completed.",
        f"Wall duration: {summary['wall_duration_s']:.2f} s; active workload/drain window: "
        f"{summary['active_window_duration_s']} s.",
        f"NVML samples: {summary['nvml_samples']} whole run; {summary['active_nvml_samples']} active phase.",
        f"Temperature: {summary['temperature_c']['min']}–{summary['temperature_c']['max']} °C; "
        f"active max {summary['active_temperature_c']['max']} °C.",
        f"Power: median {summary['power_w']['median']} W; max {summary['power_w']['max']} W.",
        f"Active GPU utilization: mean {summary['active_gpu_util_pct']['mean']}%; "
        f"max {summary['active_gpu_util_pct']['max']}%.",
        f"Active graphics clock: median {summary['active_graphics_clock_mhz']['median']} MHz.",
        f"GPU maximum temperature threshold: {summary['temperature_gpu_max_c']}; "
        f"software slowdown threshold: {summary['temperature_slowdown_threshold_c']}.",
        f"Samples with nonzero current clock-event mask: {summary['samples_with_any_clock_event_reason']}; "
        f"active-phase samples: {summary['active_samples_with_any_clock_event_reason']}.",
        f"Current event masks (whole run): {summary['clock_event_reason_samples']}.",
        f"Current event masks (active phase): {summary['active_clock_event_reason_samples']}.",
        f"Event API: {summary['clock_event_api_names']}; supported masks: {summary['supported_clock_event_masks']}.",
        "",
        "The current clock-event mask is sampled from NVML at 100 ms; zero means no currently active event reason at that sample. It does not prove the absence of brief events between samples.",
        "The run is GPU-only and intentionally sustained; it is not mixed-scheduler benchmark data and must not be combined with T15/T18 scheduling aggregates.",
        "",
        "Raw evidence: hardware/nvml_samples.jsonl, hardware/nvml_active_samples.jsonl, "
        "hardware/nvidia_smi_before.txt, hardware/nvidia_smi_after.txt, and pipeline run resources.csv.",
    ]
    (output / "t18_sustained_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "t18_sustained_report.md")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
