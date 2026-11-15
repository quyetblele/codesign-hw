"""T18: repeat T15 with independent NVIDIA dmon telemetry and per-trial correlation.

This script observes hardware only. It never changes GPU clocks, power limits or fan settings.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
QUERY_FIELDS = (
    "name,uuid,driver_version,pstate,clocks.gr,clocks.mem,temperature.gpu,"
    "power.draw,power.limit,utilization.gpu,memory.used,memory.total,"
    "clocks_throttle_reasons.active"
)


def run_capture(command: list[str], target: Path) -> int:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    target.write_text(result.stdout + ("\n[stderr]\n" + result.stderr if result.stderr else ""),
                      encoding="utf-8")
    return result.returncode


def parse_number(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_dmon(path: Path) -> list[dict]:
    samples = []
    local_tz = datetime.now().astimezone().tzinfo
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 14 or not re.fullmatch(r"\d{8}", parts[0]):
            continue
        try:
            timestamp = datetime.strptime(parts[0] + " " + parts[1],
                                           "%Y%m%d %H:%M:%S").replace(tzinfo=local_tz)
        except ValueError:
            continue
        values = [parse_number(v) for v in parts[2:14]]
        samples.append({
            "timestamp_local": timestamp.isoformat(),
            "gpu_index": values[0],
            "power_w_raw": values[1],
            "temperature_c": values[2],
            "memory_temperature_c": values[3],
            "memory_clock_mhz": values[4],
            "graphics_clock_mhz": values[5],
            "sm_util_pct": values[6],
            "memory_util_pct": values[7],
            "encoder_util_pct": values[8],
            "decoder_util_pct": values[9],
            "jpeg_util_pct": values[10],
            "ofa_util_pct": values[11],
        })
    return samples


def summarize(values: list[float]) -> dict:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "median": statistics.median(values) if values else None,
        "max": max(values) if values else None,
        "mean": statistics.fmean(values) if values else None,
    }


class NvmlSampler:
    def __init__(self, interval_s: float = 0.1):
        import pynvml
        self.api = pynvml
        self.api.nvmlInit()
        self.handle = self.api.nvmlDeviceGetHandleByIndex(0)
        self.interval_s = interval_s
        self.stop_event = threading.Event()
        self.samples: list[dict] = []
        self.errors: list[str] = []
        self.thread = threading.Thread(target=self._loop, name="t18-nvml", daemon=True)

    def _read(self) -> dict:
        api, handle = self.api, self.handle
        util = api.nvmlDeviceGetUtilizationRates(handle)
        memory = api.nvmlDeviceGetMemoryInfo(handle)
        event_getter = getattr(api, "nvmlDeviceGetCurrentClocksEventReasons", None)
        legacy_getter = getattr(api, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
        event_api = "nvmlDeviceGetCurrentClocksEventReasons" if event_getter else "legacy_throttle_fallback"
        event_error = None
        try:
            event_mask = event_getter(handle) if event_getter else legacy_getter(handle)
        except Exception as exc:
            event_error = f"{type(exc).__name__}: {exc}"
            if legacy_getter is None:
                raise
            event_api = "legacy_throttle_fallback_after_event_error"
            event_mask = legacy_getter(handle)
        legacy_mask = legacy_getter(handle) if legacy_getter else None
        supported_getter = getattr(api, "nvmlDeviceGetSupportedClocksEventReasons", None)
        supported_mask = supported_getter(handle) if supported_getter else None
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "clock_event_reasons_hex": hex(event_mask) if event_mask is not None else None,
            "clock_event_api": event_api,
            "clock_event_api_error": event_error,
            "supported_clock_event_reasons_hex": hex(supported_mask) if supported_mask is not None else None,
            "legacy_clock_throttle_reasons_hex": hex(legacy_mask) if legacy_mask is not None else None,
            "clock_throttle_reasons_hex": hex(event_mask) if event_mask is not None else None,
            "temperature_c": api.nvmlDeviceGetTemperature(handle, api.NVML_TEMPERATURE_GPU),
            "power_w": api.nvmlDeviceGetPowerUsage(handle) / 1000.0,
            "graphics_clock_mhz": api.nvmlDeviceGetClockInfo(handle, api.NVML_CLOCK_GRAPHICS),
            "memory_clock_mhz": api.nvmlDeviceGetClockInfo(handle, api.NVML_CLOCK_MEM),
            "gpu_util_pct": util.gpu,
            "memory_util_pct": util.memory,
            "memory_used_mb": memory.used / 1_000_000.0,
            "memory_total_mb": memory.total / 1_000_000.0,
            "pstate": api.nvmlDeviceGetPerformanceState(handle),
            "enforced_power_limit_w": api.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0,
            "temperature_slowdown_threshold_c": api.nvmlDeviceGetTemperatureThreshold(
                handle, api.NVML_TEMPERATURE_THRESHOLD_SLOWDOWN),
            "temperature_gpu_max_c": api.nvmlDeviceGetTemperatureThreshold(
                handle, api.NVML_TEMPERATURE_THRESHOLD_GPU_MAX),
        }

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                self.samples.append(self._read())
            except Exception as exc:
                self.errors.append(f"{type(exc).__name__}: {exc}")
            elapsed = time.monotonic() - started
            self.stop_event.wait(max(0.0, self.interval_s - elapsed))

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5)
        self.api.nvmlShutdown()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs" / "benchmark")
    parser.add_argument("--jobs", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--burst-size", type=int, default=8)
    parser.add_argument("--burst-gap", type=float, default=0.12)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--monitor-interval", type=float, default=0.1)
    parser.add_argument("--trial-timeout", type=float, default=120)
    parser.add_argument("--dmon-interval", type=int, default=1)
    parser.add_argument("--no-gpu-telemetry", action="store_true")
    args = parser.parse_args(argv)
    if (args.jobs < 4 or args.jobs % 2 or not 1 <= args.repeats <= 20
            or args.burst_size < 1 or args.burst_gap <= 0 or args.warmup < 1
            or args.monitor_interval <= 0 or args.trial_timeout <= 10
            or args.dmon_interval < 1):
        parser.error("invalid benchmark parameters")
    if shutil.which("nvidia-smi") is None:
        parser.error("nvidia-smi is required for T18 hardware telemetry")
    if not args.profile.resolve(strict=True).is_file():
        parser.error("profile file not found")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    hardware = output / ".t18_hardware_capture"
    hardware.mkdir(exist_ok=True)
    before = datetime.now(timezone.utc)
    run_capture(["nvidia-smi", "-q"], hardware / "nvidia_smi_before.txt")
    query_cmd = ["nvidia-smi", f"--query-gpu={QUERY_FIELDS}", "--format=csv,noheader"]
    run_capture(query_cmd, hardware / "gpu_query_before.csv")
    for command, filename in (
        (["uname", "-a"], "uname.txt"),
        (["lscpu"], "lscpu.txt"),
        (["free", "-h"], "memory_before.txt"),
        ([sys.executable, "--version"], "python_version.txt"),
    ):
        run_capture(command, hardware / filename)

    nvml_sampler = None
    nvml_error = None
    try:
        nvml_sampler = NvmlSampler(interval_s=0.1)
        nvml_sampler.start()
    except Exception as exc:
        nvml_error = f"{type(exc).__name__}: {exc}"

    dmon_path = hardware / "gpu_dmon.txt"
    dmon_error = hardware / "gpu_dmon_stderr.txt"
    dmon_out = dmon_path.open("w", encoding="utf-8")
    dmon_err = dmon_error.open("w", encoding="utf-8")
    dmon = subprocess.Popen(
        ["nvidia-smi", "dmon", "-s", "pcu", "-d", str(args.dmon_interval), "-o", "DT"],
        stdout=dmon_out, stderr=dmon_err, text=True,
    )
    time.sleep(max(2, args.dmon_interval + 1))
    child_log = hardware / "t15_stdout.log"
    child_err = hardware / "t15_stderr.log"
    command = [
        sys.executable, str(ROOT / "scripts" / "t15_benchmark.py"),
        "--profile", str(args.profile.resolve()),
        "--output-dir", str(output),
        "--jobs", str(args.jobs), "--repeats", str(args.repeats),
        "--seed", str(args.seed), "--burst-size", str(args.burst_size),
        "--burst-gap", str(args.burst_gap), "--warmup", str(args.warmup),
        "--monitor-interval", str(args.monitor_interval),
        "--trial-timeout", str(args.trial_timeout),
    ]
    if args.no_gpu_telemetry:
        command.append("--no-gpu-telemetry")
    process_code = 1
    try:
        child = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                               env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        child_log.write_text(child.stdout, encoding="utf-8")
        child_err.write_text(child.stderr, encoding="utf-8")
        process_code = child.returncode
        print(child.stdout, end="", flush=True)
        if child.stderr:
            print(child.stderr, file=sys.stderr, flush=True)
    finally:
        if dmon.poll() is None:
            dmon.terminate()
            try:
                dmon.wait(timeout=5)
            except subprocess.TimeoutExpired:
                dmon.kill()
                dmon.wait(timeout=5)
        dmon_out.close()
        dmon_err.close()
        if nvml_sampler is not None:
            nvml_sampler.close()
    after = datetime.now(timezone.utc)
    run_capture(query_cmd, hardware / "gpu_query_after.csv")
    run_capture(["nvidia-smi", "-q"], hardware / "nvidia_smi_after.txt")
    if process_code != 0:
        print(f"T15 subprocess failed with exit code {process_code}", file=sys.stderr)
        return process_code

    match = re.search(r"^T15 root: (.+)$", child_log.read_text(encoding="utf-8"), re.MULTILINE)
    if not match:
        raise RuntimeError("could not locate T15 benchmark directory in child output")
    benchmark = Path(match.group(1).strip()).resolve(strict=True)
    index_path = benchmark / "run_index.jsonl"
    rows = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    samples = parse_dmon(dmon_path)
    nvml_samples = nvml_sampler.samples if nvml_sampler is not None else []
    local_tz = datetime.now().astimezone().tzinfo
    active_nvml_all = []
    for row in rows:
        start_utc = datetime.fromisoformat(row["started_at_utc"])
        finish_utc = datetime.fromisoformat(row["finished_at_utc"])
        start = start_utc.astimezone(local_tz)
        finish = finish_utc.astimezone(local_tz)
        selected = [sample for sample in samples
                    if start <= datetime.fromisoformat(sample["timestamp_local"]) <= finish]
        selected_nvml = [sample for sample in nvml_samples
                         if start_utc <= datetime.fromisoformat(sample["timestamp_utc"]) <= finish_utc]
        resource_path = Path(row["run_dir"]) / "resources.csv"
        active_monotonic = []
        with resource_path.open(encoding="utf-8", newline="") as resource_file:
            for resource_row in csv.DictReader(resource_file):
                if resource_row.get("phase") in {"workload", "drain"}:
                    try:
                        active_monotonic.append(float(resource_row["timestamp_s"]))
                    except (KeyError, TypeError, ValueError):
                        pass
        active_nvml = []
        active_window = None
        if active_monotonic:
            offset_s = float(row["started_unix_s"]) - float(row["started_monotonic_s"])
            active_start = datetime.fromtimestamp(offset_s + min(active_monotonic), timezone.utc)
            active_end = datetime.fromtimestamp(offset_s + max(active_monotonic), timezone.utc)
            active_window = {"start_utc": active_start.isoformat(),
                             "end_utc": active_end.isoformat(),
                             "duration_s": (active_end-active_start).total_seconds()}
            active_nvml = [sample for sample in nvml_samples
                           if active_start <= datetime.fromisoformat(sample["timestamp_utc"]) <= active_end]
        active_nvml_all.extend(active_nvml)
        def values_for(items, key):
            return [float(item[key]) for item in items if item.get(key) is not None]
        row["gpu_hardware_telemetry"] = {
            "samples": len(selected),
            "temperature_c_max": max(values_for(selected, "temperature_c"), default=None),
            "temperature_c_min": min(values_for(selected, "temperature_c"), default=None),
            "graphics_clock_mhz_median": statistics.median(values_for(selected, "graphics_clock_mhz"))
                if values_for(selected, "graphics_clock_mhz") else None,
            "memory_clock_mhz_median": statistics.median(values_for(selected, "memory_clock_mhz"))
                if values_for(selected, "memory_clock_mhz") else None,
            "sm_util_pct_mean": statistics.fmean(values_for(selected, "sm_util_pct"))
                if values_for(selected, "sm_util_pct") else None,
            "power_w_raw_max": max(values_for(selected, "power_w_raw"), default=None),
        }
        row["nvml_hardware_telemetry"] = {
            "samples": len(selected_nvml),
            "temperature_c_max": max(values_for(selected_nvml, "temperature_c"), default=None),
            "power_w_median": statistics.median(values_for(selected_nvml, "power_w"))
                if values_for(selected_nvml, "power_w") else None,
            "power_w_max": max(values_for(selected_nvml, "power_w"), default=None),
            "graphics_clock_mhz_median": statistics.median(values_for(selected_nvml, "graphics_clock_mhz"))
                if values_for(selected_nvml, "graphics_clock_mhz") else None,
            "gpu_util_pct_mean": statistics.fmean(values_for(selected_nvml, "gpu_util_pct"))
                if values_for(selected_nvml, "gpu_util_pct") else None,
            "gpu_util_pct_max": max(values_for(selected_nvml, "gpu_util_pct"), default=None),
            "memory_used_mb_max": max(values_for(selected_nvml, "memory_used_mb"), default=None),
        }
        row["active_workload_window"] = active_window
        row["nvml_active_telemetry"] = {
            "samples": len(active_nvml),
            "temperature_c_max": max(values_for(active_nvml, "temperature_c"), default=None),
            "power_w_median": statistics.median(values_for(active_nvml, "power_w"))
                if values_for(active_nvml, "power_w") else None,
            "power_w_max": max(values_for(active_nvml, "power_w"), default=None),
            "graphics_clock_mhz_median": statistics.median(values_for(active_nvml, "graphics_clock_mhz"))
                if values_for(active_nvml, "graphics_clock_mhz") else None,
            "gpu_util_pct_mean": statistics.fmean(values_for(active_nvml, "gpu_util_pct"))
                if values_for(active_nvml, "gpu_util_pct") else None,
            "gpu_util_pct_max": max(values_for(active_nvml, "gpu_util_pct"), default=None),
        }
    index_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                          encoding="utf-8")
    (benchmark / "hardware").mkdir(exist_ok=True)
    for item in hardware.iterdir():
        if item.is_file():
            shutil.copy2(item, benchmark / "hardware" / item.name)
    with (benchmark / "hardware" / "gpu_dmon_samples.jsonl").open("w", encoding="utf-8") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    nvml_path = benchmark / "hardware" / "nvml_samples.jsonl"
    with nvml_path.open("w", encoding="utf-8") as stream:
        for sample in nvml_samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")

    temperatures = [s["temperature_c"] for s in samples if s["temperature_c"] is not None]
    clocks = [s["graphics_clock_mhz"] for s in samples if s["graphics_clock_mhz"] is not None]
    powers = [s["power_w_raw"] for s in samples if s["power_w_raw"] is not None]
    high_power = [value for value in powers if value > 250]
    valid_dmon_powers = [value for value in powers if 0 <= value <= 250]
    per_run_samples = [r["gpu_hardware_telemetry"]["samples"] for r in rows]
    nvml_per_run = [r["nvml_hardware_telemetry"]["samples"] for r in rows]
    nvml_fields = {
        "temperature_c": "temperature_c",
        "power_w": "power_w",
        "graphics_clock_mhz": "graphics_clock_mhz",
        "gpu_util_pct": "gpu_util_pct",
        "memory_util_pct": "memory_util_pct",
        "memory_used_mb": "memory_used_mb",
    }
    nvml_summary = {}
    active_nvml_summary = {}
    for output_key, field in nvml_fields.items():
        values = [float(sample[field]) for sample in nvml_samples if sample.get(field) is not None]
        active_values = [float(sample[field]) for sample in active_nvml_all if sample.get(field) is not None]
        nvml_summary[output_key] = summarize(values)
        active_nvml_summary[output_key] = summarize(active_values)
    active_per_run = [r["nvml_active_telemetry"]["samples"] for r in rows]
    event_reason_counts = Counter(sample.get("clock_event_reasons_hex", "unknown")
                                   for sample in nvml_samples)
    active_event_reason_counts = Counter(sample.get("clock_event_reasons_hex", "unknown")
                                         for sample in active_nvml_all)
    event_api_names = sorted({sample.get("clock_event_api", "unknown") for sample in nvml_samples})
    supported_event_masks = sorted({sample.get("supported_clock_event_reasons_hex")
                                    for sample in nvml_samples if sample.get("supported_clock_event_reasons_hex")})
    summary = {
        "status": "passed" if process_code == 0 and rows and nvml_samples else "failed",
        "capture_started_utc": before.isoformat(),
        "capture_finished_utc": after.isoformat(),
        "benchmark_dir": str(benchmark),
        "dmon_interval_s": args.dmon_interval,
        "dmon_samples": len(samples),
        "runs": len(rows),
        "runs_with_at_least_two_dmon_samples": sum(value >= 2 for value in per_run_samples),
        "dmon_per_run_sample_count": summarize([float(v) for v in per_run_samples]),
        "nvml_interval_s": 0.1,
        "nvml_samples": len(nvml_samples),
        "runs_with_at_least_ten_nvml_samples": sum(value >= 10 for value in nvml_per_run),
        "nvml_per_run_sample_count": summarize([float(v) for v in nvml_per_run]),
        "nvml": nvml_summary,
        "nvml_active_samples": len(active_nvml_all),
        "runs_with_at_least_two_active_nvml_samples": sum(value >= 2 for value in active_per_run),
        "nvml_active_per_run_sample_count": summarize([float(v) for v in active_per_run]),
        "nvml_active": active_nvml_summary,
        "nvml_clock_event_reason_samples": dict(event_reason_counts),
        "nvml_active_clock_event_reason_samples": dict(active_event_reason_counts),
        "nvml_clock_event_api_names": event_api_names,
        "nvml_supported_clock_event_masks": supported_event_masks,
        "nvml_samples_with_nonzero_event_mask": sum(
            count for mask, count in event_reason_counts.items() if mask not in {"0x0", "0x0000000000000000"}),
        "nvml_active_samples_with_nonzero_event_mask": sum(
            count for mask, count in active_event_reason_counts.items() if mask not in {"0x0", "0x0000000000000000"}),
        "nvml_errors": nvml_sampler.errors if nvml_sampler is not None else [nvml_error],
        "gpu_temperature_c_dmon": summarize([float(v) for v in temperatures]),
        "gpu_graphics_clock_mhz_dmon": summarize([float(v) for v in clocks]),
        "gpu_power_w_dmon_valid_only": summarize([float(v) for v in valid_dmon_powers]),
        "dmon_power_samples_over_250_excluded": len(high_power),
        "gpu_sm_util_pct_dmon": summarize([float(s["sm_util_pct"]) for s in samples
                                           if s["sm_util_pct"] is not None]),
        "no_clock_or_power_settings_changed": True,
    }
    (benchmark / "hardware_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# T18 — GPU hardware stability audit",
        "",
        f"Status: **{summary['status'].upper()}**; {len(rows)} benchmark runs; {len(samples)} GPU telemetry samples.",
        f"Sampling: NVML 100 ms plus nvidia-smi dmon {args.dmon_interval} s. No GPU clock, power limit or fan setting was changed.",
        f"Whole-run NVML temperature: median {summary['nvml']['temperature_c']['median']} °C; max {summary['nvml']['temperature_c']['max']} °C.",
        f"Whole-run NVML power: median {summary['nvml']['power_w']['median']} W; max {summary['nvml']['power_w']['max']} W.",
        f"Active workload+drain NVML samples: {summary['nvml_active_samples']}; runs with >=2 active samples: {summary['runs_with_at_least_two_active_nvml_samples']}/{len(rows)}.",
        f"Active-phase GPU utilization: median {summary['nvml_active']['gpu_util_pct']['median']}%; max {summary['nvml_active']['gpu_util_pct']['max']}%.",
        f"Active-phase power: median {summary['nvml_active']['power_w']['median']} W; max {summary['nvml_active']['power_w']['max']} W.",
        f"dmon power outliers excluded from dmon power summary: {summary['dmon_power_samples_over_250_excluded']}.",
        f"NVML current clock-event masks (whole run): {summary['nvml_clock_event_reason_samples']}.",
        f"NVML current clock-event masks (active phase): {summary['nvml_active_clock_event_reason_samples']}.",
        f"NVML event API: {summary['nvml_clock_event_api_names']}; supported masks: {summary['nvml_supported_clock_event_masks']}.",
        "",
        "## Per-run active workload telemetry (NVML at 100 ms)",
        "",
        "| Workload | Scheduler | Repeat | Active samples | Active duration s | Max temp °C | Median power W | Mean GPU util % | Max GPU util % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        tel = row["nvml_active_telemetry"]
        def fmt(value):
            return "—" if value is None else f"{value:.1f}"
        lines.append(
            f"| {row['pattern']} | {row['policy']} | {row['repeat']} | {tel['samples']} | "
            f"{fmt((row.get('active_workload_window') or {}).get('duration_s'))} | "
            f"{fmt(tel['temperature_c_max'])} | {fmt(tel['power_w_median'])} | "
            f"{fmt(tel['gpu_util_pct_mean'])} | {fmt(tel['gpu_util_pct_max'])} |"
        )
    lines += [
        "",
        "## Interpretation limits",
        "",
        "- dmon samples are periodic and may miss short-lived peaks; fewer than two samples in a run are not enough to infer a within-run thermal trend.",
        "- GPU clocks float dynamically by design. This audit observes clocks; it does not lock them.",
        "- Temperature/clock correlation is descriptive, not proof of thermal throttling. Consult nvidia-smi -q before/after and throttle-reason fields.",
        "- NVML 100 ms samples are the primary source for GPU utilization, power and clocks. They are whole-device readings, not process-specific attribution.",
        "- The dmon power column is retained raw. Values above 250 are flagged as implausible and excluded from the dmon power summary; NVML power is reported separately.",
        "- dmon uses a 1 s interval and can miss short inference bursts. NVML samples at 100 ms provide better temporal coverage but can still miss very brief peaks.",
        "- Temperature/clock correlation is descriptive, not proof of thermal throttling. Consult nvidia-smi -q before/after and throttle-reason fields.",
        "- T18 repeats the benchmark on the same laptop/WSL stack; it does not establish cross-device generalization.",
        "- Input remains a repeated test image; no classification accuracy claim is made.",
        "",
        "Raw evidence: hardware/nvml_samples.jsonl, hardware/gpu_dmon.txt, hardware/gpu_dmon_samples.jsonl, hardware/nvidia_smi_before.txt, hardware/nvidia_smi_after.txt, hardware/gpu_query_before.csv, hardware/gpu_query_after.csv, and run_index.jsonl.",
    ]
    (benchmark / "t18_hardware_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"T18 hardware audit: {benchmark / 't18_hardware_audit.md'}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
