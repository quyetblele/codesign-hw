"""Capture Windows-host nvidia-smi performance events while a WSL workload runs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time


def parse_report(raw: str) -> dict:
    events = {}
    counters = {}
    in_events = False
    in_counters = False
    pstate = None
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped == "Clocks Event Reasons":
            in_events, in_counters = True, False
            continue
        if stripped == "Clocks Event Reasons Counters":
            in_events, in_counters = False, True
            continue
        if in_events:
            match = re.match(r"(.+?)\s*:\s*(Active|Not Active)$", stripped)
            if match:
                events[match.group(1).strip()] = match.group(2)
        if in_counters:
            match = re.match(r"(.+?)\s*:\s*([0-9]+)\s*us$", stripped)
            if match:
                counters[match.group(1).strip()] = int(match.group(2))
        if stripped.startswith("Performance State"):
            pstate = stripped.split(":", 1)[1].strip()
    return {"pstate": pstate, "current_events": events, "event_counters_us": counters}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=100)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nvidia-smi", type=Path,
                        default=Path("/mnt/c/Windows/System32/nvidia-smi.exe"))
    args = parser.parse_args()
    if args.duration <= 0 or args.interval <= 0 or not args.nvidia_smi.is_file():
        parser.error("duration/interval must be positive and Windows nvidia-smi.exe must exist")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    samples = []
    errors = []
    while time.monotonic() - started < args.duration:
        tick = time.monotonic()
        try:
            result = subprocess.run(
                [str(args.nvidia_smi), "-q", "-d", "PERFORMANCE"],
                capture_output=True, text=True, timeout=8, check=False,
            )
            if result.returncode:
                raise RuntimeError(f"nvidia-smi exit={result.returncode}: {result.stderr[-500:]}")
            parsed = parse_report(result.stdout)
            parsed["timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            parsed["capture_elapsed_s"] = time.monotonic() - started
            samples.append(parsed)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        delay = args.interval - (time.monotonic() - tick)
        if delay > 0:
            time.sleep(delay)
    payload = {
        "status": "passed" if samples and not errors else "partial" if samples else "failed",
        "duration_s": time.monotonic() - started,
        "interval_s": args.interval,
        "samples": len(samples),
        "errors": errors,
        "samples_data": samples,
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "samples_data"}, indent=2))
    if samples:
        print("current event counts:")
        for name in sorted({key for sample in samples for key in sample["current_events"]}):
            counts = {value: sum(sample["current_events"].get(name) == value for sample in samples)
                      for value in ("Active", "Not Active")}
            print(f"  {name}: {counts}")
    return 0 if samples else 1


if __name__ == "__main__":
    raise SystemExit(main())
