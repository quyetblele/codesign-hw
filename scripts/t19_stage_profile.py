"""T19: isolate image preprocessing, ONNX session.run and end-to-end inference latency."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time

from edge_scheduler.core.models import Device
from edge_scheduler.inference.model_registry import MODEL_REGISTRY, PROJECT_ROOT, repository_file
from edge_scheduler.inference.onnx_backend import OnnxBackend
from edge_scheduler.inference.preprocess import preprocess_image
from t18_hardware_audit import NvmlSampler


def distribution(values: list[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "mean_ms": None, "median_ms": None, "p95_ms": None, "p99_ms": None}
    def percentile(q: float) -> float:
        return ordered[min(len(ordered) - 1, max(0, int((len(ordered) * q + 0.999999) - 1)))]
    return {
        "count": len(ordered),
        "mean_ms": statistics.fmean(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "stdev_ms": statistics.pstdev(ordered) if len(ordered) > 1 else 0.0,
    }


def measure_device(device: Device, model: str, input_ref: str, runs: int, warmup: int) -> tuple[dict, list[dict]]:
    backend = OnnxBackend(device, root=PROJECT_ROOT, model_ids=(model,),
                          warmup_runs=warmup, intra_op_num_threads=2)
    rows = []
    try:
        backend.prepare()
        for _ in range(warmup):
            backend.infer(model, input_ref)
        image_path = repository_file(PROJECT_ROOT, input_ref)
        session = backend._sessions[model]
        input_name = backend._input_names[model]
        output_name = backend._output_names[model]
        backend._check_provider(session)
        preprocess_times, session_times, validation_times, e2e_times = [], [], [], []
        for index in range(runs):
            started = time.perf_counter_ns()
            tensor = preprocess_image(image_path)
            preprocessed = time.perf_counter_ns()
            output = session.run([output_name], {input_name: tensor})[0]
            inferred = time.perf_counter_ns()
            backend._validate_output(output)
            validated = time.perf_counter_ns()
            preprocess_ms = (preprocessed - started) / 1_000_000
            session_ms = (inferred - preprocessed) / 1_000_000
            validation_ms = (validated - inferred) / 1_000_000
            preprocess_times.append(preprocess_ms)
            session_times.append(session_ms)
            validation_times.append(validation_ms)
            rows.append({"device": device.value, "phase": "split", "iteration": index,
                         "preprocess_ms": preprocess_ms, "session_run_ms": session_ms,
                         "validation_ms": validation_ms, "end_to_end_ms": None})
        for index in range(runs):
            started = time.perf_counter_ns()
            backend.infer(model, input_ref)
            finished = time.perf_counter_ns()
            elapsed = (finished - started) / 1_000_000
            e2e_times.append(elapsed)
            rows.append({"device": device.value, "phase": "end_to_end", "iteration": index,
                         "preprocess_ms": None, "session_run_ms": None,
                         "validation_ms": None, "end_to_end_ms": elapsed})
        summary = {
            "device": device.value,
            "providers": backend.session_providers[model],
            "runs": runs,
            "preprocess": distribution(preprocess_times),
            "session_run": distribution(session_times),
            "output_validation": distribution(validation_times),
            "end_to_end": distribution(e2e_times),
        }
        return summary, rows
    finally:
        backend.close()


def profile_operators(model: str, input_ref: str, profile_runs: int, warmup: int, trace_dir: Path) -> dict:
    backend = OnnxBackend(Device.GPU, root=PROJECT_ROOT, model_ids=(model,),
                          warmup_runs=warmup, intra_op_num_threads=2,
                          profile_dir=trace_dir)
    try:
        backend.prepare()
        for _ in range(profile_runs):
            backend.infer(model, input_ref)
        paths = backend.profile_paths
    finally:
        backend.close()
    paths = backend.profile_paths
    trace_path = Path(paths[model])
    events = json.loads(trace_path.read_text(encoding="utf-8"))
    nodes = [event for event in events if event.get("cat") == "Node"]
    cuda_nodes = [event for event in nodes
                  if event.get("args", {}).get("provider") == "CUDAExecutionProvider"]
    cpu_nodes = [event for event in nodes
                 if event.get("args", {}).get("provider") == "CPUExecutionProvider"]
    op_durations = {}
    for event in cuda_nodes:
        op = event.get("args", {}).get("op_name", "unknown")
        op_durations.setdefault(op, []).append(float(event.get("dur", 0.0)))
    return {
        "trace_path": str(trace_path),
        "trace_events": len(events),
        "node_events": len(nodes),
        "cuda_provider_node_events": len(cuda_nodes),
        "cpu_provider_node_events": len(cpu_nodes),
        "kernel_category_events": sum(event.get("cat") == "Kernel" for event in events),
        "cuda_node_duration_us_by_op": {
            op: distribution(values) for op, values in sorted(op_durations.items())
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_REGISTRY), default="resnet50")
    parser.add_argument("--input", default="inputs/test.jpg")
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--profile-runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "logs" / "t19_stage_profile")
    args = parser.parse_args()
    if min(args.runs, args.profile_runs, args.warmup) < 1:
        parser.error("runs, profile-runs and warmup must be >= 1")
    repository_file(PROJECT_ROOT, args.input)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_dir / run_id
    output.mkdir(parents=True, exist_ok=False)
    (output / "traces").mkdir()
    results, rows = {}, []
    cpu_result, cpu_rows = measure_device(Device.CPU, args.model, args.input, args.runs, args.warmup)
    results[Device.CPU.value] = cpu_result
    rows.extend(cpu_rows)
    sampler = NvmlSampler(0.1)
    sampler.start()
    try:
        gpu_result, gpu_rows = measure_device(Device.GPU, args.model, args.input, args.runs, args.warmup)
        results[Device.GPU.value] = gpu_result
        rows.extend(gpu_rows)
        operator_profile = profile_operators(
            args.model, args.input, args.profile_runs, args.warmup, output / "traces")
    finally:
        sampler.close()
    with (output / "stage_measurements.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "device", "phase", "iteration", "preprocess_ms", "session_run_ms",
            "validation_ms", "end_to_end_ms"))
        writer.writeheader()
        writer.writerows(rows)
    (output / "nvml_samples.jsonl").write_text(
        "".join(json.dumps(sample) + "\n" for sample in sampler.samples), encoding="utf-8")
    summary = {
        "status": "passed" if not sampler.errors and results.get("gpu", {}).get("providers", [None])[0]
            == "CUDAExecutionProvider" else "failed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "input": args.input, "runs_per_device": args.runs,
        "profile_runs": args.profile_runs, "warmup": args.warmup,
        "devices": results, "gpu_operator_profile": operator_profile,
        "nvml_samples": len(sampler.samples), "nvml_errors": sampler.errors,
        "nvml_event_masks": {},
    }
    from collections import Counter
    summary["nvml_event_masks"] = dict(Counter(
        sample.get("clock_event_reasons_hex", "unknown") for sample in sampler.samples))
    (output / "t19_stage_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# T19 — Stage-level inference profile",
        "",
        f"Status: {summary['status']}; model {args.model}; {args.runs} measured runs/device.",
        "",
        "| Device | Preprocess median / P95 ms | session.run median / P95 ms | End-to-end median / P95 ms |",
        "|---|---:|---:|---:|",
    ]
    for device in ("cpu", "gpu"):
        item = results[device]
        lines.append(
            f"| {device} | {item['preprocess']['median_ms']:.3f} / {item['preprocess']['p95_ms']:.3f} | "
            f"{item['session_run']['median_ms']:.3f} / {item['session_run']['p95_ms']:.3f} | "
            f"{item['end_to_end']['median_ms']:.3f} / {item['end_to_end']['p95_ms']:.3f} |"
        )
    lines += [
        "",
        f"ORT trace: {operator_profile['trace_events']} events; "
        f"{operator_profile['cuda_provider_node_events']} CUDA-provider Node events; "
        f"{operator_profile['kernel_category_events']} Kernel-category events.",
        f"NVML samples: {summary['nvml_samples']}; current clock-event masks: {summary['nvml_event_masks']}.",
        "",
        "session.run includes ONNX Runtime dispatch, input/output transfers and execution; this test does not independently time H2D and D2H.",
        "ORT Node events identify provider/operator timing. A Kernel-category event is only available when the ONNX Runtime build supports CUDA profiling with CUPTI.",
        "Do not interpret the profiling trace as a zero-overhead latency benchmark; use stage_measurements.csv for the separately timed non-profiled pass.",
        "",
        "Artifacts: stage_measurements.csv, t19_stage_summary.json, nvml_samples.jsonl, traces/.",
    ]
    (output / "t19_stage_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "t19_stage_report.md")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
