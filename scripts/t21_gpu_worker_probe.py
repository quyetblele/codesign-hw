"""Diagnostic: compare one vs two independent GPU sessions with one thread per session."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import random
import statistics
import threading
import time

import numpy as np

from edge_scheduler.core.models import Device
from edge_scheduler.inference.model_registry import MODEL_REGISTRY, PROJECT_ROOT
from edge_scheduler.inference.onnx_backend import OnnxBackend
from edge_scheduler.inference.precision import CUDA_CUDNN_CONV_ALGO_SEARCH
if __package__:
    from .t20_multimage_benchmark import load_dataset_manifest
else:
    from t20_multimage_benchmark import load_dataset_manifest


def partition_indices(count: int, workers: int) -> list[list[int]]:
    if type(count) is not int or count < 1 or type(workers) is not int or not 1 <= workers <= count:
        raise ValueError("require count >= workers >= 1")
    partitions = [list(range(worker, count, workers)) for worker in range(workers)]
    flattened = [index for part in partitions for index in part]
    if sorted(flattened) != list(range(count)):
        raise AssertionError("worker partition lost or duplicated an index")
    return partitions


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty timing sample")
    position = (len(ordered) - 1) * q
    lower = int(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[min(lower + 1, len(ordered) - 1)] * fraction


def timing_stats(values: list[float]) -> dict:
    return {
        "count": len(values),
        "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "p95_ms": percentile(values, 0.95),
        "p99_ms": percentile(values, 0.99),
    }


def gpu_memory_snapshot() -> dict | None:
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return {"used_bytes": int(info.used), "free_bytes": int(info.free),
                    "total_bytes": int(info.total)}
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def run_mode(model: str, worker_count: int, sequence: list[str],
             reference_outputs: dict[str, np.ndarray], warmup: int) -> dict:
    partitions = partition_indices(len(sequence), worker_count)
    ready = threading.Barrier(worker_count + 1)
    start_event = threading.Event()

    def worker(worker_index: int) -> list[dict]:
        backend = OnnxBackend(
            Device.GPU, root=PROJECT_ROOT, model_ids=(model,),
            warmup_runs=warmup, intra_op_num_threads=2, use_tf32=False,
            cudnn_conv_algo_search=CUDA_CUDNN_CONV_ALGO_SEARCH,
        )
        rows = []
        try:
            backend.prepare()
            indices = partitions[worker_index]
            for index in indices[:warmup]:
                backend.infer(model, sequence[index])
            ready.wait(timeout=120)
            if not start_event.wait(timeout=30):
                raise TimeoutError("measurement start signal was not received")
            for index in indices:
                ref = sequence[index]
                started = time.perf_counter_ns()
                output = backend.infer(model, ref)
                elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
                matches = bool(np.allclose(
                    output, reference_outputs[ref], atol=1e-5, rtol=1e-5))
                rows.append({
                    "job_index": index, "worker_index": worker_index,
                    "input_ref": ref, "elapsed_ms": elapsed,
                    "output_matches": matches,
                })
            return rows
        except BaseException:
            try:
                ready.abort()
            except Exception:
                pass
            raise
        finally:
            backend.close()

    started = time.perf_counter_ns()
    with ThreadPoolExecutor(max_workers=worker_count,
                            thread_name_prefix="t21-gpu-session") as executor:
        futures = [executor.submit(worker, index) for index in range(worker_count)]
        ready.wait(timeout=120)
        memory_after_prepare = gpu_memory_snapshot()
        started = time.perf_counter_ns()
        start_event.set()
        rows = []
        for future in futures:
            rows.extend(future.result())
    wall_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    rows.sort(key=lambda row: row["job_index"])
    if len(rows) != len(sequence) or len({row["job_index"] for row in rows}) != len(sequence):
        raise AssertionError("not every Job was executed exactly once")
    if not all(row["output_matches"] for row in rows):
        raise AssertionError("one or more outputs differ from the single-session reference")
    latencies = [row["elapsed_ms"] for row in rows]
    return {
        "workers": worker_count,
        "sessions": worker_count,
        "jobs": len(sequence),
        "wall_ms": wall_ms,
        "throughput_jobs_s": len(sequence) / (wall_ms / 1000.0),
        "job_latency": timing_stats(latencies),
        "gpu_memory_after_prepare": memory_after_prepare,
        "outputs_match_reference": True,
        "job_rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path,
                        default=PROJECT_ROOT / "data/external/caltech101_sample/manifest.json")
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_REGISTRY),
                        default=["resnet50"])
    parser.add_argument("--repeats-per-image", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "logs" / "benchmark_t21" / "gpu_worker_probe")
    args = parser.parse_args()
    if (not 1 <= args.repeats_per_image <= 20 or not 1 <= args.repeats <= 20
            or not 1 <= args.warmup <= 100 or len(set(args.models)) != len(args.models)):
        parser.error("invalid repeats, warmup or duplicate model")

    dataset, refs, dataset_sha = load_dataset_manifest(args.dataset_manifest)
    sequence = []
    for _ in range(args.repeats_per_image):
        sequence.extend(refs)
    results, csv_rows = {}, []
    for model in args.models:
        print(f"GPU session probe: {model}", flush=True)
        # Reference outputs are computed before each measured configuration.
        reference_backend = OnnxBackend(
            Device.GPU, root=PROJECT_ROOT, model_ids=(model,),
            warmup_runs=args.warmup, intra_op_num_threads=2, use_tf32=False,
            cudnn_conv_algo_search=CUDA_CUDNN_CONV_ALGO_SEARCH,
        )
        reference_backend.prepare()
        try:
            reference_outputs = {ref: reference_backend.infer(model, ref) for ref in refs}
        finally:
            reference_backend.close()

        repeat_results = []
        for repeat in range(args.repeats):
            ordered = list(sequence)
            random.Random(f"{args.seed}-{model}-{repeat}").shuffle(ordered)
            mode_order = [1, 2]
            random.Random(f"{args.seed}-{model}-{repeat}-modes").shuffle(mode_order)
            for worker_count in mode_order:
                print(f"  repeat {repeat + 1}/{args.repeats}, workers={worker_count}", flush=True)
                result = run_mode(model, worker_count, ordered, reference_outputs, args.warmup)
                result["repeat"] = repeat + 1
                repeat_results.append(result)
                for row in result["job_rows"]:
                    csv_rows.append({
                        "model": model, "repeat": repeat + 1,
                        "workers": worker_count, **row,
                    })
                print(f"    {result['throughput_jobs_s']:.2f} jobs/s; "
                      f"P95={result['job_latency']['p95_ms']:.2f} ms; "
                      f"VRAM={result['gpu_memory_after_prepare']}", flush=True)

        by_workers = {}
        for worker_count in (1, 2):
            subset = [x for x in repeat_results if x["workers"] == worker_count]
            by_workers[str(worker_count)] = {
                "throughput_jobs_s_by_repeat": [x["throughput_jobs_s"] for x in subset],
                "throughput_jobs_s_median": statistics.median(
                    x["throughput_jobs_s"] for x in subset),
                "job_p95_ms_by_repeat": [x["job_latency"]["p95_ms"] for x in subset],
                "job_p95_ms_median": statistics.median(
                    x["job_latency"]["p95_ms"] for x in subset),
                "gpu_memory_after_prepare": [x["gpu_memory_after_prepare"] for x in subset],
            }
        by_workers["2"]["throughput_speedup_vs_one"] = (
            by_workers["2"]["throughput_jobs_s_median"]
            / by_workers["1"]["throughput_jobs_s_median"]
        )
        results[model] = {"workers": by_workers, "repeats": repeat_results}

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run.mkdir(exist_ok=False)
    payload = {
        "status": "passed", "dataset": dataset["dataset"], "split": dataset["split"],
        "dataset_manifest_sha256": dataset_sha, "unique_images": len(refs),
        "jobs_per_repeat": len(sequence), "repeats": args.repeats,
        "models": results,
        "scope": [
            "Each worker creates, prepares, uses and closes its own OnnxBackend instance/session.",
            "No InferenceSession is shared concurrently between worker threads.",
            "This is an isolated backend concurrency probe, not a production Controller benchmark.",
            "Both modes use the same shuffled image sequence per repeat and verify outputs against a single-session reference.",
            "Session creation and warm-up are excluded from timed wall time; GPU memory after prepare is recorded separately.",
            "GPU clocks/power policy are not modified; results are host- and power-state-specific.",
        ],
    }
    (run / "t21_gpu_worker_probe.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with (run / "measurements.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "model", "repeat", "workers", "job_index", "worker_index",
            "input_ref", "elapsed_ms", "output_matches"))
        writer.writeheader()
        writer.writerows(csv_rows)
    lines = [
        "# T21 — Independent GPU session worker probe",
        "",
        "**Status:** PASS. Diagnostic only; no production Controller/backend code changed.",
        "",
        "| Model | GPU sessions/workers | Median throughput jobs/s | Median per-job P95 ms | Throughput speedup vs 1 worker |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, record in results.items():
        one, two = record["workers"]["1"], record["workers"]["2"]
        lines.append(
            f"| {model} | 1 | {one['throughput_jobs_s_median']:.2f} | "
            f"{one['job_p95_ms_median']:.2f} | 1.00× |"
        )
        lines.append(
            f"| {model} | 2 | {two['throughput_jobs_s_median']:.2f} | "
            f"{two['job_p95_ms_median']:.2f} | {two['throughput_speedup_vs_one']:.2f}× |"
        )
    lines += ["", "## Scope and limitations", ""]
    lines += ["- " + item for item in payload["scope"]]
    lines += ["", "Raw: t21_gpu_worker_probe.json and measurements.csv."]
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"GPU session probe report: {run / 'report.md'}", flush=True)
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
