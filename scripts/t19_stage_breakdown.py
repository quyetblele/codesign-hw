"""T19 independent GPU inference stage benchmark; does not modify the pipeline."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time

import numpy as np
import onnxruntime as ort

from edge_scheduler.inference.gpu_backend import GPUBackend
from edge_scheduler.inference.model_registry import MODEL_REGISTRY, PROJECT_ROOT, repository_file
from edge_scheduler.inference.preprocess import preprocess_image


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo = int(position)
    frac = position - lo
    return ordered[lo] * (1.0 - frac) + ordered[min(lo + 1, len(ordered) - 1)] * frac


def stats(values: list[float]) -> dict:
    return {
        "count": len(values), "median_ms": statistics.median(values),
        "mean_ms": statistics.fmean(values), "p95_ms": percentile(values, 0.95),
        "p99_ms": percentile(values, 0.99),
        "min_ms": min(values), "max_ms": max(values),
    }


def measure(operation, count: int) -> list[float]:
    samples = []
    for _ in range(count):
        start = time.perf_counter_ns()
        operation()
        samples.append((time.perf_counter_ns() - start) / 1_000_000.0)
    return samples


def benchmark_model(root: Path, model: str, input_ref: str,
                    warmup: int, runs: int, repeats: int) -> dict:
    backend = GPUBackend(root=root, model_ids=(model,), warmup_runs=warmup,
                         intra_op_num_threads=2, use_tf32=False,
                         cudnn_conv_algo_search="EXHAUSTIVE")
    backend.prepare()
    try:
        sess = backend._sessions[model]  # Diagnostic-only access; no pipeline modifications.
        input_name, output_name = backend._input_names[model], backend._output_names[model]
        path = repository_file(root, input_ref)
        tensor = preprocess_image(path)
        def cpu_io():
            return sess.run([output_name], {input_name: tensor})[0]
        def full():
            return backend.infer(model, input_ref)
        for _ in range(warmup):
            cpu_io()
            full()
        reference = cpu_io()
        # The resident-GPU measurement has no per-job input upload or output download.
        gpu_input = ort.OrtValue.ortvalue_from_numpy(tensor, "cuda", 0)
        gpu_output = ort.OrtValue.ortvalue_from_shape_and_type(
            reference.shape, np.float32, "cuda", 0)
        binding = sess.io_binding()
        binding.bind_ortvalue_input(input_name, gpu_input)
        binding.bind_ortvalue_output(output_name, gpu_output)
        def resident():
            sess.run_with_iobinding(binding)
        for _ in range(warmup):
            resident()
        observed = gpu_output.numpy()
        if not np.allclose(reference, observed, atol=1e-4, rtol=1e-4):
            raise AssertionError(f"{model}: resident GPU output diverges from session.run")
        raw = {key: [] for key in (
            "decode_resize_normalize", "session_run_cpu_io",
            "session_run_gpu_resident", "backend_infer_end_to_end",
            "create_gpu_ortvalue_from_cpu")}
        operations = {
            "decode_resize_normalize": lambda: preprocess_image(path),
            "session_run_cpu_io": cpu_io,
            "session_run_gpu_resident": resident,
            "backend_infer_end_to_end": full,
            # Includes GPU buffer creation/initialization, not exclusively H2D DMA.
            "create_gpu_ortvalue_from_cpu": lambda: ort.OrtValue.ortvalue_from_numpy(tensor, "cuda", 0),
        }
        keys = tuple(raw)
        for rep in range(repeats):
            # Rotating first operation reduces fixed ordering effects.
            order = keys[rep % len(keys):] + keys[:rep % len(keys)]
            for key in order:
                raw[key].append(measure(operations[key], runs))
        flattened = {key: [v for repeat in per_repeat for v in repeat]
                     for key, per_repeat in raw.items()}
        return {
            "model": model, "runs_per_repeat": runs, "repeats": repeats,
            "providers": backend.session_providers[model],
            "gpu_output_matches_cpu_io": True,
            "stage_statistics": {key: stats(v) for key, v in flattened.items()},
            "stage_repeat_medians_ms": {
                key: [statistics.median(rep) for rep in per_repeat]
                for key, per_repeat in raw.items()
            },
        }
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_REGISTRY),
                        default=list(MODEL_REGISTRY))
    parser.add_argument("--input", default="inputs/test.jpg")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "logs" / "profiling" / "t19_stages")
    args = parser.parse_args()
    if not (1 <= args.runs <= 10000 and 1 <= args.repeats <= 20
            and 1 <= args.warmup <= 100 and len(set(args.models)) == len(args.models)):
        parser.error("invalid run/repeat/warmup/models configuration")
    if Path(args.input).is_absolute():
        parser.error("--input must be project-relative")
    root = PROJECT_ROOT.resolve()
    models = {}
    for model in args.models:
        print(f"T19 measuring {model}", flush=True)
        models[model] = benchmark_model(
            root, model, args.input, args.warmup, args.runs, args.repeats)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / ("t19_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    target.mkdir(exist_ok=False)
    result = {
        "status": "passed", "timing_scope": "after model preparation and warmup",
        "precision": {"cuda_tf32": False, "cudnn_conv_algo_search": "EXHAUSTIVE"},
        "input": args.input,
        "interpretation_limits": [
            "Independent Python operations are not additive: their medians cannot be summed.",
            "session_run_cpu_io includes host->device and device->host transfers, execution, and ORT overhead.",
            "session_run_gpu_resident uses preallocated CUDA OrtValues with no per-Job input copy or output download; not a pure GPU-kernel timing.",
            "create_gpu_ortvalue_from_cpu includes allocation and data copy, not H2D alone.",
            "Input is one repeated image; these are performance timings, not accuracy claims.",
            "This does not test the production Controller's worker queue or multiple worker concurrency.",
        ],
        "models": models,
    }
    (target / "t19_stage_breakdown.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "# T19 — Inference stage breakdown",
        "",
        "**Status:** PASS. Diagnostics only; no changes to the production ONNX backend.",
        "",
        "| Model | Stage | Median ms | P95 ms | Mean ms |",
        "|---|---|---:|---:|---:|",
    ]
    for model, record in models.items():
        for name, metrics in record["stage_statistics"].items():
            lines.append(f"| {model} | {name} | {metrics['median_ms']:.3f} | "
                         f"{metrics['p95_ms']:.3f} | {metrics['mean_ms']:.3f} |")
    lines += ["", "## Limits", ""]
    lines += ["- " + line for line in result["interpretation_limits"]]
    lines += ["", "Official reference: https://onnxruntime.ai/docs/api/python/api_summary.html",
              "", "Raw: t19_stage_breakdown.json."]
    (target / "t19_stage_breakdown.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"T19 result: {target}", flush=True)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
