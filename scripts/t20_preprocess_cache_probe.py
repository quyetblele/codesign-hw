"""T20 diagnostic: compare path preprocessing with a bounded preprocessed-tensor LRU."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import numpy as np

from edge_scheduler.core.models import Device
from edge_scheduler.inference.model_registry import MODEL_REGISTRY, PROJECT_ROOT, repository_file
from edge_scheduler.inference.onnx_backend import OnnxBackend
from edge_scheduler.inference.preprocess import preprocess_image
from edge_scheduler.inference.precision import CUDA_CUDNN_CONV_ALGO_SEARCH
if __package__:
    from .t20_multimage_benchmark import load_dataset_manifest
else:
    from t20_multimage_benchmark import load_dataset_manifest


class PreprocessedTensorCache:
    def __init__(self, max_bytes: int):
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        self.max_bytes = max_bytes
        self._items = OrderedDict()
        self.resident_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def clear(self) -> None:
        self._items.clear()
        self.resident_bytes = 0
        self.hits = self.misses = self.evictions = 0

    def get(self, path: Path, loader=preprocess_image) -> tuple[np.ndarray, bool]:
        stat = path.stat()
        key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        if key in self._items:
            self.hits += 1
            self._items.move_to_end(key)
            return self._items[key], True
        self.misses += 1
        tensor = loader(path)
        size = int(tensor.nbytes)
        if size <= self.max_bytes:
            while self._items and self.resident_bytes + size > self.max_bytes:
                _, removed = self._items.popitem(last=False)
                self.resident_bytes -= int(removed.nbytes)
                self.evictions += 1
            self._items[key] = tensor
            self.resident_bytes += size
        return tensor, False


def distribution(values: list[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot summarize an empty timing series")
    def percentile(q: float) -> float:
        position = (len(ordered) - 1) * q
        lower = int(position)
        fraction = position - lower
        return ordered[lower] * (1 - fraction) + ordered[min(lower + 1, len(ordered) - 1)] * fraction
    return {
        "count": len(ordered),
        "mean_ms": statistics.fmean(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def run_model(model: str, refs: list[str], repeats_per_image: int,
              repeats: int, warmup: int, cache_bytes: int, seed: int) -> dict:
    backend = OnnxBackend(
        Device.GPU, root=PROJECT_ROOT, model_ids=(model,),
        warmup_runs=warmup, intra_op_num_threads=2, use_tf32=False,
        cudnn_conv_algo_search=CUDA_CUDNN_CONV_ALGO_SEARCH,
    )
    backend.prepare()
    cache = PreprocessedTensorCache(cache_bytes)
    rows = []
    try:
        session = backend._sessions[model]
        input_name = backend._input_names[model]
        output_name = backend._output_names[model]
        reference_outputs = {ref: backend.infer(model, ref) for ref in refs}

        def cached_infer(ref: str):
            path = repository_file(PROJECT_ROOT, ref)
            tensor, hit = cache.get(path)
            backend._check_provider(session)
            output = session.run([output_name], {input_name: tensor})[0]
            backend._check_provider(session)
            backend._validate_output(output)
            return output, hit

        sequence = [ref for _ in range(repeats_per_image) for ref in refs]
        modes = ("uncached", "cached")
        repeat_summaries = []
        for repeat_index in range(repeats):
            order = list(modes)
            random.Random(f"{seed}-{model}-{repeat_index}").shuffle(order)
            for mode in order:
                cache.clear()
                for index in range(warmup):
                    ref = refs[index % len(refs)]
                    if mode == "uncached":
                        backend.infer(model, ref)
                    else:
                        cached_infer(ref)
                cache.clear()
                times = []
                hits_before, misses_before = cache.hits, cache.misses
                for job_index, ref in enumerate(sequence):
                    started = time.perf_counter_ns()
                    if mode == "uncached":
                        output = backend.infer(model, ref)
                        hit = False
                    else:
                        output, hit = cached_infer(ref)
                    elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
                    if not np.allclose(output, reference_outputs[ref], atol=1e-5, rtol=1e-5):
                        raise AssertionError(f"output mismatch for {model}/{ref}/{mode}")
                    times.append(elapsed)
                    rows.append({
                        "model": model, "repeat": repeat_index + 1,
                        "mode": mode, "job_index": job_index + 1,
                        "input_ref": ref, "elapsed_ms": elapsed,
                        "cache_hit": bool(hit),
                    })
                cache_stats = {
                    "hits": cache.hits - hits_before,
                    "misses": cache.misses - misses_before,
                    "evictions": cache.evictions,
                    "resident_bytes": cache.resident_bytes,
                }
                repeat_summaries.append({
                    "repeat": repeat_index + 1, "mode": mode,
                    "timing": distribution(times), "cache": cache_stats,
                })
        by_mode = {}
        for mode in modes:
            selected = [row for row in repeat_summaries if row["mode"] == mode]
            all_times = [row["timing"]["median_ms"] for row in selected]
            by_mode[mode] = {
                "repeat_median_ms": all_times,
                "median_of_repeat_medians_ms": statistics.median(all_times),
                "repeat_p95_ms": [row["timing"]["p95_ms"] for row in selected],
                "cache_stats": [row["cache"] for row in selected],
            }
        uncached = by_mode["uncached"]["median_of_repeat_medians_ms"]
        cached = by_mode["cached"]["median_of_repeat_medians_ms"]
        return {
            "model": model, "providers": backend.session_providers[model],
            "unique_images": len(refs), "calls_per_repeat": len(sequence),
            "repeats": repeats, "cache_capacity_bytes": cache_bytes,
            "outputs_match_reference": True, "modes": by_mode,
            "median_speedup_cached_vs_uncached": uncached / cached,
            "repeat_details": repeat_summaries,
        }, rows
    finally:
        backend.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path,
                        default=PROJECT_ROOT / "data/external/oxford_iiit_pet_sample/manifest.json")
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_REGISTRY),
                        default=list(MODEL_REGISTRY))
    parser.add_argument("--repeats-per-image", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--cache-mb", type=float, default=64)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "logs" / "benchmark_t20" / "cache_probe")
    args = parser.parse_args()
    if (not 1 <= args.repeats_per_image <= 20 or not 1 <= args.repeats <= 20
            or not 1 <= args.warmup <= 100 or not 1 <= args.cache_mb <= 4096
            or len(set(args.models)) != len(args.models)):
        parser.error("invalid repeats, warmup, cache capacity or duplicate model")
    dataset, refs, dataset_sha = load_dataset_manifest(args.dataset_manifest)
    cache_bytes = int(args.cache_mb * 1024 * 1024)
    results, rows = {}, []
    for model in args.models:
        print(f"T20 cache probe: {model}", flush=True)
        summary, model_rows = run_model(
            model, refs, args.repeats_per_image, args.repeats,
            args.warmup, cache_bytes, args.seed,
        )
        results[model] = summary
        rows.extend(model_rows)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run.mkdir(exist_ok=False)
    reuse_scope = (
        f"Each of {len(refs)} images is reused {args.repeats_per_image} times per measured repeat."
        if args.repeats_per_image > 1
        else "Each of the selected images is used once per measured repeat; this is a unique-image pass."
    )
    payload = {
        "status": "passed", "dataset": dataset["dataset"],
        "dataset_manifest_sha256": dataset_sha, "unique_images": len(refs),
        "license": dataset.get("license"), "repeats_per_image": args.repeats_per_image,
        "repeats": args.repeats, "warmup": args.warmup,
        "cache_capacity_bytes": cache_bytes, "models": results,
        "scope": [
            "Diagnostic-only; no production backend or scheduler code is modified.",
            reuse_scope,
            "The uncached path calls the production backend.infer method.",
            "The cached path preserves repository path resolution, provider checks, ONNX session.run and output validation, skipping only preprocess_image on a cache hit.",
            "Cache key includes resolved path, file modification time and file size; LRU is bounded by max bytes.",
            "Cache benefit is expected only when an immutable input image is reused; a unique live frame normally causes a cache miss.",
            "This does not measure pure H2D/D2H or CUDA kernel time.",
        ],
    }
    (run / "t20_cache_probe.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with (run / "measurements.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "model", "repeat", "mode", "job_index", "input_ref", "elapsed_ms", "cache_hit"))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# T20 — Preprocessed tensor cache probe",
        "",
        "**Status:** PASS. Diagnostic only; no production code changed.",
        "",
        "| Model | Uncached median ms | Cached median ms | Speedup |",
        "|---|---:|---:|---:|",
    ]
    for model, record in results.items():
        modes = record["modes"]
        lines.append(
            f"| {model} | {modes['uncached']['median_of_repeat_medians_ms']:.3f} | "
            f"{modes['cached']['median_of_repeat_medians_ms']:.3f} | "
            f"{record['median_speedup_cached_vs_uncached']:.2f}× |"
        )
    lines += ["", "## Cache behavior", ""]
    for model, record in results.items():
        lines.append(f"### {model}")
        for mode in ("uncached", "cached"):
            lines.append(f"- {mode}: {record['modes'][mode]['cache_stats']}")
    lines += ["", "## Interpretation limits", ""]
    lines += ["- " + item for item in payload["scope"]]
    lines += ["", "Raw: t20_cache_probe.json and measurements.csv."]
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"T20 cache probe report: {run / 'report.md'}", flush=True)
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
