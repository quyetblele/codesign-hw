"""T15 manifest fidelity, run validation and statistical aggregation."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.t15_benchmark import (
    MODELS, PATTERNS, POLICIES, aggregate, checked_profile, generate_manifests,
    order_for, validate_trial,
)
from edge_scheduler.artifacts import runtime_packages
from edge_scheduler.inference.precision import CUDA_CUDNN_CONV_ALGO_SEARCH
from edge_scheduler.workload.manifest import WorkloadManifest


class T15BenchmarkTest(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)

    def make_profile(self):
        profile = {
            "run_type": "profiling", "status": "passed", "trace_enabled": False,
            "cuda_tf32": False,
            "cuda_cudnn_conv_algo_search": CUDA_CUDNN_CONV_ALGO_SEARCH,
            "packages": runtime_packages(),
            "profiles": [
                {"model_id": model, "device": device,
                 "status": "passed", "mean_service_s": 0.05 if device == "cpu" else 0.01}
                for model in MODELS for device in ("cpu", "gpu")
            ],
        }
        target = self.root / "profile.json"
        target.write_text(json.dumps(profile))
        return target

    def test_profile_environment_and_precision_gate(self):
        path = self.make_profile()
        _, means, capacity = checked_profile(path)
        self.assertEqual(means, {"cpu": .05, "gpu": .01})
        self.assertAlmostEqual(capacity, 120)
        invalid = json.loads(path.read_text())
        invalid["packages"]["nvidia-cudnn-cu12"] = "different"
        path.write_text(json.dumps(invalid))
        with self.assertRaisesRegex(ValueError, "packages differ"):
            checked_profile(path)

    def test_workloads_are_seeded_and_identical_for_policies(self):
        paths = generate_manifests(self.root, 12, 43, 120, 4, 0.25)
        self.assertEqual(set(paths), set(PATTERNS))
        for pattern in PATTERNS:
            m = WorkloadManifest.load(paths[pattern])
            self.assertEqual(len(m.items), 12)
            self.assertEqual(m.pattern, pattern)
            self.assertEqual([it.model_id for it in m.items], list(MODELS)*6)
            self.assertEqual(len(set(it.job_id for it in m.items)), 12)
        self.assertEqual(order_for(43, "low", 2), order_for(43, "low", 2))
        self.assertEqual(set(order_for(43, "low", 2)), set(POLICIES))
        self.assertTrue(all(item.arrival_offset_s == 0.0
                            for item in WorkloadManifest.load(paths["burst"]).items[:4]))

    def test_run_accounting_and_aggregation(self):
        target = self.root / "manifests"
        target.mkdir()
        m = WorkloadManifest.load(generate_manifests(target, 4, 44, 120, 2, 0.25)["low"])
        summary = {
            "status": "passed", "manifest_sha256": m.sha256,
            "replay": {"submitted_jobs": 4, "max_jitter_ms": 1},
            "jobs": {
                "accepted_jobs": 4, "completed_jobs": 4, "terminal_jobs": 4,
                "failed_jobs": 0, "reconciled": True, "throughput_jobs_s": 35,
                "devices": {"cpu": {"assigned": 4}, "gpu": {"assigned": 0}},
                "successful_job_metrics": {
                    "latency_ms": {"mean": 12, "p50": 11, "p95": 25, "p99": 28},
                    "total_wait_ms": {"p95": 3},
                },
                "scheduler_overhead_ms": {"mean": 0.05},
            },
            "logger": {"dropped_samples": 0},
            "resources": {"metrics": {"cpu_load_pct": {"mean": 20}}},
        }
        config = {
            "prepared_devices": ["cpu"], "cuda_tf32": False,
            "cuda_cudnn_conv_algo_search": CUDA_CUDNN_CONV_ALGO_SEARCH,
            "packages": runtime_packages(),
        }
        a = validate_trial(summary, config, m, "cpu-only", "low", 1, self.root)
        b = dict(a, repeat=2, latency_p95_ms=35, throughput_jobs_s=40)
        c = dict(a, repeat=3, latency_p95_ms=30, throughput_jobs_s=45)
        group = next(row for row in aggregate([a, b, c])
                     if row["pattern"] == "low" and row["policy"] == "cpu-only")
        self.assertEqual(group["repeats"], 3)
        self.assertEqual(group["latency_p95_ms_median"], 30)
        self.assertEqual(group["throughput_jobs_s_median"], 40)
        corrupted = dict(summary, manifest_sha256="invalid")
        with self.assertRaisesRegex(ValueError, "manifest validation"):
            validate_trial(corrupted, config, m, "cpu-only", "low", 1, self.root)


if __name__ == "__main__":
    unittest.main()
