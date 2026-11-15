import tempfile
import unittest
from pathlib import Path

from scripts.t30_batch_aware_benchmark import (
    CONFIGS,
    aggregate,
    create_manifests,
    paired_comparisons,
    percentile,
)
from edge_scheduler.workload.manifest import WorkloadManifest


class T30BenchmarkHelperTests(unittest.TestCase):
    def test_configuration_matrix_is_unique_and_covers_batch_effects(self):
        names = [item["name"] for item in CONFIGS]
        self.assertEqual(len(names), 13)
        self.assertEqual(len(set(names)), 13)
        for name in (
            "gpu_only_b1", "gpu_only_b4", "gpu_only_b4_adaptive", "gpu_only_b8",
            "round_robin_b1", "round_robin_b4", "round_robin_b4_adaptive",
            "round_robin_b8", "resource_aware_b1", "resource_aware_b4",
            "resource_aware_b4_adaptive", "resource_aware_b8",
        ):
            self.assertIn(name, names)
        adaptive = [item for item in CONFIGS if item.get("adaptive_wait")]
        self.assertEqual(
            {item["name"] for item in adaptive},
            {"gpu_only_b4_adaptive", "round_robin_b4_adaptive",
             "resource_aware_b4_adaptive"},
        )

    def test_percentile_uses_linear_interpolation(self):
        self.assertAlmostEqual(percentile([0.0, 10.0], 0.95), 9.5)
        self.assertEqual(percentile([], 0.95), None)

    def test_manifest_generation_is_reproducible_for_all_five_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = create_manifests(
                root / "first", jobs=48, saturated_jobs=192,
                seed=20261113, capacity=100.0,
                burst_size=8, burst_gap_s=0.12,
            )
            second = create_manifests(
                root / "second", jobs=48, saturated_jobs=192,
                seed=20261113, capacity=100.0,
                burst_size=8, burst_gap_s=0.12,
            )
            self.assertEqual(set(first), {"low", "medium", "high", "burst", "saturated"})
            for pattern in first:
                a = WorkloadManifest.load(first[pattern])
                b = WorkloadManifest.load(second[pattern])
                self.assertEqual(a.sha256, b.sha256)
                expected = 192 if pattern == "saturated" else 48
                self.assertEqual(len(a.items), expected)

    def test_aggregate_uses_median_of_run_level_metrics(self):
        rows = [
            {
                "pattern": "low", "config": "cpu_only", "status": "passed",
                "throughput_jobs_s": 10.0, "latency_p50_ms": 20.0,
                "latency_p95_ms": 40.0, "latency_p99_ms": 50.0,
                "total_wait_p95_ms": 10.0, "scheduler_overhead_mean_ms": 1.0,
                "gpu_memory_observed_max_mb": 100.0, "gpu_util_mean_pct": 5.0,
                "cpu_load_mean_pct": 20.0, "gpu_batched_job_pct": 0.0,
                "gpu_batch_collect_wait_p95_ms": None, "replay_max_jitter_ms": 2.0,
                "max_model_queue_depth": 1, "max_model_queue_oldest_age_ms": 3.0,
                "cpu_assigned": 48, "gpu_assigned": 0,
            },
            {
                "pattern": "low", "config": "cpu_only", "status": "passed",
                "throughput_jobs_s": 20.0, "latency_p50_ms": 40.0,
                "latency_p95_ms": 60.0, "latency_p99_ms": 70.0,
                "total_wait_p95_ms": 20.0, "scheduler_overhead_mean_ms": 3.0,
                "gpu_memory_observed_max_mb": 120.0, "gpu_util_mean_pct": 7.0,
                "cpu_load_mean_pct": 30.0, "gpu_batched_job_pct": 0.0,
                "gpu_batch_collect_wait_p95_ms": None, "replay_max_jitter_ms": 4.0,
                "max_model_queue_depth": 3, "max_model_queue_oldest_age_ms": 5.0,
                "cpu_assigned": 48, "gpu_assigned": 0,
            },
        ]
        result = aggregate(rows, ["low"], ["cpu_only"], repeats=2)[0]
        self.assertEqual(result["valid_repeats"], 2)
        self.assertAlmostEqual(result["throughput_jobs_s_median"], 15.0)
        self.assertAlmostEqual(result["latency_p95_ms_median"], 50.0)
        self.assertEqual(result["cpu_assigned_median"], 48)

    def test_paired_comparison_uses_same_repeat_index(self):
        rows = []
        for repeat, candidate_p95, baseline_p95, candidate_rate, baseline_rate in (
            (1, 90.0, 100.0, 110.0, 100.0),
            (2, 80.0, 100.0, 120.0, 100.0),
        ):
            rows.extend([
                {
                    "pattern": "saturated", "config": "resource_aware_b8",
                    "repeat": repeat, "status": "passed",
                    "latency_p95_ms": candidate_p95,
                    "throughput_jobs_s": candidate_rate,
                },
                {
                    "pattern": "saturated", "config": "gpu_only_b8",
                    "repeat": repeat, "status": "passed",
                    "latency_p95_ms": baseline_p95,
                    "throughput_jobs_s": baseline_rate,
                },
            ])
        result = paired_comparisons(
            rows, ["saturated"], ["resource_aware_b8", "gpu_only_b8"])
        comparison = next(
            row for row in result
            if row["candidate"] == "resource_aware_b8"
            and row["baseline"] == "gpu_only_b8"
        )
        self.assertEqual(comparison["paired_repeats"], 2)
        self.assertAlmostEqual(comparison["p95_pct_change_median"], -15.0)
        self.assertEqual(comparison["p95_improved_repeats"], 2)
        self.assertAlmostEqual(comparison["throughput_pct_change_median"], 15.0)


if __name__ == "__main__":
    unittest.main()
