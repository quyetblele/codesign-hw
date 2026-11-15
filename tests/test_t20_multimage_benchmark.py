import tempfile
import unittest
from pathlib import Path

from edge_scheduler.workload.manifest import WorkloadManifest
from scripts.t20_multimage_benchmark import generate_multi_input_manifests, write_t20_report
from scripts.t15_benchmark import PATTERNS, POLICIES


class T20MultiImageManifestTests(unittest.TestCase):
    def test_each_image_is_represented_and_manifests_are_deterministic(self):
        refs = [f"data/image_{index:02d}.jpg" for index in range(8)]
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            first_paths = generate_multi_input_manifests(
                Path(first), 24, 20261113, 100.0, 6, 0.12, refs)
            second_paths = generate_multi_input_manifests(
                Path(second), 24, 20261113, 100.0, 6, 0.12, refs)
            for pattern in ("low", "medium", "high", "burst"):
                left = WorkloadManifest.load(first_paths[pattern])
                right = WorkloadManifest.load(second_paths[pattern])
                self.assertEqual(left.sha256, right.sha256)
                self.assertEqual(len(left.items), 24)
                self.assertEqual({item.input_ref for item in left.items}, set(refs))
                self.assertEqual(len({item.job_id for item in left.items}), 24)
                self.assertEqual(
                    [item.arrival_offset_s for item in left.items],
                    sorted(item.arrival_offset_s for item in left.items),
                )

    def test_rejects_too_few_jobs_for_full_image_coverage(self):
        refs = [f"data/image_{index:02d}.jpg" for index in range(8)]
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "jobs must be"):
                generate_multi_input_manifests(
                    Path(temp), 4, 7, 100.0, 2, 0.1, refs)

    def test_rejects_duplicate_input_references(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "unique"):
                generate_multi_input_manifests(
                    Path(temp), 4, 7, 100.0, 2, 0.1,
                    ["data/a.jpg", "data/a.jpg"])


    def test_report_uses_the_exact_calibration_profile_path(self):
        plan = {
            "experiment_id": "T21",
            "repeats": 1, "dataset": "bitmind/caltech-101", "split": "train",
            "image_count": 8, "distinct_labels": 8, "jobs": 8, "seed": 7,
            "dataset_manifest_sha256": "sha256", "license": "CC BY 4.0",
            "license_status_note": "source rights caveat",
            "redistribution_status": "local-only",
            "profile_original": "logs/profiling/calibration/profile.json",
            "dataset_manifest": "data/external/sample/manifest.json",
        }
        rows = []
        for pattern in PATTERNS:
            for policy in POLICIES:
                rows.append({
                    "pattern": pattern, "policy": policy, "repeat": 1,
                    "status": "passed", "latency_p95_ms": 10.0,
                    "latency_p99_ms": 12.0, "latency_mean_ms": 8.0,
                    "queue_wait_p95_ms": 2.0, "throughput_jobs_s": 20.0,
                    "scheduler_overhead_mean_ms": 0.1, "replay_max_jitter_ms": 0.2,
                })
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_t20_report(root, plan, rows)
            report = (root / "report.md").read_text()
            self.assertIn("# T21 — Multi-image scheduler benchmark", report)
            self.assertIn("--experiment-id T21", report)
            self.assertIn("source rights caveat", report)
            self.assertIn("local-only", report)
            self.assertIn("logs/profiling/calibration/profile.json", report)
            self.assertNotIn("logs/profiling/latest.json", report)


if __name__ == "__main__":
    unittest.main()
