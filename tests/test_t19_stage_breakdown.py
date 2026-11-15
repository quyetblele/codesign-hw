"""Deterministic T19 stage-reporting math tests; no GPU required."""
import unittest

from scripts.t19_stage_breakdown import percentile, stats


class StageStatsTests(unittest.TestCase):
    def test_linear_percentiles(self):
        self.assertEqual(percentile([10, 20, 30], 0.5), 20)
        self.assertEqual(percentile([30, 10, 20], 0.0), 10)
        self.assertEqual(percentile([30, 10, 20], 1.0), 30)
        self.assertAlmostEqual(percentile([0, 100], 0.95), 95.0)

    def test_stats_preserve_count_and_units(self):
        actual = stats([2.0, 8.0, 4.0, 6.0])
        self.assertEqual(actual["count"], 4)
        self.assertEqual(actual["median_ms"], 5.0)
        self.assertEqual(actual["mean_ms"], 5.0)
        self.assertEqual(actual["min_ms"], 2.0)
        self.assertEqual(actual["max_ms"], 8.0)
        self.assertGreater(actual["p99_ms"], actual["p95_ms"])


if __name__ == "__main__":
    unittest.main()
