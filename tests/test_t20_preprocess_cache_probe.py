import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.t20_preprocess_cache_probe import PreprocessedTensorCache, distribution


class PreprocessedTensorCacheTests(unittest.TestCase):
    def test_cache_hit_and_lru_eviction_are_bounded(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root / f"{name}.jpg" for name in ("a", "b", "c")]
            for path in paths:
                path.write_bytes(b"image")
            cache = PreprocessedTensorCache(16)
            loader = lambda path: np.full((2,), len(path.name), dtype=np.float32)
            _, hit = cache.get(paths[0], loader)
            self.assertFalse(hit)
            _, hit = cache.get(paths[1], loader)
            self.assertFalse(hit)
            _, hit = cache.get(paths[0], loader)
            self.assertTrue(hit)
            _, hit = cache.get(paths[2], loader)
            self.assertFalse(hit)
            self.assertEqual(cache.hits, 1)
            self.assertEqual(cache.misses, 3)
            self.assertEqual(cache.evictions, 1)
            self.assertLessEqual(cache.resident_bytes, cache.max_bytes)
            _, hit = cache.get(paths[1], loader)
            self.assertFalse(hit)

    def test_cache_rejects_non_positive_capacity(self):
        with self.assertRaises(ValueError):
            PreprocessedTensorCache(0)

    def test_distribution(self):
        result = distribution([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["median_ms"], 2.5)
        self.assertEqual(result["min_ms"], 1.0)
        self.assertEqual(result["max_ms"], 4.0)


if __name__ == "__main__":
    unittest.main()
