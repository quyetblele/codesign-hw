import unittest

from scripts.t21_gpu_worker_probe import partition_indices


class GPUWorkerPartitionTests(unittest.TestCase):
    def test_two_workers_cover_every_job_exactly_once(self):
        parts = partition_indices(11, 2)
        self.assertEqual(parts, [[0, 2, 4, 6, 8, 10], [1, 3, 5, 7, 9]])
        flattened = [index for part in parts for index in part]
        self.assertEqual(sorted(flattened), list(range(11)))

    def test_single_worker_owns_all_jobs(self):
        self.assertEqual(partition_indices(5, 1), [[0, 1, 2, 3, 4]])

    def test_invalid_worker_count_rejected(self):
        for count, workers in ((0, 1), (3, 0), (2, 3), (True, 1)):
            with self.subTest(count=count, workers=workers):
                with self.assertRaises(ValueError):
                    partition_indices(count, workers)


if __name__ == "__main__":
    unittest.main()
