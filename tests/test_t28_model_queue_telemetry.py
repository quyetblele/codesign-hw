import sys
import time
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edge_scheduler import Device, Job
from edge_scheduler.runtime.queues import JobQueues


class ModelQueueTelemetryTests(unittest.TestCase):
    def test_depth_and_oldest_age_are_grouped_by_model(self):
        queues = JobQueues()
        first = Job("m-1", "mobilenetv2", "image-a")
        second = Job("m-2", "mobilenetv2", "image-b")
        cpu_only = Job("r-1", "resnet50", "image-c")

        for job, device in ((first, Device.GPU), (second, Device.GPU),
                            (cpu_only, Device.CPU)):
            queues.accept(job)
            queues.dispatch(job, device)

        now = time.monotonic()
        first.dispatch_time = now - 0.20
        second.dispatch_time = now - 0.05

        stats = queues.model_queue_stats()
        self.assertEqual(stats["mobilenetv2"]["queue_depth"], 2)
        self.assertGreaterEqual(stats["mobilenetv2"]["oldest_age_ms"], 190.0)
        self.assertLess(stats["mobilenetv2"]["oldest_age_ms"], 1000.0)
        self.assertEqual(stats["resnet50"]["queue_depth"], 0)
        self.assertEqual(stats["resnet50"]["oldest_age_ms"], 0.0)

    def test_running_jobs_are_not_counted_as_queued(self):
        queues = JobQueues()
        job = Job("m-1", "mobilenetv2", "image-a")
        queues.accept(job)
        queues.dispatch(job, Device.GPU)
        self.assertEqual(queues.model_queue_stats()["mobilenetv2"]["queue_depth"], 1)
        queues.device[Device.GPU].get_nowait()
        self.assertEqual(queues.model_queue_stats()["mobilenetv2"]["queue_depth"], 0)
        self.assertEqual(queues.model_queue_stats()["mobilenetv2"]["oldest_age_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
