import os
import unittest
from unittest.mock import patch

from edge_scheduler.core.models import Device, Job, JobStatus
from edge_scheduler.main import parse_args
from edge_scheduler.runtime.adaptive_batching import (
    AdaptiveBatchWaitPolicy,
    PerModelArrivalEstimator,
)
from edge_scheduler.runtime.controller import Controller
from edge_scheduler.runtime.queues import ModelBatchQueue
from edge_scheduler.runtime.schedulers import GpuOnlyScheduler


class DummyCPU:
    device = Device.CPU

    def prepare(self):
        pass

    def infer(self, model_id, input_ref):
        return (model_id, input_ref, "cpu")

    def close(self):
        pass


class DummyGPU:
    device = Device.GPU
    supports_batch = True
    batch_capacity = 4

    def __init__(self):
        self.batch_calls = []
        self.single_calls = []

    def prepare(self):
        pass

    def infer(self, model_id, input_ref):
        self.single_calls.append((model_id, input_ref))
        return (model_id, input_ref, "gpu")

    def infer_batch(self, model_id, input_refs):
        self.batch_calls.append((model_id, tuple(input_refs)))
        return [(model_id, ref, "gpu") for ref in input_refs]

    def close(self):
        pass


def scheduled_job(job_id, model_id, offset):
    return Job(
        job_id, model_id, f"{job_id}.jpg",
        arrival_offset_s=offset, arrival_schedule_provided=True,
    )


class ArrivalEstimatorTests(unittest.TestCase):
    def test_manifest_offsets_drive_per_model_ema(self):
        estimator = PerModelArrivalEstimator(alpha=0.25)
        jobs = [
            scheduled_job("a", "mobilenetv2", 0.0),
            scheduled_job("b", "mobilenetv2", 0.001),
            scheduled_job("c", "mobilenetv2", 0.003),
            scheduled_job("d", "resnet50", 0.0),
        ]
        for job in jobs:
            estimator.observe(job)
        estimate = estimator.estimate("mobilenetv2")
        self.assertEqual(estimate.samples, 2)
        self.assertEqual(estimate.source, "manifest")
        self.assertAlmostEqual(estimate.interval_s, 0.00125)
        self.assertIsNone(estimator.estimate("resnet50").interval_s)

    def test_duplicate_manifest_offsets_do_not_create_zero_intervals(self):
        estimator = PerModelArrivalEstimator()
        for index in range(4):
            estimator.observe(scheduled_job(str(index), "mobilenetv2", 0.0))
        estimate = estimator.estimate("mobilenetv2")
        self.assertEqual(estimate.samples, 0)
        self.assertIsNone(estimate.interval_s)

    def test_live_sub_half_millisecond_jitter_is_ignored(self):
        estimator = PerModelArrivalEstimator(min_live_interval_s=0.0005)
        estimator.observe(Job("a", "mobilenetv2", "a.jpg", arrival_time=10.0))
        estimator.observe(Job("b", "mobilenetv2", "b.jpg", arrival_time=10.0003))
        self.assertEqual(estimator.estimate("mobilenetv2").samples, 0)
        estimator.observe(Job("c", "mobilenetv2", "c.jpg", arrival_time=10.001))
        estimate = estimator.estimate("mobilenetv2")
        self.assertEqual(estimate.samples, 1)
        self.assertAlmostEqual(estimate.interval_s, 0.0007)


class AdaptiveWaitPolicyTests(unittest.TestCase):
    def make_estimator(self, offsets):
        estimator = PerModelArrivalEstimator()
        for index, offset in enumerate(offsets):
            estimator.observe(scheduled_job(str(index), "mobilenetv2", offset))
        return estimator

    def test_full_compatible_queue_needs_no_wait(self):
        estimator = self.make_estimator([0.0, 0.001, 0.002])
        policy = AdaptiveBatchWaitPolicy(estimator, batch_size=4)
        first = scheduled_job("first", "mobilenetv2", 0.003)
        first.dispatch_time = 1.0
        queued = [
            scheduled_job("q1", "mobilenetv2", 0.004),
            scheduled_job("q2", "mobilenetv2", 0.005),
            scheduled_job("q3", "mobilenetv2", 0.006),
        ]
        decision = policy.decide(first, queued, 1.0001, 0.001)
        self.assertEqual(decision.wait_s, 0.0)
        self.assertEqual(decision.reason, "queue_ready")

    def test_waits_only_when_predicted_fill_fits_remaining_budget(self):
        estimator = self.make_estimator([0.0, 0.0004, 0.0008])
        policy = AdaptiveBatchWaitPolicy(estimator, batch_size=4)
        first = scheduled_job("first", "mobilenetv2", 0.0012)
        first.dispatch_time = 1.0
        queued = [
            scheduled_job("q1", "mobilenetv2", 0.0016),
            scheduled_job("q2", "mobilenetv2", 0.0020),
        ]
        decision = policy.decide(first, queued, 1.0001, 0.001)
        self.assertEqual(decision.reason, "predicted_fill")
        self.assertAlmostEqual(decision.wait_s, 0.0004)
        self.assertEqual(decision.missing_jobs, 1)

    def test_does_not_wait_when_full_batch_is_unlikely(self):
        estimator = self.make_estimator([0.0, 0.002, 0.004])
        policy = AdaptiveBatchWaitPolicy(estimator, batch_size=4)
        first = scheduled_job("first", "mobilenetv2", 0.006)
        first.dispatch_time = 1.0
        decision = policy.decide(first, [], 1.0001, 0.001)
        self.assertEqual(decision.wait_s, 0.0)
        self.assertEqual(decision.reason, "fill_unlikely")

    def test_warmup_uses_bounded_budget(self):
        estimator = self.make_estimator([0.0, 0.001])
        policy = AdaptiveBatchWaitPolicy(estimator, batch_size=4)
        first = scheduled_job("first", "mobilenetv2", 0.002)
        first.dispatch_time = 1.0
        decision = policy.decide(first, [], 1.0002, 0.001)
        self.assertEqual(decision.reason, "arrival_warmup")
        self.assertAlmostEqual(decision.wait_s, 0.0008)

    def test_expired_first_job_budget_disables_wait(self):
        estimator = self.make_estimator([0.0, 0.001, 0.002])
        policy = AdaptiveBatchWaitPolicy(estimator, batch_size=4)
        first = scheduled_job("first", "mobilenetv2", 0.003)
        first.dispatch_time = 1.0
        decision = policy.decide(first, [], 1.002, 0.001)
        self.assertEqual(decision.reason, "age_budget_exhausted")
        self.assertEqual(decision.wait_s, 0.0)

    def test_other_models_do_not_count_toward_batch_fill(self):
        estimator = self.make_estimator([0.0, 0.001, 0.002])
        policy = AdaptiveBatchWaitPolicy(estimator, batch_size=4)
        first = scheduled_job("first", "mobilenetv2", 0.003)
        first.dispatch_time = 1.0
        queued = [
            scheduled_job("r1", "resnet50", 0.004),
            scheduled_job("r2", "resnet50", 0.005),
        ]
        decision = policy.decide(first, queued, 1.0001, 0.001)
        self.assertEqual(decision.same_model_queued, 0)
        self.assertEqual(decision.missing_jobs, 3)


class AdaptiveModelBatchQueueTests(unittest.TestCase):
    def test_policy_is_called_before_first_job_is_removed(self):
        queue = ModelBatchQueue()
        first = Job("first", "mobilenetv2", "first.jpg")
        second = Job("second", "mobilenetv2", "second.jpg")
        queue.put_nowait(first)
        queue.put_nowait(second)
        observed = {}

        def policy(job, pending, now, maximum):
            observed["first"] = job.job_id
            observed["pending"] = [item.job_id for item in pending]
            return 0.0

        batch, waited = queue.get_batch(4, 0.1, wait_policy=policy)
        self.assertEqual(observed["first"], "first")
        self.assertEqual(observed["pending"], ["second"])
        self.assertEqual([job.job_id for job in batch], ["first", "second"])
        self.assertLess(waited, 0.001)
        for _ in batch:
            queue.task_done()
        queue.join()

    def test_invalid_policy_budget_does_not_remove_first_job(self):
        queue = ModelBatchQueue()
        queue.put_nowait(Job("first", "mobilenetv2", "first.jpg"))
        with self.assertRaises(ValueError):
            queue.get_batch(4, 0.01, wait_policy=lambda *args: 0.02)
        self.assertEqual(queue.qsize(), 1)
        first = queue.get_nowait()
        self.assertEqual(first.job_id, "first")
        queue.task_done()
        queue.join()


class AdaptiveControllerTests(unittest.TestCase):
    def test_controller_logs_finalized_adaptive_batch_decisions(self):
        cpu = DummyCPU()
        gpu = DummyGPU()
        controller = Controller(
            GpuOnlyScheduler(),
            {Device.CPU: cpu, Device.GPU: gpu},
            gpu_batch_size=4,
            gpu_batch_wait_s=0.01,
            adaptive_gpu_batch_wait=True,
        )
        jobs = [scheduled_job(f"job-{i}", "mobilenetv2", i * 0.0002)
                for i in range(4)]
        controller.start()
        for job in jobs:
            controller.submit(job)
        self.assertTrue(controller.wait_all(timeout=5))
        controller.close()
        self.assertTrue(all(job.status is JobStatus.COMPLETED for job in jobs))
        self.assertEqual(len(gpu.batch_calls), 1)
        decisions = controller.batch_wait_decisions
        self.assertEqual(len(decisions), 1)
        self.assertIsNotNone(decisions[0]["actual_wait_ms"])
        self.assertEqual(decisions[0]["collected_jobs"], 4)
        self.assertEqual(decisions[0]["effective_batch_size"], 4)
        self.assertLessEqual(decisions[0]["selected_wait_budget_ms"], 10.0)


class AdaptiveBatchCliTests(unittest.TestCase):
    def test_adaptive_flag_requires_batching(self):
        from contextlib import redirect_stderr
        from io import StringIO
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(["--adaptive-gpu-batch-wait"])

    def test_adaptive_flag_is_enabled_for_batch_four(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            args = parse_args([
                "--gpu-batch-size", "4", "--adaptive-gpu-batch-wait",
            ])
        self.assertTrue(args.adaptive_gpu_batch_wait)
        self.assertEqual(args.gpu_batch_size, 4)


if __name__ == "__main__":
    unittest.main()
