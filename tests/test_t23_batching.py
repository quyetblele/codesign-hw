import threading
import time
import unittest

from edge_scheduler.core.models import Device, Job, JobStatus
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


class BatchGPU:
    device = Device.GPU
    supports_batch = True

    def __init__(self, *, batch_error=None):
        self.batch_error = batch_error
        self.batch_calls = []
        self.single_calls = []
        self.closed = False

    def prepare(self):
        pass

    def infer(self, model_id, input_ref):
        self.single_calls.append((model_id, input_ref))
        if input_ref == "bad-image":
            raise OSError("corrupt image")
        return (model_id, input_ref, "gpu")

    def infer_batch(self, model_id, input_refs):
        self.batch_calls.append((model_id, tuple(input_refs)))
        if self.batch_error == "input" and "bad-image" in input_refs:
            raise ValueError("invalid image in batch")
        if self.batch_error == "runtime":
            raise RuntimeError("CUDA session failed")
        return [(model_id, ref, "gpu") for ref in input_refs]

    def close(self):
        self.closed = True


def make_controller(gpu, *, batch_size=4, wait_s=0.02):
    cpu = DummyCPU()
    controller = Controller(
        GpuOnlyScheduler(),
        {Device.CPU: cpu, Device.GPU: gpu},
        gpu_batch_size=batch_size,
        gpu_batch_wait_s=wait_s,
    )
    return controller


class ModelBatchQueueTests(unittest.TestCase):
    def test_extracts_same_model_jobs_without_removing_other_models(self):
        queue = ModelBatchQueue()
        jobs = [
            Job("a1", "mobilenetv2", "a1.png"),
            Job("b1", "resnet50", "b1.png"),
            Job("a2", "mobilenetv2", "a2.png"),
        ]
        for job in jobs:
            queue.put_nowait(job)
        batch, waited = queue.get_batch(4, 0.01, timeout_s=0.01)
        self.assertEqual([job.job_id for job in batch], ["a1", "a2"])
        self.assertEqual(queue.qsize(), 1)
        self.assertGreaterEqual(waited, 0.0)
        for _ in batch:
            queue.task_done()
        remaining = queue.get_nowait()
        self.assertEqual(remaining.job_id, "b1")
        queue.task_done()
        queue.join()

    def test_waits_for_compatible_arrival_but_respects_deadline(self):
        queue = ModelBatchQueue()
        queue.put_nowait(Job("first", "mobilenetv2", "first.png"))
        result = {}
        collecting = threading.Event()

        def collect():
            result["batch"], result["wait"] = queue.get_batch(
                2, 0.5, timeout_s=0.5, on_collect=lambda *_: collecting.set(),
            )

        worker = threading.Thread(target=collect)
        worker.start()
        self.assertTrue(collecting.wait(timeout=2.0))
        queue.put_nowait(Job("second", "mobilenetv2", "second.png"))
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertEqual([job.job_id for job in result["batch"]], ["first", "second"])
        self.assertLess(result["wait"], 0.5)
        for _ in result["batch"]:
            queue.task_done()
        queue.join()

    def test_single_job_batch_wait_is_bounded(self):
        queue = ModelBatchQueue()
        queue.put_nowait(Job("only", "resnet50", "only.png"))
        batch, waited = queue.get_batch(8, 0.01, timeout_s=0.1)
        self.assertEqual(len(batch), 1)
        self.assertGreaterEqual(waited, 0.008)
        self.assertLess(waited, 0.5)
        queue.task_done()
        queue.join()


class ControllerBatchingTests(unittest.TestCase):
    def run_jobs(self, gpu, jobs, *, batch_size=4, wait_s=0.1):
        controller = make_controller(gpu, batch_size=batch_size, wait_s=wait_s)
        controller.start()
        for job in jobs:
            controller.submit(job)
        self.assertTrue(controller.wait_all(timeout=5))
        controller.close()
        return controller

    def test_same_model_jobs_are_batched_and_each_job_completes(self):
        gpu = BatchGPU()
        jobs = [Job(f"job-{i}", "mobilenetv2", f"image-{i}.png") for i in range(4)]
        controller = self.run_jobs(gpu, jobs)
        self.assertEqual(len(gpu.batch_calls), 1)
        self.assertEqual(len(gpu.batch_calls[0][1]), 4)
        self.assertTrue(all(job.status is JobStatus.COMPLETED for job in jobs))
        self.assertTrue(all(job.batch_size == 4 for job in jobs))
        started = [event for event in controller.events if event.kind.value == "STARTED"]
        self.assertEqual(len(started), 4)
        self.assertTrue(all(event.batch_size == 4 for event in started))
        self.assertEqual(controller.queues.reconcile(), (4, 4))

    def test_different_models_are_never_mixed_in_one_batch(self):
        gpu = BatchGPU()
        jobs = [
            Job("a1", "mobilenetv2", "a1.png"),
            Job("b1", "resnet50", "b1.png"),
            Job("a2", "mobilenetv2", "a2.png"),
        ]
        controller = self.run_jobs(gpu, jobs, batch_size=2)
        self.assertEqual(gpu.batch_calls, [("mobilenetv2", ("a1.png", "a2.png"))])
        self.assertEqual(gpu.single_calls, [("resnet50", "b1.png")])
        self.assertTrue(all(job.status is JobStatus.COMPLETED for job in jobs))
        self.assertEqual(controller.queues.reconcile(), (3, 3))

    def test_partial_collection_uses_single_path_and_records_single_batch_size(self):
        gpu = BatchGPU()
        jobs = [Job(f"partial-{i}", "mobilenetv2", f"image-{i}.png") for i in range(3)]
        controller = self.run_jobs(gpu, jobs, batch_size=4, wait_s=0.02)
        self.assertEqual(gpu.batch_calls, [])
        self.assertEqual(len(gpu.single_calls), 3)
        self.assertTrue(all(job.status is JobStatus.COMPLETED for job in jobs))
        self.assertTrue(all(job.batch_size == 1 for job in jobs))
        self.assertTrue(all(job.batch_collect_wait_s >= 0 for job in jobs))
        starts = [event.timestamp_s for event in controller.events
                  if event.kind.value == "STARTED"]
        self.assertEqual(starts, sorted(starts))

    def test_bad_input_falls_back_per_job_without_failing_valid_sibling(self):
        gpu = BatchGPU(batch_error="input")
        jobs = [
            Job("good", "mobilenetv2", "good-image.png"),
            Job("bad", "mobilenetv2", "bad-image"),
        ]
        controller = self.run_jobs(gpu, jobs, batch_size=2)
        self.assertEqual(jobs[0].status, JobStatus.COMPLETED)
        self.assertEqual(jobs[1].status, JobStatus.FAILED)
        self.assertEqual(len(gpu.single_calls), 2)
        self.assertEqual(controller.queues.reconcile(), (2, 2))

    def test_gpu_runtime_failure_fails_batch_without_individual_retry(self):
        gpu = BatchGPU(batch_error="runtime")
        jobs = [Job(f"job-{i}", "resnet50", f"image-{i}.png") for i in range(3)]
        controller = self.run_jobs(gpu, jobs, batch_size=3)
        self.assertTrue(all(job.status is JobStatus.FAILED for job in jobs))
        self.assertEqual(gpu.single_calls, [])
        self.assertEqual(controller.queues.reconcile(), (3, 3))

    def test_batch_size_one_preserves_single_inference_path(self):
        gpu = BatchGPU()
        jobs = [Job("one", "mobilenetv2", "one.png")]
        controller = self.run_jobs(gpu, jobs, batch_size=1)
        self.assertEqual(gpu.batch_calls, [])
        self.assertEqual(gpu.single_calls, [("mobilenetv2", "one.png")])
        self.assertEqual(jobs[0].batch_size, 1)
        self.assertEqual(controller.queues.reconcile(), (1, 1))

    def test_controller_rejects_backend_batch_capacity_mismatch(self):
        class MismatchedGPU(BatchGPU):
            batch_warmup_size = 2
        with self.assertRaisesRegex(ValueError, "does not match"):
            make_controller(MismatchedGPU(), batch_size=4)

    def test_cli_exposes_opt_in_batching_and_keeps_batch_one_default(self):
        import contextlib
        import io
        from edge_scheduler.main import parse_args
        default = parse_args(["--scheduler", "gpu-only"])
        self.assertEqual(default.gpu_batch_size, 1)
        self.assertEqual(default.gpu_batch_wait_ms, 1.0)
        enabled = parse_args([
            "--scheduler", "gpu-only", "--gpu-batch-size", "8",
            "--gpu-batch-wait-ms", "2.5", "--gpu-preprocess-workers", "4",
        ])
        self.assertEqual(enabled.gpu_batch_size, 8)
        self.assertEqual(enabled.gpu_batch_wait_ms, 2.5)
        self.assertEqual(enabled.gpu_preprocess_workers, 4)
        immediate = parse_args(["--scheduler", "gpu-only", "--gpu-batch-size", "8",
                                "--gpu-batch-wait-ms", "0"])
        self.assertEqual(immediate.gpu_batch_wait_ms, 0.0)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--scheduler", "gpu-only", "--gpu-batch-size", "8",
                        "--gpu-batch-wait-ms", "-0.1"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--scheduler", "cpu-only", "--gpu-batch-size", "8"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--scheduler", "gpu-only", "--gpu-preprocess-workers", "4"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--scheduler", "resource-aware", "--gpu-batch-size", "8",
                        "--service-profile", "unused.json"])

    def test_batching_requires_batch_capability_on_active_gpu_workers(self):
        class NoBatchGPU(DummyCPU):
            device = Device.GPU

        with self.assertRaisesRegex(ValueError, "infer_batch"):
            make_controller(NoBatchGPU(), batch_size=2)


if __name__ == "__main__":
    unittest.main()
