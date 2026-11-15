import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from edge_scheduler.core.interfaces import ResourceSnapshot, WorkerState
from edge_scheduler.core.models import Device, Job
from edge_scheduler.monitoring.monitoring_models import WorkerRegistry
from edge_scheduler.runtime.queues import JobQueues, ModelBatchQueue
from edge_scheduler.runtime.schedulers import (
    BatchServiceTimeProfile,
    ResourceAwareScheduler,
    ServiceTimeProfile,
)


PACKAGES = {"numpy": "2.2.6", "onnxruntime-gpu": "1.23.2"}


def make_profiles():
    singleton = ServiceTimeProfile(
        {
            ("mobilenetv2", Device.CPU): 0.050,
            ("mobilenetv2", Device.GPU): 0.020,
            ("resnet50", Device.CPU): 0.080,
            ("resnet50", Device.GPU): 0.030,
        },
        cuda_tf32=False,
        cuda_cudnn_conv_algo_search="EXHAUSTIVE",
        packages=PACKAGES,
    )
    batch = BatchServiceTimeProfile(
        {
            ("mobilenetv2", 8): 0.020,
            ("resnet50", 8): 0.040,
        },
        batch_size=8,
        gpu_workers=1,
        preprocess_workers=4,
        cuda_tf32=False,
        cuda_cudnn_conv_algo_search="EXHAUSTIVE",
        packages=PACKAGES,
        hardware={"name": "test GPU", "uuid": "test-uuid"},
    )
    return singleton, batch


class BatchServiceProfileTests(unittest.TestCase):
    def test_loads_valid_calibrated_profile(self):
        payload = {
            "schema_version": 1,
            "run_type": "batch_service_profile",
            "status": "passed",
            "batch_collection_wait_included": False,
            "gpu_batch_size": 8,
            "gpu_workers": 1,
            "gpu_preprocess_workers": 4,
            "cuda_tf32": False,
            "cuda_cudnn_conv_algo_search": "EXHAUSTIVE",
            "packages": PACKAGES,
            "hardware": {"name": "test GPU"},
            "profiles": [
                {
                    "model_id": "mobilenetv2",
                    "batch_size": 8,
                    "samples": 15,
                    "median_service_s": 0.020,
                    "status": "passed",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            profile = BatchServiceTimeProfile.from_file(path)
        self.assertAlmostEqual(profile.estimate("mobilenetv2", 8), 0.020)

    def test_rejects_profile_that_includes_batch_collection_wait(self):
        payload = {
            "schema_version": 1,
            "run_type": "batch_service_profile",
            "status": "passed",
            "batch_collection_wait_included": True,
            "gpu_batch_size": 8,
            "gpu_workers": 1,
            "gpu_preprocess_workers": 4,
            "cuda_tf32": False,
            "cuda_cudnn_conv_algo_search": "EXHAUSTIVE",
            "packages": PACKAGES,
            "profiles": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exclude collection wait"):
                BatchServiceTimeProfile.from_file(path)


class BatchAwareSchedulerTests(unittest.TestCase):
    def setUp(self):
        singleton, batch = make_profiles()
        self.scheduler = ResourceAwareScheduler(
            singleton,
            batch_profile=batch,
            gpu_batch_size=8,
            gpu_batch_wait_s=0.004,
        )

    def test_full_batch_uses_measured_batch_wall_time(self):
        job = Job("candidate", "mobilenetv2", "candidate.jpg")
        queued = tuple(
            Job(f"queued-{index}", "mobilenetv2", f"{index}.jpg")
            for index in range(7)
        )
        jobs = {Device.CPU: (), Device.GPU: queued}
        with patch("edge_scheduler.runtime.schedulers.time.monotonic", return_value=100.0):
            gpu_eta = self.scheduler.estimated_finish_delay(Device.GPU, job, jobs)
            chosen = self.scheduler.choose_device(job, jobs)
        self.assertAlmostEqual(gpu_eta, 0.020)
        self.assertEqual(chosen, Device.GPU)
        self.assertEqual(self.scheduler.decisions[-1]["gpu_projected_batch_size"], 8)

    def test_partial_batch_includes_collection_wait_and_single_execution(self):
        singleton, batch = make_profiles()
        singleton.seconds = {
            ("mobilenetv2", Device.CPU): 0.010,
            ("mobilenetv2", Device.GPU): 0.020,
            ("resnet50", Device.CPU): 0.080,
            ("resnet50", Device.GPU): 0.030,
        }
        scheduler = ResourceAwareScheduler(
            singleton, batch_profile=batch, gpu_batch_size=8, gpu_batch_wait_s=0.004)
        job = Job("candidate", "mobilenetv2", "candidate.jpg")
        with patch("edge_scheduler.runtime.schedulers.time.monotonic", return_value=100.0):
            gpu_eta = scheduler.estimated_finish_delay(
                Device.GPU, job, {Device.CPU: (), Device.GPU: ()})
            chosen = scheduler.choose_device(
                job, {Device.CPU: (), Device.GPU: ()})
        self.assertAlmostEqual(gpu_eta, 0.024)
        self.assertEqual(chosen, Device.CPU)

    def test_adaptive_projection_does_not_reserve_wait_when_batch_fill_is_unlikely(self):
        singleton, _ = make_profiles()
        batch4 = BatchServiceTimeProfile(
            {
                ("mobilenetv2", 4): 0.015,
                ("resnet50", 4): 0.025,
            },
            batch_size=4, gpu_workers=1, preprocess_workers=4,
            cuda_tf32=False, cuda_cudnn_conv_algo_search="EXHAUSTIVE",
            packages=PACKAGES, hardware={"name": "test GPU", "uuid": "test-uuid"},
        )
        fixed = ResourceAwareScheduler(
            singleton, batch_profile=batch4, gpu_batch_size=4,
            gpu_batch_wait_s=0.001, adaptive_batch_wait=False,
        )
        adaptive = ResourceAwareScheduler(
            singleton, batch_profile=batch4, gpu_batch_size=4,
            gpu_batch_wait_s=0.001, adaptive_batch_wait=True,
        )
        for scheduler in (fixed, adaptive):
            scheduler._arrival_interval_ema_s["mobilenetv2"] = 0.010
            scheduler._arrival_interval_samples["mobilenetv2"] = 2
        fixed_projection = fixed._project_batch("mobilenetv2", 1, 0.0, 0.001, ())
        adaptive_projection = adaptive._project_batch("mobilenetv2", 1, 0.0, 0.001, ())
        self.assertEqual(fixed_projection, (1, 0.001))
        self.assertEqual(adaptive_projection, (1, 0.0))

    def test_pending_same_model_arrivals_can_complete_projected_batch(self):
        job = Job("candidate", "mobilenetv2", "candidate.jpg")
        incoming = tuple(
            Job(f"future-{index}", "mobilenetv2", f"future-{index}.jpg")
            for index in range(7)
        )
        jobs = {Device.CPU: (), Device.GPU: (), "incoming": incoming}
        with patch("edge_scheduler.runtime.schedulers.time.monotonic", return_value=100.0):
            gpu_eta = self.scheduler.estimated_finish_delay(Device.GPU, job, jobs)
        self.assertAlmostEqual(gpu_eta, 0.020)

    def test_collecting_worker_state_is_accounted_for(self):
        cpu = WorkerState(Device.CPU, True, worker_id="cpu-0")
        gpu = WorkerState(
            Device.GPU,
            True,
            collecting_model_id="mobilenetv2",
            collecting_started_s=99.999,
            collecting_job_count=1,
            worker_id="gpu-0",
        )
        snapshot = ResourceSnapshot(
            100.0,
            10.0,
            500.0,
            500.0,
            {Device.CPU: cpu, Device.GPU: WorkerState(Device.GPU, True)},
            {Device.CPU: (cpu,), Device.GPU: (gpu,)},
            100.0,
        )
        job = Job("candidate", "mobilenetv2", "candidate.jpg")
        self.scheduler._arrival_interval_ema_s["mobilenetv2"] = 0.0005
        self.scheduler._arrival_interval_samples["mobilenetv2"] = 2
        with patch("edge_scheduler.runtime.schedulers.time.monotonic", return_value=100.0):
            gpu_eta = self.scheduler.estimated_finish_delay(
                Device.GPU, job,
                {Device.CPU: (), Device.GPU: (), "incoming": ()},
                snapshot,
            )
        self.assertAlmostEqual(gpu_eta, 0.023)

    def test_busy_gpu_projects_future_same_model_arrivals_into_batch(self):
        self.scheduler._arrival_interval_ema_s["mobilenetv2"] = 0.001
        self.scheduler._arrival_interval_samples["mobilenetv2"] = 2
        cpu = WorkerState(Device.CPU, True, worker_id="cpu-0")
        gpu = WorkerState(
            Device.GPU,
            True,
            running_model_id="resnet50",
            running_started_s=99.990,
            running_batch_size=1,
            worker_id="gpu-0",
        )
        snapshot = ResourceSnapshot(
            100.0, 10.0, 500.0, 500.0,
            {Device.CPU: cpu, Device.GPU: gpu},
            {Device.CPU: (cpu,), Device.GPU: (gpu,)},
            100.0,
        )
        job = Job("candidate", "mobilenetv2", "candidate.jpg")
        with patch("edge_scheduler.runtime.schedulers.time.monotonic", return_value=100.0):
            eta = self.scheduler.estimated_finish_delay(
                Device.GPU, job, {Device.CPU: (), Device.GPU: ()}, snapshot)
        self.assertAlmostEqual(eta, 0.040)
        self.assertEqual(self.scheduler._last_gpu_projected_batch_size, 8)

    def test_arrival_interval_estimator_uses_per_model_timestamps(self):
        first = Job("first", "mobilenetv2", "first.jpg", arrival_time=10.000)
        second = Job("second", "mobilenetv2", "second.jpg", arrival_time=10.001)
        third = Job("third", "mobilenetv2", "third.jpg", arrival_time=10.002)
        self.scheduler._record_arrival(first)
        self.scheduler._record_arrival(second)
        self.scheduler._record_arrival(third)
        self.assertEqual(self.scheduler._arrival_interval_samples["mobilenetv2"], 2)
        self.assertAlmostEqual(
            self.scheduler._arrival_interval_ema_s["mobilenetv2"], 0.001)

    def test_manifest_arrival_offsets_take_precedence_over_replay_jitter(self):
        first = Job(
            "offset-first", "resnet50", "first.jpg",
            arrival_offset_s=0.0, arrival_time=20.000,
            arrival_schedule_provided=True)
        second = Job(
            "offset-second", "resnet50", "second.jpg",
            arrival_offset_s=0.001, arrival_time=20.020,
            arrival_schedule_provided=True)
        self.scheduler._record_arrival(first)
        self.scheduler._record_arrival(second)
        self.assertAlmostEqual(
            self.scheduler._arrival_interval_ema_s["resnet50"], 0.001)

    def test_zero_offset_burst_jitter_is_not_mistaken_for_steady_arrivals(self):
        first = Job(
            "burst-first", "mobilenetv2", "first.jpg",
            arrival_offset_s=0.0, arrival_time=30.0000,
            arrival_schedule_provided=True)
        second = Job(
            "burst-second", "mobilenetv2", "second.jpg",
            arrival_offset_s=0.0, arrival_time=30.0001,
            arrival_schedule_provided=True)
        third = Job(
            "burst-third", "mobilenetv2", "third.jpg",
            arrival_offset_s=0.0, arrival_time=30.0002,
            arrival_schedule_provided=True)
        self.scheduler._record_arrival(first)
        self.scheduler._record_arrival(second)
        self.scheduler._record_arrival(third)
        self.assertNotIn("mobilenetv2", self.scheduler._arrival_interval_ema_s)

    def test_running_batch_uses_batch_service_time_for_remaining_work(self):
        cpu = WorkerState(Device.CPU, True, worker_id="cpu-0")
        gpu = WorkerState(
            Device.GPU,
            True,
            running_model_id="mobilenetv2",
            running_started_s=99.990,
            running_batch_size=8,
            worker_id="gpu-0",
        )
        snapshot = ResourceSnapshot(
            100.0, 10.0, 500.0, 500.0,
            {Device.CPU: cpu, Device.GPU: gpu},
            {Device.CPU: (cpu,), Device.GPU: (gpu,)},
            100.0,
        )
        job = Job("candidate", "mobilenetv2", "candidate.jpg")
        with patch("edge_scheduler.runtime.schedulers.time.monotonic", return_value=100.0):
            eta = self.scheduler.estimated_finish_delay(
                Device.GPU, job, {Device.CPU: (), Device.GPU: ()}, snapshot)
        self.assertAlmostEqual(eta, 0.010 + 0.024)

    def test_decision_log_includes_t28_model_queue_telemetry(self):
        cpu = WorkerState(Device.CPU, True, worker_id="cpu-0")
        gpu = WorkerState(Device.GPU, True, worker_id="gpu-0")
        snapshot = ResourceSnapshot(
            100.0, 10.0, 500.0, 500.0,
            {Device.CPU: cpu, Device.GPU: gpu},
            {Device.CPU: (cpu,), Device.GPU: (gpu,)},
            100.0,
            {"mobilenetv2": {"queue_depth": 3, "oldest_age_ms": 12.5}},
        )
        job = Job("candidate", "mobilenetv2", "candidate.jpg")
        with patch("edge_scheduler.runtime.schedulers.time.monotonic", return_value=100.0):
            self.scheduler.choose_device(job, {Device.CPU: (), Device.GPU: ()}, snapshot)
        decision = self.scheduler.decisions[-1]
        self.assertEqual(decision["gpu_model_queue_depth"], 3)
        self.assertEqual(decision["gpu_model_queue_oldest_age_ms"], 12.5)


class BatchTelemetryTests(unittest.TestCase):
    def test_cli_requires_and_accepts_batch_service_profile(self):
        import contextlib
        import io
        from edge_scheduler.main import parse_args

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args([
                "--scheduler", "resource-aware",
                "--service-profile", "singleton.json",
                "--gpu-batch-size", "8",
                "--gpu-preprocess-workers", "4",
            ])
        args = parse_args([
            "--scheduler", "resource-aware",
            "--service-profile", "singleton.json",
            "--batch-service-profile", "batch.json",
            "--gpu-batch-size", "8",
            "--gpu-preprocess-workers", "4",
        ])
        self.assertEqual(args.gpu_batch_size, 8)
        self.assertEqual(args.batch_service_profile, Path("batch.json"))

    def test_worker_registry_tracks_collecting_then_running_batch(self):
        registry = WorkerRegistry()
        registry.set_ready(Device.GPU, "gpu-0")
        registry.set_collecting(Device.GPU, "mobilenetv2", 10.0, 3, "gpu-0")
        collecting = next(
            state for state in registry.snapshot_pools()[Device.GPU]
            if state.worker_id == "gpu-0"
        )
        self.assertEqual(collecting.collecting_model_id, "mobilenetv2")
        self.assertEqual(collecting.collecting_job_count, 3)
        registry.set_running(Device.GPU, "mobilenetv2", 10.1, "gpu-0", batch_size=8)
        running = next(
            state for state in registry.snapshot_pools()[Device.GPU]
            if state.worker_id == "gpu-0"
        )
        self.assertEqual(running.running_batch_size, 8)
        self.assertIsNone(running.collecting_model_id)

    def test_queue_snapshot_can_include_incoming_jobs(self):
        queues = JobQueues()
        job = Job("pending", "mobilenetv2", "image.jpg")
        queues.accept(job)
        snapshot = queues.queued_snapshot(include_incoming=True)
        self.assertEqual(snapshot["incoming"], (job,))
        self.assertEqual(snapshot[Device.GPU], ())

    def test_model_batch_queue_reports_collection_progress(self):
        queue = ModelBatchQueue()
        queue.put_nowait(Job("first", "mobilenetv2", "first.jpg"))
        queue.put_nowait(Job("second", "mobilenetv2", "second.jpg"))
        updates = []
        batch, _ = queue.get_batch(
            2, 0.01, timeout_s=0.01,
            on_collect=lambda model, count, started: updates.append((model, count, started)),
        )
        self.assertEqual([item[1] for item in updates], [1, 2])
        self.assertEqual(len(batch), 2)
        for _ in batch:
            queue.task_done()
        queue.join()


if __name__ == "__main__":
    unittest.main()
