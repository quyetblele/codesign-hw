import unittest
from unittest.mock import patch
import math
from edge_scheduler.core.models import Device, Job
from edge_scheduler.core.interfaces import ResourceSnapshot, WorkerState
from edge_scheduler.runtime.schedulers import ResourceAwareScheduler, ServiceTimeProfile

class T13Tests(unittest.TestCase):
    def setUp(self):
        self.profile=ServiceTimeProfile({("mobilenetv2",Device.CPU):0.05,("mobilenetv2",Device.GPU):0.01})
        self.scheduler=ResourceAwareScheduler(self.profile)
        self.job=Job("test","mobilenetv2","inputs/test.jpg")
    def test_choose_gpu_idle(self):
        self.assertEqual(self.scheduler.choose_device(self.job, {Device.CPU:(),Device.GPU:()}),Device.GPU)
    def test_cpu_when_gpu_congested(self):
        queued=[Job(str(i),"mobilenetv2","inputs/test.jpg") for i in range(6)]
        self.assertEqual(self.scheduler.choose_device(self.job,{Device.CPU:(),Device.GPU:queued}),Device.CPU)
    def test_unavailable_gpu(self):
        snap=ResourceSnapshot(100,0,500,500,{Device.GPU:WorkerState(Device.GPU,False)})
        with patch("edge_scheduler.runtime.schedulers.time.monotonic",return_value=100):
            self.assertEqual(self.scheduler.choose_device(self.job,{},snap),Device.CPU)
    def test_unknown_running_not_zero(self):
        snap=ResourceSnapshot(100,0,500,500,{Device.GPU:WorkerState(Device.GPU,True,running_model_id="mobilenetv2")})
        with patch("edge_scheduler.runtime.schedulers.time.monotonic",return_value=100):
            self.assertAlmostEqual(self.scheduler.estimated_finish_delay(Device.GPU,self.job,{},snap),.02)
    def test_nonfinite_profile(self):
        for value in (float("nan"),float("inf"),0,-1):
            with self.assertRaises(ValueError):
                ServiceTimeProfile({("mobilenetv2",Device.GPU):value}).estimate("mobilenetv2",Device.GPU)
    def test_decision_log(self):
        self.scheduler.choose_device(self.job,{})
        self.assertEqual(self.scheduler.decisions[-1]["selected_device"],"gpu")

    def test_capacity_aware_pool_changes_device_choice(self):
        profile = ServiceTimeProfile({
            ("mobilenetv2", Device.CPU): 0.08,
            ("mobilenetv2", Device.GPU): 0.05,
            ("resnet50", Device.CPU): 0.20,
            ("resnet50", Device.GPU): 0.10,
        })
        queued = Job("queued", "resnet50", "inputs/test.jpg")
        current = Job("current", "mobilenetv2", "inputs/test.jpg")
        cpu_state = WorkerState(Device.CPU, True, worker_id="cpu-0")
        gpu_states = (
            WorkerState(Device.GPU, True, worker_id="gpu-0"),
            WorkerState(Device.GPU, True, worker_id="gpu-1"),
        )
        single_snapshot = ResourceSnapshot(
            100, 0, 500, 500,
            {Device.CPU: cpu_state, Device.GPU: WorkerState(Device.GPU, True)},
            {Device.CPU: (cpu_state,), Device.GPU: gpu_states[:1]},
            100,
        )
        pooled_snapshot = ResourceSnapshot(
            100, 0, 500, 500,
            {Device.CPU: cpu_state, Device.GPU: WorkerState(Device.GPU, True)},
            {Device.CPU: (cpu_state,), Device.GPU: gpu_states},
            100,
        )
        single = ResourceAwareScheduler(profile, worker_counts={Device.CPU: 1, Device.GPU: 1})
        pooled = ResourceAwareScheduler(profile, worker_counts={Device.CPU: 1, Device.GPU: 2})
        queued_jobs = {Device.CPU: (), Device.GPU: (queued,)}
        with patch("edge_scheduler.runtime.schedulers.time.monotonic", return_value=100):
            self.assertEqual(single.choose_device(current, queued_jobs, single_snapshot), Device.CPU)
            self.assertEqual(pooled.choose_device(current, queued_jobs, pooled_snapshot), Device.GPU)

    def test_missing_pool_telemetry_does_not_invent_idle_gpu_capacity(self):
        cpu = WorkerState(Device.CPU, True, worker_id="cpu-0")
        gpu = WorkerState(Device.GPU, True, estimated_remaining_known=False)
        snapshot = ResourceSnapshot(
            100, 0, 500, 500,
            {Device.CPU: cpu, Device.GPU: gpu},
            {}, 100,
        )
        scheduler = ResourceAwareScheduler(
            self.profile, worker_counts={Device.CPU: 1, Device.GPU: 2})
        with patch("edge_scheduler.runtime.schedulers.time.monotonic", return_value=100):
            self.assertTrue(math.isinf(
                scheduler.estimated_finish_delay(Device.GPU, self.job, {}, snapshot)))

    def test_capacity_aware_pool_counts_only_healthy_workers(self):
        profile = ServiceTimeProfile({
            ("mobilenetv2", Device.CPU): 0.05,
            ("mobilenetv2", Device.GPU): 0.01,
        })
        cpu = WorkerState(Device.CPU, True, worker_id="cpu-0")
        gpu_states = (
            WorkerState(Device.GPU, False, worker_id="gpu-0"),
            WorkerState(Device.GPU, True, worker_id="gpu-1"),
        )
        snapshot = ResourceSnapshot(
            100, 0, 500, 500,
            {Device.CPU: cpu, Device.GPU: WorkerState(Device.GPU, True)},
            {Device.CPU: (cpu,), Device.GPU: gpu_states},
            100,
        )
        scheduler = ResourceAwareScheduler(profile, worker_counts={Device.CPU: 1, Device.GPU: 2})
        with patch("edge_scheduler.runtime.schedulers.time.monotonic", return_value=100):
            self.assertAlmostEqual(
                scheduler.estimated_finish_delay(Device.GPU, self.job, {}, snapshot), 0.01)

    def test_pool_state_timestamp_can_be_fresh_when_hardware_sample_is_old(self):
        cpu = WorkerState(Device.CPU, True, worker_id="cpu-0")
        gpu = WorkerState(Device.GPU, True, worker_id="gpu-0")
        snapshot = ResourceSnapshot(
            1, 0, 500, 500, {Device.CPU: cpu, Device.GPU: gpu},
            {Device.CPU: (cpu,), Device.GPU: (gpu,)}, 100,
        )
        scheduler = ResourceAwareScheduler(self.profile, max_snapshot_age_s=1)
        with patch("edge_scheduler.runtime.schedulers.time.monotonic", return_value=100):
            self.assertEqual(scheduler.choose_device(self.job, {}, snapshot), Device.GPU)

    def test_invalid_worker_counts(self):
        for counts in (
            {Device.GPU: 0}, {Device.GPU: True}, {"gpu": 2}, {Device.GPU: 1.5},
        ):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                ResourceAwareScheduler(self.profile, worker_counts=counts)

    def test_both_unavailable(self):
        snap=ResourceSnapshot(100,0,500,500,{d:WorkerState(d,False) for d in Device})
        with patch("edge_scheduler.runtime.schedulers.time.monotonic",return_value=100):
            with self.assertRaises(RuntimeError):
                self.scheduler.choose_device(self.job,{},snap)
if __name__=="__main__":
    unittest.main()
