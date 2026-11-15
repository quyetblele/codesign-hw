import threading
import time
import unittest

from edge_scheduler.core.models import Device, Job, JobStatus
from edge_scheduler.monitoring.monitoring_models import WorkerRegistry
from edge_scheduler.runtime.controller import Controller
from edge_scheduler.runtime.schedulers import GpuOnlyScheduler, ResourceAwareScheduler, ServiceTimeProfile


class PoolBackend:
    def __init__(self, device, *, barrier=None, prepare_error=False, fail_first=False):
        self.device = device
        self.barrier = barrier
        self.prepare_error = prepare_error
        self.fail_first = fail_first
        self.prepared = False
        self.closed = False
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.barrier_passed = False
        self.lock = threading.Lock()

    def prepare(self):
        if self.prepare_error:
            raise RuntimeError("pool prepare failed")
        self.prepared = True

    def infer(self, model_id, input_ref):
        with self.lock:
            self.calls += 1
            call_number = self.calls
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.barrier is not None and call_number == 1:
                self.barrier.wait(timeout=2)
                self.barrier_passed = True
            if self.fail_first and call_number == 1:
                raise RuntimeError("injected GPU session failure")
            time.sleep(0.005)
            return (model_id, input_ref, self.device.value)
        finally:
            with self.lock:
                self.active -= 1

    def close(self):
        self.closed = True


def make_controller(gpu_workers=2, *, scheduler=None, barrier=None, fail_second=False):
    cpu = PoolBackend(Device.CPU)
    gpus = [
        PoolBackend(Device.GPU, barrier=barrier),
        PoolBackend(Device.GPU, barrier=barrier, prepare_error=fail_second),
    ][:gpu_workers]
    controller = Controller(
        scheduler or GpuOnlyScheduler(),
        {Device.CPU: cpu, Device.GPU: gpus[0]},
        worker_backends={Device.CPU: (cpu,), Device.GPU: tuple(gpus)},
    )
    return controller, cpu, gpus


class ControllerGPUWorkerPoolTests(unittest.TestCase):
    def test_two_workers_use_distinct_backends_concurrently_and_drain(self):
        barrier = threading.Barrier(2)
        controller, cpu, gpus = make_controller(barrier=barrier)
        controller.start()
        jobs = [Job(f"gpu-{index}", "resnet50", f"image-{index}") for index in range(20)]
        for job in jobs:
            controller.submit(job)
        self.assertTrue(controller.wait_all(timeout=5))
        self.assertTrue(all(job.status is JobStatus.COMPLETED for job in jobs))
        self.assertTrue(all(backend.calls > 0 for backend in gpus))
        self.assertTrue(all(backend.barrier_passed for backend in gpus))
        self.assertEqual(controller.diagnostics["worker_counts"]["gpu"], 2)
        controller.close()
        self.assertTrue(cpu.closed)
        self.assertTrue(all(backend.closed for backend in gpus))
        self.assertEqual(controller.diagnostics["running_workers"], [])

    def test_second_worker_prepare_failure_closes_all_attempted_sessions(self):
        controller, _, gpus = make_controller(fail_second=True)
        with self.assertRaisesRegex(RuntimeError, "pool prepare failed"):
            controller.start()
        self.assertTrue(gpus[0].closed)
        self.assertTrue(gpus[1].closed)
        self.assertFalse(controller._workers)
        controller.close()

    def test_failed_worker_becomes_unavailable_while_sibling_keeps_processing(self):
        from edge_scheduler.runtime.backend_adapter import MonitoredBackend

        barrier = threading.Barrier(2)
        registry = WorkerRegistry()
        cpu_raw = PoolBackend(Device.CPU)
        bad_raw = PoolBackend(Device.GPU, barrier=barrier, fail_first=True)
        good_raw = PoolBackend(Device.GPU, barrier=barrier)
        cpu = MonitoredBackend(cpu_raw, registry, "cpu-0")
        bad = MonitoredBackend(bad_raw, registry, "gpu-0")
        good = MonitoredBackend(good_raw, registry, "gpu-1")
        controller = Controller(
            GpuOnlyScheduler(), {Device.CPU: cpu, Device.GPU: bad},
            worker_backends={Device.CPU: (cpu,), Device.GPU: (bad, good)},
        )
        controller.start()
        jobs = [Job(f"failure-{index}", "resnet50", f"image-{index}") for index in range(20)]
        for job in jobs:
            controller.submit(job)
        self.assertTrue(controller.wait_all(timeout=5))
        self.assertGreater(good_raw.calls, 0)
        self.assertTrue(any(job.status is JobStatus.FAILED for job in jobs))
        self.assertTrue(any(job.status is JobStatus.COMPLETED for job in jobs))
        self.assertTrue(registry.snapshot()[Device.GPU].available)
        self.assertIsNone(registry.snapshot()[Device.GPU].running_model_id)
        controller.close()
        self.assertTrue(cpu_raw.closed and bad_raw.closed and good_raw.closed)

    def test_duplicate_backend_instance_is_rejected(self):
        cpu = PoolBackend(Device.CPU)
        gpu = PoolBackend(Device.GPU)
        with self.assertRaisesRegex(ValueError, "distinct backend instance"):
            Controller(
                GpuOnlyScheduler(),
                {Device.CPU: cpu, Device.GPU: gpu},
                worker_backends={Device.CPU: (cpu,), Device.GPU: (gpu, gpu)},
            )

    def test_resource_aware_scheduler_accepts_worker_pool(self):
        cpu = PoolBackend(Device.CPU)
        gpu0, gpu1 = PoolBackend(Device.GPU), PoolBackend(Device.GPU)
        scheduler = ResourceAwareScheduler(ServiceTimeProfile({
            ("resnet50", Device.CPU): 0.1,
            ("resnet50", Device.GPU): 0.01,
        }), worker_counts={Device.CPU: 1, Device.GPU: 2})
        controller = Controller(
            scheduler,
            {Device.CPU: cpu, Device.GPU: gpu0},
            worker_backends={Device.CPU: (cpu,), Device.GPU: (gpu0, gpu1)},
        )
        self.assertEqual(controller.backend_pools[Device.GPU], (gpu0, gpu1))
        self.assertTrue(scheduler.supports_worker_pools)


class WorkerRegistryPoolTests(unittest.TestCase):
    def test_device_available_while_any_worker_is_healthy(self):
        registry = WorkerRegistry()
        registry.set_ready(Device.GPU, "gpu-0")
        registry.set_ready(Device.GPU, "gpu-1")
        self.assertTrue(registry.snapshot()[Device.GPU].available)
        registry.set_unavailable(Device.GPU, "gpu-0")
        self.assertTrue(registry.snapshot()[Device.GPU].available)
        registry.set_unavailable(Device.GPU, "gpu-1")
        self.assertFalse(registry.snapshot()[Device.GPU].available)

    def test_multiple_running_workers_are_not_misrepresented_as_one(self):
        registry = WorkerRegistry()
        registry.set_ready(Device.GPU, "gpu-0")
        registry.set_ready(Device.GPU, "gpu-1")
        registry.set_running(Device.GPU, "mobilenetv2", 10.0, "gpu-0")
        state = registry.snapshot()[Device.GPU]
        self.assertEqual(state.running_model_id, "mobilenetv2")
        registry.set_running(Device.GPU, "resnet50", 11.0, "gpu-1")
        state = registry.snapshot()[Device.GPU]
        self.assertTrue(state.available)
        self.assertIsNone(state.running_model_id)
        self.assertFalse(state.estimated_remaining_known)


if __name__ == "__main__":
    unittest.main()
