"""T14 acceptance: terminal accounting, failure isolation and retryable shutdown."""
from collections import Counter, defaultdict
import threading
import unittest

from edge_scheduler.core.contracts import EventKind
from edge_scheduler.core.models import Device, Job, JobStatus
from edge_scheduler.runtime.controller import Controller
from edge_scheduler.runtime.schedulers import CpuOnlyScheduler, RoundRobinScheduler


class Backend:
    def __init__(self, device, gate=None):
        self.device = device
        self.gate = gate
        self.prepared = False
        self.closed = False

    def prepare(self):
        self.prepared = True

    def infer(self, model_id, input_ref):
        if self.gate is not None:
            started, release = self.gate
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test gate was never released")
        if input_ref == "error":
            raise ValueError("injected failure")
        return [model_id, input_ref]

    def close(self):
        self.closed = True


def audit(controller, submitted):
    accepted, terminal = controller.queues.reconcile()
    assert accepted == terminal == len(submitted), (accepted, terminal, len(submitted))
    events = defaultdict(list)
    for event in controller.events:
        events[event.job_id].append(event.kind)
    assert set(events) == {job.job_id for job in submitted}
    for job in submitted:
        kinds = events[job.job_id]
        assert kinds[0] is EventKind.ACCEPTED
        assert kinds.count(EventKind.ACCEPTED) == 1
        assert sum(k in (EventKind.COMPLETED, EventKind.FAILED) for k in kinds) == 1
        assert kinds[-1] in (EventKind.COMPLETED, EventKind.FAILED)
        assert job.terminal
    assert not controller.diagnostics["running_workers"]


class T14Reliability(unittest.TestCase):
    def test_mixed_runtime_failures_have_one_terminal_event_each(self):
        cpu, gpu = Backend(Device.CPU), Backend(Device.GPU)
        controller = Controller(RoundRobinScheduler(), {Device.CPU: cpu, Device.GPU: gpu})
        controller.start()
        jobs = [
            Job(f"mixed-{i}", "resnet50" if i % 2 else "mobilenetv2",
                "error" if i % 13 == 0 else "inputs/test.jpg")
            for i in range(130)
        ]
        try:
            for job in jobs:
                controller.submit(job)
            controller.request_shutdown()
        finally:
            controller.close(timeout=10)
        audit(controller, jobs)
        self.assertEqual(sum(job.status is JobStatus.FAILED for job in jobs), 10)
        self.assertTrue(cpu.closed and gpu.closed)
        self.assertEqual(Counter(event.kind for event in controller.events)[EventKind.ACCEPTED], 130)

    def test_scheduler_errors_fail_jobs_without_poisoning_pipeline(self):
        class RejectEverySeventh:
            def __init__(self):
                self.n = 0
            def choose_device(self, job, queued_jobs, snapshot=None):
                self.n += 1
                if self.n % 7 == 0:
                    raise RuntimeError("policy rejected")
                return Device.CPU if self.n % 2 else Device.GPU

        cpu, gpu = Backend(Device.CPU), Backend(Device.GPU)
        controller = Controller(RejectEverySeventh(), {Device.CPU: cpu, Device.GPU: gpu})
        controller.start()
        jobs = [Job(f"policy-{i}", "mobilenetv2", "inputs/test.jpg") for i in range(70)]
        try:
            for job in jobs:
                controller.submit(job)
        finally:
            controller.close(timeout=10)
        audit(controller, jobs)
        failures = [job for job in jobs if job.status is JobStatus.FAILED]
        self.assertEqual(len(failures), 10)
        self.assertTrue(all("policy rejected" in job.error for job in failures))
        self.assertTrue(all(job.status is JobStatus.COMPLETED for job in jobs if job not in failures))

    def test_timeout_preserves_jobs_until_shutdown_can_retry(self):
        started, release = threading.Event(), threading.Event()
        cpu = Backend(Device.CPU, gate=(started, release))
        gpu = Backend(Device.GPU)
        controller = Controller(CpuOnlyScheduler(), {Device.CPU: cpu, Device.GPU: gpu})
        controller.start()
        jobs = [Job(f"blocked-{i}", "mobilenetv2", "inputs/test.jpg") for i in range(3)]
        try:
            for job in jobs:
                controller.submit(job)
            controller.dispatch_pending()
            self.assertTrue(started.wait(timeout=2))
            with self.assertRaises(TimeoutError):
                controller.close(timeout=0.001)
            self.assertFalse(controller.accepting_jobs)
            self.assertEqual(controller.queues.reconcile()[0], 3)
            self.assertFalse(controller.diagnostics["closed"])
        finally:
            release.set()
            controller.close(timeout=10)
        audit(controller, jobs)
        controller.close(timeout=1)
        self.assertTrue(cpu.closed and gpu.closed)


if __name__ == "__main__":
    unittest.main()
