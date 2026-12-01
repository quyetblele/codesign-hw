import contextlib
import csv
import io
import json
import os
from pathlib import Path
import sys
import threading
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import edge_scheduler.main as app
from edge_scheduler.core.models import Device, Job
from edge_scheduler.runtime.controller import Controller
from edge_scheduler.runtime.run_results import job_row, summarize_jobs


class FakeBackend:
    def __init__(self, device):
        self.device = device
        self.prepared = False
        self.closed = False
        self.prepare_error = False
        self.session_providers = {}
        self.release_infer = None

    def prepare(self):
        if self.prepare_error:
            raise RuntimeError("GPU initialization failed")
        self.prepared = True

    def infer(self, model_id, input_ref):
        if self.release_infer is not None:
            if not self.release_infer.wait(timeout=30.0):
                raise TimeoutError("test inference gate was never released")
        else:
            time.sleep(0.01)
        if input_ref == "missing.jpg":
            raise FileNotFoundError(input_ref)
        output = np.zeros((1, 1000), np.float32)
        output[0, 1 if self.device is Device.CPU else 2] = 1
        return output

    def close(self):
        self.closed = True


class MainPipelineTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.cpu, self.gpu = FakeBackend(Device.CPU), FakeBackend(Device.GPU)
        for name, backend in (("CPUBackend", self.cpu), ("GPUBackend", self.gpu)):
            patcher = patch.object(app, name, return_value=backend)
            patcher.start()
            self.addCleanup(patcher.stop)
        environment = patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""})
        environment.start()
        self.addCleanup(environment.stop)

    def run_main(self, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = app.main([
                "--jobs", "6", "--warmup", "1", "--monitor-interval", "0.01",
                "--no-gpu-telemetry", "--output-dir", str(self.directory),
                *arguments,
            ])
        directory = next(path for path in self.directory.iterdir() if path.is_dir())
        report = json.loads((directory / "summary.json").read_text())
        return code, directory, report

    def assert_closed(self, report):
        self.assertTrue(report["controller"]["closed"])
        self.assertEqual(report["controller"]["running_workers"], [])
        self.assertFalse(report["monitor"]["running"])
        self.assertFalse(report["logger"]["running"])
        self.assertTrue(self.cpu.closed and self.gpu.closed)

    def test_round_robin_routes_jobs_and_writes_all_artifacts(self):
        code, directory, report = self.run_main()
        self.assertEqual(code, 0, report)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["jobs"]["completed_jobs"], 6)
        self.assertTrue(report["jobs"]["reconciled"])
        with (directory / "jobs.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        rows.sort(key=lambda row: row["job_id"])
        self.assertEqual([row["device"] for row in rows], ["cpu", "gpu"] * 3)
        self.assertEqual([row["top1_class"] for row in rows], ["1", "2"] * 3)
        self.assertTrue(all(float(row["latency_s"]) >= float(row["execution_s"]) for row in rows))
        self.assertTrue((directory / "config.json").is_file())
        config = json.loads((directory / "config.json").read_text())
        self.assertNotIn("cuda_tf32", config)
        self.assertEqual(config["cuda_cudnn_conv_algo_search"], "EXHAUSTIVE")
        for package in ("numpy", "Pillow", "onnxruntime-gpu", "psutil",
                        "matplotlib", "protobuf", "flatbuffers", "sympy", "packaging"):
            self.assertIn(package, config["packages"])
        self.assertNotIn("nvidia-ml-py", config["packages"])
        with (directory / "resources.csv").open() as stream:
            samples = list(csv.DictReader(stream))
        self.assertGreater(len(samples), 0)
        self.assertTrue(any(json.loads(row["workers_json"])["cpu"]["available"] for row in samples))
        self.assertTrue(all(set(json.loads(row["queue_lengths_json"])) == {"incoming", "cpu", "gpu"}
                            for row in samples))
        self.assertEqual(report["logger"]["dropped_samples"], 0)
        self.assert_closed(report)

    def test_cpu_only_routes_all_jobs_to_cpu_without_preparing_gpu(self):
        code, directory, report = self.run_main("--scheduler", "cpu-only")
        self.assertEqual(code, 0, report)
        self.assertEqual(report["jobs"]["devices"]["cpu"]["completed"], 6)
        self.assertEqual(report["jobs"]["devices"]["gpu"]["assigned"], 0)
        self.assertTrue(self.cpu.prepared)
        self.assertFalse(self.gpu.prepared)
        config = json.loads((directory / "config.json").read_text())
        self.assertEqual(config["prepared_devices"], ["cpu"])
        self.assert_closed(report)

    def test_gpu_only_routes_all_jobs_to_gpu_without_preparing_cpu(self):
        code, directory, report = self.run_main("--scheduler", "gpu-only")
        self.assertEqual(code, 0, report)
        self.assertEqual(report["jobs"]["devices"]["gpu"]["completed"], 6)
        self.assertEqual(report["jobs"]["devices"]["cpu"]["assigned"], 0)
        self.assertTrue(self.gpu.prepared)
        self.assertFalse(self.cpu.prepared)
        config = json.loads((directory / "config.json").read_text())
        self.assertEqual(config["prepared_devices"], ["gpu"])
        self.assert_closed(report)

    def test_bad_input_is_logged_as_failed_jobs_and_nonzero_exit(self):
        code, directory, report = self.run_main("--input", "missing.jpg")
        self.assertEqual(code, 1)
        self.assertEqual(report["jobs"]["failed_jobs"], 6)
        self.assertEqual(report["jobs"]["completed_jobs"], 0)
        self.assertTrue(report["jobs"]["reconciled"])
        with (directory / "jobs.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(all(row["error"] == "missing.jpg" for row in rows))
        self.assert_closed(report)

    def test_prepare_failure_cleans_partial_startup_and_reports_zero_acceptance(self):
        self.gpu.prepare_error = True
        code, directory, report = self.run_main()
        self.assertEqual(code, 1)
        self.assertTrue(any("initialization failed" in error for error in report["errors"]))
        self.assertEqual(report["jobs"]["accepted_jobs"], 0)
        self.assertTrue((directory / "jobs.csv").read_text().startswith("job_id,"))
        self.assert_closed(report)

    def test_workload_timeout_still_drains_all_accepted_jobs(self):
        original = Controller.wait_all
        calls = []

        def wait(controller, timeout):
            calls.append(timeout)
            return False if len(calls) == 1 else original(controller, timeout)

        with patch.object(Controller, "wait_all", wait):
            code, _, report = self.run_main()
        self.assertEqual(code, 1)
        self.assertEqual(report["jobs"]["completed_jobs"], 6)
        self.assertTrue(any("workload timeout" in error for error in report["errors"]))
        self.assert_closed(report)

    def test_shutdown_timeout_saves_pending_jobs_and_retries_cleanup(self):
        original_close = Controller.close
        original_wait = Controller.wait_all
        checkpoints, waits, closes = [], [], []
        release = threading.Event()
        self.addCleanup(release.set)
        self.cpu.release_infer = release
        self.gpu.release_infer = release

        def wait(controller, timeout):
            waits.append(timeout)
            return False if len(waits) == 1 else original_wait(controller, timeout)

        def close(controller, timeout):
            closes.append(timeout)
            if len(closes) == 1:
                raise TimeoutError("test drain timeout")
            checkpoints.append(json.loads(next(self.directory.glob("*/summary.json")).read_text()))
            release.set()
            return original_close(controller, timeout)

        with patch.object(Controller, "wait_all", wait), patch.object(Controller, "close", close):
            code, _, report = self.run_main()
        self.assertEqual(code, 1)
        self.assertEqual(checkpoints[0]["status"], "draining")
        self.assertEqual(len(checkpoints[0]["jobs"]["unfinished_job_ids"]), 6)
        self.assertEqual(report["jobs"]["completed_jobs"], 6)
        self.assertTrue(report["jobs"]["reconciled"])
        self.assert_closed(report)

    def test_interrupt_stops_acceptance_and_drains_already_accepted_job(self):
        original = Controller.submit
        calls = []

        def submit(controller, job):
            calls.append(job)
            if len(calls) == 2:
                raise KeyboardInterrupt()
            return original(controller, job)

        with patch.object(Controller, "submit", submit):
            code, _, report = self.run_main()
        self.assertEqual(code, 130)
        self.assertEqual(report["status"], "interrupted")
        self.assertEqual(report["jobs"]["accepted_jobs"], 1)
        self.assertEqual(report["jobs"]["completed_jobs"], 1)
        self.assert_closed(report)

    def test_build_pipeline_rolls_back_partial_resource_construction(self):
        args = app.parse_args(["--live", "--no-gpu-telemetry"])
        failures = (
            ("GPUProbe", "probe construction failed"),
            ("ResourceMonitor", "monitor construction failed"),
            ("LiveDisplay", "display construction failed"),
        )
        owned_names = {"resource-csv-writer", "metrics-writer"}
        for component, message in failures:
            with self.subTest(component=component):
                run_dir = self.directory / component
                run_dir.mkdir()
                before = {thread.ident for thread in threading.enumerate()
                          if thread.name in owned_names}
                with patch.object(app, component, side_effect=RuntimeError(message)):
                    with self.assertRaisesRegex(RuntimeError, message):
                        build_args = args
                        app.build_pipeline(build_args, run_dir)
                after = {thread.ident for thread in threading.enumerate()
                         if thread.name in owned_names}
                self.assertEqual(after, before)

    def test_replay_artifact_write_failure_still_closes_pipeline(self):
        with patch.object(app, "write_replay_csv", side_effect=OSError("replay disk full")):
            code, _, report = self.run_main()
        self.assertEqual(code, 1)
        self.assertTrue(any("replay disk full" in error for error in report["errors"]))
        self.assert_closed(report)

    def test_gpu_probe_constructor_failure_closes_logger(self):
        from unittest.mock import Mock

        logger = Mock()
        args = app.parse_args(["--scheduler", "cpu-only", "--no-gpu-telemetry"])
        with patch.object(app, "ResourceCSVLogger", return_value=logger), (
            patch.object(app, "GPUProbe", side_effect=RuntimeError("probe init failed"))
        ):
            with self.assertRaisesRegex(RuntimeError, "probe init failed"):
                app.build_pipeline(args, self.directory)
        logger.close.assert_called_once_with()

    def test_monitor_constructor_failure_releases_resources(self):
        from unittest.mock import Mock

        logger, probe, collector = Mock(), Mock(), Mock()
        args = app.parse_args(["--scheduler", "cpu-only", "--no-gpu-telemetry"])
        with patch.object(app, "ResourceCSVLogger", return_value=logger), (
            patch.object(app, "GPUProbe", return_value=probe)
        ), patch.object(app, "MetricsCollector", return_value=collector), (
            patch.object(app, "ResourceMonitor", side_effect=RuntimeError("monitor init failed"))
        ):
            with self.assertRaisesRegex(RuntimeError, "monitor init failed"):
                app.build_pipeline(args, self.directory)

        collector.close.assert_called_once_with()
        probe.close.assert_called_once_with()
        logger.close.assert_called_once_with()

    def test_cleanup_error_does_not_hide_initial_setup_failure(self):
        from unittest.mock import Mock

        logger, probe, collector = Mock(), Mock(), Mock()
        probe.close.side_effect = OSError("probe cleanup failed")
        args = app.parse_args(["--scheduler", "cpu-only", "--no-gpu-telemetry"])
        with patch.object(app, "ResourceCSVLogger", return_value=logger), (
            patch.object(app, "GPUProbe", return_value=probe)
        ), patch.object(app, "MetricsCollector", return_value=collector), (
            patch.object(app, "ResourceMonitor", side_effect=RuntimeError("monitor init failed"))
        ):
            with self.assertRaisesRegex(RuntimeError, "monitor init failed") as raised:
                app.build_pipeline(args, self.directory)

        explanation = (
            " ".join(getattr(raised.exception, "cleanup_errors", ()))
            + " ".join(getattr(raised.exception, "__notes__", ()))
        )
        self.assertIn("probe cleanup failed", explanation)
        collector.close.assert_called_once_with()
        logger.close.assert_called_once_with()

    def test_resource_sink_failure_is_not_reported_as_success(self):
        with patch.object(app.ResourceCSVLogger, "record_resource", side_effect=OSError("disk full")):
            code, _, report = self.run_main()
        self.assertEqual(code, 1)
        self.assertEqual(report["jobs"]["completed_jobs"], 6)
        self.assertIn("disk full", report["monitor"]["sink_error"])
        self.assert_closed(report)

    def test_gpu_worker_pool_runs_through_main_and_closes_every_session(self):
        second_gpu = FakeBackend(Device.GPU)
        with patch.object(app, "GPUBackend", side_effect=[self.gpu, second_gpu]):
            code, _, report = self.run_main(
                "--scheduler", "gpu-only", "--gpu-workers", "2")
        self.assertEqual(code, 0, report)
        self.assertEqual(report["jobs"]["completed_jobs"], 6)
        self.assertEqual(report["controller"]["worker_counts"]["gpu"], 2)
        self.assertEqual(len(report["backend_pool_sessions"]["gpu"]), 2)
        self.assertTrue(self.gpu.prepared and second_gpu.prepared)
        self.assertTrue(self.gpu.closed and second_gpu.closed)
        self.assert_closed(report)

    def test_resource_aware_cli_accepts_capacity_aware_gpu_pool(self):
        args = app.parse_args([
            "--scheduler", "resource-aware", "--service-profile", "profile.json",
            "--gpu-workers", "2",
        ])
        self.assertEqual(args.gpu_workers, 2)
        self.assertEqual(args.scheduler, "resource-aware")

    def test_invalid_cli_values_fail_before_creating_output(self):
        for arguments in (["--jobs", "0"], ["--monitor-interval", "nan"],
                          ["--shutdown-timeout", "inf"], ["--models", "unknown"],
                          ["--input", "/absolute/image.jpg"],
                          ["--no-gpu-telemetry", "--require-gpu-metrics"],
                          ["--scheduler", "cpu-only", "--gpu-mem-limit-mb", "512"],
                          ["--scheduler", "cpu-only", "--cuda-arena-extend-strategy", "kSameAsRequested"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    app.parse_args(arguments)
                self.assertEqual(raised.exception.code, 2)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_single_model_cli_and_manifest_pass_active_model_ids_and_cuda_memory_options(self):
        with patch.object(app, "CPUBackend", return_value=self.cpu) as cpu_cls:
            with patch.object(app, "GPUBackend", return_value=self.gpu) as gpu_cls:
                code, directory, report = self.run_main(
                    "--models", "mobilenetv2",
                    "--cudnn-conv-algo-search", "HEURISTIC",
                    "--gpu-mem-limit-mb", "512",
                    "--cuda-arena-extend-strategy", "kSameAsRequested",
                )
        self.assertEqual(code, 0, report)
        self.assertEqual(report["prepared_models"], ["mobilenetv2"])
        self.assertEqual(cpu_cls.call_args.kwargs["model_ids"], ("mobilenetv2",))
        self.assertEqual(gpu_cls.call_args.kwargs["model_ids"], ("mobilenetv2",))
        self.assertEqual(gpu_cls.call_args.kwargs["cudnn_conv_algo_search"], "HEURISTIC")
        self.assertEqual(gpu_cls.call_args.kwargs["gpu_mem_limit_mb"], 512)
        self.assertEqual(gpu_cls.call_args.kwargs["cuda_arena_extend_strategy"], "kSameAsRequested")
        self.assertNotIn("gpu_mem_limit_mb", cpu_cls.call_args.kwargs)
        self.assertNotIn("cuda_arena_extend_strategy", cpu_cls.call_args.kwargs)
        config = json.loads((directory / "config.json").read_text())
        self.assertEqual(config["cuda_cudnn_conv_algo_search"], "HEURISTIC")

        from edge_scheduler.workload.manifest import WorkloadItem, WorkloadManifest

        manifest_path = self.directory / "single_model_manifest.json"
        WorkloadManifest(
            "batch", 0, (WorkloadItem("m1", "resnet50", "inputs/test.jpg", 0.0),)
        ).save(manifest_path)
        manifest_out = self.directory / "manifest_run"
        manifest_out.mkdir()
        with patch.object(app, "CPUBackend", return_value=self.cpu) as cpu_cls:
            with patch.object(app, "GPUBackend", return_value=self.gpu) as gpu_cls:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = app.main([
                        "--manifest", str(manifest_path),
                        "--warmup", "1",
                        "--monitor-interval", "0.01",
                        "--no-gpu-telemetry",
                        "--output-dir", str(manifest_out),
                    ])
        run_dir = next(path for path in manifest_out.iterdir() if path.is_dir())
        manifest_report = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(code, 0, manifest_report)
        self.assertEqual(manifest_report["prepared_models"], ["resnet50"])
        self.assertEqual(cpu_cls.call_args.kwargs["model_ids"], ("resnet50",))
        self.assertEqual(gpu_cls.call_args.kwargs["model_ids"], ("resnet50",))

    def test_require_gpu_metrics_validates_tegra_gpu_utilization_pct(self):
        from edge_scheduler.monitoring.gpu_probe import GPUProbe

        load_file = self.directory / "tegra_load"
        load_file.write_text("450\n", encoding="ascii")
        out_ok = self.directory / "require_ok"
        out_ok.mkdir()
        with patch.object(
            app, "GPUProbe",
            side_effect=lambda **kwargs: GPUProbe(load_paths=(load_file,), **kwargs),
        ):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = app.main([
                    "--jobs", "2", "--warmup", "1", "--monitor-interval", "0.01",
                    "--require-gpu-metrics", "--output-dir", str(out_ok),
                ])
        run_ok = next(path for path in out_ok.iterdir() if path.is_dir())
        report_ok = json.loads((run_ok / "summary.json").read_text())
        self.assertEqual(code, 0, report_ok)
        self.assertGreater(
            report_ok["resources"]["metrics"]["gpu_utilization_pct"]["valid_samples"], 0
        )

        out_fail = self.directory / "require_fail"
        out_fail.mkdir()
        with patch.object(
            app, "GPUProbe",
            side_effect=lambda **kwargs: GPUProbe(
                load_paths=(self.directory / "missing_tegra_load",), **kwargs
            ),
        ):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code_fail = app.main([
                    "--jobs", "2", "--warmup", "1", "--monitor-interval", "0.01",
                    "--require-gpu-metrics", "--output-dir", str(out_fail),
                ])
        run_fail = next(path for path in out_fail.iterdir() if path.is_dir())
        report_fail = json.loads((run_fail / "summary.json").read_text())
        self.assertEqual(code_fail, 1)
        self.assertTrue(
            any("Tegra GPU utilization telemetry required" in err for err in report_fail["errors"])
        )


class RunResultsTest(unittest.TestCase):
    def test_metrics_use_successful_jobs_but_throughput_includes_last_failure(self):
        jobs = []
        for index, (arrival, dispatch, started, finished) in enumerate(((1, 2, 3, 5), (2, 2.5, 3, 6))):
            job = Job(str(index), "mobilenetv2", "image", arrival_time=arrival)
            job.mark_scheduled(Device.CPU, dispatch)
            job.mark_running(started)
            job.mark_completed(np.zeros((1, 1000), np.float32), finished)
            jobs.append(job)
        failed = Job("failed", "mobilenetv2", "image", arrival_time=3)
        failed.mark_failed("dispatch failure", 7)
        jobs.append(failed)
        summary = summarize_jobs(jobs, 3, 3)
        self.assertAlmostEqual(summary["throughput_jobs_s"], 2 / 6)
        self.assertAlmostEqual(summary["failure_rate"], 1 / 3)
        self.assertEqual(summary["successful_job_metrics"]["latency_ms"]["p95"], 4000)
        self.assertEqual(summary["successful_job_metrics"]["execution_ms"]["mean"], 2500)
        self.assertIsNone(job_row(failed)["execution_s"])
        self.assertTrue(summary["reconciled"])


@unittest.skipUnless(os.environ.get("T06_TEST_GPU") == "1" and os.environ.get("T08_TEST_GPU", "1") == "1",
                     "set T06_TEST_GPU=1 T08_TEST_GPU=1 for the real Jetson controller/ONNX/Tegra pipeline")
class RealPipelineIntegrationTest(unittest.TestCase):
    def test_three_policies_with_real_backends_resources_and_cuda_traces(self):
        with tempfile.TemporaryDirectory() as temporary:
            for policy in ("cpu-only", "gpu-only", "round-robin"):
                with self.subTest(policy=policy):
                    output = Path(temporary) / policy
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        code = app.main(["--scheduler", policy, "--jobs", "4", "--warmup", "1",
                                         "--monitor-interval", "0.05", "--require-gpu-metrics",
                                         "--profile", "--output-dir", str(output)])
                    directory = next(path for path in output.iterdir() if path.is_dir())
                    report = json.loads((directory / "summary.json").read_text())
                    self.assertEqual(code, 0, report)
                    self.assertEqual(report["jobs"]["completed_jobs"], 4)
                    self.assertTrue(report["jobs"]["reconciled"])
                    self.assertEqual(report["controller"]["running_workers"], [])
                    self.assertFalse(report["monitor"]["running"])
                    self.assertFalse(report["logger"]["running"])
                    expected_cpu = 4 if policy == "cpu-only" else 0 if policy == "gpu-only" else 2
                    self.assertEqual(report["jobs"]["devices"]["cpu"]["assigned"], expected_cpu)
                    self.assertGreater(report["resources"]["metrics"]["gpu_utilization_pct"]["valid_samples"], 0)
                    if policy == "cpu-only":
                        self.assertEqual(report["session_providers"]["gpu"], {})
                        self.assertEqual(report["profiles"]["gpu"], {})
                    else:
                        if policy == "gpu-only":
                            self.assertEqual(report["session_providers"]["cpu"], {})
                        else:
                            self.assertEqual(set(report["session_providers"]["cpu"]), {"mobilenetv2", "resnet50"})
                        for model in ("mobilenetv2", "resnet50"):
                            self.assertTrue(report["profiles"]["gpu"][model]["cuda_compute_verified"])


if __name__ == "__main__":
    unittest.main()
