from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edge_scheduler.monitoring.gpu_probe import GPUProbe
from edge_scheduler.monitoring.system_probe import SystemProbe


class SystemProbeTest(unittest.TestCase):
    def setUp(self):
        self.api = MagicMock()
        self.api.cpu_count.return_value = 8
        self.api.cpu_percent.return_value = 25.0
        self.api.virtual_memory.return_value = SimpleNamespace(
            total=8_000_000_000, available=3_000_000_000, free=100_000_000, percent=62.5
        )
        self.process = self.api.Process.return_value
        self.process.memory_info.return_value = SimpleNamespace(rss=120_000_000)
        self.process.cpu_percent.return_value = 240.0
        self.probe = SystemProbe(self.api)

    def test_units_available_ram_and_multicore_process_cpu(self):
        self.probe.start()
        sample = self.probe.read()
        self.assertEqual(sample.values["ram_free_mb"], 3000)
        self.assertEqual(sample.values["process_rss_mb"], 120)
        self.assertEqual(self.probe.metadata["memory_unit"], "MB (bytes / 1000000)")
        self.assertEqual(sample.values["process_cpu_pct"], 240)
        self.assertEqual(sample.errors, {})
        self.assertTrue(
            all(call.kwargs == {"interval": None} for call in self.api.cpu_percent.call_args_list)
        )

    def test_failed_prime_does_not_publish_first_zero(self):
        self.api.cpu_percent.side_effect = [OSError("initial failure"), 0.0, 20.0]
        self.probe.start()
        first = self.probe.read()
        self.assertIsNone(first.values["cpu_load_pct"])
        self.assertEqual(first.errors["cpu_load_pct"], "warming_up")
        self.assertEqual(self.probe.read().values["cpu_load_pct"], 20)

    def test_memory_failure_preserves_cpu(self):
        self.probe.start()
        self.api.virtual_memory.side_effect = PermissionError()
        sample = self.probe.read()
        self.assertEqual(sample.values["cpu_load_pct"], 25)
        self.assertIsNone(sample.values["ram_free_mb"])
        self.assertEqual(sample.errors["ram_free_mb"], "permission_denied")

    def test_process_permission_and_exit_are_field_errors(self):
        self.probe.start()
        self.process.memory_info.side_effect = psutil.AccessDenied(123)
        self.process.cpu_percent.side_effect = psutil.NoSuchProcess(123)
        sample = self.probe.read()
        self.assertEqual(sample.errors["process_rss_mb"], "permission_denied")
        self.assertEqual(sample.errors["process_cpu_pct"], "process_unavailable")
        self.assertEqual(sample.values["ram_free_mb"], 3000)

    def test_invalid_values_are_not_fabricated_zero(self):
        self.probe.start()
        self.api.cpu_percent.return_value = float("nan")
        self.process.cpu_percent.return_value = -1
        sample = self.probe.read()
        self.assertIsNone(sample.values["cpu_load_pct"])
        self.assertEqual(sample.errors["process_cpu_pct"], "invalid_value")


class GPUProbeTest(unittest.TestCase):
    def setUp(self):
        self.api = MagicMock()
        self.api.nvmlDeviceGetName.return_value = b"Test GPU"
        self.api.nvmlDeviceGetUUID.return_value = "GPU-test"
        self.api.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(
            total=4_294_967_296, used=1_073_741_824, free=3_221_225_472
        )
        self.api.nvmlDeviceGetUtilizationRates.return_value = SimpleNamespace(gpu=50)
        self.probe = GPUProbe(api=self.api)

    def test_read_units_metadata_and_cleanup(self):
        self.probe.start()
        self.probe.start()
        sample = self.probe.read()
        self.assertAlmostEqual(sample.values["gpu_memory_total_mb"], 4294.967296)
        self.assertAlmostEqual(sample.values["gpu_memory_used_mb"], 1073.741824)
        self.assertAlmostEqual(sample.values["gpu_memory_free_mb"], 3221.225472)
        self.assertEqual(self.probe.metadata["memory_unit"], "MB (bytes / 1000000)")
        self.assertEqual(sample.values["gpu_utilization_pct"], 50)
        self.assertEqual(self.probe.metadata["name"], "Test GPU")
        self.probe.close()
        self.probe.close()
        self.api.nvmlInit.assert_called_once()
        self.api.nvmlShutdown.assert_called_once()

    def test_unsupported_utilization_keeps_memory(self):
        self.api.nvmlDeviceGetUtilizationRates.side_effect = type(
            "NVMLError_NotSupported", (Exception,), {}
        )()
        self.probe.start()
        sample = self.probe.read()
        self.assertAlmostEqual(sample.values["gpu_memory_free_mb"], 3221.225472)
        self.assertIsNone(sample.values["gpu_utilization_pct"])
        self.assertEqual(sample.errors["gpu_utilization_pct"], "not_supported")
        self.probe.close()

    def test_memory_failure_keeps_utilization(self):
        self.api.nvmlDeviceGetMemoryInfo.side_effect = type(
            "NVMLError_NoPermission", (Exception,), {}
        )()
        self.probe.start()
        sample = self.probe.read()
        self.assertEqual(sample.errors["gpu_memory_free_mb"], "permission_denied")
        self.assertEqual(sample.values["gpu_utilization_pct"], 50)
        self.probe.close()

    def test_driver_or_library_missing_does_not_raise(self):
        for name, reason in (
            ("NVMLError_DriverNotLoaded", "driver_unavailable"),
            ("NVMLError_LibraryNotFound", "library_unavailable"),
        ):
            self.api.nvmlInit.side_effect = type(name, (Exception,), {})()
            self.probe.start()
            sample = self.probe.read()
            self.assertTrue(all(value is None for value in sample.values.values()))
            self.assertEqual(set(sample.errors.values()), {reason})
            self.probe.close()
        self.api.nvmlShutdown.assert_not_called()

    def test_uuid_selection_and_handle_failure_cleanup(self):
        probe = GPUProbe(api=self.api, device_uuid="GPU-selected")
        self.api.nvmlDeviceGetHandleByUUID.side_effect = type(
            "NVMLError_NotFound", (Exception,), {}
        )()
        probe.start()
        self.assertEqual(probe.read().errors["gpu_memory_free_mb"], "device_not_found")
        probe.close()
        self.api.nvmlDeviceGetHandleByUUID.assert_called_once_with("GPU-selected")
        self.api.nvmlShutdown.assert_called_once()

    def test_tegra_sysfs_fallback_when_nvml_import_fails(self):
        load_path = Path("/sys/devices/gpu.0/load")
        with patch.dict(sys.modules, {"pynvml": None}), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.exists",
            lambda candidate: str(candidate) == str(load_path),
        ), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.read_text",
            lambda candidate, encoding=None: "725",
        ):
            probe = GPUProbe()
            probe.start()
            sample = probe.read()

        self.assertEqual(probe.metadata["name"], "NVIDIA Tegra GPU (sysfs)")
        self.assertEqual(probe.metadata["tegra_load_path"], str(load_path))
        self.assertEqual(probe._unavailable, "tegra_sysfs_active")
        self.assertFalse(probe._initialized)
        self.assertEqual(sample.values["gpu_utilization_pct"], 72.5)
        for key in ("gpu_memory_total_mb", "gpu_memory_used_mb", "gpu_memory_free_mb"):
            self.assertIsNone(sample.values[key])
            self.assertEqual(sample.errors[key], "tegra_unified_memory")
        probe.close()

    def test_tegra_sysfs_fallback_when_nvml_initialization_raises(self):
        load_path = Path("/sys/devices/gpu.0/load")
        nvml = MagicMock()
        nvml.nvmlInit.side_effect = RuntimeError("NVML unavailable")
        with patch.dict(sys.modules, {"pynvml": nvml}), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.exists",
            lambda candidate: str(candidate) == str(load_path),
        ), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.read_text",
            lambda candidate, encoding=None: "640",
        ):
            probe = GPUProbe()
            probe.start()
            first = probe.read()
            probe.close()
            probe.start()
            second = probe.read()

        self.assertEqual(first.values["gpu_utilization_pct"], 64.0)
        self.assertEqual(second.values["gpu_utilization_pct"], 64.0)
        self.assertEqual(probe._unavailable, "tegra_sysfs_active")
        self.assertFalse(probe._initialized)
        self.assertEqual(nvml.nvmlInit.call_count, 2)
        nvml.nvmlShutdown.assert_not_called()
        probe.close()

    def test_tegra_sysfs_fallback_when_nvml_reports_unsupported_metrics(self):
        load_path = Path("/sys/devices/gpu.0/load")
        nvml = MagicMock()
        nvml.nvmlInit.return_value = None
        nvml.nvmlDeviceGetMemoryInfo.side_effect = type(
            "NVMLError_NotSupported", (Exception,), {}
        )()
        nvml.nvmlDeviceGetUtilizationRates.side_effect = type(
            "NVMLError_NotSupported", (Exception,), {}
        )()
        with patch.dict(sys.modules, {"pynvml": nvml}), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.exists",
            lambda candidate: str(candidate) == str(load_path),
        ), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.read_text",
            lambda candidate, encoding=None: "685",
        ):
            probe = GPUProbe()
            probe.start()
            sample = probe.read()
            probe.close()

        self.assertEqual(sample.values["gpu_utilization_pct"], 68.5)
        for key in ("gpu_memory_total_mb", "gpu_memory_used_mb", "gpu_memory_free_mb"):
            self.assertIsNone(sample.values[key])
            self.assertEqual(sample.errors[key], "tegra_unified_memory")
        self.assertEqual(probe.metadata["tegra_load_path"], str(load_path))
        nvml.nvmlShutdown.assert_called_once()

    def test_tegra_sysfs_utilization_fallback_preserves_supported_nvml_memory(self):
        load_path = Path("/sys/devices/gpu.0/load")
        nvml = MagicMock()
        nvml.nvmlInit.return_value = None
        nvml.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(
            total=4_000_000_000, used=1_000_000_000, free=3_000_000_000
        )
        nvml.nvmlDeviceGetUtilizationRates.side_effect = type(
            "NVMLError_NotSupported", (Exception,), {}
        )()
        with patch.dict(sys.modules, {"pynvml": nvml}), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.exists",
            lambda candidate: str(candidate) == str(load_path),
        ), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.read_text",
            lambda candidate, encoding=None: "725",
        ):
            probe = GPUProbe()
            probe.start()
            first = probe.read()
            second = probe.read()
            probe.close()

        self.assertEqual(first.values["gpu_utilization_pct"], 72.5)
        self.assertEqual(second.values["gpu_utilization_pct"], 72.5)
        self.assertEqual(first.values["gpu_memory_total_mb"], 4000.0)
        self.assertEqual(second.values["gpu_memory_free_mb"], 3000.0)
        self.assertEqual(first.errors, {})
        self.assertEqual(second.errors, {})
        nvml.nvmlDeviceGetUtilizationRates.assert_called_once()
        nvml.nvmlShutdown.assert_called_once()

    def test_tegra_sysfs_invalid_load_is_not_reported_as_zero(self):
        load_path = Path("/sys/devices/platform/gpu.0/load")
        with patch.dict(sys.modules, {"pynvml": None}), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.exists",
            lambda candidate: str(candidate) == str(load_path),
        ), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.read_text",
            lambda candidate, encoding=None: "1001",
        ):
            probe = GPUProbe()
            probe.start()
            sample = probe.read()

        self.assertIsNone(sample.values["gpu_utilization_pct"])
        self.assertEqual(sample.errors["gpu_utilization_pct"], "invalid_value")
        probe.close()

    def test_injected_nvml_api_does_not_switch_to_tegra_fallback(self):
        api = MagicMock()
        api.nvmlInit.side_effect = RuntimeError("mock NVML failure")
        load_path = Path("/sys/devices/gpu.0/load")
        with patch(
            "edge_scheduler.monitoring.gpu_probe.Path.exists",
            lambda candidate: str(candidate) == str(load_path),
        ):
            probe = GPUProbe(api=api)
            probe.start()
            sample = probe.read()

        self.assertIsNone(probe._tegra_load_path)
        self.assertEqual(
            sample.errors["gpu_utilization_pct"], "nvml_error:RuntimeError:mock NVML failure"
        )
        api.nvmlShutdown.assert_not_called()

    def test_tegra_fallback_is_cached_across_reads_and_start_is_idempotent(self):
        load_path = Path("/sys/devices/gpu.0/load")
        nvml = MagicMock()
        nvml.nvmlInit.return_value = None
        nvml.nvmlDeviceGetName.return_value = b"NVIDIA Tegra X1"
        nvml.nvmlDeviceGetUUID.return_value = "GPU-tegra"
        nvml.nvmlDeviceGetMemoryInfo.side_effect = type(
            "NVMLError_NotSupported", (Exception,), {}
        )()
        nvml.nvmlDeviceGetUtilizationRates.side_effect = type(
            "NVMLError_NotSupported", (Exception,), {}
        )()
        read_calls = 0

        def fake_read_text(candidate, encoding=None):
            nonlocal read_calls
            read_calls += 1
            return "510"

        with patch.dict(sys.modules, {"pynvml": nvml}), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.exists",
            lambda candidate: str(candidate) == str(load_path),
        ), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.read_text",
            fake_read_text,
        ):
            probe = GPUProbe()
            probe.start()
            first = probe.read()
            second = probe.read()
            self.assertEqual(probe.metadata["name"], "NVIDIA Tegra X1")
            probe.close()

            nvml.nvmlInit.side_effect = RuntimeError("NVML unavailable")
            probe.start()
            probe.start()
            third = probe.read()
            self.assertEqual(nvml.nvmlInit.call_count, 2)
            probe.close()
            probe.start()
            self.assertEqual(nvml.nvmlInit.call_count, 3)
            probe.close()

        self.assertEqual(nvml.nvmlDeviceGetMemoryInfo.call_count, 1)
        self.assertEqual(nvml.nvmlDeviceGetUtilizationRates.call_count, 1)
        self.assertEqual(read_calls, 3)
        for sample in (first, second, third):
            self.assertEqual(sample.values["gpu_utilization_pct"], 51.0)
            for key in ("gpu_memory_total_mb", "gpu_memory_used_mb", "gpu_memory_free_mb"):
                self.assertIsNone(sample.values[key])
                self.assertEqual(sample.errors[key], "tegra_unified_memory")

    def test_partial_nvml_memory_not_supported_preserves_valid_nvml_utilization(self):
        load_path = Path("/sys/devices/gpu.0/load")
        nvml = MagicMock()
        nvml.nvmlInit.return_value = None
        nvml.nvmlDeviceGetName.return_value = b"NVIDIA Tegra X1"
        nvml.nvmlDeviceGetMemoryInfo.side_effect = type(
            "NVMLError_NotSupported", (Exception,), {}
        )()
        nvml.nvmlDeviceGetUtilizationRates.return_value = SimpleNamespace(gpu=42.0)

        with patch.dict(sys.modules, {"pynvml": nvml}), patch(
            "edge_scheduler.monitoring.gpu_probe.Path.exists",
            lambda candidate: str(candidate) == str(load_path),
        ):
            probe = GPUProbe()
            probe.start()
            first = probe.read()
            second = probe.read()
            probe.close()

        self.assertEqual(probe.metadata["name"], "NVIDIA Tegra X1")
        self.assertEqual(nvml.nvmlDeviceGetMemoryInfo.call_count, 1)
        self.assertEqual(nvml.nvmlDeviceGetUtilizationRates.call_count, 2)
        for sample in (first, second):
            self.assertEqual(sample.values["gpu_utilization_pct"], 42.0)
            self.assertNotIn("gpu_utilization_pct", sample.errors)
            for key in ("gpu_memory_total_mb", "gpu_memory_used_mb", "gpu_memory_free_mb"):
                self.assertIsNone(sample.values[key])
                self.assertEqual(sample.errors[key], "tegra_unified_memory")

    def test_disabled_does_not_initialize(self):
        probe = GPUProbe(api=self.api, enabled=False)
        probe.start()
        self.assertEqual(set(probe.read().errors.values()), {"disabled"})
        probe.close()
        self.api.nvmlInit.assert_not_called()

    def test_invalid_memory_sentinel_is_unavailable(self):
        self.probe.start()
        self.api.nvmlDeviceGetMemoryInfo.return_value.free = 2**64 - 1
        sample = self.probe.read()
        self.assertIsNone(sample.values["gpu_memory_free_mb"])
        self.assertIn("gpu_memory_free_mb", sample.errors)
        self.probe.close()


if __name__ == "__main__":
    unittest.main()
