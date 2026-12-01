from pathlib import Path
import sys
import tempfile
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
        self.api.cpu_count.return_value = 4
        self.api.cpu_percent.return_value = 25.0
        self.api.virtual_memory.return_value = SimpleNamespace(
            total=4_000_000_000, available=2_000_000_000, free=100_000_000, percent=50.0
        )
        self.process = self.api.Process.return_value
        self.process.memory_info.return_value = SimpleNamespace(rss=120_000_000)
        self.process.cpu_percent.return_value = 240.0
        self.probe = SystemProbe(self.api)

    def test_units_available_ram_and_multicore_process_cpu(self):
        self.probe.start()
        sample = self.probe.read()
        self.assertEqual(sample.values["ram_free_mb"], 2000)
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
        self.assertEqual(sample.values["ram_free_mb"], 2000)

    def test_invalid_values_are_not_fabricated_zero(self):
        self.probe.start()
        self.api.cpu_percent.return_value = float("nan")
        self.process.cpu_percent.return_value = -1
        sample = self.probe.read()
        self.assertIsNone(sample.values["cpu_load_pct"])
        self.assertEqual(sample.errors["process_cpu_pct"], "invalid_value")


class GPUProbeTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_tegra_sysfs_read_units_metadata_and_idempotent_lifecycle(self):
        load_file = self.root / "load"
        load_file.write_text("725\n", encoding="ascii")
        probe = GPUProbe(load_paths=(self.root / "missing", load_file))
        self.assertEqual(set(probe.read().errors.values()), {"not_started"})

        probe.start()
        probe.start()
        sample = probe.read()
        self.assertEqual(probe.metadata["telemetry_backend"], "tegra_sysfs")
        self.assertEqual(probe.metadata["name"], "NVIDIA Tegra GPU (sysfs)")
        self.assertEqual(probe.metadata["tegra_load_path"], str(load_file))
        self.assertEqual(probe.metadata["memory_unit"], "MB (bytes / 1000000)")
        self.assertEqual(sample.values["gpu_utilization_pct"], 72.5)
        self.assertNotIn("gpu_utilization_pct", sample.errors)
        for key in ("gpu_memory_total_mb", "gpu_memory_used_mb", "gpu_memory_free_mb"):
            self.assertIsNone(sample.values[key])
            self.assertEqual(sample.errors[key], "tegra_unified_memory")

        probe.close()
        probe.close()
        self.assertEqual(set(probe.read().errors.values()), {"not_started"})

    def test_tegra_sysfs_invalid_values_are_not_fabricated_zero(self):
        load_file = self.root / "load"
        probe = GPUProbe(load_paths=(load_file,))
        for raw, expected_error in (
            ("1001", "invalid_value"),
            ("-5", "invalid_value"),
            ("not-a-number", "tegra_sysfs_read_error"),
        ):
            load_file.write_text(raw, encoding="ascii")
            probe.start()
            sample = probe.read()
            self.assertIsNone(sample.values["gpu_utilization_pct"])
            self.assertEqual(sample.errors["gpu_utilization_pct"], expected_error)
            probe.close()

    def test_tegra_sysfs_permission_error_is_reported(self):
        load_file = self.root / "load"
        load_file.write_text("500", encoding="ascii")
        probe = GPUProbe(load_paths=(load_file,))
        probe.start()
        with patch.object(Path, "read_text", side_effect=PermissionError("denied")):
            sample = probe.read()
        self.assertIsNone(sample.values["gpu_utilization_pct"])
        self.assertEqual(sample.errors["gpu_utilization_pct"], "permission_denied")
        probe.close()

    def test_missing_tegra_sysfs_reports_unavailable_without_raising(self):
        probe = GPUProbe(load_paths=(self.root / "missing1", self.root / "missing2"))
        probe.start()
        sample = probe.read()
        self.assertTrue(all(value is None for value in sample.values.values()))
        self.assertEqual(set(sample.errors.values()), {"tegra_sysfs_unavailable"})
        probe.close()

    def test_disabled_does_not_probe_sysfs(self):
        load_file = self.root / "load"
        load_file.write_text("500", encoding="ascii")
        probe = GPUProbe(enabled=False, load_paths=(load_file,))
        probe.start()
        sample = probe.read()
        self.assertTrue(all(value is None for value in sample.values.values()))
        self.assertEqual(set(sample.errors.values()), {"disabled"})
        self.assertNotIn("tegra_load_path", probe.metadata)
        probe.close()


if __name__ == "__main__":
    unittest.main()
