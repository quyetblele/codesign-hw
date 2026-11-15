import tempfile
from pathlib import Path
import unittest

from types import SimpleNamespace

from scripts.t18_hardware_audit import NvmlSampler, parse_dmon, summarize


class T18HardwareAuditTests(unittest.TestCase):
    def test_parse_timestamped_dmon_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dmon.txt"
            path.write_text(
                "#Date        Time         gpu    pwr  gtemp  mtemp   mclk   pclk     sm    mem    enc    dec    jpg    ofa\n"
                "#YYYYMMDD    HH:MM:SS     Idx      W      C      C    MHz    MHz      %      %      %      %      %      %\n"
                " 20261112    21:19:40       0     10     39      -   9001    180      0      0      0      0      0      0\n"
                " 20261112    21:19:41       0     24     52      -  12001   1800     67     31      0      0      0      0\n"
                "not a sample\n",
                encoding="utf-8",
            )
            samples = parse_dmon(path)
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["power_w_raw"], 10)
        self.assertEqual(samples[0]["temperature_c"], 39)
        self.assertEqual(samples[0]["memory_clock_mhz"], 9001)
        self.assertEqual(samples[1]["graphics_clock_mhz"], 1800)
        self.assertEqual(samples[1]["sm_util_pct"], 67)
        self.assertIsNone(samples[0]["memory_temperature_c"])

    def test_nvml_sampler_converts_power_and_records_throttle_state(self):
        class FakeNvml:
            NVML_TEMPERATURE_GPU = 0
            NVML_CLOCK_GRAPHICS = 1
            NVML_CLOCK_MEM = 2
            NVML_TEMPERATURE_THRESHOLD_SLOWDOWN = 3
            NVML_TEMPERATURE_THRESHOLD_GPU_MAX = 4

            @staticmethod
            def nvmlDeviceGetUtilizationRates(handle):
                return SimpleNamespace(gpu=15, memory=3)

            @staticmethod
            def nvmlDeviceGetMemoryInfo(handle):
                return SimpleNamespace(used=100_000_000, total=1_000_000_000)

            @staticmethod
            def nvmlDeviceGetTemperature(handle, sensor):
                return 48

            @staticmethod
            def nvmlDeviceGetPowerUsage(handle):
                return 20_000

            @staticmethod
            def nvmlDeviceGetClockInfo(handle, clock):
                return 1500 if clock == 1 else 9000

            @staticmethod
            def nvmlDeviceGetPerformanceState(handle):
                return 2

            @staticmethod
            def nvmlDeviceGetCurrentClocksEventReasons(handle):
                return 4

            @staticmethod
            def nvmlDeviceGetCurrentClocksThrottleReasons(handle):
                return 0

            @staticmethod
            def nvmlDeviceGetSupportedClocksEventReasons(handle):
                return 0x1FF

            @staticmethod
            def nvmlDeviceGetEnforcedPowerLimit(handle):
                return 75_000

            @staticmethod
            def nvmlDeviceGetTemperatureThreshold(handle, threshold):
                return 102 if threshold == 3 else 89

        sampler = NvmlSampler.__new__(NvmlSampler)
        sampler.api = FakeNvml
        sampler.handle = object()
        sample = sampler._read()
        self.assertEqual(sample["power_w"], 20.0)
        self.assertEqual(sample["gpu_util_pct"], 15)
        self.assertEqual(sample["clock_event_reasons_hex"], "0x4")
        self.assertEqual(sample["clock_event_api"], "nvmlDeviceGetCurrentClocksEventReasons")
        self.assertEqual(sample["supported_clock_event_reasons_hex"], "0x1ff")
        self.assertEqual(sample["legacy_clock_throttle_reasons_hex"], "0x0")
        self.assertEqual(sample["clock_throttle_reasons_hex"], "0x4")
        self.assertEqual(sample["enforced_power_limit_w"], 75.0)
        self.assertEqual(sample["temperature_slowdown_threshold_c"], 102)
        self.assertEqual(sample["temperature_gpu_max_c"], 89)

    def test_summary_empty_and_nonempty(self):
        empty = summarize([])
        self.assertEqual(empty["count"], 0)
        self.assertIsNone(empty["max"])
        data = summarize([10, 20, 30])
        self.assertEqual(data["count"], 3)
        self.assertEqual(data["median"], 20)
        self.assertEqual(data["max"], 30)


if __name__ == "__main__":
    unittest.main()
