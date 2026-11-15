import unittest

from scripts.t19_host_nvidia_smi_monitor import parse_report


class HostNvidiaSmiMonitorTests(unittest.TestCase):
    def test_parse_current_event_flags_and_cumulative_counters(self):
        raw = """
Performance State : P2
Clocks Event Reasons
    Idle : Not Active
    SW Power Cap : Active
    HW Slowdown : Not Active
        HW Thermal Slowdown : Not Active
        HW Power Brake Slowdown : Not Active
    SW Thermal Slowdown : Not Active
Clocks Event Reasons Counters
    SW Power Capping : 123456 us
    Sync Boost Group : 0 us
    SW Thermal Slowdown : 123456 us
    HW Thermal Slowdown : 0 us
"""
        result = parse_report(raw)
        self.assertEqual(result["pstate"], "P2")
        self.assertEqual(result["current_events"]["SW Power Cap"], "Active")
        self.assertEqual(result["current_events"]["SW Thermal Slowdown"], "Not Active")
        self.assertEqual(result["event_counters_us"]["SW Power Capping"], 123456)
        self.assertEqual(result["event_counters_us"]["SW Thermal Slowdown"], 123456)


if __name__ == "__main__":
    unittest.main()
