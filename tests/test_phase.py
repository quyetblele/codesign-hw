import unittest

from edge_scheduler.runtime.phase import Phase


class PhaseTests(unittest.TestCase):
    def test_phase_starts_initializing_and_can_be_updated(self):
        phase = Phase()

        self.assertEqual(phase.get(), "initializing")

        phase.set("prepare")
        self.assertEqual(phase.get(), "prepare")


if __name__ == "__main__":
    unittest.main()
