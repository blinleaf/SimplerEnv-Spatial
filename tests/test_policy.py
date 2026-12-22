"""Exercise the Google Robot policy interface in the simulator environment."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_simplerenv_spatial import StickyGripper, format_env_action


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.controller = StickyGripper()

    def commands(self, values):
        return [
            format_env_action([0] * 6 + [value], "sticky", self.controller)[6]
            for value in values
        ]

    def test_initial_reference_and_reset(self):
        self.assertEqual(self.commands([0, 0, 0]), [0, 0, 0])
        self.assertEqual(self.commands([1]), [-1])
        self.controller.reset()
        self.assertEqual(self.commands([1, 0.5]), [0, 1])

    def test_hold_without_queued_transitions(self):
        self.assertEqual(self.commands([1, 0] + [1] * 18), [0] + [1] * 15 + [0] * 4)
        self.assertEqual(self.commands([0]), [1])

    def test_two_holds(self):
        self.assertEqual(
            self.commands([1] + [0] * 15 + [1] * 16),
            [0] + [1] * 15 + [-1] * 15 + [0],
        )

    def test_signed_absolute_tuple(self):
        action = dict(world_vector=[1, 2, 3], rot_axangle=[4, 5, 6])
        for state, expected in [(1, 0), (-1, 1)]:
            result = format_env_action(
                ({}, dict(action, gripper=[state])), "sticky", self.controller
            )
            np.testing.assert_array_equal(result, [1, 2, 3, 4, 5, 6, expected])

    def test_reject_relative_or_invalid_inputs(self):
        for raw, value in [({}, 0), ({}, 0.25), ({"gripper_closedness_action": 1}, 1)]:
            action = dict(world_vector=[0] * 3, rot_axangle=[0] * 3, gripper=value)
            with self.assertRaisesRegex(ValueError, "absolute openness"):
                format_env_action((raw, action), "sticky", self.controller)
        for action in [[0] * 6, [0] * 6 + [np.nan]]:
            with self.assertRaises(ValueError):
                format_env_action(action, "sticky", self.controller)


if __name__ == "__main__":
    unittest.main()
