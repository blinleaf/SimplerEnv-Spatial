"""Minimal RGB policy for testing the simulator and the evaluation interface."""
import numpy as np


class ZeroPolicy:
    def reset(self, instruction):
        """Discard any state carried over from the previous episode."""

    def step(self, image, instruction):
        # Replace this with your policy. Keep the gripper open and hold the arm still.
        return np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
