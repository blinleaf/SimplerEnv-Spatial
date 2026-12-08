from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from transforms3d.euler import euler2axangle


class OctoServerDummy:
    def __init__(
        self,
        model_type: str = "octo-base",
        policy_setup: str = "widowx_bridge",
        image_size: int = 256,
        action_scale: float = 1.0,
    ) -> None:
        if policy_setup == "widowx_bridge":
            self.sticky_gripper_num_repeat = 1
            self.dataset_name = "bridge_dataset"
        elif policy_setup == "google_robot":
            self.sticky_gripper_num_repeat = 15
            self.dataset_name = "fractal20220817_data"
        else:
            raise NotImplementedError(f"Policy setup {policy_setup} not supported for octo models.")
        self.policy_setup = policy_setup

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action: Optional[np.ndarray] = None

        self.image_size = image_size
        self.action_scale = action_scale
        self.task: Optional[str] = None

        self._timestep = 0  # simple internal counter to vary dummy outputs if desired

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        image = tf.image.resize(
            image,
            size=(self.image_size, self.image_size),
            method="lanczos3",
            antialias=True,
        )
        image = tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8).numpy()
        return image

    def reset(self, task_description: str) -> None:
        self.task = task_description
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None
        self._timestep = 0

    def _dummy_raw_action_list(self) -> list[float]:
        # Produce a stable, simple dummy action vector of length 7
        # [x, y, z, roll, pitch, yaw, open_gripper]
        # Slight forward motion on x to make it non-trivial; clipped small value.
        x = float(min(0.01 * self._timestep, 0.05))
        y = 0.0
        z = 0.0
        roll = 0.0
        pitch = 0.0
        yaw = 0.0
        # Toggle open/close slowly to exercise gripper logic
        open_gripper = 1.0 if (self._timestep // 25) % 2 == 0 else 0.0
        return [x, y, z, roll, pitch, yaw, open_gripper]

    def step(
        self,
        image: np.ndarray,
        task_description: Optional[str] = None,
        *args,
        **kwargs,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Matches the public interface of OctoServerInference.step
        """
        if task_description is not None:
            if task_description != self.task:
                self.reset(task_description)

        assert image.dtype == np.uint8
        image = self._resize_image(image)

        # Generate dummy raw action like the server would return
        self._timestep += 1
        raw_list = self._dummy_raw_action_list()
        raw_action = {
            "world_vector": np.array(raw_list[:3], dtype=np.float32),
            "rotation_delta": np.array(raw_list[3:6], dtype=np.float32),
            "open_gripper": np.array(raw_list[-1:], dtype=np.float32),  # [0, 1]
        }

        # Process raw_action to environment action
        action: dict[str, np.ndarray] = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale

        action_rotation_delta = np.asarray(raw_action["rotation_delta"], dtype=np.float64)
        roll, pitch, yaw = action_rotation_delta
        action_rotation_ax, action_rotation_angle = euler2axangle(roll, pitch, yaw)
        action_rotation_axangle = action_rotation_ax * action_rotation_angle
        action["rot_axangle"] = action_rotation_axangle * self.action_scale

        if self.policy_setup == "google_robot":
            current_gripper_action = raw_action["open_gripper"]

            if self.previous_gripper_action is None:
                relative_gripper_action = np.array([0], dtype=np.float32)
            else:
                relative_gripper_action = self.previous_gripper_action - current_gripper_action
            self.previous_gripper_action = current_gripper_action

            if np.abs(relative_gripper_action) > 0.5 and self.sticky_action_is_on is False:
                self.sticky_action_is_on = True
                self.sticky_gripper_action = float(relative_gripper_action)

            if self.sticky_action_is_on:
                self.gripper_action_repeat += 1
                relative_gripper_action = np.array([self.sticky_gripper_action], dtype=np.float32)

            if self.gripper_action_repeat == self.sticky_gripper_num_repeat:
                self.sticky_action_is_on = False
                self.gripper_action_repeat = 0
                self.sticky_gripper_action = 0.0

            action["gripper"] = relative_gripper_action.astype(np.float64)

        elif self.policy_setup == "widowx_bridge":
            action["gripper"] = (2.0 * (raw_action["open_gripper"] > 0.5) - 1.0).astype(np.float64)

        action["terminate_episode"] = np.array([0.0], dtype=np.float64)

        return raw_action, action

    def visualize_epoch(self, predicted_raw_actions: Sequence[np.ndarray], images: Sequence[np.ndarray], save_path: str) -> None:
        images = [self._resize_image(image) for image in images]
        ACTION_DIM_LABELS = ["x", "y", "z", "yaw", "pitch", "roll", "grasp"]

        img_strip = np.concatenate(np.array(images[::3]), axis=1)

        figure_layout = [["image"] * len(ACTION_DIM_LABELS), ACTION_DIM_LABELS]
        plt.rcParams.update({"font.size": 12})
        fig, axs = plt.subplot_mosaic(figure_layout)
        fig.set_size_inches([45, 10])

        pred_actions = np.array(
            [
                np.concatenate([a["world_vector"], a["rotation_delta"], a["open_gripper"]], axis=-1)
                for a in predicted_raw_actions
            ]
        )
        for action_dim, action_label in enumerate(ACTION_DIM_LABELS):
            axs[action_label].plot(pred_actions[:, action_dim], label="predicted action")
            axs[action_label].set_title(action_label)
            axs[action_label].set_xlabel("Time in one episode")

        axs["image"].imshow(img_strip)
        axs["image"].set_xlabel("Time in one episode (subsampled)")
        plt.legend()
        plt.savefig(save_path)


