"""
Pi0/Pi05 Client Policy — connects to an openpi WebsocketPolicyServer.

Runs in the `simpler_env` conda environment. Implements the SimplerEnv policy
interface (reset, step, visualize_epoch). Talks to scripts/serve_policy.py
(openpi) over the openpi_client websocket protocol (msgpack).

The openpi server (pi05_bridge config) expects, after its BridgeRepackTransform,
an observation dict shaped like:
    {
        "observation.state": (8,)  float,   # x,y,z,roll,pitch,yaw,pad,gripper
        "observation.images.image_0": (H,W,3) uint8,
        "prompt": str,
    }
and returns {"actions": (action_horizon, 7)}  (x,y,z,roll,pitch,yaw,gripper).
"""

from collections import deque
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from transforms3d.euler import euler2axangle

from openpi_client import websocket_client_policy

from simpler_env.utils.action.action_ensemble import ActionEnsembler


class Pi0ClientPolicy:
    def __init__(
        self,
        server_host: str = "localhost",
        server_port: int = 8000,
        pred_action_horizon: int = 25,
        action_ensemble: bool = True,
        action_ensemble_temp: float = 0.0,
        action_scale: float = 1.0,
        replan_steps: int = 4,
        gripper_threshold: float = 0.65,
        zero_state: bool = False,
    ):
        self.server_host = server_host
        self.server_port = server_port
        self.pred_action_horizon = pred_action_horizon
        self.action_scale = action_scale
        self.gripper_threshold = gripper_threshold
        # wostate models were trained with all-zero state; send zeros to match.
        self.zero_state = zero_state

        # Receding-horizon: if replan_steps > 0, infer once and execute the first
        # `replan_steps` actions of the chunk open-loop, then re-infer. This bypasses
        # the temporal ensemble entirely.
        self.replan_steps = replan_steps
        self._action_queue = deque()

        self.use_action_ensemble = action_ensemble and replan_steps == 0
        if self.use_action_ensemble:
            self.ensembler = ActionEnsembler(
                pred_action_horizon=pred_action_horizon,
                action_ensemble_temp=action_ensemble_temp,
            )
        if self.replan_steps > 0:
            print(
                f"[Pi0Client] receding-horizon mode: horizon={pred_action_horizon}, "
                f"replan_steps={replan_steps}, gripper_threshold={gripper_threshold}"
            )
        else:
            print(
                "[Pi0Client] temporal ensemble mode is active; this is usually bad for Bridge "
                "because it washes out gripper close."
            )

        # openpi websocket client (connects + waits for server)
        self.client = websocket_client_policy.WebsocketClientPolicy(
            host=server_host, port=server_port
        )
        print(f"[Pi0Client] Connected to openpi server at {server_host}:{server_port}")

        self.task = None

    def reset(self, task_description: str) -> None:
        self.task = task_description
        self._action_queue.clear()
        if self.use_action_ensemble:
            self.ensembler.reset()
        try:
            self.client.reset()
        except Exception:
            pass

    # Bridge EE rotation reference: top-down default pose from bridge_data_robot hardware.
    # https://github.com/rail-berkeley/bridge_data_robot/blob/main/widowx_envs/widowx_controller/src/widowx_controller/widowx_controller.py#L203
    _DEFAULT_ROT = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])

    def _compute_state(self, env_obs, env):
        """Build the 8-dim bridge state [x,y,z,roll,pitch,yaw,pad,gripper].

        For wostate models (trained with zero state), return zeros.
        Otherwise use the same proprio construction as open-pi-zero's BridgeSimplerAdapter:
        - xyz from eef_pos[:3]
        - rpy: convert eef quaternion to rotation matrix, transform relative to bridge
          top-down default pose, then extract euler angles (sxyz convention)
        - gripper: eef_pos[7] (openness, 0=close, 1=open)
        Returns zeros if env_obs is unavailable.
        """
        if self.zero_state or env_obs is None:
            return np.zeros(8, dtype=np.float32)
        try:
            from transforms3d.euler import mat2euler
            from transforms3d.quaternions import quat2mat

            eef_pos = np.asarray(env_obs["agent"]["eef_pos"], dtype=np.float64)
            xyz = eef_pos[:3]
            quat_wxyz = eef_pos[3:7]  # SimplerEnv gives wxyz
            rm = quat2mat(quat_wxyz)
            # Transform to bridge top-down reference frame
            rpy = np.array(mat2euler(rm @ self._DEFAULT_ROT.T))
            gripper_openness = float(eef_pos[7])
            return np.array([xyz[0], xyz[1], xyz[2], rpy[0], rpy[1], rpy[2], 0.0, gripper_openness], dtype=np.float32)
        except Exception as e:
            print(f"[Pi0Client] state compute failed ({e}); falling back to zeros")
            return np.zeros(8, dtype=np.float32)

    def step(self, image: np.ndarray, task_description: Optional[str] = None, *args, **kwargs):
        if task_description is not None and task_description != self.task:
            self.reset(task_description)

        assert image.dtype == np.uint8, f"Expected uint8 image, got {image.dtype}"

        state = self._compute_state(kwargs.get("obs"), kwargs.get("env"))

        if self.replan_steps > 0:
            # Receding-horizon: if the queue is empty, infer a fresh chunk and enqueue
            # the first `replan_steps` actions; otherwise reuse the queued ones.
            if not self._action_queue:
                obs = {
                    "state": state,
                    "images": {"cam_high": image},
                    "prompt": self.task,
                }
                result = self.client.infer(obs)
                raw_actions = np.asarray(result["actions"])  # (horizon, 7)
                if raw_actions.shape[0] != self.pred_action_horizon:
                    raise RuntimeError(
                        f"Server returned action chunk {raw_actions.shape}, but client expects "
                        f"({self.pred_action_horizon}, 7)."
                    )
                if raw_actions.shape[1] < 7:
                    raise RuntimeError(f"Server returned invalid action shape {raw_actions.shape}")
                for a in raw_actions[: self.replan_steps]:
                    self._action_queue.append(a)
            chosen = self._action_queue.popleft()
            raw_action = {
                "world_vector": chosen[:3],
                "rotation_delta": chosen[3:6],
                "gripper": np.array([float(chosen[6])]),
            }
        else:
            # Build the observation. The openpi server runs data_transforms (BridgeInputs)
            # but NOT repack_transforms, so we send the already-repacked format that
            # BridgeInputs expects: images.cam_high, state, prompt.
            # NOTE: do NOT resize here — the server pipeline resizes to 224 internally
            # (resize_with_pad). Send the raw sim image.
            obs = {
                "state": state,
                "images": {"cam_high": image},
                "prompt": self.task,
            }
            result = self.client.infer(obs)
            raw_actions = np.asarray(result["actions"])  # (horizon, 7)
            if raw_actions.shape[0] != self.pred_action_horizon:
                raise RuntimeError(
                    f"Server returned action chunk {raw_actions.shape}, but client expects "
                    f"({self.pred_action_horizon}, 7)."
                )
            if raw_actions.shape[1] < 7:
                raise RuntimeError(f"Server returned invalid action shape {raw_actions.shape}")

            # Ensemble only the first 6 dims (xyz + rpy delta).
            # Gripper is an absolute open/close command — temporal ensembling averages it
            # toward "open" (since most training frames are open), masking the brief "close"
            # signal. Use the first chunk step's gripper directly instead.
            gripper_raw = float(raw_actions[0, 6])  # raw gripper from first step of chunk

            if self.use_action_ensemble:
                ensembled = self.ensembler.ensemble_action(raw_actions[:, :6])
            else:
                ensembled = raw_actions[0, :6]
            ensembled = np.asarray(ensembled).reshape(-1)  # (6,)

            raw_action = {
                "world_vector": ensembled[:3],
                "rotation_delta": ensembled[3:6],
                "gripper": np.array([gripper_raw]),
            }

        action = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale
        roll, pitch, yaw = raw_action["rotation_delta"].astype(np.float64)
        ax, angle = euler2axangle(roll, pitch, yaw)
        action["rot_axangle"] = (ax * angle).astype(np.float64) * self.action_scale

        # Bridge/widowx gripper: model outputs ~[0,1] (1=open, 0=close).
        # SimplerEnv widowx expects +1=open, -1=close.
        # NOTE: on sim images the model's "close" signal is weak — it never drops below
        # ~0.56 (open stays ~1.0, close-intent dips to ~0.57-0.68). A 0.5 threshold would
        # NEVER trigger close. Use a higher threshold to separate the two modes.
        gripper_val = float(raw_action["gripper"][0])
        action["gripper"] = np.array([2.0 * (gripper_val > self.gripper_threshold) - 1.0])

        action["terminate_episode"] = np.array([0.0])
        return raw_action, action

    def visualize_epoch(self, predicted_raw_actions, images, save_path):
        ACTION_DIM_LABELS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
        img_strip = np.concatenate(np.array(images[::3]), axis=1)
        figure_layout = [["image"] * len(ACTION_DIM_LABELS), ACTION_DIM_LABELS]
        plt.rcParams.update({"font.size": 12})
        fig, axs = plt.subplot_mosaic(figure_layout)
        fig.set_size_inches([45, 10])
        pred_actions = np.array([
            np.concatenate([a["world_vector"], a["rotation_delta"], a["gripper"]], axis=-1)
            for a in predicted_raw_actions
        ])
        for action_dim, action_label in enumerate(ACTION_DIM_LABELS):
            axs[action_label].plot(pred_actions[:, action_dim], label="predicted action")
            axs[action_label].set_title(action_label)
            axs[action_label].set_xlabel("Time in one episode")
        axs["image"].imshow(img_strip)
        axs["image"].set_xlabel("Time in one episode (subsampled)")
        plt.legend()
        plt.savefig(save_path)
        plt.close()
