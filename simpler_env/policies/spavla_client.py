"""
SpaVLA Client Policy - TCP socket client that communicates with spavla_server.py.

Runs in the `simpler_eval` conda environment for SimplerEnv Bridge eval.
Implements the SimplerEnv policy interface (reset, step, visualize_epoch).
"""

from collections import deque
import pickle
import socket
import struct
import time
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from transforms3d.euler import euler2axangle

from simpler_env.utils.action.action_ensemble import ActionEnsembler


class SpaVLAClientPolicy:
    def __init__(
        self,
        server_host: str = "localhost",
        server_port: int = 5556,
        pred_action_horizon: int = 25,
        action_ensemble: bool = True,
        action_ensemble_temp: float = 0.0,
        action_scale: float = 1.0,
        timeout_s: float = 60.0,
        gripper_threshold: float = 0.65,
        debug_actions: bool = False,
        zero_state: bool = False,
        replan_steps: int = 4,
        strict_state: bool = True,
    ):
        """
        Args:
            server_host: Hostname of the SpaVLA inference server.
            server_port: Port of the SpaVLA inference server.
            pred_action_horizon: Number of action steps returned by the model (chunk size).
            action_ensemble: Whether to use temporal action ensembling.
            action_ensemble_temp: Temperature for exponential weighting in ensemble.
            action_scale: Scale factor for the output actions.
            timeout_s: Socket timeout in seconds.
            debug_actions: If True, print per-step action diagnostics (gripper range,
                translation magnitude, whether close was ever triggered).
            zero_state: If True, send all-zero proprioceptive state (for models trained
                without proprio). Default False: build real 8-dim bridge proprio from env_obs,
                matching SpaVLA training (state_keys=[x,y,z,roll,pitch,yaw,pad,gripper]).
            strict_state: If True, missing eef_pos raises instead of silently sending zeros.
        """
        self.server_host = server_host
        self.server_port = server_port
        self.pred_action_horizon = pred_action_horizon
        self.action_scale = action_scale
        self.timeout_s = timeout_s
        self.gripper_threshold = gripper_threshold
        self.debug_actions = debug_actions
        self.zero_state = zero_state
        self.strict_state = strict_state
        self._dbg_step = 0
        self._dbg_grip_min = np.inf
        self._dbg_grip_max = -np.inf
        self._dbg_close_count = 0
        self._dbg_on_target_count = 0
        self._dbg_grasp_count = 0

        # Receding-horizon: if replan_steps > 0, infer once and execute the first
        # `replan_steps` actions of the chunk open-loop, then re-infer. This bypasses
        # the temporal ensemble entirely (and keeps the per-step gripper). This is the
        # mode that works for the bridge models (ensemble washes out the gripper).
        self.replan_steps = replan_steps
        self._action_queue = deque()

        # Action ensemble (only when not replanning)
        self.use_action_ensemble = action_ensemble and replan_steps == 0
        if self.use_action_ensemble:
            self.ensembler = ActionEnsembler(
                pred_action_horizon=pred_action_horizon,
                action_ensemble_temp=action_ensemble_temp,
            )
        if self.replan_steps > 0:
            print(
                f"[SpaVLA] receding-horizon mode: horizon={pred_action_horizon}, "
                f"replan_steps={replan_steps}, gripper_threshold={gripper_threshold}"
            )
        else:
            print(
                "[SpaVLA] temporal ensemble mode is active; this is usually bad for Bridge "
                "because it washes out gripper close."
            )

        # TCP connection (persistent)
        self.sock = None
        self._connect()

        self.task = None

    def _connect(self):
        """Establish TCP connection to server."""
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout_s)
        self.sock.connect((self.server_host, self.server_port))

    def _recv_msg(self) -> dict:
        """Receive a length-prefixed pickled message."""
        raw_len = b""
        while len(raw_len) < 4:
            chunk = self.sock.recv(4 - len(raw_len))
            if not chunk:
                raise ConnectionError("Server closed connection")
            raw_len += chunk
        msg_len = struct.unpack(">I", raw_len)[0]
        data = b""
        while len(data) < msg_len:
            chunk = self.sock.recv(min(msg_len - len(data), 4 * 1024 * 1024))
            if not chunk:
                raise ConnectionError("Server closed connection")
            data += chunk
        return pickle.loads(data)

    def _send_msg(self, obj: dict):
        """Send a length-prefixed pickled message."""
        data = pickle.dumps(obj)
        self.sock.sendall(struct.pack(">I", len(data)) + data)

    def _send_recv(self, msg: dict) -> dict:
        """Send a message and receive a response."""
        self._send_msg(msg)
        reply = self._recv_msg()
        if "error" in reply:
            raise RuntimeError(f"Server error: {reply['error']}")
        return reply

    # Bridge EE rotation reference: top-down default pose from bridge_data_robot hardware.
    # https://github.com/rail-berkeley/bridge_data_robot/blob/main/widowx_envs/widowx_controller/src/widowx_controller/widowx_controller.py#L203
    _DEFAULT_ROT = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])

    def _compute_state(self, env_obs, env):
        """Build the 8-dim bridge proprio state [x,y,z,roll,pitch,yaw,pad,gripper].

        Matches SpaVLA training state_keys and pi05's BridgeSimplerAdapter:
        - xyz from eef_pos[:3]
        - rpy: eef quaternion -> rotation matrix, transformed relative to bridge
          top-down default pose, then euler (sxyz)
        - index 6 is a pad slot (0.0); gripper openness = eef_pos[7]
        Returns zeros only when zero_state is set, or when strict_state=False.
        """
        if self.zero_state:
            return np.zeros(8, dtype=np.float32)
        if env_obs is None:
            msg = "env_obs is None; evaluator must pass obs=obs into model.step"
            if self.strict_state:
                raise RuntimeError(msg)
            print(f"[SpaVLA] state compute failed ({msg}); falling back to zeros")
            return np.zeros(8, dtype=np.float32)
        try:
            from transforms3d.euler import mat2euler
            from transforms3d.quaternions import quat2mat

            eef_pos = np.asarray(env_obs["agent"]["eef_pos"], dtype=np.float64)
            if eef_pos.shape[0] < 8:
                raise ValueError(f"expected eef_pos with at least 8 values, got shape {eef_pos.shape}")
            xyz = eef_pos[:3]
            quat_wxyz = eef_pos[3:7]  # SimplerEnv gives wxyz
            rm = quat2mat(quat_wxyz)
            rpy = np.array(mat2euler(rm @ self._DEFAULT_ROT.T))
            gripper_openness = float(eef_pos[7])
            return np.array(
                [xyz[0], xyz[1], xyz[2], rpy[0], rpy[1], rpy[2], 0.0, gripper_openness],
                dtype=np.float32,
            )
        except Exception as e:
            if self.strict_state:
                agent_keys = []
                try:
                    agent_keys = list(env_obs.get("agent", {}).keys())
                except Exception:
                    pass
                raise RuntimeError(
                    "SpaVLA Bridge eval requires obs['agent']['eef_pos']. "
                    f"State compute failed with {e!r}; agent keys={agent_keys}. "
                    "Use conda env simpler_eval and the eval_simplerenv/SimplerEnv checkout."
                ) from e
            print(f"[SpaVLA] state compute failed ({e}); falling back to zeros")
            return np.zeros(8, dtype=np.float32)

    def reset(self, task_description: str) -> None:
        """Reset policy state for a new episode."""
        self.task = task_description
        self._action_queue.clear()
        if self.use_action_ensemble:
            self.ensembler.reset()
        if self.debug_actions:
            if self._dbg_step > 0:
                print(
                    f"[SpaVLA-DBG] episode summary: steps={self._dbg_step} "
                    f"gripper_raw_range=[{self._dbg_grip_min:.3f}, {self._dbg_grip_max:.3f}] "
                    f"close_triggered={self._dbg_close_count}/{self._dbg_step} "
                    f"grasp_steps={self._dbg_grasp_count} "
                    f"on_target_steps={self._dbg_on_target_count} "
                    f"(threshold={self.gripper_threshold})"
                )
                if self._dbg_close_count == 0:
                    print(
                        "[SpaVLA-DBG] *** gripper NEVER closed this episode -> object cannot be grasped. "
                        "Likely cause: threshold too low for unnormalized gripper range, "
                        "and/or gripper averaged by action ensemble. ***"
                    )
            self._dbg_step = 0
            self._dbg_grip_min = np.inf
            self._dbg_grip_max = -np.inf
            self._dbg_close_count = 0
            self._dbg_on_target_count = 0
            self._dbg_grasp_count = 0
        # Notify server (optional, for any server-side caching)
        try:
            self._send_recv({"type": "reset"})
        except Exception:
            pass

    def step(
        self, image: np.ndarray, task_description: Optional[str] = None, *args, **kwargs
    ) -> tuple[dict, dict]:
        """
        Args:
            image: (H, W, 3) uint8 numpy array from ManiSkill2 environment.
            task_description: Language instruction for the task.

        Returns:
            raw_action: dict with model raw outputs.
            action: dict with keys 'world_vector', 'rot_axangle', 'gripper', 'terminate_episode'.
        """
        if task_description is not None and task_description != self.task:
            self.reset(task_description)

        assert image.dtype == np.uint8, f"Expected uint8 image, got {image.dtype}"

        env = kwargs.get("env")
        if self.debug_actions and env is not None:
            try:
                info = env.evaluate()
                self._dbg_grasp_count += int(bool(info.get("is_src_obj_grasped", False)))
                self._dbg_on_target_count += int(bool(info.get("src_on_target", False)))
            except Exception:
                pass

        # Build real proprio from env_obs (SpaVLA trained with proprio); zeros if --zero-state.
        robot_state = self._compute_state(kwargs.get("obs"), kwargs.get("env"))

        if self.replan_steps > 0:
            # Receding-horizon: infer once, execute the first `replan_steps` actions of
            # the chunk open-loop, then re-infer. Bypasses the temporal ensemble and keeps
            # the per-step gripper (the mode proven to work for bridge; see pi0_client.py).
            if not self._action_queue:
                response = self._send_recv({
                    "type": "predict",
                    "image": image,
                    "instruction": self.task,
                    "robot_state": robot_state,
                })
                raw_actions = np.asarray(response["actions"])  # (n_steps, 7)
                if raw_actions.shape[0] != self.pred_action_horizon:
                    raise RuntimeError(
                        f"Server returned action chunk {raw_actions.shape}, but client expects "
                        f"({self.pred_action_horizon}, 7). Check SpaVLA server ae-config; "
                        "Bridge requires chunk25."
                    )
                if raw_actions.shape[1] < 7:
                    raise RuntimeError(f"Server returned invalid action shape {raw_actions.shape}")
                for a in raw_actions[: self.replan_steps]:
                    self._action_queue.append(a)
            else:
                raw_actions = None
            chosen = self._action_queue.popleft()
            raw_action = {
                "world_vector": chosen[:3],
                "rotation_delta": chosen[3:6],
                "gripper": np.array([float(chosen[6])]),
            }
        else:
            response = self._send_recv({
                "type": "predict",
                "image": image,
                "instruction": self.task,
                "robot_state": robot_state,
            })
            # raw_actions shape: (n_action_steps, 7) — already unnormalized by server
            raw_actions = np.asarray(response["actions"])  # (n_steps, 7)
            if raw_actions.shape[0] != self.pred_action_horizon:
                raise RuntimeError(
                    f"Server returned action chunk {raw_actions.shape}, but client expects "
                    f"({self.pred_action_horizon}, 7). Check SpaVLA server ae-config; "
                    "Bridge requires chunk25."
                )
            if raw_actions.shape[1] < 7:
                raise RuntimeError(f"Server returned invalid action shape {raw_actions.shape}")

            # Ensemble only the first 6 dims (xyz + rpy delta). The gripper (dim 6) is an
            # absolute open/close command; temporal ensembling averages it toward "open"
            # (most chunk steps are open), washing out the brief "close" signal so the
            # gripper never closes and nothing can be grasped. Take the gripper directly
            # from the first step of the chunk instead. (Mirrors pi0_client.py.)
            gripper_raw = float(raw_actions[0, 6])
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

        # Convert to SimplerEnv action format
        action = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale

        # Convert euler angles to axis-angle
        roll, pitch, yaw = raw_action["rotation_delta"].astype(np.float64)
        action_rotation_ax, action_rotation_angle = euler2axangle(roll, pitch, yaw)
        action["rot_axangle"] = (action_rotation_ax * action_rotation_angle).astype(np.float64) * self.action_scale

        # Binarize gripper: > 0.5 → open (1.0), <= 0.5 → close (-1.0)
        gripper_val = raw_action["gripper"][0]
        action["gripper"] = np.array([2.0 * (gripper_val > self.gripper_threshold) - 1.0])

        action["terminate_episode"] = np.array([0.0])

        if self.debug_actions:
            self._dbg_step += 1
            self._dbg_grip_min = min(self._dbg_grip_min, float(gripper_val))
            self._dbg_grip_max = max(self._dbg_grip_max, float(gripper_val))
            is_close = bool(action["gripper"][0] < 0)
            self._dbg_close_count += int(is_close)
            trans_mag = float(np.linalg.norm(action["world_vector"]))
            chunk_shape = tuple(raw_actions.shape) if raw_actions is not None else "(queued)"
            if self._dbg_step <= 5 or self._dbg_step % 20 == 0:
                print(
                    f"[SpaVLA-DBG] t={self._dbg_step:3d} "
                    f"gripper_raw={float(gripper_val):.3f} -> {'CLOSE' if is_close else 'open '} "
                    f"|trans|={trans_mag:.4f} "
                    f"chunk_shape={chunk_shape}"
                )

        return raw_action, action

    def visualize_epoch(
        self, predicted_raw_actions: Sequence[dict], images: Sequence[np.ndarray], save_path: str
    ):
        """Plot action trajectories and image strip for diagnostics."""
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


def wait_for_server(
    host: str = "localhost",
    port: int = 5556,
    timeout: float = 120.0,
    expected_action_steps: Optional[int] = None,
):
    """Block until the server responds to a ping, or timeout."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(5.0)
            sock.connect((host, port))
            # Send ping
            msg = pickle.dumps({"type": "ping"})
            sock.sendall(struct.pack(">I", len(msg)) + msg)
            # Recv response
            raw_len = sock.recv(4)
            if len(raw_len) == 4:
                msg_len = struct.unpack(">I", raw_len)[0]
                data = b""
                while len(data) < msg_len:
                    chunk = sock.recv(min(msg_len - len(data), 65536))
                    if not chunk:
                        break
                    data += chunk
                reply = pickle.loads(data)
                if reply.get("status") == "ok":
                    action_steps = reply.get("action_steps")
                    if expected_action_steps is not None and action_steps != expected_action_steps:
                        raise RuntimeError(
                            f"Server at {host}:{port} reports action_steps={action_steps}; "
                            f"expected {expected_action_steps}. Restart SpaVLA server with chunk25 ae-config."
                        )
                    print(f"[Client] Server is ready at {host}:{port}")
                    if action_steps is not None:
                        print(f"[Client] Server action_steps={action_steps}")
                    sock.close()
                    return True
            sock.close()
        except (ConnectionRefusedError, socket.timeout, OSError):
            pass
        time.sleep(2.0)

    raise TimeoutError(f"Server at {host}:{port} did not respond within {timeout}s")
