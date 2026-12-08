"""
Dummy/Fake Policy that outputs all-zero actions.
Useful for testing environment setup without loading heavy models.
"""

from collections import defaultdict
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np


class DummyPolicy:
    """
    A simple dummy policy that outputs all-zero actions.
    
    This is useful for:
    - Testing environment setup without loading heavy models
    - Debugging environment behavior
    - Quick sanity checks
    - Measuring baseline performance (random/zero actions)
    """
    
    def __init__(
        self,
        policy_setup: str = "google_robot",
        action_scale: float = 1.0,
        **kwargs
    ) -> None:
        """
        Args:
            policy_setup: Robot setup, either "google_robot" or "widowx_bridge"
            action_scale: Scale factor for actions (not really used since actions are zero)
            **kwargs: Additional arguments (ignored, for compatibility)
        """
        self.policy_setup = policy_setup
        self.action_scale = action_scale
        self.task_description = None
        
        print(f"[DummyPolicy] Initialized with policy_setup={policy_setup}, action_scale={action_scale}")
        print("[DummyPolicy] This policy outputs all-zero actions!")
    
    def reset(self, task_description: str) -> None:
        """
        Reset the policy for a new episode.
        
        Args:
            task_description: Language instruction for the task
        """
        self.task_description = task_description
        print(f"[DummyPolicy] Reset with task: '{task_description}'")
    
    def step(
        self, 
        image: np.ndarray, 
        task_description: Optional[str] = None
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Take a step and return all-zero actions.
        
        Args:
            image: np.ndarray of shape (H, W, 3), uint8
            task_description: Optional[str], task description
            
        Returns:
            raw_action: dict; raw policy action output (all zeros)
            action: dict; processed action to be sent to the environment, with keys:
                - 'world_vector': np.ndarray of shape (3,), xyz translation of end-effector
                - 'rot_axangle': np.ndarray of shape (3,), axis-angle rotation of end-effector
                - 'gripper': np.ndarray of shape (1,), gripper action
                - 'terminate_episode': np.ndarray of shape (1,), termination flag
        """
        # If task description changed, reset
        if task_description is not None and task_description != self.task_description:
            self.reset(task_description)
        
        # Create all-zero raw actions
        raw_action = {
            "world_vector": np.zeros(3, dtype=np.float32),
            "rotation_delta": np.zeros(3, dtype=np.float32),
            "gripper_closedness_action": np.zeros(1, dtype=np.float32),
            "terminate_episode": np.zeros(3, dtype=np.float32),  # 3 values for RT-1 format
        }
        
        # Process to environment action format
        action = {
            "world_vector": np.zeros(3, dtype=np.float64),
            "rot_axangle": np.zeros(3, dtype=np.float64),
            "gripper": np.zeros(1, dtype=np.float64),
            "terminate_episode": np.zeros(1, dtype=np.float64),
        }
        
        return raw_action, action
    
    def visualize_epoch(
        self, 
        predicted_raw_actions: Sequence[dict[str, np.ndarray]], 
        images: Sequence[np.ndarray], 
        save_path: str
    ) -> None:
        """
        Visualize the predicted actions over an episode.
        
        Args:
            predicted_raw_actions: List of raw action dicts from each timestep
            images: List of images from each timestep
            save_path: Path to save the visualization
        """
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Collect action values over time
        action_values = defaultdict(list)
        action_names = ["world_vector", "rotation_delta", "gripper_closedness_action", "terminate_episode"]
        
        for action in predicted_raw_actions:
            for action_name in action_names:
                if action_name in action:
                    for idx in range(action[action_name].shape[0]):
                        action_values[f"{action_name}_{idx}"].append(
                            action[action_name][idx]
                        )
        
        # Create figure
        fig, axes = plt.subplots(10, 1, figsize=(12, 20))
        fig.suptitle(f"Dummy Policy Actions - Task: {self.task_description}", fontsize=14)
        
        # Plot action dimensions
        plot_idx = 0
        for action_name in action_names:
            # Determine how many dimensions this action has
            if action_name == "terminate_episode":
                n_dims = 3  # RT-1 format
            elif action_name == "gripper_closedness_action":
                n_dims = 1
            else:
                n_dims = 3
            
            for dim_idx in range(n_dims):
                key = f"{action_name}_{dim_idx}"
                if key in action_values and plot_idx < 10:
                    axes[plot_idx].plot(action_values[key], label="predicted (dummy)")
                    axes[plot_idx].set_title(key)
                    axes[plot_idx].set_xlabel("Timestep")
                    axes[plot_idx].set_ylabel("Value")
                    axes[plot_idx].legend()
                    axes[plot_idx].grid(True, alpha=0.3)
                    axes[plot_idx].axhline(y=0, color='r', linestyle='--', alpha=0.5)
                    plot_idx += 1
        
        # Hide unused subplots
        for idx in range(plot_idx, 10):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"[DummyPolicy] Saved action visualization to {save_path}")

