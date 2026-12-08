"""Opt-in WidowX tasks whose source or destination is spatially referred to.

All relations are resolved from the settled physical scene.  Actor indices are
counterbalanced and are never used as the semantic answer.  The module reuses
the existing Bridge robot, camera, controller, background overlay, and state
construction without changing any legacy environment.
"""

from __future__ import annotations

from collections import OrderedDict
from itertools import permutations
from typing import Sequence

import numpy as np
from transforms3d.euler import euler2quat

from mani_skill2_real2sim.envs.custom_scenes.move_near_in_scene import (
    MoveNearInSceneEnv,
)
from mani_skill2_real2sim.utils.registration import register_env

from .spatial_reasoning import (
    CARROT_MODEL_ID,
    CONTACT_IMPULSE_EPS,
    GREEN_BLOCK_MODEL_ID,
    PLATE_MODEL_ID,
    POLICY_CAMERA,
    _BridgePlacementToleranceMixin,
    _IncrementalBridgeMultiObjectEnv,
)


CUP_MODEL_ID = "coffee_mug"
MODEL_JSON = "incremental/info_spatial_references_v0.json"


class _CameraRelationMixin:
    """Project a settled actor COM into the policy camera."""

    def _camera_projection(self, actor) -> tuple[float, float, float]:
        params = self.get_camera_params()[POLICY_CAMERA]
        extrinsic = np.asarray(params["extrinsic_cv"], dtype=np.float64)
        intrinsic = np.asarray(params["intrinsic_cv"], dtype=np.float64)
        world = np.append(self._actor_com_pose(actor).p, 1.0)
        camera = extrinsic @ world
        depth = float(camera[2])
        if depth <= 1e-6:
            raise RuntimeError(
                f"actor {actor.name!r} is behind {POLICY_CAMERA}: depth={depth}"
            )
        pixel = intrinsic @ camera[:3]
        return float(pixel[0] / pixel[2]), float(pixel[1] / pixel[2]), depth


@register_env("IncrementalPickBlockLeftOfCup-v0", max_episode_steps=80)
class PickBlockLeftOfCup(_CameraRelationMixin, _IncrementalBridgeMultiObjectEnv):
    """Pick the one of two identical blocks left of the cup in image space."""

    NUM_EPISODES = 24
    MIN_IMAGE_GAP_PX = 18.0
    REFERENCE_MOVE_TOLERANCE = 0.03
    _LAYOUTS = (
        # (cup, block slot A, block slot B).  Actor-to-slot assignment changes
        # independently, so neither block actor is a permanent answer.
        (
            np.array([-0.220, 0.000]),
            np.array([-0.075, -0.135]),
            np.array([-0.075, 0.135]),
        ),
        (
            np.array([-0.230, -0.010]),
            np.array([-0.095, -0.150]),
            np.array([-0.055, 0.125]),
        ),
        (
            np.array([-0.205, 0.020]),
            np.array([-0.060, -0.115]),
            np.array([-0.105, 0.150]),
        ),
        (
            np.array([-0.240, 0.010]),
            np.array([-0.080, -0.145]),
            np.array([-0.080, 0.145]),
        ),
    )
    _BLOCK_YAWS = (0.0, np.pi / 4, np.pi / 2)

    def __init__(self, **kwargs):
        self._active_episode_id = 0
        self._block_actor_indices = (0, 1)
        self._relation_source_index = 0
        self._wrong_block_index = 1
        self._image_projection: dict[int, tuple[float, float, float]] = {}
        self.consecutive_target_grasp = 0
        self.lifted_target = False
        self.wrong_target_violation = False
        kwargs.pop("model_json", None)
        super().__init__(
            instance_model_ids=(
                GREEN_BLOCK_MODEL_ID,
                GREEN_BLOCK_MODEL_ID,
                CUP_MODEL_ID,
            ),
            instance_names=("green_block_0", "green_block_1", "coffee_mug_0"),
            model_json=MODEL_JSON,
            **kwargs,
        )

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        if not 0 <= int(episode_id) < cls.NUM_EPISODES:
            raise ValueError(
                f"episode_id must be in [0, {cls.NUM_EPISODES}), got {episode_id}"
            )
        episode_id = int(episode_id)
        layout_id = episode_id // 6
        within_layout = episode_id % 6
        block_yaw_id = within_layout % 3
        swap_id = within_layout // 3
        cup_xy, slot_a, slot_b = cls._LAYOUTS[layout_id]
        slots = np.vstack([slot_a, slot_b])
        actor_to_slot = (0, 1) if swap_id == 0 else (1, 0)
        block_xys = slots[np.asarray(actor_to_slot)]
        block_quat = np.asarray(
            euler2quat(0.0, 0.0, cls._BLOCK_YAWS[block_yaw_id]),
            dtype=np.float64,
        )
        return {
            "episode_id": episode_id,
            "layout_id": layout_id,
            "block_yaw_id": block_yaw_id,
            "block_actor_to_slot": actor_to_slot,
            "init_xys": np.vstack([block_xys, cup_xy]),
            "init_rot_quats": np.vstack(
                [block_quat, block_quat, euler2quat(0.0, 0.0, np.pi)]
            ),
        }

    def reset(self, seed=None, options=None):
        options = {} if options is None else options.copy()
        self.set_episode_rng(seed)
        obj_options = options.get("obj_init_options", {}).copy()
        episode_id = obj_options.get(
            "episode_id", self._episode_rng.randint(self.NUM_EPISODES)
        )
        config = self.episode_config(episode_id)
        self._active_episode_id = config["episode_id"]
        self._active_episode_config = config
        self.consecutive_target_grasp = 0
        self.lifted_target = False
        self.wrong_target_violation = False

        options["model_ids"] = list(self._instance_model_ids)
        obj_options.update(
            {
                "source_obj_id": 0,
                "target_obj_id": 2,
                "init_xys": config["init_xys"],
                "init_rot_quats": config["init_rot_quats"],
            }
        )
        options["obj_init_options"] = obj_options
        obs, info = MoveNearInSceneEnv.reset(
            self, seed=self._episode_seed, options=options
        )
        info.update(
            {
                "episode_id": self._active_episode_id,
                "layout_id": config["layout_id"],
                "block_yaw_id": config["block_yaw_id"],
                "block_actor_to_slot": config["block_actor_to_slot"],
                "relation_frame": POLICY_CAMERA,
                "block_and_cup_projection": dict(self._image_projection),
                "resolved_target_actor_index": self._relation_source_index,
                "resolved_target_actor_id": self.episode_source_obj.id,
                "resolved_target_actor_name": self.episode_source_obj.name,
                "wrong_block_actor_index": self._wrong_block_index,
            }
        )
        return obs, info

    def _initialize_episode_stats(self):
        self.episode_stats = OrderedDict(
            target_grasped=False,
            target_grasp_confirmed=False,
            target_lifted=False,
            n_target_lift_significant=0,
            wrong_block_grasped=False,
            wrong_block_lifted=False,
            reference_objects_stable=True,
        )

    def _initialize_task(self):
        super()._initialize_task()
        self.update_render()
        projection = {
            index: self._camera_projection(self.episode_objs[index])
            for index in (0, 1, 2)
        }
        cup_x = projection[2][0]
        left = [
            index
            for index in self._block_actor_indices
            if projection[index][0] < cup_x - self.MIN_IMAGE_GAP_PX
        ]
        right = [
            index
            for index in self._block_actor_indices
            if projection[index][0] > cup_x + self.MIN_IMAGE_GAP_PX
        ]
        if len(left) != 1 or len(right) != 1:
            raise RuntimeError(
                "scene must contain exactly one block on each image-space side "
                f"of the cup; projection={projection}"
            )
        self._image_projection = projection
        self._relation_source_index = left[0]
        self._wrong_block_index = right[0]
        self._bind_source_target(self._relation_source_index, 2)
        self.target_height_after_settle = float(
            self.episode_obj_xyzs_after_settle[self._relation_source_index][2]
        )
        self.wrong_height_after_settle = float(
            self.episode_obj_xyzs_after_settle[self._wrong_block_index][2]
        )

    def evaluate(self, **kwargs):
        target = self.episode_source_obj
        wrong = self.episode_objs[self._wrong_block_index]
        cup = self.episode_objs[2]
        target_grasped = bool(self.agent.check_grasp(target))
        wrong_grasped = bool(self.agent.check_grasp(wrong))

        if target_grasped:
            self.consecutive_target_grasp += 1
        else:
            self.consecutive_target_grasp = 0
            self.lifted_target = False
        grasp_confirmed = self.consecutive_target_grasp >= 5

        target_height_delta = float(target.pose.p[2] - self.target_height_after_settle)
        target_free = not self._non_robot_contact_ids(target)
        self.lifted_target = self.lifted_target or bool(
            grasp_confirmed and target_free and target_height_delta > 0.01
        )
        lifted_significantly = bool(
            self.lifted_target and target_height_delta > 0.02
        )

        wrong_height_delta = float(wrong.pose.p[2] - self.wrong_height_after_settle)
        wrong_free = not self._non_robot_contact_ids(wrong)
        wrong_lifted = bool(
            wrong_grasped and wrong_free and wrong_height_delta > 0.02
        )
        self.wrong_target_violation = self.wrong_target_violation or wrong_lifted

        wrong_move = float(
            np.linalg.norm(
                wrong.pose.p[:2]
                - self.episode_obj_xyzs_after_settle[self._wrong_block_index][:2]
            )
        )
        cup_move = float(
            np.linalg.norm(cup.pose.p[:2] - self.episode_obj_xyzs_after_settle[2][:2])
        )
        references_stable = bool(
            wrong_move < self.REFERENCE_MOVE_TOLERANCE
            and cup_move < self.REFERENCE_MOVE_TOLERANCE
        )

        self.episode_stats["target_grasped"] |= target_grasped
        self.episode_stats["target_grasp_confirmed"] |= grasp_confirmed
        self.episode_stats["target_lifted"] |= self.lifted_target
        self.episode_stats["n_target_lift_significant"] += int(
            lifted_significantly
        )
        self.episode_stats["wrong_block_grasped"] |= wrong_grasped
        self.episode_stats["wrong_block_lifted"] = self.wrong_target_violation
        self.episode_stats["reference_objects_stable"] &= references_stable

        target_success = self.lifted_target or (
            self.episode_stats["n_target_lift_significant"] >= 5
        )
        success = bool(
            target_success
            and not self.wrong_target_violation
            and self.episode_stats["reference_objects_stable"]
        )
        return {
            "target_actor_index": self._relation_source_index,
            "target_actor_id": target.id,
            "wrong_block_actor_index": self._wrong_block_index,
            "wrong_block_actor_id": wrong.id,
            "target_grasped": target_grasped,
            "target_grasp_confirmed": grasp_confirmed,
            "target_height_delta": target_height_delta,
            "target_free_of_support": target_free,
            "target_lifted": self.lifted_target,
            "wrong_block_grasped": wrong_grasped,
            "wrong_block_lifted": wrong_lifted,
            "wrong_target_violation": self.wrong_target_violation,
            "wrong_block_move_distance": wrong_move,
            "cup_move_distance": cup_move,
            "reference_objects_stable": references_stable,
            "episode_stats": self.episode_stats,
            "success": success,
        }

    def get_language_instruction(self, **kwargs):
        return "pick up the block to the left of the cup"


class _RelationalCarrotPlatePlacement(
    _BridgePlacementToleranceMixin,
    _CameraRelationMixin,
    _IncrementalBridgeMultiObjectEnv,
):
    """Shared strict final-state semantics for carrot-to-referred-plate tasks."""

    NUM_EPISODES = 24
    REFERENCE_MOVE_TOLERANCE = 0.03
    _PLATE_COUNT: int

    def __init__(self, *, plate_count: int, **kwargs):
        self._active_episode_id = 0
        self._PLATE_COUNT = int(plate_count)
        self._plate_actor_indices = tuple(range(2, 2 + self._PLATE_COUNT))
        self._relation_target_index = self._plate_actor_indices[0]
        self._relation_debug: dict = {}
        kwargs.pop("model_json", None)
        super().__init__(
            instance_model_ids=(CARROT_MODEL_ID, CUP_MODEL_ID)
            + (PLATE_MODEL_ID,) * self._PLATE_COUNT,
            instance_names=("carrot_0", "coffee_mug_0")
            + tuple(f"plate_{index}" for index in range(self._PLATE_COUNT)),
            model_json=MODEL_JSON,
            **kwargs,
        )

    def reset(self, seed=None, options=None):
        options = {} if options is None else options.copy()
        self.set_episode_rng(seed)
        obj_options = options.get("obj_init_options", {}).copy()
        episode_id = obj_options.get(
            "episode_id", self._episode_rng.randint(self.NUM_EPISODES)
        )
        config = self.episode_config(episode_id)
        self._active_episode_id = config["episode_id"]
        self._active_episode_config = config

        options["model_ids"] = list(self._instance_model_ids)
        obj_options.update(
            {
                "source_obj_id": 0,
                "target_obj_id": 2,
                "init_xys": config["init_xys"],
                "init_rot_quats": config["init_rot_quats"],
            }
        )
        options["obj_init_options"] = obj_options
        obs, info = MoveNearInSceneEnv.reset(
            self, seed=self._episode_seed, options=options
        )
        info.update(
            {
                "episode_id": self._active_episode_id,
                "layout_id": config["layout_id"],
                "plate_actor_to_slot": config["plate_actor_to_slot"],
                "relation_type": self.RELATION_TYPE,
                "relation_debug": self._relation_debug,
                "resolved_target_actor_index": self._relation_target_index,
                "resolved_target_actor_id": self.episode_target_obj.id,
                "resolved_target_actor_name": self.episode_target_obj.name,
            }
        )
        return obs, info

    def _initialize_episode_stats(self):
        self.episode_stats = OrderedDict(
            moved_carrot=False,
            grasped_carrot=False,
            src_on_target=False,
            src_on_wrong_plate=False,
            contact_with_target=False,
            reference_objects_stable=True,
        )

    def _resolve_target_plate(self) -> tuple[int, dict]:
        raise NotImplementedError

    def _initialize_task(self):
        super()._initialize_task()
        self.update_render()
        target_index, debug = self._resolve_target_plate()
        if target_index not in self._plate_actor_indices:
            raise RuntimeError(f"relation resolver returned non-plate {target_index}")
        self._relation_target_index = int(target_index)
        self._relation_debug = debug
        self._bind_source_target(0, target_index)

    def evaluate(self, **kwargs):
        source = self.episode_source_obj
        target = self.episode_target_obj
        wrong_indices = [
            index
            for index in self._plate_actor_indices
            if index != self._target_actor_index
        ]
        source_move = float(
            np.linalg.norm(
                self.source_obj_pose.p[:2]
                - self.episode_source_obj_xyz_after_settle[:2]
            )
        )
        moved_carrot = source_move > 0.03
        grasped_carrot = bool(self.agent.check_grasp(source))
        target_geometry = self._on_plate_geometry(
            self._source_actor_index, self._target_actor_index
        )
        target_contact = self._contact_impulse(source, target) > CONTACT_IMPULSE_EPS
        wrong_contact = any(
            self._contact_impulse(source, self.episode_objs[index])
            > CONTACT_IMPULSE_EPS
            for index in wrong_indices
        )
        wrong_geometry = any(
            self._on_plate_geometry(self._source_actor_index, index)
            for index in wrong_indices
        )
        unwanted_contact = bool(
            self._non_robot_contact_ids(source) - {target.id}
        )

        reference_move_distances = {
            index: float(
                np.linalg.norm(
                    self.episode_objs[index].pose.p[:2]
                    - self.episode_obj_xyzs_after_settle[index][:2]
                )
            )
            for index in range(1, len(self.episode_objs))
        }
        references_stable = all(
            distance < self.REFERENCE_MOVE_TOLERANCE
            for distance in reference_move_distances.values()
        )
        src_on_target = bool(
            moved_carrot
            and target_geometry
            and target_contact
            and not wrong_contact
            and not unwanted_contact
            and references_stable
        )
        src_on_wrong_plate = bool(wrong_contact or wrong_geometry)
        success = bool(src_on_target and not src_on_wrong_plate)

        self.episode_stats["moved_carrot"] |= moved_carrot
        self.episode_stats["grasped_carrot"] |= grasped_carrot
        self.episode_stats["src_on_target"] = src_on_target
        self.episode_stats["src_on_wrong_plate"] |= src_on_wrong_plate
        self.episode_stats["contact_with_target"] = target_contact
        self.episode_stats["reference_objects_stable"] &= references_stable
        return {
            "moved_carrot": moved_carrot,
            "grasped_carrot": grasped_carrot,
            "target_plate_actor_index": self._target_actor_index,
            "target_plate_actor_id": target.id,
            "target_geometry": target_geometry,
            "contact_with_target": target_contact,
            "contact_with_wrong_plate": wrong_contact,
            "wrong_plate_geometry": wrong_geometry,
            "unwanted_contact": unwanted_contact,
            "reference_move_distances": reference_move_distances,
            "reference_objects_stable": references_stable,
            "src_on_target": src_on_target,
            "src_on_wrong_plate": src_on_wrong_plate,
            "episode_stats": self.episode_stats,
            "success": success,
        }


@register_env("IncrementalPutCarrotOnPlateBehindCup-v0", max_episode_steps=120)
class PutCarrotOnPlateBehindCup(_RelationalCarrotPlatePlacement):
    """Put the carrot on the unique plate farther from the camera than the cup."""

    RELATION_TYPE = "camera_depth_behind"
    MIN_DEPTH_GAP_M = 0.035
    _LAYOUTS = (
        (
            np.array([-0.060, -0.100]),
            np.array([-0.160, 0.000]),
            (np.array([-0.283, -0.068]), np.array([-0.020, 0.077])),
        ),
        (
            np.array([-0.060, -0.110]),
            np.array([-0.160, 0.020]),
            (np.array([-0.294, -0.020]), np.array([-0.011, 0.094])),
        ),
        (
            np.array([-0.120, 0.170]),
            np.array([-0.160, -0.020]),
            (np.array([-0.272, -0.114]), np.array([-0.038, 0.045])),
        ),
        (
            np.array([-0.080, -0.110]),
            np.array([-0.150, 0.010]),
            (np.array([-0.280, -0.035]), np.array([-0.005, 0.055])),
        ),
    )
    _CUP_YAWS = (0.0, 2 * np.pi / 3, 4 * np.pi / 3)

    def __init__(self, **kwargs):
        super().__init__(plate_count=2, **kwargs)

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        if not 0 <= int(episode_id) < cls.NUM_EPISODES:
            raise ValueError(
                f"episode_id must be in [0, {cls.NUM_EPISODES}), got {episode_id}"
            )
        episode_id = int(episode_id)
        layout_id = episode_id // 6
        within_layout = episode_id % 6
        cup_yaw_id = within_layout % 3
        swap_id = within_layout // 3
        carrot_xy, cup_xy, slots = cls._LAYOUTS[layout_id]
        actor_to_slot = (0, 1) if swap_id == 0 else (1, 0)
        plate_xys = np.vstack(slots)[np.asarray(actor_to_slot)]
        expected_target_actor_index = 2 + actor_to_slot.index(0)
        return {
            "episode_id": episode_id,
            "layout_id": layout_id,
            "cup_yaw_id": cup_yaw_id,
            "plate_actor_to_slot": actor_to_slot,
            "expected_target_actor_index": expected_target_actor_index,
            "init_xys": np.vstack([carrot_xy, cup_xy, plate_xys]),
            "init_rot_quats": np.vstack(
                [
                    euler2quat(0.0, 0.0, np.pi),
                    euler2quat(0.0, 0.0, cls._CUP_YAWS[cup_yaw_id]),
                    np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
                ]
            ),
        }

    def _resolve_target_plate(self) -> tuple[int, dict]:
        projections = {
            index: self._camera_projection(self.episode_objs[index])
            for index in (1, *self._plate_actor_indices)
        }
        cup_depth = projections[1][2]
        behind = [
            index
            for index in self._plate_actor_indices
            if projections[index][2] > cup_depth + self.MIN_DEPTH_GAP_M
        ]
        front = [
            index
            for index in self._plate_actor_indices
            if projections[index][2] < cup_depth - self.MIN_DEPTH_GAP_M
        ]
        if len(behind) != 1 or len(front) != 1:
            raise RuntimeError(
                "scene must contain one plate behind and one plate in front of "
                f"the cup in {POLICY_CAMERA}; projections={projections}"
            )
        target_index = behind[0]
        expected = self._active_episode_config["expected_target_actor_index"]
        if target_index != expected:
            raise RuntimeError(
                f"settled behind relation changed: expected={expected}, got={target_index}"
            )
        return target_index, {
            "relation_frame": POLICY_CAMERA,
            "camera_projection_u_v_depth": projections,
            "cup_depth_m": cup_depth,
            "behind_plate_actor_index": target_index,
            "front_plate_actor_index": front[0],
            "minimum_depth_gap_m": min(
                projections[target_index][2] - cup_depth,
                cup_depth - projections[front[0]][2],
            ),
        }

    def get_language_instruction(self, **kwargs):
        return "put the carrot on the plate behind the cup"


@register_env("IncrementalPutCarrotOnPlateNearestCup-v0", max_episode_steps=120)
class PutCarrotOnPlateNearestCup(_RelationalCarrotPlatePlacement):
    """Put the carrot on the unique plate nearest to the cup in table XY."""

    RELATION_TYPE = "nearest_xy_distance"
    MIN_DISTANCE_MARGIN_M = 0.025
    _PLATE_SLOTS = (
        np.array([-0.290, -0.140]),
        np.array([-0.290, 0.140]),
        np.array([-0.040, 0.000]),
    )
    _LAYOUTS = (
        # (carrot, cup, nearest physical plate slot)
        (np.array([-0.080, 0.120]), np.array([-0.160, -0.140]), 0),
        (np.array([-0.080, -0.120]), np.array([-0.160, 0.140]), 1),
        (np.array([-0.090, -0.120]), np.array([-0.040, 0.130]), 2),
    )
    _CUP_YAWS = (0.0, np.pi)
    _PLATE_PERMUTATIONS = (
        (0, 1, 2),
        (1, 2, 0),
        (2, 0, 1),
        (0, 2, 1),
    )

    def __init__(self, **kwargs):
        super().__init__(plate_count=3, **kwargs)

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        if not 0 <= int(episode_id) < cls.NUM_EPISODES:
            raise ValueError(
                f"episode_id must be in [0, {cls.NUM_EPISODES}), got {episode_id}"
            )
        episode_id = int(episode_id)
        layout_id = episode_id // 8
        within_layout = episode_id % 8
        cup_yaw_id = within_layout % 2
        permutation_id = within_layout // 2
        carrot_xy, cup_xy, nearest_slot = cls._LAYOUTS[layout_id]
        actor_to_slot = cls._PLATE_PERMUTATIONS[permutation_id]
        plate_xys = np.vstack(cls._PLATE_SLOTS)[np.asarray(actor_to_slot)]
        expected_target_actor_index = 2 + actor_to_slot.index(nearest_slot)
        return {
            "episode_id": episode_id,
            "layout_id": layout_id,
            "cup_yaw_id": cup_yaw_id,
            "plate_actor_to_slot": actor_to_slot,
            "nearest_physical_slot": nearest_slot,
            "expected_target_actor_index": expected_target_actor_index,
            "init_xys": np.vstack([carrot_xy, cup_xy, plate_xys]),
            "init_rot_quats": np.vstack(
                [
                    euler2quat(0.0, 0.0, np.pi),
                    euler2quat(0.0, 0.0, cls._CUP_YAWS[cup_yaw_id]),
                    np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
                ]
            ),
        }

    def _resolve_target_plate(self) -> tuple[int, dict]:
        cup_xy = self._actor_com_pose(self.episode_objs[1]).p[:2]
        distances = {
            index: float(
                np.linalg.norm(
                    self._actor_com_pose(self.episode_objs[index]).p[:2] - cup_xy
                )
            )
            for index in self._plate_actor_indices
        }
        order = tuple(sorted(self._plate_actor_indices, key=distances.__getitem__))
        margin = distances[order[1]] - distances[order[0]]
        if margin < self.MIN_DISTANCE_MARGIN_M:
            raise RuntimeError(
                "nearest plate is ambiguous after settling: "
                f"order={order}, distances={distances}, margin={margin}"
            )
        target_index = order[0]
        expected = self._active_episode_config["expected_target_actor_index"]
        if target_index != expected:
            raise RuntimeError(
                f"settled nearest relation changed: expected={expected}, got={target_index}"
            )
        return target_index, {
            "distance_metric": "table_xy_center_distance_m",
            "cup_xy": np.asarray(cup_xy).copy(),
            "plate_distances_m": distances,
            "plate_order_nearest_to_farthest": order,
            "nearest_distance_margin_m": margin,
        }

    def get_language_instruction(self, **kwargs):
        return "put the carrot on the plate closest to the cup"


__all__: Sequence[str] = (
    "PickBlockLeftOfCup",
    "PutCarrotOnPlateBehindCup",
    "PutCarrotOnPlateNearestCup",
)
