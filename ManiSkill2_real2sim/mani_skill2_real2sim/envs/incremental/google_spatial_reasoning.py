"""Opt-in Google Robot tasks for spatially grounded manipulation.

The environments in this module retain the upstream Google Robot scene,
camera, controller, visual matching overlays, and object assets.  They only
add deterministic layouts, episode-conditioned English instructions, semantic
role resolution, and stricter success predicates.  Importing the legacy
environment package does not register these tasks; registration remains behind
``mani_skill2_real2sim.envs.incremental``.
"""

from __future__ import annotations

from collections import OrderedDict
from itertools import permutations
from typing import Sequence

import cv2
import numpy as np
import sapien.core as sapien
from transforms3d.euler import euler2quat
from transforms3d.quaternions import quat2mat

from mani_skill2_real2sim import ASSET_DIR
from mani_skill2_real2sim.envs.custom_scenes.move_near_in_scene import (
    MoveNearGoogleBakedTexInSceneEnvV1,
    MoveNearInSceneEnv,
)
from mani_skill2_real2sim.envs.custom_scenes.open_drawer_in_scene import (
    CloseDrawerCustomInSceneEnv,
    OpenDrawerCustomInSceneEnv,
)
from mani_skill2_real2sim.envs.custom_scenes.place_in_closed_drawer_in_scene import (
    PlaceIntoClosedDrawerCustomInSceneEnv,
)
from mani_skill2_real2sim.utils.registration import register_env
from mani_skill2_real2sim.utils.sapien_utils import (
    compute_total_impulse,
    get_entity_by_name,
    get_pairwise_contacts,
)


GOOGLE_POLICY_CAMERA = "overhead_camera"
CAN_MODEL_ID = "baked_opened_coke_can_v2"
APPLE_MODEL_ID = "baked_apple_v2"
ORANGE_MODEL_ID = "baked_orange_v2"
ORDINAL_NAMES = {1: "first", 2: "second", 3: "third"}
DRAWER_BY_ORDINAL = {1: "top", 2: "middle", 3: "bottom"}
CONTACT_IMPULSE_EPS = 1e-8


class _IncrementalGoogleTabletopEnv(MoveNearGoogleBakedTexInSceneEnvV1):
    """Google tabletop plumbing with unique names for repeated assets."""

    OVERLAY_FILENAME = "google_move_near_real_eval_1.png"

    def __init__(
        self,
        *,
        instance_model_ids: Sequence[str],
        instance_names: Sequence[str],
        **kwargs,
    ):
        if len(instance_model_ids) != len(instance_names):
            raise ValueError("instance model ids and names must align")
        if len(set(instance_names)) != len(instance_names):
            raise ValueError("every physical actor must have a unique name")
        self._instance_model_ids = tuple(instance_model_ids)
        self._instance_names = tuple(instance_names)
        self._active_episode_id = 0
        self._active_episode_config: dict = {}
        kwargs.pop("model_ids", None)
        super().__init__(model_ids=sorted(set(instance_model_ids)), **kwargs)

    def _setup_obj_configs(self):
        # This replaces MoveNearGoogleInSceneEnv's fixed three-object triplets.
        self.special_density_dict = {
            APPLE_MODEL_ID: 200,
            ORANGE_MODEL_ID: 200,
        }

    def _setup_prepackaged_env_init_config(self):
        config = super()._setup_prepackaged_env_init_config()
        config["rgb_overlay_path"] = str(
            ASSET_DIR / "real_inpainting" / self.OVERLAY_FILENAME
        )
        return config

    def _additional_prepackaged_config_reset(self, options):
        """Choose the robot appearance from the explicit episode config."""
        options["robot_init_options"] = {
            "init_xy": [0.35, 0.21],
            "init_rot_quat": (
                sapien.Pose(q=euler2quat(0, 0, -0.09))
                * sapien.Pose(q=[0, 0, 0, 1])
            ).q,
        }
        appearances = (
            "",
            "recolor_tabletop_visual_matching_1",
            "recolor_tabletop_visual_matching_2",
            "recolor_cabinet_visual_matching_1",
        )
        appearance_id = int(self._active_episode_config.get("appearance_id", 0))
        new_urdf_version = appearances[appearance_id % len(appearances)]
        if new_urdf_version != self.urdf_version:
            self.urdf_version = new_urdf_version
            self._configure_agent()
            return True
        return False

    def _load_model(self):
        if len(self.episode_model_ids) != len(self._instance_names):
            raise RuntimeError("episode model count does not match actor names")
        self.episode_objs = []
        for model_id, model_scale, instance_name in zip(
            self.episode_model_ids,
            self.episode_model_scales,
            self._instance_names,
        ):
            density = self.special_density_dict.get(
                model_id, self.model_db[model_id].get("density", 1000)
            )
            actor = self._build_actor_helper(
                model_id,
                self._scene,
                scale=model_scale,
                density=density,
                physical_material=self._scene.create_physical_material(
                    static_friction=self.obj_static_friction,
                    dynamic_friction=self.obj_dynamic_friction,
                    restitution=0.0,
                ),
                root_dir=self.asset_root,
            )
            actor.name = instance_name
            self.episode_objs.append(actor)

            # Match the rough, non-metallic baked-texture VM objects.
            for visual in actor.get_visual_bodies():
                for render_shape in visual.get_render_shapes():
                    material = render_shape.material
                    material.set_roughness(1.0)
                    material.set_metallic(0.0)
                    material.set_specular(0.0)
                    render_shape.set_material(material)

    @staticmethod
    def _actor_com_pose(actor: sapien.Actor) -> sapien.Pose:
        return actor.pose.transform(actor.cmass_local_pose)

    def _world_bbox_size(self, actor_index: int) -> np.ndarray:
        local_size = np.asarray(self.episode_model_bbox_sizes[actor_index])
        return np.abs(quat2mat(self.episode_objs[actor_index].pose.q)) @ local_size

    def _bind_roles(
        self,
        *,
        source_index: int,
        target_index: int,
        destination_candidate_indices: Sequence[int] = (),
        reference_indices: Sequence[int] = (),
    ) -> None:
        self._source_actor_index = int(source_index)
        self._target_actor_index = int(target_index)
        self._destination_candidate_indices = tuple(
            int(index) for index in destination_candidate_indices
        )
        self._reference_indices = tuple(int(index) for index in reference_indices)
        self.episode_source_obj = self.episode_objs[source_index]
        self.episode_target_obj = self.episode_objs[target_index]
        self.episode_source_obj_bbox_world = self._world_bbox_size(source_index)
        self.episode_target_obj_bbox_world = self._world_bbox_size(target_index)
        self.episode_source_obj_xyz_after_settle = np.asarray(
            self.episode_obj_xyzs_after_settle[source_index]
        ).copy()
        self.episode_target_obj_xyz_after_settle = np.asarray(
            self.episode_obj_xyzs_after_settle[target_index]
        ).copy()

    def _camera_projection(self, actor: sapien.Actor) -> tuple[float, float, float]:
        params = self.get_camera_params()[GOOGLE_POLICY_CAMERA]
        extrinsic = np.asarray(params["extrinsic_cv"], dtype=np.float64)
        intrinsic = np.asarray(params["intrinsic_cv"], dtype=np.float64)
        world = np.append(self._actor_com_pose(actor).p, 1.0)
        camera = extrinsic @ world
        depth = float(camera[2])
        if depth <= 1e-6:
            raise RuntimeError(
                f"actor {actor.name!r} is behind {GOOGLE_POLICY_CAMERA}"
            )
        pixel = intrinsic @ camera[:3]
        return float(pixel[0] / pixel[2]), float(pixel[1] / pixel[2]), depth

    def _non_robot_contact_ids(self, actor: sapien.Actor) -> set[int]:
        robot_ids = {link.id for link in self.agent.robot.get_links()}
        contact_ids: set[int] = set()
        for contact in self._scene.get_contacts():
            if contact.actor0.id == actor.id:
                other = contact.actor1
            elif contact.actor1.id == actor.id:
                other = contact.actor0
            else:
                continue
            impulse = sum(
                float(np.linalg.norm(point.impulse)) for point in contact.points
            )
            if impulse > CONTACT_IMPULSE_EPS and other.id not in robot_ids:
                contact_ids.add(other.id)
        return contact_ids

    def _reset_from_config(self, seed, options, config):
        options = {} if options is None else options.copy()
        self._active_episode_id = int(config["episode_id"])
        self._active_episode_config = config
        obj_options = options.get("obj_init_options", {}).copy()
        options["model_ids"] = list(self._instance_model_ids)
        obj_options.update(
            {
                # Temporary roles are required during actor initialization;
                # semantic roles are rebound after the objects settle.
                "source_obj_id": 0,
                "target_obj_id": 1,
                "init_xys": np.asarray(config["init_xys"]),
                "init_rot_quats": np.asarray(config["init_rot_quats"]),
            }
        )
        options["obj_init_options"] = obj_options
        return MoveNearInSceneEnv.reset(self, seed=seed, options=options)

    def _evaluate_spatial_pick(self) -> dict:
        target = self.episode_source_obj
        wrong = self.episode_objs[self._wrong_candidate_index]
        target_grasped = bool(self.agent.check_grasp(target, max_angle=80))
        wrong_grasped = bool(self.agent.check_grasp(wrong, max_angle=80))

        self._target_grasp_streak = (
            self._target_grasp_streak + 1 if target_grasped else 0
        )
        self._wrong_grasp_streak = self._wrong_grasp_streak + 1 if wrong_grasped else 0
        target_grasp_confirmed = self._target_grasp_streak >= 5
        wrong_grasp_confirmed = self._wrong_grasp_streak >= 3

        target_height_delta = float(
            target.pose.p[2]
            - self.episode_obj_xyzs_after_settle[self._source_actor_index][2]
        )
        target_lifted_now = bool(
            target_grasp_confirmed
            and not self._non_robot_contact_ids(target)
            and target_height_delta > 0.02
        )
        if target_lifted_now:
            self._target_lift_frames += 1

        wrong_height_delta = float(
            wrong.pose.p[2]
            - self.episode_obj_xyzs_after_settle[self._wrong_candidate_index][2]
        )
        wrong_moved = float(
            np.linalg.norm(
                wrong.pose.p[:2]
                - self.episode_obj_xyzs_after_settle[self._wrong_candidate_index][:2]
            )
        )
        wrong_violation_now = bool(
            wrong_grasp_confirmed or wrong_height_delta > 0.02 or wrong_moved > 0.04
        )
        self._wrong_target_violation |= wrong_violation_now

        references_stable = all(
            float(
                np.linalg.norm(
                    self.episode_objs[index].pose.p[:2]
                    - self.episode_obj_xyzs_after_settle[index][:2]
                )
            )
            < 0.04
            for index in self._reference_indices
        )
        self._reference_stability_violation |= not references_stable
        success = bool(
            self._target_lift_frames >= 5
            and not self._wrong_target_violation
            and not self._reference_stability_violation
        )

        current = dict(
            target_grasped=target_grasped,
            target_grasp_confirmed=target_grasp_confirmed,
            target_lifted=target_lifted_now,
            target_lift_frames=self._target_lift_frames,
            wrong_candidate_grasped=wrong_grasped,
            wrong_candidate_violation=self._wrong_target_violation,
            reference_objects_stable=not self._reference_stability_violation,
            success=success,
        )
        self.episode_stats.update(current)
        current["episode_stats"] = self.episode_stats
        return current

    def _evaluate_spatial_move(self) -> dict:
        source = self.episode_source_obj
        target = self.episode_target_obj
        source_xy = self._actor_com_pose(source).p[:2]
        target_xy = self._actor_com_pose(target).p[:2]
        source_move = float(
            np.linalg.norm(
                source_xy
                - self.episode_obj_xyzs_after_settle[self._source_actor_index][:2]
            )
        )
        distance_to_target = float(np.linalg.norm(source_xy - target_xy))
        source_radius = float(np.linalg.norm(self._world_bbox_size(self._source_actor_index)[:2]) / 2)
        target_radius = float(np.linalg.norm(self._world_bbox_size(self._target_actor_index)[:2]) / 2)
        near_target = distance_to_target < source_radius + target_radius + 0.10

        wrong_distances = [
            float(
                np.linalg.norm(
                    source_xy - self._actor_com_pose(self.episode_objs[index]).p[:2]
                )
            )
            for index in self._destination_candidate_indices
            if index != self._target_actor_index
        ]
        closest_to_target = all(
            distance_to_target + 0.01 < distance for distance in wrong_distances
        )

        protected_indices = set(self._destination_candidate_indices) | set(
            self._reference_indices
        )
        protected_moves = {
            index: float(
                np.linalg.norm(
                    self.episode_objs[index].pose.p[:2]
                    - self.episode_obj_xyzs_after_settle[index][:2]
                )
            )
            for index in protected_indices
        }
        protected_stable = all(move < 0.05 for move in protected_moves.values())
        self._wrong_object_violation |= not protected_stable

        all_objects_on_table = all(
            float(
                self.episode_objs[index].pose.p[2]
                - self.episode_obj_xyzs_after_settle[index][2]
            )
            > -0.03
            for index in range(len(self.episode_objs))
        )
        success = bool(
            source_move > 0.05
            and near_target
            and closest_to_target
            and all_objects_on_table
            and not self._wrong_object_violation
        )
        current = dict(
            moved_source=source_move > 0.05,
            source_move_distance=source_move,
            near_resolved_target=near_target,
            closest_to_resolved_target=closest_to_target,
            protected_objects_stable=not self._wrong_object_violation,
            protected_object_move_distances=protected_moves,
            all_objects_on_table=all_objects_on_table,
            success=success,
        )
        self.episode_stats.update(current)
        current["episode_stats"] = self.episode_stats
        return current


class _SpatialPickTask(_IncrementalGoogleTabletopEnv):
    OVERLAY_FILENAME = "google_coke_can_real_eval_1.png"

    def _initialize_episode_stats(self):
        self._target_grasp_streak = 0
        self._wrong_grasp_streak = 0
        self._target_lift_frames = 0
        self._wrong_target_violation = False
        self._reference_stability_violation = False
        self.episode_stats = OrderedDict(
            target_grasped=False,
            target_grasp_confirmed=False,
            target_lifted=False,
            target_lift_frames=0,
            wrong_candidate_grasped=False,
            wrong_candidate_violation=False,
            reference_objects_stable=True,
            success=False,
        )

    def evaluate(self, **kwargs):
        return self._evaluate_spatial_pick()


@register_env("IncrementalGooglePickRelativeCan-v0", max_episode_steps=80)
class PickRelativeCan(_SpatialPickTask):
    """Pick the identical can left or right of an apple in image space."""

    NUM_EPISODES = 24
    MIN_IMAGE_GAP_PX = 24.0
    RELATIONS = ("left", "right")
    _LAYOUTS = (
        np.array([[-0.14, 0.05], [-0.14, 0.33], [-0.32, 0.19]]),
        np.array([[-0.18, 0.04], [-0.12, 0.34], [-0.31, 0.19]]),
        np.array([[-0.12, 0.07], [-0.18, 0.31], [-0.30, 0.19]]),
    )

    def __init__(self, **kwargs):
        self._candidate_indices = (0, 1)
        self._relation = "left"
        self._wrong_candidate_index = 1
        self._projection: dict[int, tuple[float, float, float]] = {}
        super().__init__(
            instance_model_ids=(CAN_MODEL_ID, CAN_MODEL_ID, APPLE_MODEL_ID),
            instance_names=("coke_can_0", "coke_can_1", "apple_reference"),
            **kwargs,
        )

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        if not 0 <= int(episode_id) < cls.NUM_EPISODES:
            raise ValueError(f"episode_id must be in [0, {cls.NUM_EPISODES})")
        episode_id = int(episode_id)
        relation_id = episode_id % 2
        swap_id = (episode_id // 2) % 2
        yaw_id = (episode_id // 4) % 2
        layout_id = episode_id // 8
        layout = cls._LAYOUTS[layout_id].copy()
        if swap_id:
            layout[[0, 1]] = layout[[1, 0]]
        can_quat = euler2quat(np.pi / 2, 0, yaw_id * np.pi)
        return {
            "episode_id": episode_id,
            "relation": cls.RELATIONS[relation_id],
            "swap_id": swap_id,
            "yaw_id": yaw_id,
            "layout_id": layout_id,
            "appearance_id": episode_id % 4,
            "init_xys": layout,
            "init_rot_quats": np.vstack([can_quat, can_quat, [1, 0, 0, 0]]),
        }

    def reset(self, seed=None, options=None):
        options = {} if options is None else options.copy()
        self.set_episode_rng(seed)
        obj_options = options.get("obj_init_options", {}).copy()
        episode_id = int(
            obj_options.get("episode_id", self._episode_rng.randint(self.NUM_EPISODES))
        )
        config = self.episode_config(episode_id)
        self._relation = config["relation"]
        obs, info = self._reset_from_config(self._episode_seed, options, config)
        info.update(
            episode_id=episode_id,
            relation=self._relation,
            relation_frame=GOOGLE_POLICY_CAMERA,
            appearance_id=config["appearance_id"],
            camera_projection=self._projection,
            resolved_target_actor_index=self._source_actor_index,
            resolved_target_actor_name=self.episode_source_obj.name,
            wrong_candidate_actor_index=self._wrong_candidate_index,
        )
        return obs, info

    def _initialize_task(self):
        super()._initialize_task()
        self.update_render()
        projection = {
            index: self._camera_projection(self.episode_objs[index])
            for index in range(3)
        }
        reference_x = projection[2][0]
        left = [index for index in self._candidate_indices if projection[index][0] < reference_x]
        right = [index for index in self._candidate_indices if projection[index][0] > reference_x]
        if len(left) != 1 or len(right) != 1:
            raise RuntimeError(f"expected one can on each side of apple: {projection}")
        if min(reference_x - projection[left[0]][0], projection[right[0]][0] - reference_x) < self.MIN_IMAGE_GAP_PX:
            raise RuntimeError(f"image-space relation margin is too small: {projection}")
        self._projection = projection
        self._source_actor_index = left[0] if self._relation == "left" else right[0]
        self._wrong_candidate_index = right[0] if self._relation == "left" else left[0]
        self._bind_roles(
            source_index=self._source_actor_index,
            target_index=2,
            reference_indices=(2,),
        )

    def get_language_instruction(self, **kwargs):
        return f"pick up the can to the {self._relation} of the apple"


@register_env("IncrementalGooglePickDistanceCan-v0", max_episode_steps=80)
class PickDistanceCan(_SpatialPickTask):
    """Pick the identical can closest to or farthest from an apple."""

    NUM_EPISODES = 24
    MIN_DISTANCE_MARGIN_M = 0.08
    RELATIONS = ("closest", "farthest")
    _LAYOUTS = (
        np.array([[-0.20, 0.10], [-0.12, 0.34], [-0.31, 0.12]]),
        np.array([[-0.18, 0.30], [-0.11, 0.04], [-0.31, 0.28]]),
        np.array([[-0.22, 0.08], [-0.12, 0.32], [-0.32, 0.05]]),
    )

    def __init__(self, **kwargs):
        self._candidate_indices = (0, 1)
        self._relation = "closest"
        self._wrong_candidate_index = 1
        self._distances_to_reference: dict[int, float] = {}
        super().__init__(
            instance_model_ids=(CAN_MODEL_ID, CAN_MODEL_ID, APPLE_MODEL_ID),
            instance_names=("coke_can_0", "coke_can_1", "apple_reference"),
            **kwargs,
        )

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        if not 0 <= int(episode_id) < cls.NUM_EPISODES:
            raise ValueError(f"episode_id must be in [0, {cls.NUM_EPISODES})")
        episode_id = int(episode_id)
        relation_id = episode_id % 2
        swap_id = (episode_id // 2) % 2
        yaw_id = (episode_id // 4) % 2
        layout_id = episode_id // 8
        layout = cls._LAYOUTS[layout_id].copy()
        if swap_id:
            layout[[0, 1]] = layout[[1, 0]]
        can_quat = euler2quat(np.pi / 2, 0, yaw_id * np.pi)
        return {
            "episode_id": episode_id,
            "relation": cls.RELATIONS[relation_id],
            "swap_id": swap_id,
            "yaw_id": yaw_id,
            "layout_id": layout_id,
            "appearance_id": episode_id % 4,
            "init_xys": layout,
            "init_rot_quats": np.vstack([can_quat, can_quat, [1, 0, 0, 0]]),
        }

    def reset(self, seed=None, options=None):
        options = {} if options is None else options.copy()
        self.set_episode_rng(seed)
        obj_options = options.get("obj_init_options", {}).copy()
        episode_id = int(
            obj_options.get("episode_id", self._episode_rng.randint(self.NUM_EPISODES))
        )
        config = self.episode_config(episode_id)
        self._relation = config["relation"]
        obs, info = self._reset_from_config(self._episode_seed, options, config)
        info.update(
            episode_id=episode_id,
            relation=self._relation,
            relation_frame="world_xy",
            appearance_id=config["appearance_id"],
            distances_to_reference=self._distances_to_reference,
            resolved_target_actor_index=self._source_actor_index,
            resolved_target_actor_name=self.episode_source_obj.name,
            wrong_candidate_actor_index=self._wrong_candidate_index,
        )
        return obs, info

    def _initialize_task(self):
        super()._initialize_task()
        reference_xy = self._actor_com_pose(self.episode_objs[2]).p[:2]
        distances = {
            index: float(
                np.linalg.norm(self._actor_com_pose(self.episode_objs[index]).p[:2] - reference_xy)
            )
            for index in self._candidate_indices
        }
        order = sorted(self._candidate_indices, key=distances.get)
        if distances[order[1]] - distances[order[0]] < self.MIN_DISTANCE_MARGIN_M:
            raise RuntimeError(f"distance relation margin is too small: {distances}")
        self._distances_to_reference = distances
        self._source_actor_index = order[0] if self._relation == "closest" else order[-1]
        self._wrong_candidate_index = order[-1] if self._relation == "closest" else order[0]
        self._bind_roles(
            source_index=self._source_actor_index,
            target_index=2,
            reference_indices=(2,),
        )

    def get_language_instruction(self, **kwargs):
        if self._relation == "closest":
            return "pick up the can closest to the apple"
        return "pick up the can farthest from the apple"


class _SpatialMoveTask(_IncrementalGoogleTabletopEnv):
    def _initialize_episode_stats(self):
        self._wrong_object_violation = False
        self.episode_stats = OrderedDict(
            moved_source=False,
            source_move_distance=0.0,
            near_resolved_target=False,
            closest_to_resolved_target=False,
            protected_objects_stable=True,
            all_objects_on_table=True,
            success=False,
        )

    def evaluate(self, **kwargs):
        return self._evaluate_spatial_move()


@register_env("IncrementalGoogleMoveAppleNearOrdinalCan-v0", max_episode_steps=80)
class MoveAppleNearOrdinalCan(_SpatialMoveTask):
    """Move an apple near the first, second, or third can from the left."""

    NUM_EPISODES = 24
    MIN_IMAGE_GAP_PX = 20.0
    _PERMUTATIONS = tuple(permutations(range(3)))
    # Combined with the four layouts, this schedule makes both the requested
    # ordinal and the resolved physical can actor occur exactly eight times.
    _ORDINAL_OFFSETS_BY_PERMUTATION = (2, 2, 1, 1, 0, 0)
    _LAYOUTS = (
        np.array([[-0.07, 0.19], [-0.34, 0.04], [-0.34, 0.19], [-0.34, 0.34]]),
        np.array([[-0.06, 0.17], [-0.33, 0.03], [-0.30, 0.19], [-0.35, 0.35]]),
        np.array([[-0.08, 0.21], [-0.35, 0.05], [-0.32, 0.20], [-0.31, 0.34]]),
        np.array([[-0.05, 0.19], [-0.31, 0.04], [-0.35, 0.18], [-0.32, 0.35]]),
    )

    def __init__(self, **kwargs):
        self._can_indices = (1, 2, 3)
        self._target_ordinal = 1
        self._can_order_left_to_right: tuple[int, ...] = ()
        self._projection: dict[int, tuple[float, float, float]] = {}
        super().__init__(
            instance_model_ids=(APPLE_MODEL_ID, CAN_MODEL_ID, CAN_MODEL_ID, CAN_MODEL_ID),
            instance_names=("apple_source", "coke_can_0", "coke_can_1", "coke_can_2"),
            **kwargs,
        )

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        if not 0 <= int(episode_id) < cls.NUM_EPISODES:
            raise ValueError(f"episode_id must be in [0, {cls.NUM_EPISODES})")
        episode_id = int(episode_id)
        layout_id = episode_id // 6
        permutation_id = episode_id % 6
        target_ordinal = (
            layout_id + cls._ORDINAL_OFFSETS_BY_PERMUTATION[permutation_id]
        ) % 3 + 1
        layout = cls._LAYOUTS[layout_id].copy()
        can_slots = layout[1:].copy()
        actor_to_slot = cls._PERMUTATIONS[permutation_id]
        layout[1:] = can_slots[np.asarray(actor_to_slot)]
        can_quat = euler2quat(np.pi / 2, 0, (permutation_id % 2) * np.pi)
        return {
            "episode_id": episode_id,
            "layout_id": layout_id,
            "permutation_id": permutation_id,
            "actor_to_slot": actor_to_slot,
            "target_ordinal": target_ordinal,
            "appearance_id": episode_id % 4,
            "init_xys": layout,
            "init_rot_quats": np.vstack([[1, 0, 0, 0], can_quat, can_quat, can_quat]),
        }

    def reset(self, seed=None, options=None):
        options = {} if options is None else options.copy()
        self.set_episode_rng(seed)
        obj_options = options.get("obj_init_options", {}).copy()
        episode_id = int(
            obj_options.get("episode_id", self._episode_rng.randint(self.NUM_EPISODES))
        )
        config = self.episode_config(episode_id)
        self._target_ordinal = int(config["target_ordinal"])
        obs, info = self._reset_from_config(self._episode_seed, options, config)
        info.update(
            episode_id=episode_id,
            target_ordinal=self._target_ordinal,
            target_ordinal_name=ORDINAL_NAMES[self._target_ordinal],
            relation_frame=GOOGLE_POLICY_CAMERA,
            appearance_id=config["appearance_id"],
            can_order_left_to_right=self._can_order_left_to_right,
            camera_projection=self._projection,
            resolved_target_actor_index=self._target_actor_index,
            resolved_target_actor_name=self.episode_target_obj.name,
        )
        return obs, info

    def _initialize_task(self):
        super()._initialize_task()
        self.update_render()
        projection = {
            index: self._camera_projection(self.episode_objs[index])
            for index in range(4)
        }
        order = tuple(sorted(self._can_indices, key=lambda index: projection[index][0]))
        gaps = [projection[b][0] - projection[a][0] for a, b in zip(order, order[1:])]
        if min(gaps) < self.MIN_IMAGE_GAP_PX:
            raise RuntimeError(f"ordinal can gaps are too small: {projection}")
        self._projection = projection
        self._can_order_left_to_right = order
        target_index = order[self._target_ordinal - 1]
        self._bind_roles(
            source_index=0,
            target_index=target_index,
            destination_candidate_indices=self._can_indices,
        )

    def get_language_instruction(self, **kwargs):
        ordinal = ORDINAL_NAMES[self._target_ordinal]
        return f"move the apple near the {ordinal} can from the left"


@register_env("IncrementalGoogleMoveAppleNearRelativeCan-v0", max_episode_steps=80)
class MoveAppleNearRelativeCan(_SpatialMoveTask):
    """Move an apple near the can left or right of an orange."""

    NUM_EPISODES = 24
    MIN_IMAGE_GAP_PX = 22.0
    RELATIONS = ("left", "right")
    _LAYOUTS = (
        np.array([[-0.06, 0.19], [-0.34, 0.03], [-0.34, 0.35], [-0.20, 0.19]]),
        np.array([[-0.05, 0.17], [-0.32, 0.04], [-0.35, 0.34], [-0.19, 0.19]]),
        np.array([[-0.07, 0.21], [-0.35, 0.05], [-0.31, 0.33], [-0.21, 0.19]]),
    )

    def __init__(self, **kwargs):
        self._can_indices = (1, 2)
        self._relation = "left"
        self._projection: dict[int, tuple[float, float, float]] = {}
        super().__init__(
            instance_model_ids=(APPLE_MODEL_ID, CAN_MODEL_ID, CAN_MODEL_ID, ORANGE_MODEL_ID),
            instance_names=("apple_source", "coke_can_0", "coke_can_1", "orange_reference"),
            **kwargs,
        )

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        if not 0 <= int(episode_id) < cls.NUM_EPISODES:
            raise ValueError(f"episode_id must be in [0, {cls.NUM_EPISODES})")
        episode_id = int(episode_id)
        relation_id = episode_id % 2
        swap_id = (episode_id // 2) % 2
        yaw_id = (episode_id // 4) % 2
        layout_id = episode_id // 8
        layout = cls._LAYOUTS[layout_id].copy()
        if swap_id:
            layout[[1, 2]] = layout[[2, 1]]
        can_quat = euler2quat(np.pi / 2, 0, yaw_id * np.pi)
        return {
            "episode_id": episode_id,
            "relation": cls.RELATIONS[relation_id],
            "swap_id": swap_id,
            "yaw_id": yaw_id,
            "layout_id": layout_id,
            "appearance_id": episode_id % 4,
            "init_xys": layout,
            "init_rot_quats": np.vstack([[1, 0, 0, 0], can_quat, can_quat, [1, 0, 0, 0]]),
        }

    def reset(self, seed=None, options=None):
        options = {} if options is None else options.copy()
        self.set_episode_rng(seed)
        obj_options = options.get("obj_init_options", {}).copy()
        episode_id = int(
            obj_options.get("episode_id", self._episode_rng.randint(self.NUM_EPISODES))
        )
        config = self.episode_config(episode_id)
        self._relation = config["relation"]
        obs, info = self._reset_from_config(self._episode_seed, options, config)
        info.update(
            episode_id=episode_id,
            relation=self._relation,
            relation_frame=GOOGLE_POLICY_CAMERA,
            appearance_id=config["appearance_id"],
            camera_projection=self._projection,
            resolved_target_actor_index=self._target_actor_index,
            resolved_target_actor_name=self.episode_target_obj.name,
        )
        return obs, info

    def _initialize_task(self):
        super()._initialize_task()
        self.update_render()
        projection = {
            index: self._camera_projection(self.episode_objs[index])
            for index in range(4)
        }
        reference_x = projection[3][0]
        left = [index for index in self._can_indices if projection[index][0] < reference_x]
        right = [index for index in self._can_indices if projection[index][0] > reference_x]
        if len(left) != 1 or len(right) != 1:
            raise RuntimeError(f"expected one can on each side of orange: {projection}")
        if min(reference_x - projection[left[0]][0], projection[right[0]][0] - reference_x) < self.MIN_IMAGE_GAP_PX:
            raise RuntimeError(f"relative target margin is too small: {projection}")
        self._projection = projection
        target_index = left[0] if self._relation == "left" else right[0]
        self._bind_roles(
            source_index=0,
            target_index=target_index,
            destination_candidate_indices=self._can_indices,
            reference_indices=(3,),
        )

    def get_language_instruction(self, **kwargs):
        return f"move the apple near the can to the {self._relation} of the orange"


class _OrdinalDrawerMixin:
    """Episode-conditioned drawer target with deterministic VM variation."""

    NUM_EPISODES = 24
    DRAWER_ACTION = "open"
    FIXED_MODEL_ID = None
    DRAWER_VIEW_IDS = tuple(range(8))
    _OVERLAY_IDS = ("a0", "a1", "a2", "b0", "b1", "b2", "c0", "c1", "c2")
    _ROBOT_XS = (0.644, 0.765, 0.889, 0.652, 0.752, 0.851, 0.665, 0.765, 0.865)
    _ROBOT_YS = (-0.179, -0.182, -0.203, 0.009, 0.009, 0.035, 0.224, 0.222, 0.222)
    _ROBOT_ROT_ZS = (-0.03, -0.02, -0.06, 0.0, 0.0, 0.0, 0.0, -0.025, -0.025)

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        if not 0 <= int(episode_id) < cls.NUM_EPISODES:
            raise ValueError(f"episode_id must be in [0, {cls.NUM_EPISODES})")
        episode_id = int(episode_id)
        ordinal = episode_id % 3 + 1
        view_slot = episode_id // 3
        return {
            "episode_id": episode_id,
            "target_ordinal": ordinal,
            "drawer_id": DRAWER_BY_ORDINAL[ordinal],
            "view_id": cls.DRAWER_VIEW_IDS[view_slot % len(cls.DRAWER_VIEW_IDS)],
            "appearance_id": episode_id % 4,
            "object_xy_id": view_slot % 4,
        }

    def _initialize_episode_stats(self):
        self.cur_subtask_id = 0
        self._wrong_drawer_violation = False
        self._drawer_was_opened = False
        self._placement_streak = 0
        self.episode_stats = OrderedDict(
            target_qpos=0.0,
            wrong_drawers_stable=True,
            target_condition_met=False,
            success=False,
        )

    def reset(self, seed=None, options=None):
        options = {} if options is None else options.copy()
        self.set_episode_rng(seed)
        obj_options = options.get("obj_init_options", {}).copy()
        episode_id = int(
            obj_options.get("episode_id", self._episode_rng.randint(self.NUM_EPISODES))
        )
        config = self.episode_config(episode_id)
        previous_drawer = getattr(self, "drawer_id", None)
        self._active_episode_id = episode_id
        self._active_episode_config = config
        self._target_ordinal = int(config["target_ordinal"])
        self.drawer_ids = [config["drawer_id"]]
        options["reconfigure"] = bool(
            options.get("reconfigure", False) or previous_drawer != config["drawer_id"]
        )

        if self.FIXED_MODEL_ID is not None:
            options["model_id"] = self.FIXED_MODEL_ID
            object_xys = (
                np.array([-0.10, 0.01]),
                np.array([-0.08, 0.06]),
                np.array([-0.06, 0.10]),
                np.array([-0.09, 0.04]),
            )
            obj_options.setdefault("init_xy", object_xys[config["object_xy_id"]])
            obj_options.setdefault("init_rot_quat", [1, 0, 0, 0])
        obj_options["episode_id"] = episode_id
        options["obj_init_options"] = obj_options

        obs, info = super().reset(seed=self._episode_seed, options=options)
        self._all_drawer_joint_indices = {
            drawer: self.joint_names.index(f"{drawer}_drawer_joint")
            for drawer in ("top", "middle", "bottom")
        }
        self._initial_drawer_qpos = np.asarray(self.art_obj.get_qpos()).copy()
        info.update(
            episode_id=episode_id,
            target_ordinal=self._target_ordinal,
            target_ordinal_name=ORDINAL_NAMES[self._target_ordinal],
            resolved_drawer_id=self.drawer_id,
            view_id=config["view_id"],
            appearance_id=config["appearance_id"],
            initial_drawer_qpos=self._drawer_qpos_by_name(),
        )
        return obs, info

    def _additional_prepackaged_config_reset(self, options):
        config = self._active_episode_config
        view_id = int(config["view_id"])
        options["robot_init_options"] = {
            "init_xy": [self._ROBOT_XS[view_id], self._ROBOT_YS[view_id]],
            "init_rot_quat": (
                sapien.Pose(q=euler2quat(0, 0, self._ROBOT_ROT_ZS[view_id]))
                * sapien.Pose(q=[0, 0, 0, 1])
            ).q,
        }
        overlay_path = ASSET_DIR / "real_inpainting" / f"open_drawer_{self._OVERLAY_IDS[view_id]}.png"
        overlay = cv2.imread(str(overlay_path))
        if overlay is None:
            raise FileNotFoundError(overlay_path)
        self.rgb_overlay_img = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB) / 255

        appearances = (
            "",
            "recolor_tabletop_visual_matching_1",
            "recolor_tabletop_visual_matching_2",
            "recolor_cabinet_visual_matching_1",
        )
        new_urdf_version = appearances[int(config["appearance_id"]) % 4]
        if new_urdf_version != self.urdf_version:
            self.urdf_version = new_urdf_version
            self._configure_agent()
            return True
        return False

    def _drawer_qpos_by_name(self) -> dict[str, float]:
        qpos = np.asarray(self.art_obj.get_qpos())
        return {
            drawer: float(qpos[index])
            for drawer, index in self._all_drawer_joint_indices.items()
        }

    def _wrong_drawers_are_stable(self) -> bool:
        qpos = np.asarray(self.art_obj.get_qpos())
        stable = all(
            abs(float(qpos[index] - self._initial_drawer_qpos[index])) <= 0.03
            for drawer, index in self._all_drawer_joint_indices.items()
            if drawer != self.drawer_id
        )
        self._wrong_drawer_violation |= not stable
        return not self._wrong_drawer_violation

    def evaluate(self, **kwargs):
        qpos = self._drawer_qpos_by_name()
        target_qpos = qpos[self.drawer_id]
        if self.DRAWER_ACTION == "open":
            target_condition = target_qpos >= 0.15
        elif self.DRAWER_ACTION == "close":
            target_condition = target_qpos <= 0.05
        else:
            raise RuntimeError(f"unsupported drawer action {self.DRAWER_ACTION!r}")
        wrong_stable = self._wrong_drawers_are_stable()
        success = bool(target_condition and wrong_stable)
        self.episode_stats.update(
            target_qpos=target_qpos,
            wrong_drawers_stable=wrong_stable,
            target_condition_met=target_condition,
            success=success,
        )
        return dict(
            success=success,
            target_qpos=target_qpos,
            drawer_qpos=qpos,
            wrong_drawers_stable=wrong_stable,
            episode_stats=self.episode_stats,
        )

    def get_language_instruction(self, **kwargs):
        ordinal = ORDINAL_NAMES[self._target_ordinal]
        return f"{self.DRAWER_ACTION} the {ordinal} drawer from the top"


@register_env("IncrementalGoogleOpenOrdinalDrawer-v0", max_episode_steps=113)
class OpenOrdinalDrawer(_OrdinalDrawerMixin, OpenDrawerCustomInSceneEnv):
    DRAWER_ACTION = "open"


@register_env("IncrementalGoogleCloseOrdinalDrawer-v0", max_episode_steps=113)
class CloseOrdinalDrawer(_OrdinalDrawerMixin, CloseDrawerCustomInSceneEnv):
    DRAWER_ACTION = "close"


@register_env("IncrementalGooglePutAppleInOrdinalDrawer-v0", max_episode_steps=200)
class PutAppleInOrdinalDrawer(_OrdinalDrawerMixin, PlaceIntoClosedDrawerCustomInSceneEnv):
    """Open the ordinal drawer and leave the apple stably inside it."""

    DRAWER_ACTION = "place"
    FIXED_MODEL_ID = APPLE_MODEL_ID
    # Match the three upstream put-in-drawer camera/background columns.
    DRAWER_VIEW_IDS = (0, 3, 6, 0, 3, 6, 0, 3)

    def evaluate(self, **kwargs):
        qpos = self._drawer_qpos_by_name()
        target_qpos = qpos[self.drawer_id]
        self._drawer_was_opened |= target_qpos >= 0.15
        wrong_stable = self._wrong_drawers_are_stable()

        object_com = self.obj.pose.transform(self.obj.cmass_local_pose)
        object_in_drawer_frame = self.drawer_link.pose.inv() * object_com
        local = np.asarray(object_in_drawer_frame.p)
        center_inside = bool(
            -0.25 <= local[0] <= 0.23
            and abs(float(local[1])) <= 0.23
            and -0.07 <= local[2] <= 0.08
        )

        contact_infos = get_pairwise_contacts(
            self._scene.get_contacts(),
            self.obj,
            self.drawer_link,
            collision_shape1=self.drawer_collision,
        )
        bottom_contact = bool(
            np.linalg.norm(compute_total_impulse(contact_infos)) > 1e-6
        )
        released = not bool(self.agent.check_grasp(self.obj, max_angle=80))
        valid_now = bool(
            self._drawer_was_opened
            and target_qpos >= 0.05
            and center_inside
            and bottom_contact
            and released
            and wrong_stable
        )
        self._placement_streak = self._placement_streak + 1 if valid_now else 0
        success = self._placement_streak >= 3
        self.episode_stats.update(
            target_qpos=target_qpos,
            wrong_drawers_stable=wrong_stable,
            target_condition_met=valid_now,
            drawer_was_opened=self._drawer_was_opened,
            object_center_inside_target_drawer=center_inside,
            object_bottom_contact=bottom_contact,
            object_released=released,
            placement_streak=self._placement_streak,
            success=success,
        )
        return dict(
            success=success,
            target_qpos=target_qpos,
            drawer_qpos=qpos,
            wrong_drawers_stable=wrong_stable,
            drawer_was_opened=self._drawer_was_opened,
            object_center_in_drawer_frame=local,
            object_center_inside_target_drawer=center_inside,
            object_bottom_contact=bottom_contact,
            object_released=released,
            placement_streak=self._placement_streak,
            episode_stats=self.episode_stats,
        )

    def get_language_instruction(self, **kwargs):
        ordinal = ORDINAL_NAMES[self._target_ordinal]
        return f"put the apple into the {ordinal} drawer from the top"

    def is_final_subtask(self):
        return True
