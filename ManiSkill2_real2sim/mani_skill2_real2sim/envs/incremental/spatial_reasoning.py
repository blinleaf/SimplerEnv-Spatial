"""Opt-in WidowX tasks for spatially grounded object selection.

The classes in this module intentionally reuse the existing Bridge visual-
matching environment, robot, camera, controller, observations, and evaluator.
Only task-local scene construction, target binding, language, and success
predicates are new.
"""

from __future__ import annotations

from collections import OrderedDict
from itertools import permutations
from typing import Iterable, Sequence

import numpy as np
import sapien.core as sapien
from transforms3d.euler import euler2quat
from transforms3d.quaternions import quat2mat

from mani_skill2_real2sim.envs.custom_scenes.move_near_in_scene import (
    MoveNearInSceneEnv,
)
from mani_skill2_real2sim.envs.custom_scenes.put_on_in_scene import (
    PutOnBridgeInSceneEnv,
)
from mani_skill2_real2sim.utils.registration import register_env


CARROT_MODEL_ID = "bridge_carrot_generated_modified"
PLATE_MODEL_ID = "bridge_plate_objaverse_larger"
GREEN_BLOCK_MODEL_ID = "baked_green_cube_3cm"
YELLOW_BLOCK_MODEL_ID = "baked_yellow_cube_3cm"
POLICY_CAMERA = "3rd_view_camera"
CONTACT_IMPULSE_EPS = 1e-8
ORDINAL_NAMES = {1: "first", 2: "second", 3: "third"}


class _IncrementalBridgeMultiObjectEnv(PutOnBridgeInSceneEnv):
    """Bridge task plumbing for repeated models with distinct actor identity."""

    def __init__(
        self,
        *,
        instance_model_ids: Sequence[str],
        instance_names: Sequence[str],
        **kwargs,
    ):
        if len(instance_model_ids) != len(instance_names):
            raise ValueError("instance_model_ids and instance_names must align")
        if len(set(instance_names)) != len(instance_names):
            raise ValueError("every actor instance must have a unique name")

        self._instance_model_ids = tuple(instance_model_ids)
        self._instance_names = tuple(instance_names)

        # These arguments are consumed by PutOnBridgeInSceneEnv.__init__.  The
        # concrete tasks override reset and always provide the complete model
        # list, so the single dummy configuration is never used for a rollout.
        kwargs.pop("model_ids", None)
        super().__init__(
            source_obj_name=self._instance_model_ids[0],
            target_obj_name=self._instance_model_ids[1],
            xy_configs=[np.zeros((len(self._instance_model_ids), 2))],
            quat_configs=[
                np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (len(self._instance_model_ids), 1))
            ],
            model_ids=sorted(set(self._instance_model_ids)),
            **kwargs,
        )

    def _load_model(self):
        """Load repeated assets while keeping every physical instance distinct."""
        if len(self.episode_model_ids) != len(self._instance_names):
            raise RuntimeError(
                "episode model count does not match the task instance specification"
            )

        self.episode_objs = []
        for model_id, model_scale, instance_name in zip(
            self.episode_model_ids,
            self.episode_model_scales,
            self._instance_names,
        ):
            density = self.model_db[model_id].get("density", 1000)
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

    @staticmethod
    def _actor_com_pose(actor: sapien.Actor) -> sapien.Pose:
        return actor.pose.transform(actor.cmass_local_pose)

    def _world_bbox_size(self, actor_index: int) -> np.ndarray:
        """Axis-aligned world bbox size for one episode actor."""
        actor = self.episode_objs[actor_index]
        local_size = np.asarray(self.episode_model_bbox_sizes[actor_index])
        return np.abs(quat2mat(actor.pose.q)) @ local_size

    def _bind_source_target(self, source_index: int, target_index: int) -> None:
        """Bind task roles after all objects have settled."""
        self._source_actor_index = int(source_index)
        self._target_actor_index = int(target_index)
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

    def _record_settled_actor_state(self) -> None:
        self.episode_obj_xyzs_after_settle = [
            np.asarray(actor.pose.p).copy() for actor in self.episode_objs
        ]

    @staticmethod
    def _contact_matches(contact, actor_a: sapien.Actor, actor_b: sapien.Actor) -> bool:
        ids = {contact.actor0.id, contact.actor1.id}
        return ids == {actor_a.id, actor_b.id}

    def _contact_impulse(self, actor_a: sapien.Actor, actor_b: sapien.Actor) -> float:
        total = 0.0
        for contact in self._scene.get_contacts():
            if not self._contact_matches(contact, actor_a, actor_b):
                continue
            total += sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
        return total

    def _contact_actor_ids(
        self, actor: sapien.Actor, *, min_impulse: float = CONTACT_IMPULSE_EPS
    ) -> set[int]:
        actor_ids: set[int] = set()
        for contact in self._scene.get_contacts():
            if contact.actor0.id == actor.id:
                other = contact.actor1
            elif contact.actor1.id == actor.id:
                other = contact.actor0
            else:
                continue
            impulse = sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
            if impulse > min_impulse:
                actor_ids.add(other.id)
        return actor_ids

    def _project_actor_image_x(self, actor: sapien.Actor) -> float:
        params = self.get_camera_params()[POLICY_CAMERA]
        extrinsic = np.asarray(params["extrinsic_cv"], dtype=np.float64)
        intrinsic = np.asarray(params["intrinsic_cv"], dtype=np.float64)
        world = np.append(self._actor_com_pose(actor).p, 1.0)
        camera = extrinsic @ world
        if camera[2] <= 1e-6:
            raise RuntimeError(
                f"actor {actor.name!r} is behind {POLICY_CAMERA}: z={camera[2]}"
            )
        pixel = intrinsic @ camera[:3]
        return float(pixel[0] / pixel[2])

    def _on_plate_geometry(
        self,
        source_index: int,
        plate_index: int,
        *,
        center_fraction: float = 0.82,
        z_clearance: float = 0.03,
    ) -> bool:
        source = self.episode_objs[source_index]
        plate = self.episode_objs[plate_index]
        source_pos = self._actor_com_pose(source).p
        plate_pos = self._actor_com_pose(plate).p
        offset = source_pos - plate_pos
        source_half = self._world_bbox_size(source_index) / 2
        plate_half = self._world_bbox_size(plate_index) / 2

        # The carrot is slightly longer than the plate diameter, so requiring its
        # full bounding box inside the plate is physically impossible.  Require
        # its center to lie in the plate's inner region, plus a direct contact.
        xy_limit = self._plate_xy_limit(
            plate_index, center_fraction=center_fraction
        )
        xy_ok = float(np.linalg.norm(offset[:2])) <= xy_limit
        z_ok = 0.0 < float(offset[2]) <= float(
            plate_half[2] + source_half[2] + z_clearance
        )
        return bool(xy_ok and z_ok)

    def _plate_xy_limit(
        self, plate_index: int, *, center_fraction: float
    ) -> float:
        """Return the task-local radial tolerance for an object on a plate."""
        plate_half = self._world_bbox_size(plate_index) / 2
        return center_fraction * float(np.min(plate_half[:2]))

    def _non_robot_contact_ids(self, actor: sapien.Actor) -> set[int]:
        robot_ids = {link.id for link in self.agent.robot.get_links()}
        return self._contact_actor_ids(actor) - robot_ids


@register_env("IncrementalPutCarrotOnSecondPlateFromLeft-v0", max_episode_steps=80)
class PutCarrotOnSecondPlateFromLeft(_IncrementalBridgeMultiObjectEnv):
    """Put one carrot on the image-space middle of three identical plates."""

    NUM_EPISODES = 24
    _PLATE_LAYOUTS = (
        np.array([[-0.235, -0.135], [-0.235, 0.000], [-0.235, 0.135]]),
        np.array([[-0.220, -0.135], [-0.250, 0.000], [-0.220, 0.135]]),
        np.array([[-0.250, -0.135], [-0.220, 0.000], [-0.250, 0.135]]),
        np.array([[-0.225, -0.145], [-0.245, 0.000], [-0.225, 0.145]]),
    )
    _CARROT_XYS = (
        np.array([-0.070, -0.055]),
        np.array([-0.070, 0.055]),
        np.array([-0.055, 0.000]),
    )
    _CARROT_YAWS = (np.pi, -np.pi / 2)
    _PLATE_PERMUTATIONS = tuple(permutations(range(3)))

    def __init__(self, **kwargs):
        self._active_episode_id = 0
        self._plate_actor_indices = (1, 2, 3)
        self._plate_order_left_to_right: tuple[int, ...] = ()
        self._plate_image_x: dict[int, float] = {}
        self._target_plate_ordinal_from_left = 2
        self.consecutive_grasp = 0
        super().__init__(
            instance_model_ids=(CARROT_MODEL_ID, PLATE_MODEL_ID, PLATE_MODEL_ID, PLATE_MODEL_ID),
            instance_names=("carrot_0", "plate_0", "plate_1", "plate_2"),
            **kwargs,
        )

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        if not 0 <= int(episode_id) < cls.NUM_EPISODES:
            raise ValueError(
                f"episode_id must be in [0, {cls.NUM_EPISODES}), got {episode_id}"
            )
        episode_id = int(episode_id)
        yaw_id = episode_id % len(cls._CARROT_YAWS)
        carrot_xy_id = (episode_id // len(cls._CARROT_YAWS)) % len(cls._CARROT_XYS)
        layout_id = episode_id // (len(cls._CARROT_YAWS) * len(cls._CARROT_XYS))
        actor_to_slot = cls._PLATE_PERMUTATIONS[episode_id % len(cls._PLATE_PERMUTATIONS)]
        slots = cls._PLATE_LAYOUTS[layout_id]
        plate_xys = slots[np.asarray(actor_to_slot)]
        return {
            "episode_id": episode_id,
            "layout_id": layout_id,
            "carrot_xy_id": carrot_xy_id,
            "carrot_yaw_id": yaw_id,
            "target_plate_ordinal_from_left": 2,
            "plate_actor_to_slot": actor_to_slot,
            "init_xys": np.vstack([cls._CARROT_XYS[carrot_xy_id], plate_xys]),
            "init_rot_quats": np.vstack(
                [euler2quat(0, 0, cls._CARROT_YAWS[yaw_id]), np.tile([1, 0, 0, 0], (3, 1))]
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
        self._target_plate_ordinal_from_left = int(
            config["target_plate_ordinal_from_left"]
        )
        if self._target_plate_ordinal_from_left not in ORDINAL_NAMES:
            raise ValueError(
                "target plate ordinal must be one of 1, 2, or 3; got "
                f"{self._target_plate_ordinal_from_left}"
            )
        self.consecutive_grasp = 0

        options["model_ids"] = list(self._instance_model_ids)
        obj_options.update(
            {
                "source_obj_id": 0,
                # Placeholder only. _initialize_task resolves the requested
                # ordinal after the mounted policy camera is at its final pose.
                "target_obj_id": 1,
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
                "carrot_xy_id": config["carrot_xy_id"],
                "carrot_yaw_id": config["carrot_yaw_id"],
                "plate_actor_to_slot": config["plate_actor_to_slot"],
                "target_plate_ordinal_from_left": (
                    self._target_plate_ordinal_from_left
                ),
                "plate_order_left_to_right": self._plate_order_left_to_right,
                "plate_image_x": dict(self._plate_image_x),
                "resolved_target_actor_id": self.episode_target_obj.id,
                "resolved_target_actor_name": self.episode_target_obj.name,
            }
        )
        if "orientation_repeat_id" in config:
            info["orientation_repeat_id"] = config["orientation_repeat_id"]
        return obs, info

    def _initialize_episode_stats(self):
        self.episode_stats = OrderedDict(
            moved_carrot=False,
            grasped_carrot=False,
            src_on_target=False,
            src_on_wrong_plate=False,
            contact_with_target=False,
        )

    def _initialize_task(self):
        super()._initialize_task()
        # The policy camera is mounted on the robot.  Actor initialization keeps
        # the robot far from the table and _initialize_agent moves it back just
        # before this hook; sync render transforms before reading the extrinsic.
        self.update_render()
        image_x = {
            index: self._project_actor_image_x(self.episode_objs[index])
            for index in self._plate_actor_indices
        }
        order = tuple(sorted(self._plate_actor_indices, key=image_x.__getitem__))
        gaps = np.diff([image_x[index] for index in order])
        if len(gaps) != 2 or float(np.min(gaps)) < 20.0:
            raise RuntimeError(
                f"plates are not visually separable in {POLICY_CAMERA}: "
                f"order={order}, image_x={image_x}"
            )
        self._plate_image_x = image_x
        self._plate_order_left_to_right = order
        self._bind_source_target(
            0, order[self._target_plate_ordinal_from_left - 1]
        )

    def evaluate(self, **kwargs):
        source = self.episode_source_obj
        target = self.episode_target_obj
        wrong_plates = [
            self.episode_objs[index]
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
            self._contact_impulse(source, plate) > CONTACT_IMPULSE_EPS
            for plate in wrong_plates
        )
        wrong_geometry = any(
            self._on_plate_geometry(self._source_actor_index, index)
            for index in self._plate_actor_indices
            if index != self._target_actor_index
        )

        allowed_non_robot_ids = {target.id}
        unwanted_contact = bool(
            self._non_robot_contact_ids(source) - allowed_non_robot_ids
        )
        src_on_target = bool(
            target_geometry
            and target_contact
            and not wrong_contact
            and not unwanted_contact
        )
        src_on_wrong_plate = bool(wrong_contact or wrong_geometry)
        success = src_on_target and not src_on_wrong_plate

        self.episode_stats["moved_carrot"] = moved_carrot
        self.episode_stats["grasped_carrot"] = (
            self.episode_stats["grasped_carrot"] or grasped_carrot
        )
        self.episode_stats["src_on_target"] = src_on_target
        self.episode_stats["src_on_wrong_plate"] = (
            self.episode_stats["src_on_wrong_plate"] or src_on_wrong_plate
        )
        self.episode_stats["contact_with_target"] = target_contact

        return {
            "moved_carrot": moved_carrot,
            "grasped_carrot": grasped_carrot,
            "target_plate_ordinal_from_left": (
                self._target_plate_ordinal_from_left
            ),
            "target_plate_actor_id": target.id,
            "target_geometry": target_geometry,
            "contact_with_target": target_contact,
            "contact_with_wrong_plate": wrong_contact,
            "unwanted_contact": unwanted_contact,
            "src_on_target": src_on_target,
            "src_on_wrong_plate": src_on_wrong_plate,
            "episode_stats": self.episode_stats,
            "success": success,
        }

    def get_language_instruction(self, **kwargs):
        ordinal = ORDINAL_NAMES[self._target_plate_ordinal_from_left]
        return f"put the carrot on the {ordinal} plate from the left"


@register_env("IncrementalPickCarrotOnPlate-v0", max_episode_steps=80)
class PickCarrotOnPlate(_IncrementalBridgeMultiObjectEnv):
    """Pick the one of two identical carrots that starts on the plate."""

    NUM_EPISODES = 24
    _LAYOUTS = (
        (np.array([-0.225, -0.105]), np.array([-0.070, 0.100])),
        (np.array([-0.225, 0.105]), np.array([-0.070, -0.100])),
        (np.array([-0.245, -0.065]), np.array([-0.055, 0.140])),
        (np.array([-0.245, 0.065]), np.array([-0.055, -0.140])),
    )
    _CARROT_YAWS = (np.pi, -np.pi / 2, 0.0)

    def __init__(self, **kwargs):
        self._active_episode_id = 0
        self._expected_on_plate_index = 0
        self._relation_target_index = 0
        self._wrong_carrot_index = 1
        self.consecutive_target_grasp = 0
        self.lifted_target = False
        self.wrong_target_violation = False
        super().__init__(
            instance_model_ids=(CARROT_MODEL_ID, CARROT_MODEL_ID, PLATE_MODEL_ID),
            instance_names=("carrot_0", "carrot_1", "plate_0"),
            **kwargs,
        )

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        if not 0 <= int(episode_id) < cls.NUM_EPISODES:
            raise ValueError(
                f"episode_id must be in [0, {cls.NUM_EPISODES}), got {episode_id}"
            )
        episode_id = int(episode_id)
        yaw_id = episode_id % len(cls._CARROT_YAWS)
        on_plate_index = (episode_id // len(cls._CARROT_YAWS)) % 2
        layout_id = episode_id // (len(cls._CARROT_YAWS) * 2)
        plate_xy, table_carrot_xy = cls._LAYOUTS[layout_id]
        return {
            "episode_id": episode_id,
            "layout_id": layout_id,
            "carrot_yaw_id": yaw_id,
            "on_plate_actor_index": on_plate_index,
            "table_carrot_actor_index": 1 - on_plate_index,
            "plate_xy": plate_xy.copy(),
            "table_carrot_xy": table_carrot_xy.copy(),
            "carrot_quat": np.asarray(
                euler2quat(0, 0, cls._CARROT_YAWS[yaw_id]), dtype=np.float64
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
        self._expected_on_plate_index = config["on_plate_actor_index"]
        self.consecutive_target_grasp = 0
        self.lifted_target = False
        self.wrong_target_violation = False

        options["model_ids"] = list(self._instance_model_ids)
        obj_options.update(
            {
                # Placeholders; _initialize_task binds the relation-resolved roles.
                "source_obj_id": 0,
                "target_obj_id": 2,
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
                "carrot_yaw_id": config["carrot_yaw_id"],
                "expected_on_plate_actor_index": self._expected_on_plate_index,
                "resolved_on_plate_actor_index": self._relation_target_index,
                "resolved_target_actor_id": self.episode_source_obj.id,
                "resolved_target_actor_name": self.episode_source_obj.name,
                "wrong_carrot_actor_id": self.episode_objs[
                    self._wrong_carrot_index
                ].id,
            }
        )
        return obs, info

    def _initialize_episode_stats(self):
        self.episode_stats = OrderedDict(
            target_grasped=False,
            target_grasp_confirmed=False,
            target_lifted=False,
            n_target_lift_significant=0,
            wrong_carrot_grasped=False,
            wrong_carrot_lifted=False,
        )

    @staticmethod
    def _set_actor_pose(
        actor: sapien.Actor,
        xyz: Iterable[float],
        quat: Iterable[float],
        *,
        lock_xy_rotation: bool = True,
    ) -> None:
        actor.set_pose(sapien.Pose(np.asarray(xyz), np.asarray(quat)))
        actor.set_velocity(np.zeros(3))
        actor.set_angular_velocity(np.zeros(3))
        if lock_xy_rotation:
            actor.lock_motion(0, 0, 0, 1, 1, 0)

    def _initialize_actors(self):
        config = self._active_episode_config
        on_plate_index = config["on_plate_actor_index"]
        table_index = config["table_carrot_actor_index"]
        plate_index = 2
        on_plate_carrot = self.episode_objs[on_plate_index]
        table_carrot = self.episode_objs[table_index]
        plate = self.episode_objs[plate_index]

        self.agent.robot.set_pose(sapien.Pose([-10, 0, 0]))
        on_plate_carrot.set_pose(sapien.Pose([-10, -10, self.scene_table_height + 1]))
        on_plate_carrot.lock_motion(1, 1, 1, 1, 1, 1)

        drop_z = self.scene_table_height + 0.5
        self._set_actor_pose(plate, [*config["plate_xy"], drop_z], [1, 0, 0, 0])
        self._set_actor_pose(
            table_carrot,
            [*config["table_carrot_xy"], drop_z],
            config["carrot_quat"],
        )
        self._settle(0.6)
        plate.lock_motion(0, 0, 0, 0, 0, 0)
        table_carrot.lock_motion(0, 0, 0, 0, 0, 0)
        plate.set_pose(plate.pose)
        table_carrot.set_pose(table_carrot.pose)
        self._settle(0.5)

        # Stabilize the support while the second carrot is dropped onto it, then
        # unlock every actor before the policy receives the first observation.
        plate.lock_motion(1, 1, 1, 1, 1, 1)
        plate_half_z = self.episode_model_bbox_sizes[plate_index][2] / 2
        carrot_half_z = self.episode_model_bbox_sizes[on_plate_index][2] / 2
        carrot_z = float(plate.pose.p[2] + plate_half_z + carrot_half_z + 0.012)
        self._set_actor_pose(
            on_plate_carrot,
            [plate.pose.p[0], plate.pose.p[1], carrot_z],
            config["carrot_quat"],
        )
        self._settle(0.5)
        plate.lock_motion(0, 0, 0, 0, 0, 0)
        on_plate_carrot.lock_motion(0, 0, 0, 0, 0, 0)
        plate.set_pose(plate.pose)
        on_plate_carrot.set_pose(on_plate_carrot.pose)
        for actor in self.episode_objs:
            actor.set_velocity(np.zeros(3))
            actor.set_angular_velocity(np.zeros(3))
        self._settle(0.7)

        linear_speed = sum(float(np.linalg.norm(actor.velocity)) for actor in self.episode_objs)
        angular_speed = sum(
            float(np.linalg.norm(actor.angular_velocity)) for actor in self.episode_objs
        )
        if linear_speed > 1e-3 or angular_speed > 1e-2:
            self._settle(1.0)

        self._record_settled_actor_state()
        self._bind_source_target(0, plate_index)

    def _initialize_task(self):
        super()._initialize_task()
        plate_index = 2
        plate = self.episode_objs[plate_index]
        candidates = []
        relation_debug = {}
        for carrot_index in (0, 1):
            carrot = self.episode_objs[carrot_index]
            geometry = self._on_plate_geometry(carrot_index, plate_index)
            contact = self._contact_impulse(carrot, plate) > CONTACT_IMPULSE_EPS
            relation_debug[carrot_index] = {
                "geometry": geometry,
                "contact": contact,
                "contact_impulse": self._contact_impulse(carrot, plate),
            }
            if geometry and contact:
                candidates.append(carrot_index)

        if len(candidates) != 1:
            raise RuntimeError(
                "relational grasp scene must contain exactly one carrot on the plate; "
                f"got candidates={candidates}, details={relation_debug}"
            )
        relation_target = candidates[0]
        if relation_target != self._expected_on_plate_index:
            raise RuntimeError(
                "settled relation does not match the generated episode: "
                f"expected={self._expected_on_plate_index}, resolved={relation_target}"
            )

        self._relation_target_index = relation_target
        self._wrong_carrot_index = 1 - relation_target
        self._relation_debug = relation_debug
        self._bind_source_target(relation_target, plate_index)
        self.target_height_after_settle = float(
            self.episode_obj_xyzs_after_settle[relation_target][2]
        )
        self.wrong_carrot_height_after_settle = float(
            self.episode_obj_xyzs_after_settle[self._wrong_carrot_index][2]
        )

    def evaluate(self, **kwargs):
        target = self.episode_source_obj
        wrong = self.episode_objs[self._wrong_carrot_index]
        target_grasped = bool(self.agent.check_grasp(target))
        wrong_grasped = bool(self.agent.check_grasp(wrong))

        if target_grasped:
            self.consecutive_target_grasp += 1
        else:
            self.consecutive_target_grasp = 0
            self.lifted_target = False
        target_grasp_confirmed = self.consecutive_target_grasp >= 5

        target_height_delta = float(target.pose.p[2] - self.target_height_after_settle)
        target_free_of_support = not self._non_robot_contact_ids(target)
        self.lifted_target = self.lifted_target or (
            target_grasp_confirmed
            and target_free_of_support
            and target_height_delta > 0.01
        )
        target_lifted_significantly = bool(
            self.lifted_target and target_height_delta > 0.02
        )

        wrong_height_delta = float(
            wrong.pose.p[2] - self.wrong_carrot_height_after_settle
        )
        wrong_free_of_support = not self._non_robot_contact_ids(wrong)
        wrong_lifted = bool(
            wrong_grasped and wrong_free_of_support and wrong_height_delta > 0.02
        )
        self.wrong_target_violation = self.wrong_target_violation or wrong_lifted

        self.episode_stats["target_grasped"] = (
            self.episode_stats["target_grasped"] or target_grasped
        )
        self.episode_stats["target_grasp_confirmed"] = (
            self.episode_stats["target_grasp_confirmed"]
            or target_grasp_confirmed
        )
        self.episode_stats["target_lifted"] = (
            self.episode_stats["target_lifted"] or self.lifted_target
        )
        self.episode_stats["n_target_lift_significant"] += int(
            target_lifted_significantly
        )
        self.episode_stats["wrong_carrot_grasped"] = (
            self.episode_stats["wrong_carrot_grasped"] or wrong_grasped
        )
        self.episode_stats["wrong_carrot_lifted"] = self.wrong_target_violation

        # A collision that merely knocks the selected carrot off the plate is
        # not a successful "pick up".  Require a stable two-finger grasp before
        # accepting the lift; five significant-lift frames keep the result true
        # after release.  Lifting the relation-wrong carrot invalidates the run.
        target_success = self.lifted_target or (
            self.episode_stats["n_target_lift_significant"] >= 5
        )
        success = bool(target_success and not self.wrong_target_violation)

        return {
            "target_actor_id": target.id,
            "wrong_carrot_actor_id": wrong.id,
            "target_grasped": target_grasped,
            "target_grasp_confirmed": target_grasp_confirmed,
            "consecutive_target_grasp": target_grasp_confirmed,
            "target_height_delta": target_height_delta,
            "target_free_of_support": target_free_of_support,
            "target_lifted": self.lifted_target,
            "target_lifted_significantly": target_lifted_significantly,
            "wrong_carrot_grasped": wrong_grasped,
            "wrong_carrot_lifted": wrong_lifted,
            "wrong_target_violation": self.wrong_target_violation,
            "episode_stats": self.episode_stats,
            "success": success,
        }

    def get_language_instruction(self, **kwargs):
        return "pick up the carrot that is on the plate"


@register_env("IncrementalStackBlockFromPlateOnOtherBlock-v0", max_episode_steps=80)
class StackBlockFromPlateOnOtherBlock(_IncrementalBridgeMultiObjectEnv):
    """Move the relation-selected block from a plate onto the other block."""

    NUM_EPISODES = 24
    _LAYOUTS = (
        (np.array([-0.225, -0.105]), np.array([-0.070, 0.100])),
        (np.array([-0.225, 0.105]), np.array([-0.070, -0.100])),
        (np.array([-0.245, -0.065]), np.array([-0.055, 0.140])),
        (np.array([-0.245, 0.065]), np.array([-0.055, -0.140])),
    )
    _BLOCK_YAWS = (0.0, np.pi / 4, np.pi / 2)
    _BLOCK_COLORS = ("green", "yellow")
    STACK_XY_TOLERANCE = 0.018
    STACK_Z_TOLERANCE = 0.008

    def __init__(self, **kwargs):
        self._active_episode_id = 0
        self._expected_on_plate_index = 0
        self._relation_source_index = 0
        self._relation_target_index = 1
        kwargs.pop("model_json", None)
        super().__init__(
            instance_model_ids=(
                GREEN_BLOCK_MODEL_ID,
                YELLOW_BLOCK_MODEL_ID,
                PLATE_MODEL_ID,
            ),
            instance_names=("green_block_0", "yellow_block_0", "plate_0"),
            model_json="incremental/info_relational_stack_v0.json",
            **kwargs,
        )

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        if not 0 <= int(episode_id) < cls.NUM_EPISODES:
            raise ValueError(
                f"episode_id must be in [0, {cls.NUM_EPISODES}), got {episode_id}"
            )
        episode_id = int(episode_id)
        yaw_id = episode_id % len(cls._BLOCK_YAWS)
        on_plate_index = (episode_id // len(cls._BLOCK_YAWS)) % 2
        layout_id = episode_id // (len(cls._BLOCK_YAWS) * 2)
        plate_xy, table_block_xy = cls._LAYOUTS[layout_id]
        return {
            "episode_id": episode_id,
            "layout_id": layout_id,
            "block_yaw_id": yaw_id,
            "on_plate_actor_index": on_plate_index,
            "table_block_actor_index": 1 - on_plate_index,
            "plate_xy": plate_xy.copy(),
            "table_block_xy": table_block_xy.copy(),
            "block_quat": np.asarray(
                euler2quat(0, 0, cls._BLOCK_YAWS[yaw_id]), dtype=np.float64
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
        self._expected_on_plate_index = config["on_plate_actor_index"]

        options["model_ids"] = list(self._instance_model_ids)
        obj_options.update(
            {
                # Placeholders; relation roles are bound after physical settling.
                "source_obj_id": 0,
                "target_obj_id": 1,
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
                "expected_on_plate_actor_index": self._expected_on_plate_index,
                "resolved_on_plate_actor_index": self._relation_source_index,
                "source_color": self._BLOCK_COLORS[self._relation_source_index],
                "target_color": self._BLOCK_COLORS[self._relation_target_index],
                "resolved_target_actor_id": self.episode_source_obj.id,
                "resolved_target_actor_name": self.episode_source_obj.name,
                "stack_support_actor_id": self.episode_target_obj.id,
                "stack_support_actor_name": self.episode_target_obj.name,
            }
        )
        return obs, info

    def _initialize_episode_stats(self):
        self.episode_stats = OrderedDict(
            source_grasped=False,
            source_lifted=False,
            source_on_target=False,
            source_still_on_plate=False,
            reverse_stack=False,
        )

    @staticmethod
    def _set_actor_pose(
        actor: sapien.Actor,
        xyz: Iterable[float],
        quat: Iterable[float],
        *,
        lock_xy_rotation: bool = True,
    ) -> None:
        actor.set_pose(sapien.Pose(np.asarray(xyz), np.asarray(quat)))
        actor.set_velocity(np.zeros(3))
        actor.set_angular_velocity(np.zeros(3))
        if lock_xy_rotation:
            actor.lock_motion(0, 0, 0, 1, 1, 0)

    def _initialize_actors(self):
        config = self._active_episode_config
        source_index = config["on_plate_actor_index"]
        target_index = config["table_block_actor_index"]
        plate_index = 2
        source = self.episode_objs[source_index]
        target = self.episode_objs[target_index]
        plate = self.episode_objs[plate_index]

        self.agent.robot.set_pose(sapien.Pose([-10, 0, 0]))
        source.set_pose(sapien.Pose([-10, -10, self.scene_table_height + 1]))
        source.lock_motion(1, 1, 1, 1, 1, 1)

        drop_z = self.scene_table_height + 0.5
        self._set_actor_pose(plate, [*config["plate_xy"], drop_z], [1, 0, 0, 0])
        self._set_actor_pose(
            target,
            [*config["table_block_xy"], drop_z],
            config["block_quat"],
        )
        self._settle(0.6)
        plate.lock_motion(0, 0, 0, 0, 0, 0)
        target.lock_motion(0, 0, 0, 0, 0, 0)
        plate.set_pose(plate.pose)
        target.set_pose(target.pose)
        self._settle(0.5)

        plate.lock_motion(1, 1, 1, 1, 1, 1)
        plate_half_z = self.episode_model_bbox_sizes[plate_index][2] / 2
        block_half_z = self.episode_model_bbox_sizes[source_index][2] / 2
        source_z = float(plate.pose.p[2] + plate_half_z + block_half_z + 0.010)
        self._set_actor_pose(
            source,
            [plate.pose.p[0], plate.pose.p[1], source_z],
            config["block_quat"],
        )
        self._settle(0.5)
        plate.lock_motion(0, 0, 0, 0, 0, 0)
        source.lock_motion(0, 0, 0, 0, 0, 0)
        plate.set_pose(plate.pose)
        source.set_pose(source.pose)
        for actor in self.episode_objs:
            actor.set_velocity(np.zeros(3))
            actor.set_angular_velocity(np.zeros(3))
        self._settle(0.7)

        linear_speed = sum(
            float(np.linalg.norm(actor.velocity)) for actor in self.episode_objs
        )
        angular_speed = sum(
            float(np.linalg.norm(actor.angular_velocity))
            for actor in self.episode_objs
        )
        if linear_speed > 1e-3 or angular_speed > 1e-2:
            self._settle(1.0)

        self._record_settled_actor_state()
        self._bind_source_target(0, 1)

    def _initialize_task(self):
        super()._initialize_task()
        plate_index = 2
        plate = self.episode_objs[plate_index]
        candidates = []
        relation_debug = {}
        for block_index in (0, 1):
            block = self.episode_objs[block_index]
            geometry = self._on_plate_geometry(block_index, plate_index)
            impulse = self._contact_impulse(block, plate)
            contact = impulse > CONTACT_IMPULSE_EPS
            relation_debug[block_index] = {
                "geometry": geometry,
                "contact": contact,
                "contact_impulse": impulse,
            }
            if geometry and contact:
                candidates.append(block_index)

        if len(candidates) != 1:
            raise RuntimeError(
                "relational stack scene must contain exactly one block on the plate; "
                f"got candidates={candidates}, details={relation_debug}"
            )
        source_index = candidates[0]
        if source_index != self._expected_on_plate_index:
            raise RuntimeError(
                "settled relation does not match the generated episode: "
                f"expected={self._expected_on_plate_index}, resolved={source_index}"
            )

        target_index = 1 - source_index
        self._relation_source_index = source_index
        self._relation_target_index = target_index
        self._relation_debug = relation_debug
        self._bind_source_target(source_index, target_index)
        self.source_height_after_settle = float(
            self.episode_obj_xyzs_after_settle[source_index][2]
        )
        self.target_xyz_after_settle = np.asarray(
            self.episode_obj_xyzs_after_settle[target_index]
        ).copy()

    def _stack_geometry(self, upper_index: int, lower_index: int) -> tuple[bool, float, float]:
        upper = self.episode_objs[upper_index]
        lower = self.episode_objs[lower_index]
        upper_pos = self._actor_com_pose(upper).p
        lower_pos = self._actor_com_pose(lower).p
        offset = upper_pos - lower_pos
        upper_half = self._world_bbox_size(upper_index) / 2
        lower_half = self._world_bbox_size(lower_index) / 2
        xy_error = float(np.linalg.norm(offset[:2]))
        expected_z = float(upper_half[2] + lower_half[2])
        z_error = abs(float(offset[2]) - expected_z)
        geometry = bool(
            offset[2] > 0
            and xy_error <= self.STACK_XY_TOLERANCE
            and z_error <= self.STACK_Z_TOLERANCE
        )
        return geometry, xy_error, z_error

    def evaluate(self, **kwargs):
        source = self.episode_source_obj
        target = self.episode_target_obj
        plate = self.episode_objs[2]
        source_grasped = bool(self.agent.check_grasp(source))
        source_height_delta = float(source.pose.p[2] - self.source_height_after_settle)
        source_plate_contact = (
            self._contact_impulse(source, plate) > CONTACT_IMPULSE_EPS
        )
        source_lifted_now = bool(
            source_height_delta > 0.01 and not source_plate_contact
        )
        source_on_target_geometry, xy_error, z_error = self._stack_geometry(
            self._source_actor_index, self._target_actor_index
        )
        target_contact = (
            self._contact_impulse(source, target) > CONTACT_IMPULSE_EPS
        )
        unwanted_contact = bool(
            self._non_robot_contact_ids(source) - {target.id}
        )
        reverse_geometry, _, _ = self._stack_geometry(
            self._target_actor_index, self._source_actor_index
        )
        reverse_contact = target_contact and reverse_geometry
        source_on_target = bool(
            source_on_target_geometry
            and target_contact
            and not source_plate_contact
            and not unwanted_contact
        )

        self.episode_stats["source_grasped"] = (
            self.episode_stats["source_grasped"] or source_grasped
        )
        self.episode_stats["source_lifted"] = (
            self.episode_stats["source_lifted"] or source_lifted_now
        )
        self.episode_stats["source_on_target"] = source_on_target
        self.episode_stats["source_still_on_plate"] = source_plate_contact
        self.episode_stats["reverse_stack"] = reverse_contact

        success = bool(
            source_on_target
            and self.episode_stats["source_lifted"]
            and not reverse_contact
        )
        target_move_distance = float(
            np.linalg.norm(target.pose.p[:2] - self.target_xyz_after_settle[:2])
        )
        return {
            "source_actor_id": source.id,
            "target_actor_id": target.id,
            "source_color": self._BLOCK_COLORS[self._source_actor_index],
            "target_color": self._BLOCK_COLORS[self._target_actor_index],
            "source_grasped": source_grasped,
            "source_height_delta": source_height_delta,
            "source_lifted": self.episode_stats["source_lifted"],
            "source_plate_contact": source_plate_contact,
            "source_target_contact": target_contact,
            "stack_xy_error": xy_error,
            "stack_z_error": z_error,
            "source_on_target": source_on_target,
            "reverse_stack": reverse_contact,
            "target_move_distance": target_move_distance,
            "unwanted_contact": unwanted_contact,
            "episode_stats": self.episode_stats,
            "success": success,
        }

    def get_language_instruction(self, **kwargs):
        return "pick up the block on the plate and place it on the other block"


class _BridgePlacementToleranceMixin:
    """Use the established Bridge placement footprint instead of an inscribed disk.

    The upstream ``PutOnInSceneEnv`` accepts a source COM inside the target's
    XY bounding-box diagonal plus 3 mm.  The first incremental task version
    used 82% of the plate's inscribed radius, which was substantially stricter
    than the benchmark it extends.  Contact and wrong-target rejection remain
    mandatory, so this only removes a success-predicate mismatch.
    """

    def _plate_xy_limit(
        self, plate_index: int, *, center_fraction: float
    ) -> float:
        del center_fraction
        plate_half = self._world_bbox_size(plate_index) / 2
        return float(np.linalg.norm(plate_half[:2]) + 0.003)


@register_env(
    "IncrementalPutCarrotOnSecondPlateFromLeftCalibrated-v1",
    max_episode_steps=80,
)
class PutCarrotOnSecondPlateFromLeftCalibrated(
    _BridgePlacementToleranceMixin, PutCarrotOnSecondPlateFromLeft
):
    """Bridge-aligned geometry for the ordinal three-plate task.

    The target relation and three visually identical plates are unchanged.
    Object distances now lie in the same range as ``PutCarrotOnPlateInScene``
    rather than concentrating every episode at the far edge of that range.
    """

    _PLATE_LAYOUTS = (
        np.array([[-0.225, -0.135], [-0.225, 0.000], [-0.225, 0.135]]),
        np.array([[-0.235, -0.135], [-0.205, 0.000], [-0.235, 0.135]]),
        np.array([[-0.205, -0.135], [-0.225, 0.000], [-0.205, 0.135]]),
        np.array([[-0.220, -0.145], [-0.210, 0.000], [-0.220, 0.145]]),
    )
    _CARROT_XYS = (
        np.array([-0.085, -0.075]),
        np.array([-0.085, 0.075]),
        np.array([-0.085, 0.000]),
    )


@register_env(
    "IncrementalPutCarrotOnOrdinalPlateFromLeftCalibrated-v2",
    max_episode_steps=80,
)
class PutCarrotOnOrdinalPlateFromLeftCalibrated(
    PutCarrotOnSecondPlateFromLeftCalibrated
):
    """Put the carrot on an episode-conditioned ordinal plate.

    The first, second, and third plates from image-left each occur eight times.
    Every six-episode layout block contains every ordinal twice, and both
    carrot yaws contain every ordinal four times.  This keeps the requested
    ordinal independent of one fixed scene layout or orientation.
    """

    _TARGET_ORDINAL_SCHEDULE = (
        3, 3, 1, 2, 2, 1,
        3, 1, 2, 3, 1, 2,
        2, 1, 3, 2, 3, 1,
        1, 2, 1, 3, 2, 3,
    )

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        config = super().episode_config(episode_id)
        config["target_plate_ordinal_from_left"] = (
            cls._TARGET_ORDINAL_SCHEDULE[int(episode_id)]
        )
        return config


@register_env(
    "IncrementalPutCarrotOnOrdinalPlateEasyGraspCalibrated-v3",
    max_episode_steps=80,
)
class PutCarrotOnOrdinalPlateEasyGraspCalibrated(
    PutCarrotOnOrdinalPlateFromLeftCalibrated
):
    """Ordinal three-plate task with the reliable carrot grasp orientation.

    The v2 evaluation showed that the existing policy grasped the carrot in
    11/12 episodes at yaw=pi, but only 2/12 at yaw=-pi/2.  Keep all 24 v2
    episode layouts, plate permutations, carrot positions, and target-ordinal
    assignments exactly unchanged while replacing only the carrot yaw with
    pi.  ``orientation_repeat_id`` records the original two-way orientation
    slot, so the counterbalanced episode design remains auditable.
    """

    _EASY_GRASP_YAW = np.pi

    @classmethod
    def episode_config(cls, episode_id: int) -> dict:
        # Do not shorten _CARROT_YAWS: the parent uses its length to factor the
        # 24 episode ids into yaw, carrot position, and layout.  Replacing the
        # quaternion after factorization preserves every non-yaw variable.
        config = super().episode_config(episode_id)
        config["orientation_repeat_id"] = config["carrot_yaw_id"]
        config["carrot_yaw_id"] = 0
        config["init_rot_quats"][0] = np.asarray(
            euler2quat(0, 0, cls._EASY_GRASP_YAW), dtype=np.float64
        )
        return config


@register_env("IncrementalPickCarrotOnPlateCalibrated-v1", max_episode_steps=80)
class PickCarrotOnPlateCalibrated(PickCarrotOnPlate):
    """Counterbalanced near/far layouts on the original Bridge XY grid."""

    _LAYOUTS = (
        (np.array([-0.235, -0.075]), np.array([-0.085, 0.075])),
        (np.array([-0.085, 0.075]), np.array([-0.235, -0.075])),
        (np.array([-0.235, 0.075]), np.array([-0.085, 0.075])),
        (np.array([-0.085, -0.075]), np.array([-0.235, -0.075])),
    )


@register_env(
    "IncrementalStackBlockFromPlateOnOtherBlockCalibrated-v1",
    max_episode_steps=80,
)
class StackBlockFromPlateOnOtherBlockCalibrated(
    StackBlockFromPlateOnOtherBlock
):
    """Counterbalanced Bridge-grid layouts with the upstream stack tolerance."""

    _LAYOUTS = (
        (np.array([-0.235, -0.075]), np.array([-0.085, 0.075])),
        (np.array([-0.085, 0.075]), np.array([-0.235, -0.075])),
        (np.array([-0.235, 0.075]), np.array([-0.085, 0.075])),
        (np.array([-0.085, -0.075]), np.array([-0.235, -0.075])),
    )
    # ``PutOnInSceneEnv`` uses ||target_half_xy|| + 3 mm.  For 3 cm cubes
    # that is about 24 mm; keep an explicit value so the criterion is auditable.
    STACK_XY_TOLERANCE = 0.024
    STACK_Z_TOLERANCE = 0.010


__all__ = [
    "PutCarrotOnSecondPlateFromLeft",
    "PickCarrotOnPlate",
    "StackBlockFromPlateOnOtherBlock",
    "PutCarrotOnSecondPlateFromLeftCalibrated",
    "PutCarrotOnOrdinalPlateFromLeftCalibrated",
    "PutCarrotOnOrdinalPlateEasyGraspCalibrated",
    "PickCarrotOnPlateCalibrated",
    "StackBlockFromPlateOnOtherBlockCalibrated",
]
