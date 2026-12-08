"""Opt-in Google spatial tasks aligned with the robot overlay pose and the annotation convention.

v0/v1 IDs are unchanged. The new IDs correct two deviations:

1. Pick robot pose. The shared tabletop base resets every task to the MoveNear
   visual-matching pose ([0.35, 0.21], yaw -0.09), but Pick tasks overlay
   ``google_coke_can_real_eval_1.png``, which upstream SIMPLER pairs with the
   GraspSingle pose ([0.35, 0.20], yaw 0); the real background was rotated about
   5 degrees against the rendered table. Pick IDs here use the matching pose.
2. Spatial language. Front/behind and hypothetical camera turns follow the training
   annotation (``robot_frame_relations``): "in front of" is farther from the robot, and
   "After the camera turns left/right by 90 degrees" is an in-place observer yaw, replacing
   the camera-depth reading and the imagined orbit around the apple.

Targets, layouts, success predicates and the reported ``success`` are otherwise
unchanged. Pick IDs additionally report ``success_simpler_semantic`` (upstream lift
rule with permanent wrong-object failure) for comparison.
"""
import re

from mani_skill2_real2sim.utils.registration import register_env
from .fractal_qa21 import FractalQA21Pick, FractalQA21Move
from .fractal_qa21_calibration import FractalQA21PickPhysicalCal, FractalQA21MovePhysicalCal
from .google_spatial_reasoning import PickDistanceCan, PickRelativeCan
from .google_vmva24_v2 import PICK_ROBOT_INIT, POSE_PROTOCOLS, SUCCESS_PROTOCOLS, _SimplerAlignedV2
from . import robot_frame_relations as rf

PICK_OVERLAY = 'google_coke_can_real_eval_1.png'
SPATIAL_FRAMES = ('robot', 'camera')
CAN_NAMES = ('red Coke can', 'green 7up can')


class _MatchedPickPose:
    def __init__(self, robot_pose_protocol='simpler_task_matched', success_protocol='strict', **kwargs):
        if robot_pose_protocol not in POSE_PROTOCOLS or success_protocol not in SUCCESS_PROTOCOLS:
            raise ValueError((robot_pose_protocol, success_protocol))
        if self.OVERLAY_FILENAME != PICK_OVERLAY:
            raise ValueError(f'Only Pick tasks on {PICK_OVERLAY} use the GraspSingle pose')
        self.robot_pose_protocol, self.success_protocol = robot_pose_protocol, success_protocol
        super().__init__(**kwargs)

    def _additional_prepackaged_config_reset(self, options):
        reconfigure = super()._additional_prepackaged_config_reset(options)
        if self.robot_pose_protocol == 'simpler_task_matched':
            options['robot_init_options'] = {key: list(value) for key, value in PICK_ROBOT_INIT.items()}
        return reconfigure

    def _reset_from_config(self, seed, options, config):
        obs, info = super()._reset_from_config(seed, options, config)
        info.update(robot_pose_protocol=self.robot_pose_protocol, success_protocol=self.success_protocol,
                    robot_init_xy=self.agent.robot.pose.p[:2].tolist(), robot_init_quat=self.agent.robot.pose.q.tolist())
        return obs, info

    def _initialize_episode_stats(self):
        super()._initialize_episode_stats()
        self._semantic_grasp_streaks = {}
        self._semantic_significant_lifts = 0
        self._semantic_violation = False

    def evaluate(self, **kwargs):
        result = dict(super().evaluate(**kwargs))
        result.pop('episode_stats', None)
        # Same predicate implementation as VM24/VA24 v2; it reads only shared base-env state.
        extra = _SimplerAlignedV2._simpler_semantic_pick(self)
        extra['success_strict'] = bool(result['success'])
        extra['success'] = extra['success_simpler_semantic'] if self.success_protocol == 'simpler_semantic' else extra['success_strict']
        self.episode_stats.update(extra)
        result.update(extra)
        result['episode_stats'] = self.episode_stats
        return result


class _RobotFrameQA21:
    def __init__(self, spatial_frame='robot', **kwargs):
        if spatial_frame not in SPATIAL_FRAMES:
            raise ValueError(spatial_frame)
        self.spatial_frame = spatial_frame
        super().__init__(**kwargs)

    def _initialize_task(self):
        super()._initialize_task()
        self._qa21_metadata['spatial_frame'] = self.spatial_frame
        if self.spatial_frame != 'robot':
            return
        if self.reference_mode == 'camera_rotation':
            self._robot_frame_camera_turn()
        elif self.reference_mode in ('relative', 'direction_metric'):
            self._robot_frame_depth_word()

    def _relation(self, index, reference, turn=None):
        parts = rf.components(*rf.base_delta(self, self.episode_objs[index], self.episode_objs[reference]))
        return rf.turned(parts, turn) if turn else parts

    def _robot_frame_camera_turn(self):
        source, wrong, apple = self._source_actor_index, self._wrong_candidate_index, 2
        turn = 'left' if (self._active_episode_id//4) % 2 == 0 else 'right'
        relation, landmark = self._relation(source, apple, turn), 'apple'
        if not relation or rf.satisfies(self._relation(wrong, apple, turn), relation):
            # Same fallback as v1: name the other can as the landmark.
            relation, landmark = self._relation(source, wrong, turn), CAN_NAMES[wrong]
        if not relation:
            raise RuntimeError('Camera-turn relation is within the deadband')
        description = f'the can {rf.phrase(relation)} the {landmark}'
        verb = f'pick {description}.' if self.ACTION == 'pick' else f'move {description} near the apple.'
        self._set_instruction(f'After the camera turns {turn} by 90 degrees, {verb}',
                              camera_turn=turn, turned_relation=rf.code(relation), relation_landmark=landmark)

    def _robot_frame_depth_word(self):
        old = re.search(r'\b(in front of|behind)\b', self._initial_instruction)
        if old is None:
            return  # left/right already agrees with the robot frame
        source, wrong = self._source_actor_index, self._wrong_candidate_index
        forward = {i: rf.base_delta(self, self.episode_objs[i], self.episode_objs[2])[0] for i in (source, wrong)}
        if forward[source]*forward[wrong] >= 0 or min(abs(v) for v in forward.values()) < .025:
            raise RuntimeError(f'Robot-frame front/behind does not separate the cans: {forward}')
        word = 'in front of' if forward[source] > 0 else 'behind'
        self._set_instruction(self._initial_instruction[:old.start()] + word + self._initial_instruction[old.end():],
                              robot_frame_forward_offsets=forward)

    def _set_instruction(self, instruction, **metadata):
        self._initial_instruction = instruction
        self._qa21_metadata.update(metadata, instruction=instruction)


@register_env('IncrementalFractalQA21Pick-v2', max_episode_steps=80)
class FractalQA21PickV2(_MatchedPickPose, _RobotFrameQA21, FractalQA21Pick):
    pass


@register_env('IncrementalFractalQA21PickPhysicalCal-v2', max_episode_steps=120)
class FractalQA21PickPhysicalCalV2(_MatchedPickPose, _RobotFrameQA21, FractalQA21PickPhysicalCal):
    pass


@register_env('IncrementalFractalQA21Move-v2', max_episode_steps=80)
class FractalQA21MoveV2(_RobotFrameQA21, FractalQA21Move):
    pass


@register_env('IncrementalFractalQA21MovePhysicalCal-v2', max_episode_steps=120)
class FractalQA21MovePhysicalCalV2(_RobotFrameQA21, FractalQA21MovePhysicalCal):
    pass


@register_env('IncrementalGooglePickRelativeCan-v1', max_episode_steps=80)
class PickRelativeCanV1(_MatchedPickPose, PickRelativeCan):
    pass


@register_env('IncrementalGooglePickDistanceCan-v1', max_episode_steps=80)
class PickDistanceCanV1(_MatchedPickPose, PickDistanceCan):
    pass
