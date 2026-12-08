"""Opt-in VM24/VA24 v2: upstream-matched Pick robot pose, dual success predicates.

The v1 IDs are unchanged. v2 corrects two deviations from upstream SIMPLER:

1. Robot pose. The shared tabletop base always resets the robot to the MoveNear
   visual-matching pose ([0.35, 0.21], yaw -0.09). Pick tasks, however, overlay
   ``google_coke_can_real_eval_1.png``, which upstream pairs with the GraspSingle
   pose ([0.35, 0.20], yaw 0); with the MoveNear pose the real background is
   rotated about 5 degrees against the rendered table. Upstream VA Pick scripts
   use the same GraspSingle pose, so v2 applies it to both VM24 and VA24.
2. Pick success. The inherited predicate needs a 5-frame grasp streak plus
   5 lift frames above 2 cm, and fails permanently once any non-target object is
   pushed 4 cm. v2 also evaluates the upstream GraspSingle lift rule (grasped,
   no non-robot contact, lifted >1 cm; or 5 frames >2 cm) while still failing
   permanently once a non-target object is picked up (held for 3 frames, or held
   and lifted >2 cm). Bumping a non-target is no longer a failure by itself.

Both predicates are reported on every step as ``success_strict`` and
``success_simpler_semantic``; ``success`` follows ``success_protocol``. Move
tasks keep the inherited, already overlay-matched pose and their predicate.
"""
from mani_skill2_real2sim.utils.registration import register_env
from .google_vmva24 import GoogleDiversityVMVA24, GoogleCompactQA21VMVA24

PICK_ROBOT_INIT = dict(init_xy=[0.35, 0.20], init_rot_quat=[0., 0., 0., 1.])
POSE_PROTOCOLS = ('simpler_task_matched', 'legacy_movenear')
SUCCESS_PROTOCOLS = ('simpler_semantic', 'strict')


class _SimplerAlignedV2:
    def __init__(self, robot_pose_protocol='simpler_task_matched',
                 success_protocol='simpler_semantic', **kwargs):
        if robot_pose_protocol not in POSE_PROTOCOLS or success_protocol not in SUCCESS_PROTOCOLS:
            raise ValueError((robot_pose_protocol, success_protocol))
        self.robot_pose_protocol = robot_pose_protocol
        self.success_protocol = success_protocol
        super().__init__(**kwargs)

    def _is_move_task(self):
        return self.KIND.startswith('move')

    def _additional_prepackaged_config_reset(self, options):
        reconfigure = super()._additional_prepackaged_config_reset(options)
        if self.robot_pose_protocol == 'simpler_task_matched' and not self._is_move_task():
            options['robot_init_options'] = {key: list(value) for key, value in PICK_ROBOT_INIT.items()}
        return reconfigure

    def _reset_from_config(self, seed, options, config):
        obs, info = super()._reset_from_config(seed, options, config)
        protocol = dict(robot_pose_protocol=self.robot_pose_protocol, success_protocol=self.success_protocol,
                        robot_init_xy=self.agent.robot.pose.p[:2].tolist(),
                        robot_init_quat=self.agent.robot.pose.q.tolist())
        self._ood_metadata.update(protocol)
        info.update(protocol)
        return obs, info

    def _initialize_episode_stats(self):
        super()._initialize_episode_stats()
        self._semantic_grasp_streaks = {}
        self._semantic_significant_lifts = 0
        self._semantic_violation = False

    def _simpler_semantic_pick(self):
        index = self._source_actor_index
        target = self.episode_source_obj
        grasped = bool(self.agent.check_grasp(target, max_angle=80))
        height = float(target.pose.p[2] - self.episode_obj_xyzs_after_settle[index][2])
        # Upstream GraspSingleInSceneEnv: lifted while grasped and free of
        # non-robot contact; the lift state is dropped whenever the grasp is lost.
        lifted_now = grasped and not self._non_robot_contact_ids(target) and height > .01
        self._semantic_significant_lifts += int(lifted_now and height > .02)
        lift_success = lifted_now or self._semantic_significant_lifts >= 5
        for i, actor in enumerate(self.episode_objs):
            if i == index:
                continue
            held = bool(self.agent.check_grasp(actor, max_angle=80))
            streak = self._semantic_grasp_streaks.get(i, 0) + 1 if held else 0
            self._semantic_grasp_streaks[i] = streak
            lifted = held and float(actor.pose.p[2] - self.episode_obj_xyzs_after_settle[i][2]) > .02
            self._semantic_violation |= streak >= 3 or lifted
        return dict(simpler_lifted_now=lifted_now, simpler_significant_lifts=self._semantic_significant_lifts,
                    wrong_object_picked=self._semantic_violation,
                    success_simpler_semantic=bool(lift_success and not self._semantic_violation))

    def evaluate(self, **kwargs):
        result = dict(super().evaluate(**kwargs))
        result.pop('episode_stats', None)
        strict = bool(result['success'])
        extra = dict(success_simpler_semantic=strict) if self._is_move_task() else self._simpler_semantic_pick()
        extra['success_strict'] = strict
        extra['success'] = extra['success_simpler_semantic'] if self.success_protocol == 'simpler_semantic' else strict
        self.episode_stats.update(extra)
        result.update(extra)
        result['episode_stats'] = self.episode_stats
        return result


@register_env('IncrementalGoogleDiversityVMVA24-v2', max_episode_steps=80)
class GoogleDiversityVMVA24V2(_SimplerAlignedV2, GoogleDiversityVMVA24):
    pass


@register_env('IncrementalGoogleCompactQA21VMVA24-v2', max_episode_steps=80)
class GoogleCompactQA21VMVA24V2(_SimplerAlignedV2, GoogleCompactQA21VMVA24):
    pass
