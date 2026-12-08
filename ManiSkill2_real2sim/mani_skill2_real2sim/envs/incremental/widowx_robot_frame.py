"""Opt-in WidowX "behind the cup" task with the annotation's robot-frame meaning.

The v0-v2 tasks resolve "behind the cup" as the plate farther from the policy camera.
The Bridge 3rd-view camera sits near the robot base looking forward, so that plate is
farther from the robot -- which the training annotation calls "in front of". Here
"behind" is the plate nearer the robot base than the cup (robot base frame, -x), with
the same 3.5 cm separation margin. Layouts, instruction, success predicate and time
limit are inherited from the calibrated v2 task; its IDs are unchanged.
"""
from mani_skill2_real2sim.utils.registration import register_env
from .widowx_layout_round2 import PutCarrotBehindCupSourceCal
from . import robot_frame_relations as rf


@register_env('IncrementalPutCarrotBehindCupRobotFrame-v1', max_episode_steps=120)
class PutCarrotBehindCupRobotFrame(PutCarrotBehindCupSourceCal):
    def _resolve_target_plate(self):
        cup = self.episode_objs[1]
        forward = {i: rf.base_delta(self, self.episode_objs[i], cup)[0] for i in self._plate_actor_indices}
        behind = [i for i, dx in forward.items() if dx < -self.MIN_DEPTH_GAP_M]
        front = [i for i, dx in forward.items() if dx > self.MIN_DEPTH_GAP_M]
        if len(behind) != 1 or len(front) != 1:
            raise RuntimeError(f'Need one plate behind and one in front of the cup in the robot frame: {forward}')
        return behind[0], {
            'relation_frame': 'robot_base',
            'forward_offset_from_cup_m': forward,
            'behind_plate_actor_index': behind[0],
            'front_plate_actor_index': front[0],
            'minimum_forward_gap_m': min(abs(v) for v in forward.values()),
        }


@register_env('IncrementalPutCarrotFrontBehindCupRobotFrame-v1', max_episode_steps=120)
class PutCarrotFrontBehindCupRobotFrame(PutCarrotBehindCupRobotFrame):
    """Balanced robot-frame front/behind on the same 24 layouts.

    Even episodes ask for the plate "behind the cup" (nearer the robot), odd episodes
    for the plate "in front of the cup" (farther). Each layout has three of each and the
    target is the near plate in 12 episodes and the far plate in 12, so a preference for
    one plate position cannot score without reading the relation.
    """
    def _relation(self):
        return 'behind' if self._active_episode_config['episode_id'] % 2 == 0 else 'front'

    def _resolve_target_plate(self):
        target, debug = super()._resolve_target_plate()
        if self._relation() == 'front':
            target = debug['front_plate_actor_index']
        return target, dict(debug, relation=self._relation())

    def get_language_instruction(self, **kwargs):
        word = 'behind' if self._relation() == 'behind' else 'in front of'
        return f'put the carrot on the plate {word} the cup'
