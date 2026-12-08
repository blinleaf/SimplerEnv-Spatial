"""Opt-in diagnostic twin of the robot-frame WidowX behind-cup task (identical layouts)."""
from mani_skill2_real2sim.utils.registration import register_env
from .widowx_robot_frame import PutCarrotBehindCupRobotFrame


@register_env('IncrementalPutCarrotFrontOfCupRobotFrame-v1', max_episode_steps=120)
class PutCarrotFrontOfCupRobotFrame(PutCarrotBehindCupRobotFrame):
    """Diagnostic twin on identical layouts: "in front of the cup" = the plate farther from the robot.

    Its target is the plate the v0-v2 tasks called "behind", so together with the robot-frame
    "behind" task it separates language understanding from a plate/position preference.
    """
    def _resolve_target_plate(self):
        _, debug = super()._resolve_target_plate()
        return debug['front_plate_actor_index'], dict(debug, relation='front')

    def get_language_instruction(self, **kwargs):
        return 'put the carrot on the plate in front of the cup'
