"""Opt-in v2 of the object-count OOD Pick tasks: upstream-matched Pick robot pose, dual predicates.

The v1 Pick tasks overlay ``google_coke_can_real_eval_1.png`` but reset the robot to the Move Near
pose, the same deviation fixed for Google 18 in ``google_qa21_v2``. v2 applies the GraspSingle pose and
records ``success_strict`` (the v1 predicate, over every non-target) and ``success_simpler_semantic``;
``success`` follows ``success_protocol``. Layouts, instructions and targets are unchanged; the Move task
already uses its matched pose and keeps its v1 ID.
"""
from mani_skill2_real2sim.utils.registration import register_env
from .google_count_ood import OODPickCanOrdinal, OODPickCanDistance, OODPickAppleOrdinal
from .google_qa21_v2 import _MatchedPickPose, PICK_OVERLAY


@register_env('IncrementalGoogleOODPickCanOrdinal-v2', max_episode_steps=80)
class OODPickCanOrdinalV2(_MatchedPickPose, OODPickCanOrdinal):
    OVERLAY_FILENAME = PICK_OVERLAY


@register_env('IncrementalGoogleOODPickCanDistance-v2', max_episode_steps=80)
class OODPickCanDistanceV2(_MatchedPickPose, OODPickCanDistance):
    OVERLAY_FILENAME = PICK_OVERLAY


@register_env('IncrementalGoogleOODPickAppleOrdinal-v2', max_episode_steps=80)
class OODPickAppleOrdinalV2(_MatchedPickPose, OODPickAppleOrdinal):
    OVERLAY_FILENAME = PICK_OVERLAY
