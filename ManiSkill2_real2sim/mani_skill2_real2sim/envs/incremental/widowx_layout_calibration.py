"""New, opt-in physical layouts; no success/controller/model changes.

Development candidates for the three difficult relational placement tasks.
Retain the complete 24-episode identity/color permutations and English text.
Historical classes and registrations remain unchanged.
"""
import numpy as np

from mani_skill2_real2sim.utils.registration import register_env
from .spatial_references import PutCarrotOnPlateBehindCup, PutCarrotOnPlateNearestCup
from .spatial_reasoning import StackBlockFromPlateOnOtherBlockCalibrated


@register_env('IncrementalPutCarrotBehindCupReachable-v1', max_episode_steps=120)
class PutCarrotBehindCupReachable(PutCarrotOnPlateBehindCup):
    """Offset the cup laterally so the rear plate remains visible and reachable."""
    _LAYOUTS = (
        (np.array([-.085, -.10]), np.array([-.115, .035]),
         (np.array([-.245, -.085]), np.array([-.055, .17]))),
        (np.array([-.085, .135]), np.array([-.145, -.025]),
         (np.array([-.255, .105]), np.array([-.025, .015]))),
        (np.array([-.075, -.10]), np.array([-.125, .03]),
         (np.array([-.235, -.105]), np.array([-.05, .16]))),
        (np.array([-.075, .135]), np.array([-.135, -.03]),
         (np.array([-.245, .10]), np.array([-.025, .015]))),
    )


@register_env('IncrementalPutCarrotNearestCupReachable-v1', max_episode_steps=120)
class PutCarrotNearestCupReachable(PutCarrotOnPlateNearestCup):
    """All three candidate plates share the reachable row; cup selects each equally."""
    _PLATE_SLOTS = tuple(np.array([-.225, y]) for y in (-.14, 0., .14))
    _LAYOUTS = (
        (np.array([-.075, .09]), np.array([-.10, -.14]), 0),
        (np.array([-.075, .15]), np.array([-.10, 0.]), 1),
        (np.array([-.075, -.09]), np.array([-.10, .14]), 2),
    )


@register_env('IncrementalStackBlockFromPlateCompact-v2', max_episode_steps=120)
class StackBlockFromPlateCompact(StackBlockFromPlateOnOtherBlockCalibrated):
    """Shorten transport, preserving both directions, color roles, and three yaws."""
    _LAYOUTS = (
        (np.array([-.205, -.055]), np.array([-.085, .015])),
        (np.array([-.085, .055]), np.array([-.205, -.015])),
        (np.array([-.205, .055]), np.array([-.085, -.015])),
        (np.array([-.085, -.055]), np.array([-.205, .015])),
    )
