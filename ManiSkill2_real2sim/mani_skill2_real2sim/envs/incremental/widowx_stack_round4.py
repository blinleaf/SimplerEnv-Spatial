"""Intermediate transport-distance candidate; original success rules unchanged."""
import numpy as np
from mani_skill2_real2sim.utils.registration import register_env
from .widowx_layout_round2 import StackBlockFromPlateLateralCal


@register_env('IncrementalStackBlockFromPlateMediumCal-v5', max_episode_steps=120)
class StackBlockFromPlateMediumCal(StackBlockFromPlateLateralCal):
    _LAYOUTS = (
        (np.array([-.18,-.0575]),np.array([-.18,.0575])),
        (np.array([-.18,.0575]),np.array([-.18,-.0575])),
        (np.array([-.13,-.0575]),np.array([-.13,.0575])),
        (np.array([-.13,.0575]),np.array([-.13,-.0575])),
    )
