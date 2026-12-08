"""Correct a rejected development layout before any policy evaluation."""
import numpy as np
from mani_skill2_real2sim.utils.registration import register_env
from .widowx_layout_round2 import PutCarrotNearestCupTriangleCal


@register_env('IncrementalPutCarrotNearestCupTriangleCal-v3', max_episode_steps=120)
class PutCarrotNearestCupTriangleTableCal(PutCarrotNearestCupTriangleCal):
    # The v2 third-layout cup fell off the scanned table during preflight.
    # Keep all 24 episodes, all three target slots, and the same resolver.
    _LAYOUTS = (
        (np.array([-.075,.085]),np.array([-.145,-.16]),0),
        (np.array([-.075,-.085]),np.array([-.145,.16]),1),
        (np.array([-.085,-.11]),np.array([-.04,.13]),2),
    )
