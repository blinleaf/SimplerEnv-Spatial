"""Second development candidates, retaining old versions and success rules."""
import numpy as np
from mani_skill2_real2sim.utils.registration import register_env
from .spatial_reasoning import PickCarrotOnPlateCalibrated
from .spatial_references import PutCarrotOnPlateNearestCup
from .widowx_layout_calibration import PutCarrotBehindCupReachable, StackBlockFromPlateCompact


@register_env('IncrementalPickCarrotOnPlateYawCal-v2', max_episode_steps=120)
class PickCarrotOnPlateYawCal(PickCarrotOnPlateCalibrated):
    """Same roles and layouts, three grasp orientations around longitudinal zero."""
    _CARROT_YAWS = (-np.pi/12, 0., np.pi/12)


@register_env('IncrementalPutCarrotBehindCupSourceCal-v2', max_episode_steps=120)
class PutCarrotBehindCupSourceCal(PutCarrotBehindCupReachable):
    """Keep all reference positions; pull the right-side source into the grasp area."""
    _LAYOUTS = tuple((np.array([-.12,.11]) if i in (1,3) else carrot.copy(),
                      cup.copy(), tuple(plate.copy() for plate in plates))
                     for i,(carrot,cup,plates) in enumerate(PutCarrotBehindCupReachable._LAYOUTS))


@register_env('IncrementalStackBlockFromPlateYawCal-v3', max_episode_steps=120)
class StackBlockFromPlateYawCal(StackBlockFromPlateCompact):
    """Preserve both directions/color roles; three yaws around the aligned orientation."""
    _BLOCK_YAWS = (np.pi/2-np.pi/18, np.pi/2, np.pi/2+np.pi/18)


@register_env('IncrementalStackBlockFromPlateLateralCal-v3', max_episode_steps=120)
class StackBlockFromPlateLateralCal(StackBlockFromPlateYawCal):
    """Short lateral transfers at two reachable depths, including both directions."""
    _LAYOUTS = (
        (np.array([-.18,-.065]),np.array([-.18,.065])),
        (np.array([-.18,.065]),np.array([-.18,-.065])),
        (np.array([-.13,-.065]),np.array([-.13,.065])),
        (np.array([-.13,.065]),np.array([-.13,-.065])),
    )


@register_env('IncrementalPutCarrotNearestCupTriangleCal-v2', max_episode_steps=120)
class PutCarrotNearestCupTriangleCal(PutCarrotOnPlateNearestCup):
    """Compact triangle with all three target slots, retaining distance ambiguity guard."""
    _PLATE_SLOTS = (np.array([-.245,-.125]),np.array([-.245,.125]),np.array([-.105,0.]))
    _LAYOUTS = (
        (np.array([-.075,.085]),np.array([-.145,-.16]),0),
        (np.array([-.075,-.085]),np.array([-.145,.16]),1),
        (np.array([-.085,-.11]),np.array([.015,.035]),2),
    )
