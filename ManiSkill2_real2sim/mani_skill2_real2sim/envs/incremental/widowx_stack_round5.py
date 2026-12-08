"""Small workspace and orientation perturbations; no predicate/physics overrides."""
import numpy as np
from mani_skill2_real2sim.utils.registration import register_env
from .widowx_layout_round2 import StackBlockFromPlateLateralCal


def translated(x, y):
    delta=np.array([x,y])
    return tuple((source+delta,target+delta)
                 for source,target in StackBlockFromPlateLateralCal._LAYOUTS)


@register_env('IncrementalStackBlockShiftNear-v6', max_episode_steps=120)
class StackBlockShiftNear(StackBlockFromPlateLateralCal):
    _LAYOUTS=translated(.025,0.)


@register_env('IncrementalStackBlockShiftFar-v6', max_episode_steps=120)
class StackBlockShiftFar(StackBlockFromPlateLateralCal):
    _LAYOUTS=translated(-.025,0.)


@register_env('IncrementalStackBlockShiftLeft-v6', max_episode_steps=120)
class StackBlockShiftLeft(StackBlockFromPlateLateralCal):
    _LAYOUTS=translated(0.,-.025)


@register_env('IncrementalStackBlockShiftRight-v6', max_episode_steps=120)
class StackBlockShiftRight(StackBlockFromPlateLateralCal):
    _LAYOUTS=translated(0.,.025)


@register_env('IncrementalStackBlockYawFine-v6', max_episode_steps=120)
class StackBlockYawFine(StackBlockFromPlateLateralCal):
    _BLOCK_YAWS=(np.pi/2-np.pi/36,np.pi/2,np.pi/2+np.pi/36)
