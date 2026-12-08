"""Explicit third-round development variants; no success-predicate overrides."""
import numpy as np
from transforms3d.euler import euler2quat
from mani_skill2_real2sim.utils.registration import register_env
from .spatial_references import PutCarrotOnPlateNearestCup, _RelationalCarrotPlatePlacement
from .widowx_layout_round2 import StackBlockFromPlateLateralCal
from .widowx_nearest_round2b import PutCarrotNearestCupTriangleTableCal


@register_env('IncrementalStackBlockFromPlateShortCal-v4', max_episode_steps=120)
class StackBlockFromPlateShortCal(StackBlockFromPlateLateralCal):
    """10cm rather than13cm lateral transport; keep both directions, depths, colors."""
    _LAYOUTS = (
        (np.array([-.18,-.05]),np.array([-.18,.05])),
        (np.array([-.18,.05]),np.array([-.18,-.05])),
        (np.array([-.13,-.05]),np.array([-.13,.05])),
        (np.array([-.13,.05]),np.array([-.13,-.05])),
    )


@register_env('IncrementalPutCarrotNearestCupSourceCal-v4', max_episode_steps=120)
class PutCarrotNearestCupSourceCal(PutCarrotNearestCupTriangleTableCal):
    """Three plates retained; use the same grasp location for every target slot."""
    _LAYOUTS = tuple((np.array([-.06,-.105]),cup.copy(),slot)
                     for _,cup,slot in PutCarrotNearestCupTriangleTableCal._LAYOUTS)


@register_env('IncrementalPutCarrotNearestCupTwoPlate-v1', max_episode_steps=120)
class PutCarrotNearestCupTwoPlate(PutCarrotOnPlateNearestCup):
    """Lower-difficulty TWO-plate track, explicitly distinct from the THREE-plate track.

The cup location chooses either plate equally. Source is identical across
targets; neither model identity nor a source-target-distance shortcut selects
the answer. Inherit the original settled-distance resolver and strict success.
"""
    _CUP_YAWS = (0.,2*np.pi/3,4*np.pi/3)

    def __init__(self, **kwargs):
        _RelationalCarrotPlatePlacement.__init__(self,plate_count=2,**kwargs)

    @classmethod
    def episode_config(cls,episode_id):
        eid=int(episode_id)
        if not 0<=eid<24:raise ValueError(eid)
        layout=eid//6
        yaw=eid%3
        assignment=(0,1) if eid%6<3 else (1,0)
        nearest=layout%2
        row_x=-.235 if layout<2 else -.205
        slots=np.array([[row_x,-.085],[row_x,.085]])
        cup=np.array([-.105 if layout<2 else -.09, -.145 if nearest==0 else .145])
        return dict(episode_id=eid,layout_id=layout,cup_yaw_id=yaw,
            plate_actor_to_slot=assignment,nearest_physical_slot=nearest,
            expected_target_actor_index=2+assignment.index(nearest),
            init_xys=np.vstack([[-.07,0.],cup,slots[np.array(assignment)]]),
            init_rot_quats=np.vstack([euler2quat(0,0,np.pi),euler2quat(0,0,cls._CUP_YAWS[yaw]),
                                      [1,0,0,0],[1,0,0,0]]))
