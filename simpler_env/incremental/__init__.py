"""Explicit entry point for incremental tasks.

Importing :mod:`simpler_env` alone does not import this module and therefore
does not register any incremental environments.  New evaluations must opt in
with ``from simpler_env import incremental`` and call ``incremental.make``.
"""

from copy import deepcopy

import gymnasium as gym

# Registration is intentionally local to this opt-in module.
from mani_skill2_real2sim.envs import incremental as _incremental_envs  # noqa: F401


ENVIRONMENTS = [
    "incremental_widowx_carrot_on_plate_smoke",
    "incremental_widowx_put_carrot_on_second_plate",
    "incremental_widowx_pick_carrot_on_plate",
    "incremental_widowx_stack_block_from_plate",
    "incremental_widowx_put_carrot_on_second_plate_calibrated",
    "incremental_widowx_put_carrot_on_ordinal_plate_calibrated",
    "incremental_widowx_put_carrot_on_ordinal_plate_easy_grasp",
    "incremental_widowx_pick_carrot_on_plate_calibrated",
    "incremental_widowx_stack_block_from_plate_calibrated",
    "incremental_widowx_pick_block_left_of_cup",
    "incremental_widowx_put_carrot_on_plate_behind_cup",
    "incremental_widowx_put_carrot_on_plate_nearest_to_cup",
    "incremental_google_robot_pick_relative_can",
    "incremental_google_robot_pick_distance_can",
    "incremental_google_robot_move_apple_near_ordinal_can",
    "incremental_google_robot_move_apple_near_relative_can",
    "incremental_google_robot_open_ordinal_drawer",
    "incremental_google_robot_close_ordinal_drawer",
    "incremental_google_robot_put_apple_in_ordinal_drawer",
]

ENVIRONMENT_MAP = {
    "incremental_widowx_carrot_on_plate_smoke": (
        "IncrementalPutCarrotOnPlateSmoke-v0",
        {},
    ),
    "incremental_widowx_put_carrot_on_second_plate": (
        "IncrementalPutCarrotOnSecondPlateFromLeft-v0",
        {},
    ),
    "incremental_widowx_pick_carrot_on_plate": (
        "IncrementalPickCarrotOnPlate-v0",
        {},
    ),
    "incremental_widowx_stack_block_from_plate": (
        "IncrementalStackBlockFromPlateOnOtherBlock-v0",
        {},
    ),
    "incremental_widowx_put_carrot_on_second_plate_calibrated": (
        "IncrementalPutCarrotOnSecondPlateFromLeftCalibrated-v1",
        {},
    ),
    "incremental_widowx_put_carrot_on_ordinal_plate_calibrated": (
        "IncrementalPutCarrotOnOrdinalPlateFromLeftCalibrated-v2",
        {},
    ),
    "incremental_widowx_put_carrot_on_ordinal_plate_easy_grasp": (
        "IncrementalPutCarrotOnOrdinalPlateEasyGraspCalibrated-v3",
        {},
    ),
    "incremental_widowx_pick_carrot_on_plate_calibrated": (
        "IncrementalPickCarrotOnPlateCalibrated-v1",
        {},
    ),
    "incremental_widowx_stack_block_from_plate_calibrated": (
        "IncrementalStackBlockFromPlateOnOtherBlockCalibrated-v1",
        {},
    ),
    "incremental_widowx_pick_block_left_of_cup": (
        "IncrementalPickBlockLeftOfCup-v0",
        {},
    ),
    "incremental_widowx_put_carrot_on_plate_behind_cup": (
        "IncrementalPutCarrotOnPlateBehindCup-v0",
        {},
    ),
    "incremental_widowx_put_carrot_on_plate_nearest_to_cup": (
        "IncrementalPutCarrotOnPlateNearestCup-v0",
        {},
    ),
    "incremental_google_robot_pick_relative_can": (
        "IncrementalGooglePickRelativeCan-v0",
        {},
    ),
    "incremental_google_robot_pick_distance_can": (
        "IncrementalGooglePickDistanceCan-v0",
        {},
    ),
    "incremental_google_robot_move_apple_near_ordinal_can": (
        "IncrementalGoogleMoveAppleNearOrdinalCan-v0",
        {},
    ),
    "incremental_google_robot_move_apple_near_relative_can": (
        "IncrementalGoogleMoveAppleNearRelativeCan-v0",
        {},
    ),
    "incremental_google_robot_open_ordinal_drawer": (
        "IncrementalGoogleOpenOrdinalDrawer-v0",
        {},
    ),
    "incremental_google_robot_close_ordinal_drawer": (
        "IncrementalGoogleCloseOrdinalDrawer-v0",
        {},
    ),
    "incremental_google_robot_put_apple_in_ordinal_drawer": (
        "IncrementalGooglePutAppleInOrdinalDrawer-v0",
        {},
    ),
}


for _qa_action in ("pick", "move"):
    for _qa_mode in ("direct", "relative", "ordinal", "comparison", "metric", "direction_metric", "camera_rotation"):
        _qa_alias = f"incremental_fractal_qa21_{_qa_action}_{_qa_mode}"
        ENVIRONMENTS.append(_qa_alias)
        ENVIRONMENT_MAP[_qa_alias] = (
            f"IncrementalFractalQA21{_qa_action.title()}-v0", {"reference_mode": _qa_mode}
        )


for _ood_kind, _ood_class in (
    ('pick_can_ordinal', 'PickCanOrdinal'),
    ('pick_can_distance', 'PickCanDistance'),
    ('pick_apple_ordinal', 'PickAppleOrdinal'),
    ('move_can_to_apple_ordinal', 'MoveCanToAppleOrdinal'),
):
    for _ood_count in (3, 4):
        _ood_alias = f'incremental_google_ood_{_ood_kind}_{_ood_count}'
        ENVIRONMENTS.append(_ood_alias)
        ENVIRONMENT_MAP[_ood_alias] = (
            f'IncrementalGoogleOOD{_ood_class}-v1', {'candidate_count': _ood_count}
        )


from mani_skill2_real2sim.envs.incremental.google_diversity import ASSET_SETS, SCENES, TASK_KINDS

for _kind in TASK_KINDS:
    for _assets in ASSET_SETS:
        for _scene in SCENES:
            _alias = f'incremental_google_diversity_{_kind}_{_assets}_{_scene}'
            ENVIRONMENTS.append(_alias)
            ENVIRONMENT_MAP[_alias] = ('IncrementalGoogleDiversity-v1',
                                       dict(task_kind=_kind, asset_set=_assets, scene_variant=_scene))


from mani_skill2_real2sim.envs.incremental.google_compact_qa21 import MODES as COMPACT_MODES

for _mode in COMPACT_MODES:
    _alias = 'incremental_google_compact_' + _mode
    ENVIRONMENTS.append(_alias)
    ENVIRONMENT_MAP[_alias] = ('IncrementalGoogleCompactQA21-v1', {'reference_mode': _mode})


def make(task_name: str, **kwargs):
    """Create an opt-in incremental environment without mutating defaults."""
    if task_name not in ENVIRONMENT_MAP:
        raise KeyError(
            f"Incremental task {task_name!r} is not supported; "
            f"available tasks: {ENVIRONMENTS}"
        )
    env_name, defaults = ENVIRONMENT_MAP[task_name]
    env_kwargs = deepcopy(defaults)
    env_kwargs.update({"obs_mode": "rgbd", "prepackaged_config": True})
    env_kwargs.update(kwargs)
    return gym.make(env_name, **env_kwargs)


__all__ = ["ENVIRONMENTS", "ENVIRONMENT_MAP", "make"]
