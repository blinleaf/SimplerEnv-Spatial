"""Opt-in physical initialization calibration. Original v0 tasks are unchanged.

Both candidate cans receive identical rotation changes, and all three actors
receive identical translation. Grounding is recomputed from the settled scene.
No success predicate, policy observation, model identity or answer is modified.
"""
import copy

import numpy as np
from transforms3d.euler import euler2quat
from transforms3d.quaternions import qmult

from mani_skill2_real2sim.utils.registration import register_env
from .fractal_qa21 import FractalQA21Pick, FractalQA21Move


def calibrated_config(config, yaw_degrees=0.0, shift_x_m=0.0, tilt_degrees=0.0, layout_scale=1.0):
    if (yaw_degrees not in (0, 45, 90) or shift_x_m not in (0, .04, .08)
            or tilt_degrees not in (0, 90) or layout_scale not in (1.0, .85)):
        raise ValueError('Supported: yaw 0/45/90, x shift 0/4/8 cm, tilt 0/90, layout scale 1/.85')
    result = copy.deepcopy(config)
    result['init_xys'] = np.asarray(result['init_xys'], dtype=float).copy()
    if layout_scale != 1.0:
        center = result['init_xys'].mean(axis=0)
        result['init_xys'] = center + layout_scale*(result['init_xys']-center)
    result['init_xys'][:, 0] += shift_x_m
    result['init_rot_quats'] = np.asarray(result['init_rot_quats'], dtype=float).copy()
    if yaw_degrees or tilt_degrees:
        delta = euler2quat(np.deg2rad(tilt_degrees), 0, np.deg2rad(yaw_degrees))
        for index in (0, 1):
            result['init_rot_quats'][index] = qmult(delta, result['init_rot_quats'][index])
    result['physical_calibration'] = dict(yaw_degrees=yaw_degrees, shift_x_m=shift_x_m, tilt_degrees=tilt_degrees, layout_scale=layout_scale)
    return result


class _PhysicalCalibration:
    def __init__(self, calibration_yaw_degrees=0, calibration_shift_x_m=0, calibration_tilt_degrees=0, calibration_layout_scale=1.0, **kwargs):
        self.calibration_yaw_degrees = calibration_yaw_degrees
        self.calibration_shift_x_m = calibration_shift_x_m
        self.calibration_tilt_degrees = calibration_tilt_degrees
        self.calibration_layout_scale = calibration_layout_scale
        super().__init__(**kwargs)

    def _reset_from_config(self, seed, options, config):
        config = calibrated_config(config, self.calibration_yaw_degrees, self.calibration_shift_x_m, self.calibration_tilt_degrees, self.calibration_layout_scale)
        return super()._reset_from_config(seed, options, config)

    def _initialize_task(self):
        super()._initialize_task()
        self._qa21_metadata['physical_calibration'] = self._active_episode_config['physical_calibration']


@register_env('IncrementalFractalQA21PickPhysicalCal-v1', max_episode_steps=120)
class FractalQA21PickPhysicalCal(_PhysicalCalibration, FractalQA21Pick):
    pass


@register_env('IncrementalFractalQA21MovePhysicalCal-v1', max_episode_steps=120)
class FractalQA21MovePhysicalCal(_PhysicalCalibration, FractalQA21Move):
    pass
