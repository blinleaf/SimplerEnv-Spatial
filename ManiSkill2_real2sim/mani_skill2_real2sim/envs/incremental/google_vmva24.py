"""Opt-in, custom VM24/VA24; not the original SIMPLER full-grid protocol.

Only initialization/rendering changes. Policy inputs and success predicates are
inherited verbatim. Curated anchors, when provided, are explicitly development
data selected using prior policy success, not an unbiased held-out benchmark.
"""
from copy import deepcopy

import numpy as np
from transforms3d.euler import euler2quat
from transforms3d.quaternions import qmult

from mani_skill2_real2sim.utils.registration import register_env
from .google_diversity import GoogleDiversity
from .google_compact_qa21 import GoogleCompactQA21

VA_VARIANTS = ('background1', 'background2', 'darker', 'brighter',
               'table1', 'table2', 'distractor1', 'distractor2')
BASE_SCENE = 'google_pick_coke_can_1_v4'
SCENE_VARIANTS = {
    'background1': BASE_SCENE + '_alt_background',
    'background2': BASE_SCENE + '_alt_background_2',
    'table1': 'Baked_sc1_staging_objaverse_cabinet1_h870',
    'table2': 'Baked_sc1_staging_objaverse_cabinet2_h870',
}
# Four paper VA axes only. Extra objects are not pears/lemons or named
# landmarks, so "the three pears" and unique sponge/Pepsi remain unambiguous.
# This is a custom light subset, not the original task's distractor placements.
DISTRACTOR_MODELS = ('baked_orange_v2', 'baked_opened_7up_can_v2')
DISTRACTOR_XYS = ((-.45, .13), (-.45, .38))


class _VMVA24:
    def __init__(self, visual_protocol='vm24', episode_sources=None,
                 episode_perturbations=None, candidate_spacing=1., **kwargs):
        if visual_protocol not in ('vm24', 'va24'):
            raise ValueError(visual_protocol)
        self.visual_protocol = visual_protocol
        self.candidate_spacing = float(candidate_spacing)
        if not np.isfinite(self.candidate_spacing) or not 1. <= self.candidate_spacing <= 1.3:
            raise ValueError('Candidate spacing multiplier must be within [1,1.3]')
        self.episode_sources = list(range(24)) if episode_sources is None else list(episode_sources)
        self.episode_perturbations = ([[0., 0., 0.]] * 24 if episode_perturbations is None
                                      else deepcopy(episode_perturbations))
        if len(self.episode_sources) != 24 or any(type(i) is not int or not 0 <= i < 24
                                                 for i in self.episode_sources):
            raise ValueError('Require 24 valid source layout IDs')
        p = np.asarray(self.episode_perturbations, dtype=float)
        if p.shape != (24, 3) or not np.isfinite(p).all() or np.any(abs(p[:, :2]) > .02) or np.any(abs(p[:, 2]) > 5):
            raise ValueError('Perturbations are [dx metres,dy metres,yaw degrees], <=2cm/5deg')
        self.success_selected = episode_sources is not None
        self._visual_variant = 'matched' if visual_protocol == 'vm24' else VA_VARIANTS[0]
        # Constructor pins overlay ON only for VM; VA is entirely rendered.
        kwargs['scene_variant'] = 'real_overlay' if visual_protocol == 'vm24' else 'sim_background_1'
        super().__init__(**kwargs)

    def _reset_from_config(self, seed, options, config):
        slot = int(config['episode_id'])
        anchor = self.episode_sources[slot]
        if not hasattr(self, '_core_instance_models'):
            self._core_instance_models = self._instance_model_ids
            self._core_instance_names = self._instance_names
        self._instance_model_ids = self._core_instance_models
        self._instance_names = self._core_instance_names
        config = deepcopy(self.episode_config(anchor))
        if self.candidate_spacing != 1.:
            config['init_xys'] = np.asarray(config['init_xys']).copy()
            center_y = np.mean(config['init_xys'][:3, 1])
            config['init_xys'][:3, 1] = center_y + self.candidate_spacing * (config['init_xys'][:3, 1]-center_y)
        dx, dy, yaw = self.episode_perturbations[slot]
        config['init_xys'] = np.asarray(config['init_xys']).copy() + [dx, dy]
        delta = euler2quat(0, 0, np.deg2rad(yaw))
        config['init_rot_quats'] = np.asarray([qmult(delta, q) for q in config['init_rot_quats']])
        config['appearance_id'] = 0  # fixed Google Robot, default visual appearance
        variant = 'matched' if self.visual_protocol == 'vm24' else VA_VARIANTS[slot // 3]
        count = {'distractor1': 1, 'distractor2': 2}.get(variant, 0)
        if count:
            self._instance_model_ids += DISTRACTOR_MODELS[:count]
            self._instance_names += tuple(f'va_distractor_{i}' for i in range(count))
            config['init_xys'] = np.vstack([config['init_xys'], DISTRACTOR_XYS[:count]])
            rotations = [[1., 0., 0., 0.], euler2quat(np.pi/2, 0, 0)]
            config['init_rot_quats'] = np.vstack([config['init_rot_quats'], rotations[:count]])
        scene = SCENE_VARIANTS.get(variant, BASE_SCENE)
        options = {} if options is None else dict(options)
        if self.scene_name != scene or self._visual_variant != variant:
            options['reconfigure'] = True
        self.scene_name, self._visual_variant = scene, variant
        self.slightly_darker_lighting = variant == 'darker'
        self.slightly_brighter_lighting = variant == 'brighter'
        obs, info = super()._reset_from_config(seed, options, config)
        provenance = dict(visual_protocol=self.visual_protocol, visual_variant=variant,
                          protocol_episode_id=slot, source_episode_id=anchor,
                          success_selected_development=self.success_selected,
                          initialization_perturbation=[dx, dy, yaw], scene_name=scene,
                          fixed_robot_appearance=0, actual_camera_moved=False,
                          visual_protocol_revision='paper_four_axes_v1',
                          distractor_count=count, distractor_models=list(DISTRACTOR_MODELS[:count]))
        provenance['candidate_spacing'] = self.candidate_spacing
        self._ood_metadata.update(provenance)
        info.update(provenance)
        return obs, info

    def _initialize_task(self):
        super()._initialize_task()
        # Reuse the existing "do not move protected objects" predicate also
        # for new distractors. Targets/candidate sets and thresholds unchanged.
        self._reference_indices = tuple(sorted(set(self._reference_indices) |
            set(range(len(self._core_instance_models), len(self.episode_objs)))))


@register_env('IncrementalGoogleDiversityVMVA24-v1', max_episode_steps=80)
class GoogleDiversityVMVA24(_VMVA24, GoogleDiversity):
    pass


@register_env('IncrementalGoogleCompactQA21VMVA24-v1', max_episode_steps=80)
class GoogleCompactQA21VMVA24(_VMVA24, GoogleCompactQA21):
    pass
