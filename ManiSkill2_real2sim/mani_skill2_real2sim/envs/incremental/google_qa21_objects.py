"""Opt-in Google 18 QA21 templates with other candidate and reference objects.

The QA21 v2 tasks (matched Pick pose, robot-frame front/behind and camera turns, dual Pick
predicates) use a red Coke can, a green 7up can and an apple. ``object_set`` swaps these for:

- ``cubes_apple``: green and yellow cubes (the WidowX/Bridge baked 3 cm cubes, scaled to 5 cm for the
  Google gripper) with the apple as reference;
- ``vegetables_sponge``: the Bridge carrot and eggplant with the sponge as reference;
- ``fruits_sponge``: an orange and an apple with the sponge as reference.

Cubes, eggplants and carrots are absent or nearly absent from the Fractal spatial QA used in training
(0, 0 and 4 of 148,674 questions); oranges, apples and sponges are common. Layouts, target resolution,
ambiguity checks and success predicates are the QA21 ones; the language is the same template with the
candidate names, the category noun and the reference name substituted. Non-can objects rest in their
natural orientation instead of the tilted can pose. Existing IDs are unchanged.
"""
import json
import re

import numpy as np

from mani_skill2_real2sim import ASSET_DIR
from mani_skill2_real2sim.utils.registration import register_env
from .fractal_qa21 import FractalQA21Pick, FractalQA21Move
from .google_qa21_v2 import _MatchedPickPose, _RobotFrameQA21
from .google_spatial_reasoning import CAN_MODEL_ID, APPLE_MODEL_ID

CUBE_SCALE = 5/3
OBJECT_SETS = {
    'cubes_apple': dict(models=('baked_green_cube_3cm', 'baked_yellow_cube_3cm', APPLE_MODEL_ID),
                        names=('green cube', 'yellow cube'), noun='cube', reference='apple'),
    'vegetables_sponge': dict(models=('bridge_carrot_generated_modified', 'eggplant', 'baked_sponge_v2'),
                              names=('carrot', 'eggplant'), noun='vegetable', reference='sponge'),
    'fruits_sponge': dict(models=('baked_orange_v2', APPLE_MODEL_ID, 'baked_sponge_v2'),
                          names=('orange', 'apple'), noun='fruit', reference='sponge'),
}
ORIGINAL_MODELS = (CAN_MODEL_ID, 'baked_opened_7up_can_v2', APPLE_MODEL_ID)


def bridge_model_entries():
    """Model-db entries of the Bridge assets; the cubes get the Google-scale size."""
    custom = ASSET_DIR/'custom'
    entries = json.loads((custom/'info_bridge_custom_v0.json').read_text())
    entries.update(json.loads((custom/'info_bridge_custom_baked_tex_v0.json').read_text()))
    out = {k: dict(entries[k]) for k in ('baked_green_cube_3cm', 'baked_yellow_cube_3cm', 'bridge_carrot_generated_modified', 'eggplant')}
    for cube in ('baked_green_cube_3cm', 'baked_yellow_cube_3cm'):
        out[cube]['scales'] = [CUBE_SCALE]
    return out


def rename(text, spec):
    """Substitute the QA21 names in one pass (candidate names may contain the old reference word)."""
    marks = {'\x00': spec['names'][0], '\x01': spec['names'][1], '\x02': spec['reference'], '\x03': spec['noun']}
    text = text.replace('red Coke can', '\x00').replace('green 7up can', '\x01')
    text = re.sub(r'\bapple\b', '\x02', text)
    text = re.sub(r'\bcan\b', '\x03', text)
    for mark, word in marks.items():
        text = text.replace(mark, word)
    return text


class _ObjectSetQA21:
    def __init__(self, object_set='cubes_apple', **kwargs):
        if object_set not in OBJECT_SETS:
            raise ValueError(object_set)
        self.object_set = object_set
        self._object_spec = OBJECT_SETS[object_set]
        self._objects_swapped = False  # the constructor's own reset still loads the QA21 cans
        override = dict(kwargs.pop('model_db_override', None) or {})
        override.update(bridge_model_entries())
        super().__init__(model_db_override=override, **kwargs)
        # The constructor's first reset used the cans; model ids are per reset, so the next reset
        # reconfigures with the replacement objects (same mechanism as google_vmva24_v3).
        self._instance_model_ids = self._object_spec['models']
        self._instance_names = tuple(f'{self.object_set}_{i}' for i in range(3))
        self._objects_swapped = True

    def _reset_from_config(self, seed, options, config):
        config = dict(config)
        quats = np.asarray(config['init_rot_quats'], dtype=float).copy()
        for i, model in enumerate(self._instance_model_ids):
            if model not in ORIGINAL_MODELS[:2]:
                quats[i] = [1., 0., 0., 0.]  # natural resting pose; the tilt is for cans only
        config['init_rot_quats'] = quats
        obs, info = super()._reset_from_config(seed, options, config)
        info.update(object_set=self.object_set, episode_model_ids=list(self.episode_model_ids),
                    episode_model_scales=[float(s) for s in self.episode_model_scales])
        return obs, info

    def _initialize_task(self):
        super()._initialize_task()
        if not self._objects_swapped:
            return
        if tuple(self.episode_model_ids) != self._object_spec['models']:
            raise RuntimeError(f'Object set not loaded: {self.episode_model_ids}')
        spec = self._object_spec
        self._initial_instruction = rename(self._initial_instruction, spec)
        self._qa21_metadata.update(instruction=self._initial_instruction, object_set=self.object_set,
                                   source_name=spec['names'][self._source_actor_index],
                                   relation_landmark=rename(self._qa21_metadata.get('relation_landmark', spec['reference']), spec))


@register_env('IncrementalFractalQA21ObjectsPick-v1', max_episode_steps=80)
class FractalQA21ObjectsPick(_ObjectSetQA21, _MatchedPickPose, _RobotFrameQA21, FractalQA21Pick):
    pass


@register_env('IncrementalFractalQA21ObjectsMove-v1', max_episode_steps=80)
class FractalQA21ObjectsMove(_ObjectSetQA21, _RobotFrameQA21, FractalQA21Move):
    pass
