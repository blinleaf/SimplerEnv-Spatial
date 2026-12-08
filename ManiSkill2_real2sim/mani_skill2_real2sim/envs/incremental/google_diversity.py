"""Opt-in object/scene diversity track; never alters the frozen Google suite."""
import json
from pathlib import Path

import numpy as np
from transforms3d.euler import euler2quat

from mani_skill2_real2sim.utils.registration import register_env
from .google_count_ood import _CountOOD, ORDINALS
from .google_spatial_reasoning import _IncrementalGoogleTabletopEnv

# Assets installed here explicitly, not into the shared upstream asset store.
ASSET_ROOT = Path(__file__).resolve().parents[3] / 'data/custom/incremental/google_diversity'
ASSET_SETS = {
    'lemon_pepsi': (('custom_lemon',) * 3, 'baked_opened_pepsi_can_v2', 'lemons', 'Pepsi can'),
    'pear_sponge': (('custom_pear',) * 3, 'baked_sponge_v2', 'pears', 'sponge'),
    'mixed_fruit_7up': (('custom_lemon', 'custom_pear', 'baked_orange_v2'),
                       'baked_opened_7up_can_v2', 'pieces of fruit', '7UP can'),
}
SCENES = {
    'real_overlay': 'google_pick_coke_can_1_v4',
    'sim_background_1': 'google_pick_coke_can_1_v4_alt_background',
    'sim_background_2': 'google_pick_coke_can_1_v4_alt_background_2',
}
TASK_KINDS = ('pick_ordinal', 'pick_distance', 'move_ordinal')
REFERENCE_ASSETS = {
    'pepsi': ('baked_opened_pepsi_can_v2', 'Pepsi can'),
    'sponge': ('baked_sponge_v2', 'sponge'),
    '7up': ('baked_opened_7up_can_v2', '7UP can'),
}


@register_env('IncrementalGoogleDiversity-v1', max_episode_steps=80)
class GoogleDiversity(_CountOOD):
    """Three spatial candidates and one landmark; roles bound after settling.

    Pick and move predicates are inherited unchanged from the multi-object OOD
    tasks. Scene variants explicitly disable the real overlay; robot, camera,
    controller and action semantics remain unchanged.
    """

    def __init__(self, asset_set='lemon_pepsi', scene_variant='real_overlay',
                 task_kind='pick_ordinal', reference_asset=None,
                 candidate_style='textured', translation_x=0., **kwargs):
        if asset_set not in ASSET_SETS or scene_variant not in SCENES or task_kind not in TASK_KINDS:
            raise ValueError((asset_set, scene_variant, task_kind))
        self.asset_set, self.scene_variant, self.KIND = asset_set, scene_variant, task_kind
        self._configure_presentation(candidate_style, translation_x)
        self.candidate_count = 3
        self._candidate_indices = (0, 1, 2)
        self._instruction, self._ood_metadata = '', {}
        candidates, reference, self._candidate_noun, self._reference_noun = ASSET_SETS[asset_set]
        # Reference identity is independently configurable, not tied to fruit type.
        if reference_asset is not None:
            if reference_asset not in REFERENCE_ASSETS:
                raise ValueError(reference_asset)
            reference, self._reference_noun = REFERENCE_ASSETS[reference_asset]
        self.reference_asset = reference
        self.OVERLAY_FILENAME = ('google_move_near_real_eval_1.png' if task_kind.startswith('move')
                                 else 'google_coke_can_real_eval_1.png')
        metadata = ASSET_ROOT / 'model_metadata.json'
        if not metadata.is_file():
            raise FileNotFoundError('Run tools/prepare_google_diversity_assets.py first')
        if 'model_db_override' in kwargs:
            raise ValueError('Diversity v1 uses pinned asset metadata')
        _IncrementalGoogleTabletopEnv.__init__(
            self, instance_model_ids=(*candidates, reference),
            instance_names=('div_candidate_0', 'div_candidate_1', 'div_candidate_2', 'div_reference'),
            model_db_override=json.loads(metadata.read_text()), **kwargs)

    def _check_assets(self):
        for model_id in self.model_ids:
            root = ASSET_ROOT if model_id in ('custom_lemon', 'custom_pear') else self.asset_root
            model_dir = root / 'models' / model_id
            if not (model_dir / 'collision.obj').is_file() or not any(
                    (model_dir / f'textured.{ext}').is_file() for ext in ('obj', 'dae', 'glb')):
                raise FileNotFoundError(f'Missing diversity asset: {model_dir}')

    def _build_actor_helper(self, model_id, *args, **kwargs):
        if model_id in ('custom_lemon', 'custom_pear'):
            kwargs['root_dir'] = ASSET_ROOT
        return super()._build_actor_helper(model_id, *args, **kwargs)

    def _configure_presentation(self, style, translation_x):
        if style not in ('textured', 'colored') or not -.08 <= float(translation_x) <= .08:
            raise ValueError((style, translation_x))
        self.candidate_style, self.translation_x = style, float(translation_x)

    def _load_model(self):
        super()._load_model()
        self._candidate_visual_materials=None
        self._apply_candidate_presentation()

    def _reset_from_config(self, seed, options, config):
        # Apply once, after the concrete subclass has finished its geometry.
        shift = getattr(self, 'translation_x', 0.)
        if shift:
            config = dict(config)
            config['init_xys'] = np.array(config['init_xys'], copy=True)
            config['init_xys'][:, 0] += shift
        return super()._reset_from_config(seed, options, config)

    def _apply_candidate_presentation(self):
        self._candidate_color_names = None
        if getattr(self, 'candidate_style', 'textured') != 'colored':
            return
        colors = ((.8, .06, .035, 1.), (.055, .5, .055, 1.), (.95, .68, .025, 1.))
        names = ('red', 'green', 'yellow')
        offset = self._active_episode_config['episode_id']//6
        self._candidate_color_names = [names[(i+offset)%3] for i in range(3)]
        # Bind unique materials before the first render. Later resets update
        # their colors in place rather than replacing live GPU bindings.
        materials=getattr(self, '_candidate_visual_materials', None)
        if materials is not None:
            for i,material in enumerate(materials):
                material.set_base_color(colors[(i+offset)%3])
            return
        materials=[]
        for i in range(3):
            # A fresh visual-only material: collision, mass, friction, pose and
            # target selection are untouched. Color never appears in the question.
            material = self._renderer.create_material()
            material.set_base_color(colors[(i+offset)%3])
            material.set_roughness(1.)
            material.set_metallic(0.)
            material.set_specular(0.)
            materials.append(material)
            for visual in self.episode_objs[i].get_visual_bodies():
                for shape in visual.get_render_shapes():
                    shape.set_material(material)
        self._candidate_visual_materials=materials

    def _setup_prepackaged_env_init_config(self):
        config = super()._setup_prepackaged_env_init_config()
        config['scene_name'] = SCENES[self.scene_variant]
        if self.scene_variant != 'real_overlay':
            config.update(rgb_overlay_path=None, rgb_overlay_cameras=[])
        return config

    def episode_config(self, episode_id):
        eid = int(episode_id)
        if not 0 <= eid < 24:
            raise ValueError(eid)
        # Same geometry in every asset/scene cell; no score-dependent filtering.
        slots = np.column_stack((np.full(3, -.14-.015*(eid//8)), [.015, .18, .345]))
        reference = np.array([-.335, -.04 if (eid//2)%2 == 0 else .40])
        assignment = np.roll(np.arange(3), eid//3)
        if self.KIND == 'pick_distance':
            # Settled pear/orange COMs can shift in x. Put the landmark closer
            # to the candidate row so nearest/farthest isn't an x/y tradeoff.
            # Fixed for ALL distance cells, not a per-failure retry or filter.
            reference = np.array([-.28, -.085 if (eid//2)%2 == 0 else .48])
            near_slot = 0 if reference[1] < 0 else 2
            selected_slot = near_slot if eid%2 == 0 else 2-near_slot
            assignment = np.roll(np.arange(3), (eid//2)%3-selected_slot)
        quats = [euler2quat(np.pi/2, 0, (eid//3)%2*np.pi) if 'can' in mid
                 else np.array([1., 0., 0., 0.]) for mid in self._instance_model_ids]
        return dict(episode_id=eid, appearance_id=(eid+eid//4)%4,
                    target_ordinal=eid%3+1, distance_relation='closest' if eid%2 == 0 else 'farthest',
                    init_xys=np.vstack([slots[assignment], reference]), init_rot_quats=np.asarray(quats))

    def _initialize_task(self):
        _IncrementalGoogleTabletopEnv._initialize_task(self)
        self._apply_candidate_presentation()
        self.update_render()
        projection = {i: self._camera_projection(a) for i, a in enumerate(self.episode_objs)}
        order = sorted(range(3), key=lambda i: projection[i][0])
        if min(np.diff([projection[i][0] for i in order])) < self.MIN_IMAGE_GAP:
            raise RuntimeError('Visually ambiguous candidate layout')
        config = self._active_episode_config
        rank = config['target_ordinal']
        chosen = order[rank-1]
        distances = {i: float(np.linalg.norm(self._actor_com_pose(self.episode_objs[i]).p[:2]-
                                           self._actor_com_pose(self.episode_objs[3]).p[:2])) for i in range(3)}
        if self.KIND == 'pick_distance':
            ordered = sorted(range(3), key=distances.get)
            near = config['distance_relation'] == 'closest'
            gap = distances[ordered[1]]-distances[ordered[0]] if near else distances[ordered[-1]]-distances[ordered[-2]]
            if gap < self.MIN_DISTANCE_GAP:
                raise RuntimeError(f'Ambiguous distance relation: episode={config["episode_id"]}, '
                                   f'distances={distances}, positions={[a.pose.p.tolist() for a in self.episode_objs]}')
            chosen = ordered[0] if near else ordered[-1]
            phrase = 'closest to' if near else 'farthest from'
            self._instruction = f'Among the three {self._candidate_noun}, pick up the one {phrase} the {self._reference_noun}.'
        elif self.KIND == 'pick_ordinal':
            self._instruction = f'Among the three {self._candidate_noun}, pick up the {ORDINALS[rank-1]} one from left to right.'
        else:
            self._instruction = f'Move the {self._reference_noun} near the {ORDINALS[rank-1]} of the three {self._candidate_noun}, counting from left to right.'
        move = self.KIND.startswith('move')
        source, target = (3, chosen) if move else (chosen, 3)
        self._bind_roles(source_index=source, target_index=target,
                         destination_candidate_indices=(0, 1, 2) if move else (),
                         reference_indices=tuple(i for i in range(4) if i != source))
        self._ood_metadata = dict(asset_set=self.asset_set, scene_variant=self.scene_variant,
                                  reference_asset=self.reference_asset,
                                  task_kind=self.KIND, episode_id=config['episode_id'],
                                  source_actor_index=source, target_actor_index=target,
                                  ordinal=order.index(chosen)+1, appearance_id=config['appearance_id'],
                                  instruction=self._instruction, model_ids=list(self._instance_model_ids),
                                  candidate_style=self.candidate_style, translation_x=self.translation_x,
                                  requested_material_colors=self._candidate_color_names,
                                  distances_to_reference=distances, camera_projection=projection,
                                  split_status='development_not_verified_training_disjoint')
