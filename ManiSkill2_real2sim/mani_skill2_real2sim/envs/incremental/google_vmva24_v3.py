"""Opt-in VM24/VA24 v3 options on top of v2 (upstream Pick pose, dual predicates).

Each option isolates one suspected reason why VM24 scores below VA24, although
upstream SIMPLER visual matching is normally the easier protocol. The defaults
reproduce v2 exactly; v1/v2 IDs are unchanged.

- ``vm_robot_appearance='simpler_sweep'``: VM24 cycles the four upstream visual
  matching robot URDFs (six episodes each), as upstream VM evaluation does. VA24
  keeps the default robot, as upstream VA scripts do.
- ``landmark_range='simpler_pick'``: landmark objects (the sponge / Pepsi
  references, including a moved reference) start inside the upstream Pick object
  range x in [-0.35, -0.12], y in [-0.02, 0.42], with a 5 mm margin for the
  per-episode perturbation. Candidates and VA distractors are not moved.
- ``candidate_model='baked_apple_v2'``: the three pear candidates use the upstream
  baked apple, a visual-matching asset, and instructions say apples. This is a
  diagnostic of third-party asset realism, not a replacement of the pear track.
  ``candidate_model='custom_lemon'`` likewise uses the lemon of the diversity track
  (instructions say lemons), for object-generalization variants.
- ``spatial_frame='robot'``: front/behind and camera turns follow the training annotation
  (``robot_frame_relations``). ``pick_direction_metric`` reads front/behind along the robot
  base x axis ("in front of" = farther from the robot) instead of camera depth, and
  ``pick_camera_orbit`` becomes "After the camera turns left/right by 90 degrees, pick up the
  leftmost/middle/rightmost pear" -- an in-place observer yaw as in the annotator, whose new
  right axis is the old forward axis for a left turn, instead of an imagined orbit around the
  sponge. The target pear is unchanged; only its position word is recomputed. Relations to the
  sponge/Pepsi landmarks are not unique for these staggered rows, so the ordering form is used.
  ``camera_turn_form='landmark'`` instead uses the annotation's own form, "... pick up the pear
  <relation> the sponge", on a dedicated unselected layout: the sponge in the middle and the three
  pears in a T around it (two diagonally in front and one behind, or mirrored), where every pear's
  turned relation is unique. 24 episodes balance both turns, both T orientations and all three
  target positions; layouts are not selected from model successes.

Targets are still resolved from settled geometry; tasks whose relation becomes
ambiguous raise at reset exactly as before.
"""
import re

import numpy as np

from transforms3d.euler import euler2quat

from mani_skill2_real2sim.utils.registration import register_env
from .google_vmva24_v2 import GoogleDiversityVMVA24V2, GoogleCompactQA21VMVA24V2
from . import robot_frame_relations as rf

APPEARANCES = ('fixed_default', 'simpler_sweep')
LANDMARK_RANGES = ('original', 'simpler_pick')
CANDIDATE_MODELS = ('custom_pear', 'baked_apple_v2', 'custom_lemon')
CANDIDATE_NOUNS = {'baked_apple_v2': ('apple', 'apples'), 'custom_lemon': ('lemon', 'lemons')}
SPATIAL_FRAMES = ('camera', 'robot')
CAMERA_TURN_FORMS = ('ordering', 'landmark')
# Landmark camera-turn layout: robot-frame (forward, left) offsets of the three settled pear
# centers of mass from the sponge's. Robot at world (0.35, 0.20) facing -x, so world = sponge -
# (forward, left). Dropped pears roll by a reproducible (-0.6, +7.1) cm relative to the sponge
# (std 3 mm over the 24 VM and VA layouts); spawn points are pre-compensated for it.
TURN_SPONGE_XY = np.array([-.235, .20])
PEAR_SETTLE_DRIFT = np.array([-.006, .071])
TURN_ARRANGEMENTS = {'front2': ((.09, .13), (.09, -.13), (-.10, 0.)),
                     'back2': ((-.09, .13), (-.09, -.13), (.10, 0.))}
TURN_PEPSI_XY = np.array([-.38, -.025])
PICK_RANGE_X, PICK_RANGE_Y = (-.345, -.125), (-.015, .415)
FIRST_LANDMARK = 3  # candidates are actors 0-2 in every diversity/compact layout


class _V3Options:
    def __init__(self, vm_robot_appearance='fixed_default', landmark_range='original',
                 candidate_model='custom_pear', spatial_frame='camera', camera_turn_form='ordering', **kwargs):
        if (vm_robot_appearance not in APPEARANCES or landmark_range not in LANDMARK_RANGES
                or candidate_model not in CANDIDATE_MODELS or spatial_frame not in SPATIAL_FRAMES
                or camera_turn_form not in CAMERA_TURN_FORMS):
            raise ValueError((vm_robot_appearance, landmark_range, candidate_model, spatial_frame, camera_turn_form))
        if camera_turn_form == 'landmark' and candidate_model != 'custom_pear':
            raise ValueError('The landmark camera-turn layout compensates the pear settle drift only')
        self.spatial_frame = spatial_frame
        self.camera_turn_form = camera_turn_form
        self.vm_robot_appearance = vm_robot_appearance
        self.landmark_range = landmark_range
        self.candidate_model = candidate_model
        self._protocol_slot = 0
        super().__init__(**kwargs)
        if candidate_model != 'custom_pear':
            # The constructor's first reset used pears; model ids are per-reset, so the
            # next reset reconfigures with the replacement candidates.
            def swap(ids):
                return tuple(candidate_model if m == 'custom_pear' else m for m in ids)
            self._instance_model_ids = swap(self._instance_model_ids)
            if hasattr(self, '_core_instance_models'):
                self._core_instance_models = swap(self._core_instance_models)
            self._candidate_noun = self._candidate_noun.replace('pears', CANDIDATE_NOUNS[candidate_model][1])

    def _landmark_turn(self):
        return (self.spatial_frame == 'robot' and self.camera_turn_form == 'landmark'
                and getattr(self, 'reference_mode', None) == 'pick_camera_orbit')

    def episode_config(self, episode_id):
        config = super().episode_config(episode_id)
        if self._landmark_turn():
            eid = int(episode_id)
            arrangement = 'front2' if (eid//6) % 2 == 0 else 'back2'
            target_slot = eid % 3
            assignment = np.roll(np.arange(3), eid//12 + eid % 3)  # actor i sits at slot assignment[i]
            slots = TURN_SPONGE_XY - np.asarray(TURN_ARRANGEMENTS[arrangement]) - PEAR_SETTLE_DRIFT
            sponge = TURN_SPONGE_XY + [-.005*(eid//8), 0.]
            config.update(camera_turn='left' if (eid//3) % 2 == 0 else 'right', arrangement=arrangement,
                          target_slot=target_slot, target_actor=int(np.flatnonzero(assignment == target_slot)[0]),
                          init_xys=np.vstack([slots[assignment] + [-.005*(eid//8), 0.], sponge, TURN_PEPSI_XY]),
                          init_rot_quats=np.vstack([np.tile([1., 0., 0., 0.], (4, 1)), euler2quat(np.pi/2, 0, (eid//3) % 2*np.pi)]))
        if self.landmark_range == 'simpler_pick':
            xys = np.array(config['init_xys'], dtype=float)
            xys[FIRST_LANDMARK:, 0] = np.clip(xys[FIRST_LANDMARK:, 0], *PICK_RANGE_X)
            xys[FIRST_LANDMARK:, 1] = np.clip(xys[FIRST_LANDMARK:, 1], *PICK_RANGE_Y)
            config['init_xys'] = xys
        return config

    def _reset_from_config(self, seed, options, config):
        self._protocol_slot = int(config['episode_id'])
        obs, info = super()._reset_from_config(seed, options, config)
        extra = dict(vm_robot_appearance=self.vm_robot_appearance, landmark_range=self.landmark_range,
                     candidate_model=self.candidate_model, spatial_frame=self.spatial_frame,
                     camera_turn_form=self.camera_turn_form, robot_urdf_version=self.urdf_version or 'default')
        if self.vm_robot_appearance == 'simpler_sweep' and self.visual_protocol == 'vm24':
            extra['fixed_robot_appearance'] = None
        self._ood_metadata.update(extra)
        info.update(extra)
        return obs, info

    def _additional_prepackaged_config_reset(self, options):
        if self.vm_robot_appearance == 'simpler_sweep' and self.visual_protocol == 'vm24':
            slot = self._protocol_slot
            self._active_episode_config['appearance_id'] = (slot + slot//4) % 4
        return super()._additional_prepackaged_config_reset(options)

    def _initialize_task(self):
        if self._landmark_turn():
            self._landmark_camera_turn()
            return
        super()._initialize_task()
        mode = getattr(self, 'reference_mode', None)
        if self.spatial_frame == 'robot' and mode == 'pick_direction_metric':
            self._robot_frame_depth_word()
        elif self.spatial_frame == 'robot' and mode == 'pick_camera_orbit':
            self._robot_frame_camera_turn()
        if self.candidate_model != 'custom_pear':
            singular, plural = CANDIDATE_NOUNS[self.candidate_model]
            self._instruction = self._instruction.replace('pears', plural).replace('pear', singular)
            self._ood_metadata['instruction'] = self._instruction

    def _set_instruction(self, instruction, **metadata):
        self._instruction = instruction
        self._ood_metadata.update(metadata, instruction=instruction, spatial_frame=self.spatial_frame)

    def _robot_frame_depth_word(self):
        old = re.search(r'\b(in front of|behind)\b', self._instruction)
        if old is None:
            return  # left/right already agrees with the robot frame
        source, sponge = self._source_actor_index, self.episode_objs[3]
        forward = {i: rf.base_delta(self, self.episode_objs[i], sponge)[0] for i in range(3)}
        side = 1 if forward[source] > 0 else -1
        matches = [i for i in range(3) if forward[i]*side > .025]
        if len(matches) < 2 or source not in matches:
            raise RuntimeError(f'Robot-frame direction cannot give a nontrivial candidate set: {forward}')
        word = 'in front of' if side > 0 else 'behind'
        self._set_instruction(self._instruction[:old.start()] + word + self._instruction[old.end():],
                              direction_only_candidates=matches, robot_frame_forward_offsets=forward)

    def _robot_frame_camera_turn(self):
        source, sponge = self._source_actor_index, self.episode_objs[3]
        turn = 'left' if (self._active_episode_config['episode_id']//3) % 2 == 0 else 'right'
        # In-place yaw: after a left turn the new right axis is the old forward (robot +x) axis.
        lateral = {i: rf.base_delta(self, self.episode_objs[i], sponge)[0]*(1 if turn == 'left' else -1) for i in range(3)}
        order = sorted(range(3), key=lateral.get)
        if min(lateral[b]-lateral[a] for a, b in zip(order, order[1:])) < .025:
            raise RuntimeError(f'Turned left-right order is ambiguous: {lateral}')
        position = ('leftmost', 'middle', 'rightmost')[order.index(source)]
        self._set_instruction(f'After the camera turns {turn} by 90 degrees, pick up the {position} pear.',
                              camera_turn=turn, turned_order=order, turned_lateral_m=lateral, actual_camera_moved=False)


    def _landmark_camera_turn(self):
        """Own object setup and roles; the compact orbit resolver is not used for this layout."""
        from .google_spatial_reasoning import _IncrementalGoogleTabletopEnv
        _IncrementalGoogleTabletopEnv._initialize_task(self)
        self._apply_candidate_presentation()
        self.update_render()
        config = self._active_episode_config
        source, sponge, turn = config['target_actor'], self.episode_objs[3], config['camera_turn']
        def relation(i):
            return rf.turned(rf.components(*rf.base_delta(self, self.episode_objs[i], sponge)), turn)
        target = relation(source)
        if not target or any(rf.satisfies(relation(i), target) for i in range(3) if i != source):
            raise RuntimeError(f'Camera-turn relation is not unique: {[relation(i) for i in range(3)]}')
        # Every non-target actor, VA distractors included, is protected as in _VMVA24.
        self._bind_roles(source_index=source, target_index=3, destination_candidate_indices=(),
                         reference_indices=tuple(i for i in range(len(self.episode_objs)) if i != source))
        projections = {i: self._camera_projection(a) for i, a in enumerate(self.episode_objs)}
        image_order = sorted(range(3), key=lambda i: projections[i][0])
        if min(np.diff([projections[i][0] for i in image_order])) < 18:
            raise RuntimeError('Candidates overlap in image ordering')
        xy = np.asarray([self._actor_com_pose(a).p[:2] for a in self.episode_objs])
        self._instruction = f'After the camera turns {turn} by 90 degrees, pick up the pear {rf.phrase(target)} the sponge.'
        self._ood_metadata = dict(
            candidate_count=3, reference_mode=self.reference_mode, instruction=self._instruction,
            asset_set=self.asset_set, scene_variant=self.scene_variant, task_kind=self.reference_mode, episode_id=config['episode_id'], source_actor_index=source, target_actor_index=3,
            resolved_candidate_index=source, ordinal=image_order.index(source)+1, appearance_id=config['appearance_id'],
            model_ids=list(self._instance_model_ids), distances_to_reference=np.linalg.norm(xy[:3]-xy[3], axis=1).tolist(),
            layout_variant='landmark_turn', instruction_style=self.instruction_style, reference_asset=self.reference_asset,
            candidate_style=self.candidate_style, translation_x=self.translation_x,
            requested_material_colors=self._candidate_color_names, spatial_frame=self.spatial_frame,
            camera_turn=turn, turned_relation=rf.code(target),
            turned_relations={i: rf.code(relation(i)) for i in range(3)},
            robot_frame_offsets={i: rf.base_delta(self, self.episode_objs[i], sponge) for i in range(3)}, arrangement=config['arrangement'],
            target_slot=config['target_slot'], relation_landmark='sponge', actual_camera_moved=False,
            requires_complex_reasoning=True, split_status='development_unselected_layout')

@register_env('IncrementalGoogleDiversityVMVA24-v3', max_episode_steps=80)
class GoogleDiversityVMVA24V3(_V3Options, GoogleDiversityVMVA24V2):
    pass


@register_env('IncrementalGoogleCompactQA21VMVA24-v3', max_episode_steps=80)
class GoogleCompactQA21VMVA24V3(_V3Options, GoogleCompactQA21VMVA24V2):
    pass
