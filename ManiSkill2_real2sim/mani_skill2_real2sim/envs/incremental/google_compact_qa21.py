"""Compact Google spatial tasks aligned with docs/demands.md, opt-in only.

Question generation uses settled initial geometry. Hidden role metadata is for
auditing only; policy inputs remain RGB plus English instruction, never an answer.
"""
import json
import numpy as np
from transforms3d.euler import euler2quat
from mani_skill2_real2sim.utils.registration import register_env
from .google_diversity import GoogleDiversity, ASSET_ROOT, SCENES, REFERENCE_ASSETS
from .google_spatial_reasoning import _IncrementalGoogleTabletopEnv, GOOGLE_POLICY_CAMERA

MODES = ('pick_distance_rank', 'pick_metric', 'move_metric', 'pick_direction_metric',
         'pick_viewpoint', 'move_compass', 'pick_camera_orbit')
COMPLEX_MODES = ('pick_viewpoint', 'move_compass', 'pick_camera_orbit')
ORDINALS = ('first', 'second', 'third')


def normalized(v):
    v = np.asarray(v, dtype=float)
    if np.linalg.norm(v) < 1e-6:
        raise ValueError('Reference direction is undefined')
    return v / np.linalg.norm(v)


def facing_right(forward):
    """Standing upright on a z-up table: person's right is clockwise of forward."""
    n = normalized(forward)
    return np.array([n[1], -n[0]])


def orbit_right(camera_right, camera_away, turn):
    """Orbit to current camera-left/right by 90 degrees, still facing the origin.

    For camera at (0,-1), looking +y, a left orbit ends at (-1,0),
    looking +x; the imagined image-right direction is -y, not +y.
    """
    right, away = normalized(camera_right), normalized(camera_away)
    if abs(np.dot(right, away)) > 1e-5 or turn not in ('left', 'right'):
        raise ValueError('Invalid camera basis or turn')
    return -away if turn == 'left' else away


def camera_orbit_axis(extrinsic, origin, turn):
    # Orbit is centered on the sponge, which need not be at the optical axis.
    # Using the old camera optical-forward here would rotate around the wrong
    # point. Recover the actual camera center from the world-to-camera matrix.
    camera_xy = np.linalg.inv(np.asarray(extrinsic))[:2, 3]
    toward_origin = normalized(np.asarray(origin) - camera_xy)
    return orbit_right(facing_right(toward_origin), toward_origin, turn), camera_xy


def metric_label(distances, chosen):
    distances = np.asarray(distances)
    cm = int(np.floor(distances[chosen] * 100 + .5))
    errors = np.abs(distances - cm / 100)
    # about N cm means within 1 cm; all competitors are at least 4 cm away
    # from that number, so the numeric label actually disambiguates.
    if errors[chosen] > .01 or any(errors[i] < .04 for i in range(3) if i != chosen):
        raise RuntimeError(f'Centimetre label ambiguous: {cm=}, {distances=}')
    return cm


def axis_order(xy, origin, axis, min_gap=.025):
    values = (np.asarray(xy) - origin) @ normalized(axis)
    order = np.argsort(values).tolist()
    if min(np.diff(values[order])) < min_gap:
        raise RuntimeError(f'Imagined-axis ordering ambiguous: {values}')
    return order, values.tolist()


@register_env('IncrementalGoogleCompactQA21-v1', max_episode_steps=80)
class GoogleCompactQA21(GoogleDiversity):
    def __init__(self, reference_mode='pick_metric', scene_variant='sim_background_1',
                 layout_variant='original', instruction_style='original', reference_asset='sponge',
                 candidate_style='textured', translation_x=0., **kwargs):
        if reference_mode not in MODES or scene_variant not in SCENES:
            raise ValueError((reference_mode, scene_variant))
        self.reference_mode, self.scene_variant = reference_mode, scene_variant
        self._configure_presentation(candidate_style, translation_x)
        if layout_variant not in ('original', 'reachable', 'inline') or instruction_style not in ('original', 'concise', 'units', 'question'):
            raise ValueError((layout_variant, instruction_style))
        if reference_asset not in ('sponge', 'pepsi') or (reference_mode in COMPLEX_MODES and reference_asset != 'sponge'):
            raise ValueError('Only metric tasks support the alternate landmark')
        if layout_variant == 'inline' and reference_mode in COMPLEX_MODES:
            raise ValueError('Inline layout is a metric-only calibration')
        self.layout_variant, self.instruction_style = layout_variant, instruction_style
        self.KIND = 'move_ordinal' if reference_mode.startswith('move') else 'pick_ordinal'
        self.reference_asset, self._reference_noun = REFERENCE_ASSETS[reference_asset]
        self.asset_set = 'pear_'+reference_asset
        self._candidate_noun = 'pears'
        self.candidate_count, self._candidate_indices = 3, (0, 1, 2)
        self._instruction, self._ood_metadata = '', {}
        self.OVERLAY_FILENAME = ('google_move_near_real_eval_1.png' if self.KIND.startswith('move')
                                 else 'google_coke_can_real_eval_1.png')
        models = ('custom_pear',) * 3 + (self.reference_asset,)
        if reference_mode in COMPLEX_MODES:
            models += ('baked_opened_pepsi_can_v2',)
        _IncrementalGoogleTabletopEnv.__init__(
            self, instance_model_ids=models,
            instance_names=tuple(f'compact_actor_{i}' for i in range(len(models))),
            model_db_override=json.loads((ASSET_ROOT/'model_metadata.json').read_text()), **kwargs)

    def episode_config(self, episode_id):
        config = super().episode_config(episode_id)
        eid = int(episode_id)
        if self.reference_mode in COMPLEX_MODES:
            # Stagger depth as well as lateral position so a 90-degree imagined
            # camera change does not make all three candidates tied in depth.
            slots = np.array([[-.12, .02], [-.23, .18], [-.34, .34]])
            slots[:, 0] -= .005*(eid//8)
            assignment = np.roll(np.arange(3), eid//3)
            config['init_xys'] = np.vstack([slots[assignment], [-.20, .48], [-.38, -.035]])
            config['init_rot_quats'] = np.vstack([np.tile([1., 0., 0., 0.], (4, 1)),
                                                  euler2quat(np.pi/2, 0, (eid//3)%2*np.pi)])
        else:
            # All numeric/rank modes use the same geometry, including Move.
            config['init_xys'][3] = [-.28, -.085 if (eid//2)%2 == 0 else .48]
        if getattr(self, 'layout_variant', 'original') == 'reachable':
            assignment = np.roll(np.arange(3), eid//3)
            if self.reference_mode in COMPLEX_MODES:
                slots = np.array([[-.16, .04], [-.23, .18], [-.30, .32]])
                slots[:, 0] -= .005*(eid//8)
                config['init_xys'] = np.vstack([slots[assignment], [-.21, .46], [-.38, -.025]])
            else:
                slots = np.column_stack((np.full(3, -.14-.005*(eid//8)), [.055, .185, .315]))
                reference = [-.18, -.005 if (eid//2)%2 == 0 else .46]
                config['init_xys'] = np.vstack([slots[assignment], reference])
        if getattr(self, 'layout_variant', 'original') == 'inline':
            # Keep three alternatives and balanced target ordinals. Collinear
            # centers reduce the depth/lateral tradeoff in metric estimation.
            slots = np.column_stack((np.full(3, -.14-.005*(eid//8)), [.005, .14, .275]))
            assignment = np.roll(np.arange(3), eid//3)
            reference = [-.15-.005*(eid//8), -.07 if (eid//2)%2 == 0 else .46]
            config['init_xys'] = np.vstack([slots[assignment], reference])
        return config

    def _initialize_task(self):
        # Reuse object setup, not the older task's language or target resolver.
        _IncrementalGoogleTabletopEnv._initialize_task(self)
        self._apply_candidate_presentation()
        self.update_render()
        eid = self._active_episode_config['episode_id']
        mode = self.reference_mode
        xy = np.asarray([self._actor_com_pose(a).p[:2] for a in self.episode_objs])
        projections = {i: self._camera_projection(a) for i, a in enumerate(self.episode_objs)}
        image_order = sorted(range(3), key=lambda i: projections[i][0])
        if min(np.diff([projections[i][0] for i in image_order])) < 18:
            raise RuntimeError('Candidates overlap in image ordering')
        distances = np.linalg.norm(xy[:3]-xy[3], axis=1)
        rank = eid%3 + 1
        selected = image_order[rank-1]
        audit = dict(candidate_count=3, reference_mode=mode,
                     requires_complex_reasoning=mode in COMPLEX_MODES)
        if mode == 'pick_distance_rank':
            order = np.argsort(distances).tolist()
            if min(np.diff(distances[order])) < .025:
                raise RuntimeError('Distance ranks ambiguous')
            selected = order[rank-1]
            instruction = f'Among the three pears, pick up the {ORDINALS[rank-1]} closest to the sponge.'
            audit.update(requested_rank=rank, relation_order=order)
        elif mode in ('pick_metric', 'move_metric', 'pick_direction_metric'):
            cm = metric_label(distances, selected)
            description = f'the pear whose center is about {cm} cm from the sponge\'s center across the tabletop'
            if mode == 'pick_direction_metric':
                offsets = np.array([projections[i][0]-projections[3][0] for i in range(3)])
                side = -1 if offsets[selected] < 0 else 1
                direction_matches = np.flatnonzero(offsets * side > 18).tolist()
                if len(direction_matches) < 2 or selected not in direction_matches:
                    # Use camera depth when perspective puts the selected pear
                    # directly above the landmark in image-x. Never fall back
                    # to a relation that alone selects a unique object.
                    offsets = np.array([projections[i][2]-projections[3][2] for i in range(3)])
                    side = -1 if offsets[selected] < 0 else 1
                    direction_matches = np.flatnonzero(offsets * side > .025).tolist()
                    direction = 'in front of' if side < 0 else 'behind'
                else:
                    direction = 'to the left of' if side < 0 else 'to the right of'
                if len(direction_matches) < 2 or selected not in direction_matches:
                    raise RuntimeError(f'Direction cannot provide a nontrivial candidate set: {eid=}, {offsets=}')
                description = (f'the pear whose center is {direction} the sponge in the current view '
                               f'and about {cm} cm from its center across the tabletop')
                audit['direction_only_candidates'] = direction_matches
            instruction = ('At the start of this task, identify '+description+'. Move the sponge near that pear.'
                           if mode == 'move_metric' else 'Pick up '+description+'.')
            audit.update(requested_cm=cm, metric_tolerance_cm=1,
                         without_distance_candidates=3, with_distance_candidates=[selected])
        elif mode == 'pick_viewpoint':
            right = facing_right(xy[4]-xy[3])
            order, values = axis_order(xy[:3], xy[3], right)
            selected = order[rank-1]
            instruction = ('Imagine standing at the sponge and facing the Pepsi can. '
                           f'From that viewpoint, pick up the {ORDINALS[rank-1]} pear from left to right among the three pears.')
            audit.update(requested_rank=rank, relation_order=order, imagined_right=right.tolist(), axis_values=values)
        elif mode == 'move_compass':
            east = facing_right(xy[4]-xy[3])
            order, values = axis_order(xy[:3], xy[3], east)
            direction = 'east' if eid%2 == 0 else 'west'
            selected = order[-1] if direction == 'east' else order[0]
            instruction = ('Treat the direction from the sponge to the Pepsi can as north. '
                           f'Move the sponge near the pear farthest {direction} among the three pears in that compass frame.')
            audit.update(compass_direction=direction, relation_order=order, east_axis=east.tolist(), axis_values=values)
        else:
            extrinsic = np.asarray(self.get_camera_params()[GOOGLE_POLICY_CAMERA]['extrinsic_cv'])
            turn = 'left' if (eid//3)%2 == 0 else 'right'
            virtual_right, camera_xy = camera_orbit_axis(extrinsic, xy[3], turn)
            order, values = axis_order(xy[:3], xy[3], virtual_right)
            selected = order[rank-1]
            instruction = (f'Imagine moving the camera 90 degrees around the sponge toward the camera\'s current {turn}, '
                           'while keeping it pointed at the sponge. '
                           f'In that imagined view, pick up the {ORDINALS[rank-1]} pear from left to right among the three pears.')
            audit.update(requested_rank=rank, camera_orbit=turn, relation_order=order,
                         imagined_right=virtual_right.tolist(), axis_values=values,
                         initial_camera_xy=camera_xy.tolist(), orbit_center_xy=xy[3].tolist(),
                         actual_camera_moved=False)
        move = mode.startswith('move')
        if self.instruction_style in ('concise', 'units', 'question'):
            if mode in ('pick_metric', 'move_metric'):
                phrase = f'the pear about {cm} cm from the sponge'
                instruction = (f'Move the sponge next to the pear initially about {cm} cm away from it.' if move
                               else f'Pick up {phrase}.')
            elif mode == 'pick_direction_metric':
                instruction = f'Pick up the pear {direction} the sponge and about {cm} cm away from it.'
            elif mode == 'pick_camera_orbit':
                position = ('leftmost', 'middle', 'rightmost')[rank-1]
                instruction = (f'Imagine the camera orbiting 90 degrees to the {turn} around the sponge, '
                               f'still looking at it. Pick up the {position} pear in that new view.')
        if self.instruction_style == 'units':
            instruction = instruction.replace(' cm ', ' centimeters ')
        if self.instruction_style == 'question' and mode in ('pick_metric', 'move_metric', 'pick_direction_metric'):
            condition = f'about {cm} centimeters from the sponge'
            if mode == 'pick_direction_metric':
                condition = f'{direction} the sponge and {condition}'
            instruction = (f'Which of the three pears is {condition} at the start? '
                           + ('Move the sponge near that pear.' if move else 'Pick up that pear.'))
        if self._reference_noun != 'sponge':
            instruction = instruction.replace('sponge', self._reference_noun)
        source, target = (3, selected) if move else (selected, 3)
        self._bind_roles(source_index=source, target_index=target,
                         destination_candidate_indices=(0, 1, 2) if move else (),
                         reference_indices=tuple(i for i in range(len(xy)) if i != source))
        self._instruction = instruction
        self._ood_metadata = dict(audit, instruction=instruction, asset_set=self.asset_set,
                                  scene_variant=self.scene_variant, task_kind=mode, episode_id=eid,
                                  source_actor_index=source, target_actor_index=target,
                                  resolved_candidate_index=selected, ordinal=image_order.index(selected)+1,
                                  appearance_id=self._active_episode_config['appearance_id'],
                                  model_ids=list(self._instance_model_ids), distances_to_reference=distances.tolist(),
                                  layout_variant=self.layout_variant, instruction_style=self.instruction_style,
                                  reference_asset=self.reference_asset,
                                  candidate_style=self.candidate_style, translation_x=self.translation_x,
                                  requested_material_colors=self._candidate_color_names,
                                  split_status='development_selected_not_held_out')
