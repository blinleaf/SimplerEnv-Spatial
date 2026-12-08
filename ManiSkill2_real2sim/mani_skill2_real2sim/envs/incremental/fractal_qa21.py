"""QA-2.1-style source grounding on paired Google Robot scenes.

All language variants share geometry, object roles and success predicates.
Direct-name controls reveal the requested source name, never hidden state.
No training annotations or future frames enter policy observations.
"""
from collections import OrderedDict

import numpy as np

from mani_skill2_real2sim.utils.registration import register_env
from .google_spatial_reasoning import (
    _SpatialPickTask, _SpatialMoveTask, PickDistanceCan,
    CAN_MODEL_ID, APPLE_MODEL_ID, GOOGLE_POLICY_CAMERA,
)


MODES = ('direct', 'relative', 'ordinal', 'comparison', 'metric',
         'direction_metric', 'camera_rotation')


def resolve_description(mode, source, projections, distances, episode_id):
    """Generate a uniquely grounded description from initial scene geometry."""
    names = ('red Coke can', 'green 7up can')
    wrong = 1-source
    if mode == 'direct':
        return 'the '+names[source]
    if mode == 'ordinal':
        reverse = (episode_id//4)%2 == 1
        order = sorted((0,1), key=lambda i:projections[i][0], reverse=reverse)
        ordinal = ('first','second')[order.index(source)]
        direction = 'right to left' if reverse else 'left to right'
        return f'the {ordinal} can from {direction} among the red Coke can and green 7up can'
    if mode == 'comparison':
        adjective = 'nearer to' if distances[source]<distances[wrong] else 'farther from'
        return f'the can {adjective} the apple among the red Coke can and green 7up can'
    cm = int(np.floor(distances[source]*100+.5))
    if mode == 'metric':
        if abs(distances[wrong]*100-cm)<4:
            raise RuntimeError('Metric description does not uniquely separate candidates')
        return f'the can whose center is about {cm} cm from the apple\'s center'
    # Relations refer to the current policy camera. Prefer left/right if the
    # apple lies between candidates; otherwise use camera depth front/behind.
    if mode in ('relative','direction_metric'):
        x = [projections[i][0]-projections[2][0] for i in (0,1)]
        depth = [projections[i][2]-projections[2][2] for i in (0,1)]
        if x[0]*x[1]<0 and min(abs(v) for v in x)>=18:
            direction = 'to the left of' if x[source]<0 else 'to the right of'
        elif depth[0]*depth[1]<0 and min(abs(v) for v in depth)>=.025:
            direction = 'in front of' if depth[source]<0 else 'behind'
        else:
            # Pairwise relations remain unambiguous even if both candidates
            # are on the same side of the apple. The reference is named.
            if abs(projections[source][0]-projections[wrong][0])<18:
                raise RuntimeError('Pairwise image relation is ambiguous')
            direction = 'to the left of' if projections[source][0]<projections[wrong][0] else 'to the right of'
            if mode == 'relative':
                return f'the can {direction} the {names[wrong]}'
            return f'the can {direction} the {names[wrong]} and about {cm} cm from the apple\'s center'
        if mode == 'relative':
            return f'the can {direction} the apple'
        return f'the can whose center is {direction} and about {cm} cm from the apple\'s center'
    raise ValueError(mode)


class _QA21SourceTask(_SpatialPickTask):
    NUM_EPISODES = 24
    ACTION = 'pick'
    # Keep the verified near/far geometry, but balance appearance within each
    # target/layout block rather than making target parity predict appearance.
    def __init__(self, reference_mode='relative', **kwargs):
        if reference_mode not in MODES:
            raise ValueError(reference_mode)
        self.reference_mode = reference_mode
        self._candidate_indices=(0,1)
        self._wrong_candidate_index=1
        self._source_actor_index=0
        self._initial_instruction='Pick the red Coke can.'
        self._qa21_metadata={}
        super().__init__(instance_model_ids=(CAN_MODEL_ID,'baked_opened_7up_can_v2',APPLE_MODEL_ID),
                         instance_names=('red_coke_can','green_7up_can','apple_reference'),**kwargs)

    @classmethod
    def episode_config(cls, episode_id):
        config=PickDistanceCan.episode_config(episode_id)
        # All four appearances occur in each eight-episode layout block.
        config['appearance_id']=(int(episode_id)//2)%4
        return config

    def _initialize_episode_stats(self):
        if self.ACTION=='pick':
            super()._initialize_episode_stats()
        else:
            _SpatialMoveTask._initialize_episode_stats(self)

    def _initialize_task(self):
        super()._initialize_task()
        self.update_render()
        projection={i:self._camera_projection(actor) for i,actor in enumerate(self.episode_objs)}
        xy=[self._actor_com_pose(actor).p[:2] for actor in self.episode_objs]
        distances={i:float(np.linalg.norm(xy[i]-xy[2])) for i in (0,1)}
        if abs(distances[0]-distances[1])<.08:
            raise RuntimeError(f'QA21 near/far margin too small: {distances}')
        order=sorted((0,1),key=distances.get)
        source=order[self._active_episode_id%2]
        wrong=1-source
        self._wrong_candidate_index=wrong
        self._bind_roles(source_index=source,target_index=2,
                         destination_candidate_indices=(2,),
                         reference_indices=(2,) if self.ACTION=='pick' else (2,wrong))
        if self.reference_mode=='camera_rotation':
            # Explicit counterfactual orbit of the tabletop viewing basis;
            # no physical camera or image rotation is applied to observations.
            extrinsic=np.asarray(self.get_camera_params()[GOOGLE_POLICY_CAMERA]['extrinsic_cv'])
            right=extrinsic[0,:2]; right=right/np.linalg.norm(right)
            away=np.array([-right[1],right[0]])
            if np.dot(away,extrinsic[2,:2])<0: away=-away
            turn='left' if (self._active_episode_id//4)%2==0 else 'right'
            virtual_right=away if turn=='left' else -away
            virtual_away=-right if turn=='left' else right
            differences={i:xy[i]-xy[2] for i in (0,1)}
            # Retain both horizontal axes so each candidate has a quadrant.
            def quadrant(i):
                d=differences[i]
                return ('front' if np.dot(d,virtual_away)<0 else 'behind')+'-'+('left' if np.dot(d,virtual_right)<0 else 'right')
            target_relation=quadrant(source)
            reference_name='apple'
            if quadrant(wrong)==target_relation:
                # Explicit pairwise reference rather than two candidates
                # sharing an ambiguous quadrant of the same reference.
                differences[source]=xy[source]-xy[wrong]
                target_relation=quadrant(source)
                reference_name=('red Coke can','green 7up can')[wrong]
            description=f'the can {target_relation} of the {reference_name}'
            prefix=f'Imagine the camera moves 90 degrees to the {turn} around the apple while facing the apple. '
        else:
            description=resolve_description(self.reference_mode,source,projection,distances,self._active_episode_id)
            prefix=''
        if self.ACTION=='pick':
            instruction=prefix+'Pick '+description+'.'
        else:
            instruction=prefix+'Move '+description+' near the apple.'
        self._initial_instruction=instruction
        self._qa21_metadata=dict(reference_mode=self.reference_mode,action=self.ACTION,
            episode_id=self._active_episode_id,source_actor_index=source,wrong_actor_index=wrong,
            source_name=('red Coke can','green 7up can')[source],instruction=instruction,
            initial_projection=projection,initial_distances_m=distances,
            appearance_id=self._active_episode_config['appearance_id'])

    def reset(self,seed=None,options=None):
        options={} if options is None else options.copy()
        self.set_episode_rng(seed)
        eid=int(options.get('obj_init_options',{}).get('episode_id',self._episode_rng.randint(24)))
        config=self.episode_config(eid)
        obs,info=self._reset_from_config(self._episode_seed,options,config)
        info.update(self._qa21_metadata)
        return obs,info

    def evaluate(self,**kwargs):
        if self.ACTION=='pick': return self._evaluate_spatial_pick()
        return self._evaluate_spatial_move()

    def get_language_instruction(self,**kwargs):
        return self._initial_instruction


@register_env('IncrementalFractalQA21Pick-v0',max_episode_steps=80)
class FractalQA21Pick(_QA21SourceTask):
    ACTION='pick'


@register_env('IncrementalFractalQA21Move-v0',max_episode_steps=80)
class FractalQA21Move(_QA21SourceTask):
    ACTION='move'
    OVERLAY_FILENAME='google_move_near_real_eval_1.png'
    _MOVE_LAYOUTS=(
        np.array([[-.13,.04],[-.09,.35],[-.38,.12]]),
        np.array([[-.13,.34],[-.09,.03],[-.38,.26]]),
        np.array([[-.10,.06],[-.06,.35],[-.36,.13]]),
    )

    @classmethod
    def episode_config(cls,episode_id):
        config=super().episode_config(episode_id)
        layout=cls._MOVE_LAYOUTS[config['layout_id']].copy()
        if config['swap_id']: layout[[0,1]]=layout[[1,0]]
        config['init_xys']=layout
        return config
