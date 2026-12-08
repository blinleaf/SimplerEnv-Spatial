"""Opt-in object-count OOD candidates; unchanged Google rendering/control plumbing.

OOD means a proposed count/composition split, not verified absence from training.
Each task has exactly 24 predetermined episodes. No score-dependent filtering.
"""
from collections import OrderedDict
import numpy as np
from transforms3d.euler import euler2quat
from mani_skill2_real2sim.utils.registration import register_env
from .google_spatial_reasoning import _IncrementalGoogleTabletopEnv, CAN_MODEL_ID, APPLE_MODEL_ID

ORDINALS = ('first', 'second', 'third', 'fourth')


class _CountOOD(_IncrementalGoogleTabletopEnv):
    KIND = 'pick_can_ordinal'
    NUM_EPISODES = 24
    MIN_IMAGE_GAP = 18.0
    MIN_DISTANCE_GAP = .025

    def __init__(self, candidate_count=3, **kwargs):
        self.candidate_count = int(candidate_count)
        if self.candidate_count not in (3,4):
            raise ValueError('Object-count track supports exactly 3 or 4 candidates')
        n = self.candidate_count
        apple_candidates = self.KIND in ('pick_apple_ordinal', 'move_can_to_apple_ordinal')
        candidate_model = APPLE_MODEL_ID if apple_candidates else CAN_MODEL_ID
        reference_model = CAN_MODEL_ID if apple_candidates else APPLE_MODEL_ID
        self._candidate_indices = tuple(range(n))
        self._instruction = ''
        self._ood_metadata = {}
        self.OVERLAY_FILENAME = ('google_move_near_real_eval_1.png' if self.KIND.startswith('move')
                                 else 'google_coke_can_real_eval_1.png')
        super().__init__(instance_model_ids=(candidate_model,)*n+(reference_model,),
                         instance_names=tuple(f'ood_candidate_{i}' for i in range(n))+('ood_reference',), **kwargs)

    def episode_config(self, episode_id):
        eid = int(episode_id)
        if not 0 <= eid < 24:
            raise ValueError(eid)
        n = self.candidate_count
        layout = eid//8
        # Candidates lie in a visually separable row; actor order rotates independently.
        slots = np.column_stack((np.full(n, -.14-.015*layout), np.linspace(.015,.345,n)))
        assignment = np.roll(np.arange(n), eid//n)
        reference = np.array([-.335, -.04 if (eid//2)%2 == 0 else .40])
        if self.KIND == 'pick_can_distance':
            nearest_slot=0 if reference[1]<0 else n-1
            selected_slot=nearest_slot if eid%2==0 else n-1-nearest_slot
            # Every actor is selected equally often for closest AND farthest.
            selected_actor=(eid//2)%n
            assignment=np.roll(np.arange(n),selected_actor-selected_slot)
        can_quat = euler2quat(np.pi/2, 0, (eid//n)%2*np.pi)
        quats = [can_quat if mid == CAN_MODEL_ID else np.array([1.,0.,0.,0.]) for mid in self._instance_model_ids]
        return dict(episode_id=eid, appearance_id=(eid+eid//4)%4, layout_id=layout,
                    target_ordinal=eid%n+1, distance_relation='closest' if eid%2 == 0 else 'farthest',
                    actor_to_slot=assignment.tolist(), init_xys=np.vstack([slots[assignment],reference]),
                    init_rot_quats=np.asarray(quats))

    def reset(self, seed=None, options=None):
        options = {} if options is None else options.copy()
        self.set_episode_rng(seed)
        eid=int(options.get('obj_init_options',{}).get('episode_id',self._episode_rng.randint(24)))
        config=self.episode_config(eid)
        obs,info=self._reset_from_config(self._episode_seed,options,config)
        info.update(self._ood_metadata)
        return obs,info

    def _initialize_episode_stats(self):
        self._target_grasp_streak=0
        self._target_lift_frames=0
        self._wrong_grasp_streaks={}
        self._wrong_object_violation=False
        self.episode_stats=OrderedDict(success=False)

    def _initialize_task(self):
        super()._initialize_task()
        self.update_render()
        n=self.candidate_count
        projection={i:self._camera_projection(a) for i,a in enumerate(self.episode_objs)}
        order=sorted(range(n),key=lambda i:projection[i][0])
        if min(np.diff([projection[i][0] for i in order])) < self.MIN_IMAGE_GAP:
            raise RuntimeError('OOD ordinal candidates are visually ambiguous')
        config=self._active_episode_config
        rank=config['target_ordinal']
        chosen=order[rank-1]
        distances={i:float(np.linalg.norm(self._actor_com_pose(self.episode_objs[i]).p[:2]-
                                         self._actor_com_pose(self.episode_objs[n]).p[:2])) for i in range(n)}
        if self.KIND == 'pick_can_distance':
            ordered=sorted(range(n),key=distances.get)
            closest=config['distance_relation']=='closest'
            margin=(distances[ordered[1]]-distances[ordered[0]] if closest else
                    distances[ordered[-1]]-distances[ordered[-2]])
            if margin < self.MIN_DISTANCE_GAP:
                raise RuntimeError(f'OOD distance ambiguity: {distances}')
            chosen=ordered[0] if closest else ordered[-1]
            phrase='closest to' if closest else 'farthest from'
            self._instruction=f'Pick up the Coke can {phrase} the apple among the {n} Coke cans.'
        elif self.KIND == 'pick_can_ordinal':
            self._instruction=f'Pick up the {ORDINALS[rank-1]} Coke can from left to right among the {n} Coke cans.'
        elif self.KIND == 'pick_apple_ordinal':
            self._instruction=f'Pick up the {ORDINALS[rank-1]} apple from left to right among the {n} apples.'
        else:
            self._instruction=f'Move the Coke can near the {ORDINALS[rank-1]} apple from left to right among the {n} apples.'
        move=self.KIND.startswith('move')
        source,target=(n,chosen) if move else (chosen,n)
        self._bind_roles(source_index=source,target_index=target,
                         destination_candidate_indices=tuple(range(n)) if move else (),
                         reference_indices=tuple(i for i in range(n+1) if i != source))
        self._ood_metadata=dict(ood_axis='candidate_count',ood_status='candidate_training_audit_pending',
                               candidate_count=n,task_kind=self.KIND,episode_id=config['episode_id'],
                               source_actor_index=source,target_actor_index=target,
                               ordinal=order.index(chosen)+1,relation=config['distance_relation'],
                               camera_projection=projection,distances_to_reference=distances,
                               instruction=self._instruction,appearance_id=config['appearance_id'])

    def get_language_instruction(self, **kwargs):
        return self._instruction

    def evaluate(self, **kwargs):
        if self.KIND.startswith('move'):
            # Existing predicate already checks all destination candidates/references.
            return self._evaluate_spatial_move()
        source=self.episode_source_obj
        grasped=bool(self.agent.check_grasp(source,max_angle=80))
        self._target_grasp_streak=self._target_grasp_streak+1 if grasped else 0
        height=float(source.pose.p[2]-self.episode_obj_xyzs_after_settle[self._source_actor_index][2])
        lifted=self._target_grasp_streak>=5 and height>.02 and not self._non_robot_contact_ids(source)
        self._target_lift_frames+=int(lifted)
        # Generalize the two-candidate predicate to EVERY non-target, not just one distractor.
        wrong=[]
        for i,actor in enumerate(self.episode_objs):
            if i==self._source_actor_index:
                continue
            held=bool(self.agent.check_grasp(actor,max_angle=80))
            self._wrong_grasp_streaks[i]=self._wrong_grasp_streaks.get(i,0)+1 if held else 0
            delta=actor.pose.p-self.episode_obj_xyzs_after_settle[i]
            if self._wrong_grasp_streaks[i]>=3 or delta[2]>.02 or np.linalg.norm(delta[:2])>.04:
                wrong.append(i)
        self._wrong_object_violation |= bool(wrong)
        success=bool(self._target_lift_frames>=5 and not self._wrong_object_violation)
        self.episode_stats.update(target_grasped=grasped,target_lifted=bool(lifted),
                                 target_lift_frames=self._target_lift_frames,
                                 wrong_actor_indices_now=wrong,wrong_object_violation=self._wrong_object_violation,
                                 success=success)
        return dict(self.episode_stats,episode_stats=self.episode_stats)


@register_env('IncrementalGoogleOODPickCanOrdinal-v1',max_episode_steps=80)
class OODPickCanOrdinal(_CountOOD):
    KIND='pick_can_ordinal'


@register_env('IncrementalGoogleOODPickCanDistance-v1',max_episode_steps=80)
class OODPickCanDistance(_CountOOD):
    KIND='pick_can_distance'


@register_env('IncrementalGoogleOODPickAppleOrdinal-v1',max_episode_steps=80)
class OODPickAppleOrdinal(_CountOOD):
    KIND='pick_apple_ordinal'


@register_env('IncrementalGoogleOODMoveCanToAppleOrdinal-v1',max_episode_steps=80)
class OODMoveCanToAppleOrdinal(_CountOOD):
    KIND='move_can_to_apple_ordinal'
