"""Measured flat-ground collection DR and physical command memory.

Context122: friction1, zero29, torso COM3, Kp ratios29, Kd ratios29,
physics-substep lag1, previous issued physical position target29, fresh-delay1.
Only the first three blocks reproduce historical xi33. No terrain is encoded.
"""
import numpy as np
import torch
from holomotion.src.algo.mbrl.collection.physics_context import MeasuredPhysicsContext33
from holomotion.src.models.world_model.context import CONTEXT_DIM


def measured_mass_names(runtime):
    return tuple(getattr(runtime.domain_randomization, 'measured_mass_body_names', ()))

class MeasuredCollectionContext:
    dimension = CONTEXT_DIM
    def __init__(self, runtime):
        self.runtime = rt = runtime
        self.mass_names = measured_mass_names(rt)
        self.mass_ids = getattr(rt.domain_randomization, 'measured_mass_body_ids', None)
        self.dimension = CONTEXT_DIM + len(self.mass_names)
        if int(rt.sim.mj_model.nhfield):
            raise ValueError('Collection adaptation currently supports plane terrain only')
        if rt.delay.history.shape[0] - 1 >= rt.decimation:
            raise ValueError('Physical command context requires max delay shorter than one policy step')
        self.base = MeasuredPhysicsContext33(rt)
        joint_ids = torch.as_tensor(rt.robot.indexing.joint_ids).detach().cpu().numpy()[torch.as_tensor(rt.adapter.joint_ids).detach().cpu().numpy()]
        trnid = np.asarray(rt.sim.mj_model.actuator_trnid)[:, 0]
        ordered = []
        for joint in joint_ids:
            matches = np.flatnonzero(trnid == joint)
            if len(matches) != 1:
                raise ValueError('Collection context requires exactly one actuator per policy joint')
            ordered.append(int(matches[0]))
        self.ids = torch.tensor(ordered, device=rt.default.device)
        self.kp_base = torch.as_tensor(rt.sim.get_default_field('actuator_gainprm'),device=rt.default.device)[self.ids,0]
        self.kd_base = torch.as_tensor(rt.sim.get_default_field('actuator_biasprm'),device=rt.default.device)[self.ids,2]
        if (self.kp_base == 0).any() or (self.kd_base == 0).any():
            raise ValueError('Every policy joint needs nonzero nominal Kp and Kd')
    def __call__(self):
        rt = self.runtime
        kp = self.base._worlds(rt.sim.model.actuator_gainprm,2)[:,self.ids,0] / self.kp_base
        kd = self.base._worlds(rt.sim.model.actuator_biasprm,2)[:,self.ids,2] / self.kd_base
        delay = rt.delay
        previous = delay.history[delay.cursor,:, :,0]
        # Reset queues are lazily filled by the first new command; stale slots
        # must neither enter model inputs nor appear as actuator memory.
        previous = torch.where(delay.fresh[:,None], rt.default, previous)
        values = (self.base(), kp, kd, delay.lags[:,None].to(kp), previous,
                  delay.fresh[:,None].to(kp))
        if self.mass_ids is not None:
            mass = self.base._worlds(rt.sim.model.body_mass, 1)[:, self.mass_ids]
            values += (mass,)
        return torch.cat(values, -1)
    def receipt(self):
        value = self()
        if value.shape != (self.runtime.num_envs, self.dimension) or not torch.isfinite(value).all():
            raise ValueError('Incomplete or nonfinite collection physics context')
        result = dict(schema='measured_collection_context122_v1',dimension=self.dimension,
            fields=['effective sliding friction','29 default offsets','torso COM xyz',
                    '29 measured Kp ratios','29 measured Kd ratios','physics-substep lag',
                    '29 previous physical position targets','fresh delay queue flag'],
            joint_order='Actor contract / HoloMotion policy order',terrain='plane',
            randomization_added_by_adapter=False,
            imagined_command_memory='advanced from imagined clipped action, never real future actions')
        if self.mass_names:
            mass = value[:, CONTEXT_DIM:]
            if (mass <= 0).any() or (mass.amax(0) <= mass.amin(0)).any():
                raise ValueError('Each robot body must have positive randomized mass')
            result.update(schema='measured_collection_context_body_mass_v1',
                          mass_body_names=list(self.mass_names),
                          observed_min_mass_kg=mass.amin(0).cpu().tolist(),
                          observed_max_mass_kg=mass.amax(0).cpu().tolist())
            result['fields'].append('measured robot body masses in kg')
        return result



def collection_replay_transition(post, snapshot, terminal_ids, push_ids, timeout, boundary):
    """Use the transition BEFORE external kicks and cut the subsequent sequence.

    A kick is a dynamics discontinuity, not an episode failure. Its pre-kick
    physics step remains a valid one-step training target.
    """
    if snapshot is None or snapshot.shape != post.shape:
        raise RuntimeError('Collection DR requires a primary pre-reset/pre-push State71 snapshot')
    cut = timeout.clone() | boundary
    cut[push_ids] = True
    return snapshot.clone(), cut
