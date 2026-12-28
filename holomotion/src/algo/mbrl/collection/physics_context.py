"""Measured physics context: friction (1), joint-default offsets (29), and torso COM offsets (3).

This is an input adapter, never a randomizer. Reference normalization lives in
heading_so3_dynamics.normalize_physics_context. Unsupported randomization
cannot be silently represented by a constant or an incomplete context.
"""
import torch

class MeasuredPhysicsContext33:
    dimension = 33
    def __init__(self, runtime):
        self.runtime=runtime
        self.num_envs=int(runtime.num_envs)
        names=list(runtime.robot.body_names)
        self.torso_id=int(runtime.robot.indexing.body_ids[names.index('torso_link')])
        plane_ids=[i for i,t in enumerate(runtime.sim.mj_model.geom_type) if int(t)==0]
        randomized = getattr(runtime, 'mbrl_collection_randomization', {})
        if randomized.get('heightfield'):
            plane_ids += [i for i,t in enumerate(runtime.sim.mj_model.geom_type) if int(t)==1]
        if not plane_ids or (not randomized.get('heightfield') and len(plane_ids)!=1):
            raise ValueError('Reference context requires one measured plane; terrain context is not encoded')
        self.plane_id=plane_ids[0]
        if runtime.default.shape!=(self.num_envs,29) or runtime.nominal_default.shape!=runtime.default.shape:
            raise ValueError('Context joint-default offsets must use the 29-action order')
        dr=getattr(runtime,'domain_randomization',None)
        applied=set(getattr(dr,'applied',())) if dr is not None else set()
        if applied-{'default_dof_pos_bias','rigid_body_com','rigid_body_material'}-set(randomized.get('encoded_events', ())) - set(randomized.get('unencoded_events', ())):
            raise ValueError('Randomization not covered by reference xi33: '+str(sorted(applied)))
        if 'rigid_body_material' in applied and not hasattr(runtime,'mbrl_friction'):
            raise ValueError('Per-geom material DR needs an explicit measured effective friction, not a plane-only guess')
        if 'rigid_body_com' in applied:
            selected=dr.config['rigid_body_com']['params']['body_names']
            if selected not in ('torso_link',['torso_link']):
                raise ValueError('Reference xi33 only carries torso COM randomization')
        self.applied=sorted(applied)
    def _worlds(self,value,unbatched_dimensions):
        value=torch.as_tensor(value,device=self.runtime.default.device,dtype=self.runtime.default.dtype)
        if value.ndim==unbatched_dimensions:value=value.unsqueeze(0)
        if value.shape[0]==1:return value.expand(self.num_envs,*value.shape[1:])
        if value.shape[0]!=self.num_envs:raise ValueError('Model field world count differs from collection')
        return value
    def __call__(self):
        rt=self.runtime
        friction=getattr(rt,'mbrl_friction',None)
        if friction is None:friction=self._worlds(rt.sim.model.geom_friction,2)[:,self.plane_id,0]
        friction=torch.as_tensor(friction,device=rt.default.device,dtype=rt.default.dtype).reshape(self.num_envs,1)
        offset=rt.default-rt.nominal_default
        com=self._worlds(rt.sim.model.body_ipos,2)[:,self.torso_id]
        base=self._worlds(rt.sim.get_default_field('body_ipos'),2)[:,self.torso_id]
        return torch.cat((friction,offset,com-base),-1)
    def receipt(self):
        return dict(schema='supermimic_measured_xi33_v1',dimension=33,
            fields=['plane/effective sliding friction','29 PD default-joint offsets','torso COM offset xyz'],
            normalization='(mu-.75)/.45; joint offsets/.01; torso COM offsets/.05',
            physical_randomization_applied=self.applied,randomization_added_by_adapter=False)


def bind_shared_foot_friction(runtime, *, allow_heightfield=False):
    """Read the actual plane/foot contact coefficient, including geom priority."""
    import numpy as np
    rt=runtime
    names=list(rt.robot.body_names)
    feet=("left_ankle_roll_link","right_ankle_roll_link")
    body_ids=[int(rt.robot.indexing.body_ids[names.index(name)]) for name in feet]
    model=rt.sim.mj_model
    collision=(np.asarray(model.geom_contype)!=0)|(np.asarray(model.geom_conaffinity)!=0)
    ground_types = (0, 1) if allow_heightfield else (0,)
    planes=np.where(np.isin(np.asarray(model.geom_type), ground_types)&collision)[0]
    foot_ids=np.where(np.isin(np.asarray(model.geom_bodyid),body_ids)&collision)[0]
    if not len(planes) or (not allow_heightfield and len(planes)!=1) or not len(foot_ids):
        raise ValueError("Shared friction requires one plane and both feet")
    priority=np.asarray(model.geom_priority)
    if not (priority[foot_ids]==priority[foot_ids[0]]).all():
        raise ValueError("Foot friction priorities differ")
    values=torch.as_tensor(rt.sim.model.geom_friction,device=rt.default.device,dtype=rt.default.dtype)
    if values.ndim==2:values=values.unsqueeze(0).expand(rt.num_envs,-1,-1)
    foot=values[:,foot_ids,0]
    if (foot.amax(-1)-foot.amin(-1)!=0).any():
        raise ValueError("Actual foot friction is not shared")
    ground=values[:,planes,0]
    if not (priority[planes]==priority[planes[0]]).all() or (ground-ground[:,:1]).abs().max()!=0:
        raise ValueError("Ground patches must share one priority and friction for xi33")
    plane=ground[:,0]
    a,b=int(priority[foot_ids[0]]),int(priority[planes[0]])
    effective=foot[:,0] if a>b else plane if a<b else torch.maximum(foot[:,0],plane)
    rt.mbrl_friction=effective
    return dict(source="actual native geom fields and contact priority",foot_priority=a,plane_priority=b,
                effective_min=float(effective.min()),effective_max=float(effective.max()),
                foot_geoms=len(foot_ids),worlds=rt.num_envs)
