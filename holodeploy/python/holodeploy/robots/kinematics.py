"""MuJoCo model construction (with payloads) and forward kinematics."""

from __future__ import annotations

import numpy as np

from holodeploy.core.config import REPO_ROOT, resolve_path
from holodeploy.robots.spec import RobotSpec


def build_mj_model(spec: RobotSpec, *, fix_base: bool = False):
    """Load the robot MJCF and attach declared payloads as rigid bodies."""
    import mujoco

    mj_spec = mujoco.MjSpec.from_file(str(spec.mjcf_path()))
    for p in spec.payloads:
        parent = mj_spec.body(p.body)
        if parent is None:
            raise KeyError(f"payload '{p.name}': body '{p.body}' not in MJCF")
        body = parent.add_body()
        body.name = f"payload_{p.name}"
        body.pos = list(p.pos)
        body.mass = float(p.mass)
        body.inertia = list(p.inertia)
        body.explicitinertial = True
        geom = body.add_geom()
        geom.name = f"payload_{p.name}_geom"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = list(p.size)
        geom.density = 0.0  # inertia comes from the explicit inertial above
        geom.rgba = [0.15, 0.55, 0.3, 0.8]
        geom.contype = 1
        geom.conaffinity = 1
        if p.mesh:
            mesh_path = resolve_path(p.mesh, REPO_ROOT)
            if mesh_path.exists():
                geom.rgba = [0.15, 0.55, 0.3, 0.0]  # keep box for collision, hide it
    if fix_base:
        root = mj_spec.body(spec.sim.get("base_body", "pelvis"))
        for j in list(root.joints):
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                mj_spec.delete(j)
    model = mj_spec.compile()
    actuator_map(model, spec)  # validates
    return model


def actuator_map(model, spec: RobotSpec):
    """Return (robot_actuator_ids[N], extra_actuator_ids[M]) by joint name."""
    by_joint = {model.joint(model.actuator_trnid[i, 0]).name: i for i in range(model.nu)}
    missing = [n for n in spec.joint_names if n not in by_joint]
    if missing:
        raise ValueError(f"{spec.name}: MJCF has no actuator for joints {missing}")
    ids = np.asarray([by_joint[n] for n in spec.joint_names], dtype=np.int64)
    extra = np.asarray(sorted(set(range(model.nu)) - set(ids.tolist())), dtype=np.int64)
    return ids, extra


class MujocoKinematics:
    """Fixed-root forward kinematics (root at origin, identity orientation)."""

    def __init__(self, spec: RobotSpec) -> None:
        import mujoco

        self._mj = mujoco
        self.spec = spec
        self.model = build_mj_model(spec)
        self.data = mujoco.MjData(self.model)
        ids, _ = actuator_map(self.model, spec)
        self.qadr = np.asarray([self.model.jnt_qposadr[self.model.actuator_trnid[i, 0]] for i in ids])
        self.base_body = spec.sim.get("base_body", "pelvis")

    def body_poses_root_frame(self, q: np.ndarray, bodies: list[str]):
        d = self.data
        d.qpos[:] = 0.0
        d.qpos[3] = 1.0  # free joint identity quaternion
        d.qpos[self.qadr] = q
        self._mj.mj_kinematics(self.model, d)
        base = self.model.body(self.base_body).id
        bp = d.xpos[base].copy()
        from holodeploy.core.math3d import quat_conj, quat_mul, quat_rotate

        bq_inv = quat_conj(d.xquat[base].copy())
        out = {}
        for b in bodies:
            i = self.model.body(b).id
            out[b] = (quat_rotate(bq_inv, d.xpos[i] - bp), quat_mul(bq_inv, d.xquat[i].copy()))
        return out
