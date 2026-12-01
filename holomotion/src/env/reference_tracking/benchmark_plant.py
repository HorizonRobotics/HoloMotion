"""Load one robot and its external-PD actuator from a benchmark plant profile."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np

from .robot import G1_JOINT_NAMES


@dataclass
class BenchmarkPlant:
    name: str
    model: mujoco.MjModel
    floor_name: str
    effort: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    offset: np.ndarray
    scale: np.ndarray
    qadr: np.ndarray
    vadr: np.ndarray
    actuator: np.ndarray
    substeps: int
    profile_sha256: str

    @classmethod
    def from_config(cls, path):
        path = Path(path)
        profile_raw = path.read_bytes()
        config = json.loads(profile_raw)
        xml = path.parent / config["xml"]
        if sha256(xml.read_bytes()).hexdigest() != config["xml_sha256"]:
            raise ValueError(f"Robot XML checksum mismatch for {path}")
        if config["actuator"] != "external_pd" or config["joint_names"] != G1_JOINT_NAMES:
            raise ValueError(f"Unsupported actuator or joint order in {path}")
        vectors = [np.asarray(config[key], dtype=float) for key in
                   ("torque_limits_nm", "kp", "kd", "position_offset_rad", "action_scale_rad")]
        if any(v.shape != (29,) or not np.isfinite(v).all() for v in vectors):
            raise ValueError(f"Invalid per-joint actuator configuration in {path}")
        if (vectors[0] <= 0).any() or any((v < 0).any() for v in vectors[1:3]):
            raise ValueError(f"Invalid torque limits or gains in {path}")
        model = mujoco.MjModel.from_xml_path(str(xml))
        model.opt.timestep = config["physics_dt_s"]
        if not 0 < model.opt.timestep <= config["control_dt_s"] or config["control_dt_s"] != 0.02:
            raise ValueError("Invalid timing for a 50 Hz tracking policy")
        substeps = round(config["control_dt_s"] / model.opt.timestep)
        if not np.isclose(substeps * model.opt.timestep, config["control_dt_s"]):
            raise ValueError("Control interval must contain an integer number of physics steps")
        floor = config["floor_geom"]
        if model.geom(floor).type[0] != mujoco.mjtGeom.mjGEOM_PLANE:
            raise ValueError(f"Expected a ground plane in {path}")
        joints = np.array([model.joint(n).id for n in G1_JOINT_NAMES])
        transmissions = model.actuator_trnid[:, 0].tolist()
        if model.nu != len(joints) or set(transmissions) != set(joints):
            raise ValueError("Expected one torque motor per policy joint")
        actuator = np.array([transmissions.index(j) for j in joints])
        return cls(config["name"], model, floor, *vectors, model.jnt_qposadr[joints],
                   model.jnt_dofadr[joints], actuator, substeps, sha256(profile_raw).hexdigest())

    def substep(self, data, target, velocity, kp, kd, feedforward):
        torque = kp * (target - data.qpos[self.qadr]) + kd * (velocity - data.qvel[self.vadr])
        data.ctrl[self.actuator] = np.clip(torque + feedforward, -self.effort, self.effort)
        mujoco.mj_step(self.model, data)
