"""Generic single-network ONNX policy with a declarative observation list.

Covers the common IsaacLab / HoloMotion export style: an MLP (or any network with
one float input) fed by concatenated proprioceptive + command terms with optional
history, outputting joint position offsets::

    q_target = default_q + action_scale * action

Joint metadata may come from the YAML or from ONNX ``metadata_props``
(``joint_names``, ``default_joint_pos``, ``action_scale``, ``joint_stiffness``,
``joint_damping`` as CSV -- the HoloMotion export convention).

Example controller YAML::

    kind: onnx_tracker
    name: my_velocity_policy
    model: models/velocity/policy.onnx
    control_hz: 50
    metadata_from_onnx: true
    history_layout: term_major      # term_major | time_major
    observations:
      - {term: velocity_command, scale: [2.0, 2.0, 0.25], history: 5}
      - {term: base_ang_vel, scale: 0.25, history: 5}
      - {term: projected_gravity, history: 5}
      - {term: dof_pos, history: 5}             # q - default, policy joint order
      - {term: dof_vel, scale: 0.05, history: 5}
      - {term: last_action, history: 5}
      - {term: ref_dof_pos, frames: [0, 5, 10]} # from CommandFrame.joint_reference

Terms: ``velocity_command``, ``base_ang_vel``, ``projected_gravity``, ``dof_pos``,
``dof_pos_abs``, ``dof_vel``, ``last_action``, ``ref_dof_pos``, ``ref_dof_pos_rel``,
``ref_dof_vel``, ``vr_3point``, ``constant``.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from holodeploy.controllers.base import CONTROLLER_REGISTRY, Controller, ControllerInfo
from holodeploy.core.config import expand_env, resolve_path
from holodeploy.core.math3d import gravity_in_body
from holodeploy.core.types import CommandFrame, JointCommand, RobotState
from holodeploy.robots.spec import RobotSpec

VR_KEYS = ("left_wrist", "right_wrist", "head")


def _csv(s: str) -> np.ndarray:
    return np.asarray([float(v) for v in str(s).replace(" ", "").split(",") if v], np.float32)


@CONTROLLER_REGISTRY.register("onnx_tracker")
class OnnxTrackerController(Controller):
    kind = "onnx_tracker"

    def __init__(self, robot: RobotSpec, cfg: dict[str, Any]) -> None:
        super().__init__(robot, cfg)
        cfg = expand_env(cfg)
        self.model_path = resolve_path(cfg["model"])
        self.providers = cfg.get("providers", "cpu")
        self.control_hz = float(cfg.get("control_hz", 50.0))
        self.terms = list(cfg.get("observations") or [])
        if not self.terms:
            raise ValueError(f"{self.name}: 'observations' must list at least one term")
        self.layout = str(cfg.get("history_layout", "term_major"))
        self.sha = cfg.get("sha256")
        self.model = None
        self._cfg_joint = cfg
        self._configure_joints(cfg, {})

    # ------------------------------------------------------------------ setup
    def _configure_joints(self, cfg: dict[str, Any], meta: dict[str, str]) -> None:
        r = self.robot

        def pick(key: str, meta_key: str, default):
            if key in cfg:
                return np.asarray(cfg[key], np.float32)
            if meta_key in meta:
                return _csv(meta[meta_key])
            return default

        names = cfg.get("joint_names") or (
            [n for n in meta["joint_names"].split(",") if n] if "joint_names" in meta else None)
        self.policy_joints = list(names or r.joint_names)
        self.p2r = r.index(self.policy_joints)  # policy index -> robot index
        n = len(self.policy_joints)
        self.default_p = pick("default_q", "default_joint_pos", r.stand_q[self.p2r]).reshape(n)
        self.scale_p = np.broadcast_to(pick("action_scale", "action_scale", 0.25), (n,)).copy()
        self.kp_p = np.broadcast_to(pick("kp", "joint_stiffness", r.stand_kp[self.p2r]), (n,)).copy()
        self.kd_p = np.broadcast_to(pick("kd", "joint_damping", r.stand_kd[self.p2r]), (n,)).copy()
        # joints not driven by the policy are held at the robot stand pose
        self.default_r = r.stand_q.astype(np.float32).copy()
        self.default_r[self.p2r] = self.default_p
        self.kp_r = r.stand_kp.astype(np.float32).copy()
        self.kd_r = r.stand_kd.astype(np.float32).copy()
        self.kp_r[self.p2r] = self.kp_p
        self.kd_r[self.p2r] = self.kd_p

    @property
    def info(self) -> ControllerInfo:
        return ControllerInfo(
            name=self.name, kind=self.kind, control_hz=self.control_hz,
            accepted_channels=[{"velocity"}, {"joint_reference"}, set()],
            default_q=self.default_r, kp=self.kp_r, kd=self.kd_r,
            model_files={"policy": str(self.model_path)},
            model_sha256={"policy": self.sha} if self.sha else {},
            compatible_robots=list(self.cfg.get("compatible_robots") or []),
        )  # fmt: skip

    def load(self) -> None:
        from holodeploy.inference.onnx_session import OnnxModel

        self.model = OnnxModel(self.model_path, self.providers, expected_sha256=self.sha)
        if self.cfg.get("metadata_from_onnx", True) and self.model.metadata:
            self._configure_joints(self._cfg_joint, self.model.metadata)
        dim = self._obs_dim()
        if self.model.input_dim() != dim:
            raise ValueError(f"{self.name}: model expects {self.model.input_dim()} inputs, "
                             f"observation list produces {dim}")
        if self.model.output_dim() != len(self.policy_joints):
            raise ValueError(f"{self.name}: model outputs {self.model.output_dim()} actions for "
                             f"{len(self.policy_joints)} joints")
        self._reset_buffers()

    def _term_dim(self, t: dict[str, Any]) -> int:
        n = len(self.policy_joints)
        name = t["term"]
        base = {"velocity_command": 3, "base_ang_vel": 3, "projected_gravity": 3, "dof_pos": n,
                "dof_pos_abs": n, "dof_vel": n, "last_action": n, "vr_3point": 21}.get(name)  # fmt: skip
        if name in ("ref_dof_pos", "ref_dof_pos_rel", "ref_dof_vel"):
            return n * len(t.get("frames", [0]))
        if name == "constant":
            return len(np.atleast_1d(t["value"]))
        if base is None:
            raise ValueError(f"unknown observation term '{name}'")
        return base

    def _obs_dim(self) -> int:
        return sum(self._term_dim(t) * int(t.get("history", 1)) for t in self.terms)

    def _reset_buffers(self) -> None:
        self.hist = [deque(maxlen=int(t.get("history", 1))) for t in self.terms]
        self.last_action = np.zeros(len(self.policy_joints), np.float32)

    def reset(self, state: RobotState) -> None:
        if self.model is None:
            self.load()
        self._reset_buffers()

    # ------------------------------------------------------------------ step
    def _term(self, t: dict[str, Any], st: RobotState, f: CommandFrame) -> np.ndarray:
        name = t["term"]
        q = st.q[self.p2r]
        if name == "velocity_command":
            v = f.velocity if f.velocity is not None else np.zeros(3, np.float32)
        elif name == "base_ang_vel":
            v = st.base_gyro
        elif name == "projected_gravity":
            v = gravity_in_body(st.base_quat_wxyz)
        elif name == "dof_pos":
            v = q - self.default_p
        elif name == "dof_pos_abs":
            v = q
        elif name == "dof_vel":
            v = st.dq[self.p2r]
        elif name == "last_action":
            v = self.last_action
        elif name in ("ref_dof_pos", "ref_dof_pos_rel", "ref_dof_vel"):
            src = f.joint_velocity_reference if name == "ref_dof_vel" else f.joint_reference
            if src is None:
                ref = np.repeat((q if name != "ref_dof_vel" else np.zeros_like(q))[None], 1, 0)
            else:
                ref = np.asarray(src, np.float32).reshape(-1, self.robot.num_joints)[:, self.p2r]
            idx = np.minimum(np.asarray(t.get("frames", [0])), len(ref) - 1)
            v = ref[idx] - (self.default_p if name == "ref_dof_pos_rel" else 0.0)
        elif name == "vr_3point":
            if f.vr_3point is None:
                v = np.zeros(21, np.float32)
            else:
                v = np.concatenate([np.concatenate([f.vr_3point[k].pos for k in VR_KEYS]),
                                    np.concatenate([f.vr_3point[k].quat_wxyz for k in VR_KEYS])])
        elif name == "constant":
            v = np.atleast_1d(t["value"])
        else:  # pragma: no cover
            raise KeyError(name)
        v = np.asarray(v, np.float32).reshape(-1) * np.asarray(t.get("scale", 1.0), np.float32)
        clip = t.get("clip")
        return np.clip(v, -clip, clip) if clip else v

    def step(self, state: RobotState, frame: CommandFrame) -> JointCommand:
        parts = []
        for t, h in zip(self.terms, self.hist):
            v = self._term(t, state, frame)
            if not h:
                for _ in range(h.maxlen):
                    h.append(v)  # IsaacLab-style: pad history with the first sample
            else:
                h.append(v)
            parts.append(list(h))
        if self.layout == "time_major":
            hmax = max(len(p) for p in parts)
            obs = np.concatenate([p[min(i, len(p) - 1)] for i in range(hmax) for p in parts])
        else:
            obs = np.concatenate([np.concatenate(p) for p in parts])
        a = self.model.run1(obs).astype(np.float32)
        if not np.all(np.isfinite(a)):
            raise FloatingPointError(f"{self.name}: non-finite action")
        clip = self.cfg.get("action_clip")
        if clip:
            a = np.clip(a, -clip, clip)
        self.last_action = a
        q = self.default_r.copy()
        q[self.p2r] = self.default_p + self.scale_p * a
        return JointCommand(q=q, kp=self.kp_r, kd=self.kd_r)

    def telemetry(self) -> dict[str, Any]:
        return {"action_raw": self.last_action}
