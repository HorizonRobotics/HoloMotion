"""MuJoCo simulation HAL.

Physics runs at ``sim.timestep`` (default 2 ms) and applies the motor-driver PD
law ``tau = kp (q* - q) + kd (dq* - dq) + tau_ff`` clipped to the effort limits --
the same contract as the Unitree motor drivers, so controllers see identical
semantics in sim and on hardware.

Modes
-----
* lockstep (default for tests / batch eval): the runtime calls ``step(dt)``.
* realtime: a background thread advances physics against the wall clock (used
  for interactive teleop / DAgger in simulation).
"""

from __future__ import annotations

import threading
import time

import numpy as np

from holodeploy.core.types import JointCommand, RemoteState, RobotState
from holodeploy.hal.base import HAL_REGISTRY, RobotInterface
from holodeploy.robots.kinematics import actuator_map, build_mj_model
from holodeploy.robots.spec import RobotSpec


def _flag(value: object, name: str) -> bool:
    """Profile flags may arrive as strings after ``${VAR:-false}`` expansion;
    ``bool("false")`` would be True, so parse them explicitly."""
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off", ""):
            return False
        raise ValueError(f"hal.{name}: expected a boolean, got {value!r}")
    return bool(value)


@HAL_REGISTRY.register("mujoco")
class MujocoSim(RobotInterface):
    def __init__(
        self,
        spec: RobotSpec,
        *,
        realtime: bool = False,
        viewer: bool = False,
        fix_base: bool = False,
        init_q: np.ndarray | None = None,
        elastic_band: bool = True,
        band_release_on: str = "ACTIVE",
        seed: int = 0,
        **_: object,
    ) -> None:
        super().__init__(spec)
        import mujoco

        realtime = _flag(realtime, "realtime")
        viewer = _flag(viewer, "viewer")
        fix_base = _flag(fix_base, "fix_base")
        elastic_band = _flag(elastic_band, "elastic_band")

        self._mj = mujoco
        self.model = build_mj_model(spec, fix_base=fix_base)
        self.model.opt.timestep = float(spec.sim.get("timestep", 0.002))
        self.data = mujoco.MjData(self.model)
        self.realtime = realtime
        self.lockstep = not realtime
        self.fix_base = fix_base
        self.viewer_enabled = viewer
        self._viewer = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._rng = np.random.default_rng(seed)
        n = spec.num_joints
        self.act_ids, self.extra_ids = actuator_map(self.model, spec)
        jid = self.model.actuator_trnid[:, 0]
        self.qadr = np.asarray([self.model.jnt_qposadr[jid[i]] for i in self.act_ids])
        self.vadr = np.asarray([self.model.jnt_dofadr[jid[i]] for i in self.act_ids])
        self.extra_qadr = np.asarray([self.model.jnt_qposadr[jid[i]] for i in self.extra_ids], int)
        self.extra_vadr = np.asarray([self.model.jnt_dofadr[jid[i]] for i in self.extra_ids], int)
        self.extra_kp = float(spec.sim.get("extra_actuator_kp", 5.0))
        self.extra_kd = float(spec.sim.get("extra_actuator_kd", 0.2))
        self._cmd = JointCommand.zero_torque(n)
        self._tau = np.zeros(n)
        self.effort = spec.effort_limit.astype(np.float64)
        self.base_body = self.model.body(spec.sim.get("base_body", "pelvis")).id
        self.tick = 0
        self.remote = RemoteState()
        # elastic band holds the pelvis like a gantry until released (sim only)
        # (virtual gantry, like SONIC's sim): holds the pelvis while the robot is
        # PASSIVE/STANDUP/HOLD and is released when the FSM enters ``band_release_on``.
        self.band_enabled = elastic_band and not fix_base
        self.band_release_on = band_release_on
        self.band_target = np.array(spec.sim.get("init_base_pos", [0.0, 0.0, 0.793]), float)
        self.band_kp, self.band_kd = 2000.0, 200.0
        self._band_default = self.band_enabled
        self.reset(init_q)

    # ------------------------------------------------------------------ control
    def reset(self, init_q: np.ndarray | None = None) -> None:
        with self._lock:
            self._mj.mj_resetData(self.model, self.data)
            if not self.fix_base:
                self.data.qpos[0:3] = self.spec.sim.get("init_base_pos", [0.0, 0.0, 0.793])
                self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            q0 = self.spec.stand_q if init_q is None else np.asarray(init_q)
            self.data.qpos[self.qadr] = q0
            self._mj.mj_forward(self.model, self.data)
            self.tick = 0

    def notify_mode(self, mode: str) -> None:
        if mode == self.band_release_on:
            self.band_enabled = False
        elif mode in ("PASSIVE", "DAMPING") and self._band_default:
            self.band_enabled = True  # re-hang only if the sim started hanging

    def set_remote(self, remote: RemoteState) -> None:
        self.remote = remote

    def start(self) -> None:
        if self.viewer_enabled:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        if self.realtime:
            self._running = True
            self._thread = threading.Thread(target=self._rt_loop, name="mujoco-sim", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def write_command(self, cmd: JointCommand) -> None:
        with self._lock:
            self._cmd = cmd.copy()

    def _physics_step(self) -> None:
        d = self.data
        c = self._cmd
        q = d.qpos[self.qadr]
        dq = d.qvel[self.vadr]
        tau = c.kp * (c.q - q) + c.kd * (c.dq - dq) + c.tau_ff
        tau = np.clip(tau, -self.effort, self.effort)
        self._tau = tau
        d.ctrl[self.act_ids] = tau
        if self.extra_ids.size:
            d.ctrl[self.extra_ids] = (
                -self.extra_kp * d.qpos[self.extra_qadr] - self.extra_kd * d.qvel[self.extra_vadr]
            )
        if self.band_enabled and not self.fix_base:
            p = d.qpos[0:3]
            v = d.qvel[0:3]
            f = self.band_kp * (self.band_target - p) - self.band_kd * v
            d.xfrc_applied[self.base_body, 0:3] = f
            # keep the pelvis upright like a harness above the CoM would (world frame)
            w, x, y, z = d.qpos[3:7]
            up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
            err = np.cross(up, [0.0, 0.0, 1.0])
            omega_w = d.xmat[self.base_body].reshape(3, 3) @ d.qvel[3:6]
            d.xfrc_applied[self.base_body, 3:6] = 400.0 * err - 40.0 * omega_w
        else:
            d.xfrc_applied[self.base_body, :] = 0.0
        self._mj.mj_step(self.model, d)
        self.tick += 1

    def step(self, dt: float) -> None:
        n = max(1, int(round(dt / self.model.opt.timestep))) if dt > 0 else 0
        with self._lock:
            for _ in range(n):
                self._physics_step()
        if self._viewer is not None:
            self._viewer.sync()

    def _rt_loop(self) -> None:
        h = self.model.opt.timestep
        nxt = time.perf_counter()
        last_sync = 0.0
        while self._running:
            with self._lock:
                self._physics_step()
            nxt += h
            now = time.perf_counter()
            if self._viewer is not None and now - last_sync > 1 / 60:
                self._viewer.sync()
                last_sync = now
            sleep = nxt - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            elif sleep < -0.1:
                nxt = time.perf_counter()  # fell behind; do not spiral

    # ------------------------------------------------------------------ state
    def read_state(self) -> RobotState:
        with self._lock:
            d = self.data
            if self.fix_base:
                quat = np.array([1.0, 0, 0, 0])
                gyro = np.zeros(3)
                acc = np.array([0.0, 0.0, 9.81])
                pos = np.zeros(3)
                lin = np.zeros(3)
            else:
                quat = d.qpos[3:7].copy()
                gyro = d.qvel[3:6].copy()  # free joint angular velocity is body frame
                from holodeploy.core.math3d import quat_rotate_inverse

                acc = quat_rotate_inverse(quat, d.qacc[0:3] + np.array([0, 0, 9.81]))
                pos = d.qpos[0:3].copy()
                lin = d.qvel[0:3].copy()
            return RobotState(
                stamp_ns=time.monotonic_ns() if self.realtime
                else int(round(self.tick * self.model.opt.timestep * 1e9)),
                q=d.qpos[self.qadr].astype(np.float32),
                dq=d.qvel[self.vadr].astype(np.float32),
                tau=self._tau.astype(np.float32),
                base_quat_wxyz=quat.astype(np.float32),
                base_gyro=gyro.astype(np.float32),
                base_acc=acc.astype(np.float32),
                remote=self.remote,
                tick=self.tick,
                base_pos=pos.astype(np.float32),
                base_lin_vel=lin.astype(np.float32),
            )

    @property
    def sim_time(self) -> float:
        return self.tick * self.model.opt.timestep
