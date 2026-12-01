"""Unitree "hg" low-level DDS HAL (G1 / H1-2) via ``unitree_sdk2py``.

* subscribes ``rt/lowstate`` (500 Hz) and converts to ``RobotState``;
* publishes ``rt/lowcmd`` from its own 500 Hz thread, re-sending the latest
  latched target (motor drivers expect a continuous stream);
* nothing is published until the first ``write_command`` (PASSIVE == silent);
* ``release_motion_mode`` asks MotionSwitcher to release the built-in sport/AI
  controller before we take over (the robot must be hanging or in damping).
"""

from __future__ import annotations

import threading
import time

import numpy as np

from holodeploy.core.types import JointCommand, RobotState
from holodeploy.hal.base import HAL_REGISTRY, RobotInterface
from holodeploy.robots.spec import RobotSpec
from holodeploy.teleop.remote import decode_wireless_remote


@HAL_REGISTRY.register("unitree_hg")
class UnitreeHG(RobotInterface):
    lockstep = False

    def __init__(self, spec: RobotSpec, *, network_interface: str | None = None,
                 domain_id: int | None = None, release_motion_mode: bool | None = None,
                 check_crc: bool | None = None, **_: object) -> None:
        super().__init__(spec)
        t = spec.transport
        self.nic = network_interface or t.get("network_interface", "eth0")
        self.domain_id = int(domain_id if domain_id is not None else t.get("domain_id", 0))
        self.release = bool(t.get("release_motion_mode", True)
                            if release_motion_mode is None else release_motion_mode)
        self.command_hz = float(t.get("command_hz", 500))
        self.num_motors = int(t.get("num_motors", 35))
        self.mode_pr = int(t.get("mode_pr", 0))
        self.state_mode = str(t.get("lowstate_mode", "poll"))  # poll | callback
        self.check_crc = bool(t.get("check_lowstate_crc", True) if check_crc is None else check_crc)
        self.idx = spec.motor_index
        self._lock = threading.Lock()
        self._state: RobotState | None = None
        self._state_stamp = -1
        self._raw = None
        self._raw_stamp = 0
        self._mode_machine: int | None = None
        self._cmd: JointCommand | None = None
        self._running = False
        self._writer: threading.Thread | None = None
        self.crc_errors = 0
        self.writes = 0

    def start(self) -> None:
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        ChannelFactoryInitialize(self.domain_id, self.nic)
        self._crc = CRC()
        self._msg = unitree_hg_msg_dds__LowCmd_()
        if self.release:
            self._release_motion_mode()
        self._pub = ChannelPublisher(self.spec.transport.get("lowcmd_topic", "rt/lowcmd"), LowCmd_)
        self._pub.Init()
        topic = self.spec.transport.get("lowstate_topic", "rt/lowstate")
        self._reader = None
        if self.state_mode == "poll":
            # KeepLast(1) reader polled at the control rate: DDS keeps only the newest
            # sample and Python deserialises one message per tick instead of 500/s.
            from cyclonedds.domain import DomainParticipant
            from cyclonedds.qos import Policy, Qos
            from cyclonedds.sub import DataReader
            from cyclonedds.topic import Topic

            dp = DomainParticipant(self.domain_id)
            self._reader = DataReader(dp, Topic(dp, topic, LowState_),
                                      Qos(Policy.History.KeepLast(1)))
            self._raw_first_ns = 0
        else:
            self._sub = ChannelSubscriber(topic, LowState_)
            self._sub.Init(self._on_state, 10)
        self._running = True
        self._writer = threading.Thread(target=self._write_loop, name="lowcmd", daemon=True)
        self._writer.start()

    def _release_motion_mode(self) -> None:
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
            MotionSwitcherClient,
        )

        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        for _ in range(10):
            status, result = msc.CheckMode()
            name = (result or {}).get("name") if isinstance(result, dict) else None
            if not name:
                return
            print(f"[unitree_hg] releasing motion mode '{name}'")
            msc.ReleaseMode()
            time.sleep(1.0)
        raise RuntimeError("could not release the robot's built-in motion mode")

    def _on_state(self, msg) -> None:
        # 500 Hz DDS callback: keep it minimal (GIL!) -- store the raw message and
        # convert lazily in read_state(), which runs at the control rate.
        if self.check_crc and self._crc.Crc(msg) != msg.crc:
            self.crc_errors += 1
            return
        with self._lock:
            self._raw = msg
            self._raw_stamp = time.monotonic_ns()
            self._mode_machine = int(msg.mode_machine)

    def _convert(self, msg, stamp_ns: int) -> RobotState:
        n = self.spec.num_joints
        ms = msg.motor_state
        q = np.empty(n, np.float32)
        dq = np.empty(n, np.float32)
        tau = np.empty(n, np.float32)
        temp = np.empty(n, np.float32)
        for i, m in enumerate(self.idx):
            s = ms[m]
            q[i], dq[i], tau[i] = s.q, s.dq, s.tau_est
            temp[i] = s.temperature[0] if hasattr(s.temperature, "__len__") else s.temperature
        imu = msg.imu_state
        return RobotState(
            stamp_ns=stamp_ns,
            q=q,
            dq=dq,
            tau=tau,
            base_quat_wxyz=np.asarray(imu.quaternion, np.float32),
            base_gyro=np.asarray(imu.gyroscope, np.float32),
            base_acc=np.asarray(imu.accelerometer, np.float32),
            remote=decode_wireless_remote(msg.wireless_remote),
            tick=int(msg.tick),
            motor_temperature=temp,
        )

    def _poll(self) -> None:
        try:
            samples = self._reader.take(N=1)
        except Exception:  # noqa: BLE001
            return
        if samples:
            self._on_state(samples[-1])

    def read_state(self) -> RobotState | None:
        if self._reader is not None:
            self._poll()
        with self._lock:
            raw, stamp = self._raw, self._raw_stamp
        if raw is None:
            return None
        if self._state is None or self._state_stamp != stamp:
            self._state = self._convert(raw, stamp)
            self._state_stamp = stamp
        return self._state

    def write_command(self, cmd: JointCommand) -> None:
        with self._lock:
            self._cmd = cmd

    def _fill(self, cmd: JointCommand, mode_machine: int) -> None:
        m = self._msg
        m.mode_pr = self.mode_pr
        m.mode_machine = mode_machine
        for i, mi in enumerate(self.idx):
            mc = m.motor_cmd[mi]
            mc.mode = 1
            mc.q = float(cmd.q[i])
            mc.dq = float(cmd.dq[i])
            mc.kp = float(cmd.kp[i])
            mc.kd = float(cmd.kd[i])
            mc.tau = float(cmd.tau_ff[i])
        m.crc = self._crc.Crc(m)

    def _write_loop(self) -> None:
        period = 1.0 / self.command_hz
        nxt = time.perf_counter()
        filled = None  # (cmd identity, mode_machine) currently encoded in self._msg
        while self._running:
            with self._lock:
                cmd, mm = self._cmd, self._mode_machine
            if cmd is not None and mm is not None:
                if filled is None or filled[0] is not cmd or filled[1] != mm:
                    self._fill(cmd, mm)  # only when a new target arrives (control rate)
                    filled = (cmd, mm)
                self._pub.Write(self._msg)
                self.writes += 1
            nxt += period
            sl = nxt - time.perf_counter()
            if sl > 0:
                time.sleep(sl)
            else:
                nxt = time.perf_counter()

    def stop(self) -> None:
        st = self.read_state()
        if self._cmd is not None and st is not None:
            self.write_command(JointCommand.damping(self.spec.num_joints, self.spec.damping_kd,
                                                    q=st.q))
            time.sleep(0.5)
        self._running = False
        if self._writer is not None:
            self._writer.join(timeout=1.0)
