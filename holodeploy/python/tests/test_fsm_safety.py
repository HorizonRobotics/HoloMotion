import numpy as np

from holodeploy.core.types import JointCommand, RobotState
from holodeploy.runtime.fsm import Mode, RobotFSM
from holodeploy.runtime.safety import SafetySupervisor


def _state(g1, **kw):
    n = g1.num_joints
    d = dict(stamp_ns=0, q=g1.stand_q.copy(), dq=np.zeros(n, np.float32), tau=np.zeros(n, np.float32),
             base_quat_wxyz=np.array([1, 0, 0, 0], np.float32), base_gyro=np.zeros(3, np.float32),
             base_acc=np.zeros(3, np.float32))
    d.update(kw)
    return RobotState(**d)


def test_fsm_happy_path_and_estop_latch():
    f = RobotFSM(stand_duration_s=1.0, estop_damping_s=2.0)
    assert f.handle("activate", 0.0) is None  # cannot activate from PASSIVE
    f.handle("standup", 0.0)
    assert f.mode == Mode.STANDUP
    f.tick(1.1)
    assert f.mode == Mode.HOLD
    assert f.handle("activate", 1.2, can_activate=False, activate_block_reason="x") is None
    f.handle("activate", 1.3)
    assert f.mode == Mode.ACTIVE
    f.fault(1.4, "tilt")
    assert f.mode == Mode.ESTOP
    assert f.handle("damp", 1.5) is None  # latched during damping window
    f.tick(3.5)
    assert f.mode == Mode.PASSIVE


def test_safety_state_faults(g1):
    s = SafetySupervisor(g1)
    assert s.check_state(_state(g1), 0, active=True).fault is None
    assert "stale" in s.check_state(_state(g1), int(1e9), active=True).fault
    tilted = _state(g1, base_quat_wxyz=np.array([0.5, 0.866, 0, 0], np.float32))
    assert "tilt" in s.check_state(tilted, 0, active=True).fault
    nan = _state(g1, q=np.full(29, np.nan, np.float32))
    assert "non-finite" in s.check_state(nan, 0, active=False).fault


def test_safety_filter_clamps(g1):
    # step clamp is off by default (robot yaml); enable it explicitly here
    assert SafetySupervisor(g1).max_step == float("inf")
    s = SafetySupervisor(g1, {"max_target_step_rad": 0.35})
    st = _state(g1)
    q = st.q.copy()
    q[3] += 2.0  # big knee jump
    q[0] = 10.0  # beyond limit
    cmd, rep = s.filter_command(JointCommand(q=q, kp=np.full(29, 50.0), kd=np.ones(29)), st)
    assert rep.clamped_joints >= 2
    assert abs(cmd.q[3] - st.q[3]) <= s.max_step + 1e-6
    assert cmd.q[0] <= g1.q_max[0]
    bad, rep = s.filter_command(JointCommand(q=np.full(29, np.nan), kp=np.ones(29), kd=np.ones(29)), st)
    assert rep.fault and np.all(bad.kp == 0)
