use hd_core::{events, JointCommand, RobotSpec};
use hd_guard::{GuardConfig, GuardCore, Mode, NullHal, NullHalProbe};

const DT: f64 = 0.02;

struct Rig {
    core: GuardCore,
    hal: NullHalProbe,
    g: RobotSpec,
    t: f64,
}

impl Rig {
    fn new() -> Self {
        Self::with_continuity(true)
    }

    fn with_continuity(enabled: bool) -> Self {
        let g = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
        let hal = NullHal::new(&g).lockstep(true);
        let probe = hal.probe();
        let config = GuardConfig { hold_torque_continuity: enabled, ..GuardConfig::default() };
        let core = GuardCore::new(g.clone(), Box::new(hal), g.stand_q.clone(), config)
            .unwrap();
        let mut r = Self { core, hal: probe, g, t: 0.0 };
        r.tick(None);
        r
    }

    fn tick(&mut self, policy: Option<&JointCommand>) -> Option<JointCommand> {
        self.t += DT;
        self.core.step(DT);
        let now_ns = (self.t * 1e9).round() as i64;
        self.core.read_state();
        self.core.check(now_ns, self.t);
        let p = if self.core.mode() == Mode::Active { policy } else { None };
        self.core.command(p, self.t, now_ns).cloned()
    }

    fn event(&mut self, ev: &str) -> Option<String> {
        self.core.handle_event(ev, self.t, Ok(())).refused
    }

    /// STANDUP -> HOLD -> ACTIVE.
    fn to_active(&mut self) {
        assert_eq!(self.event(events::STANDUP), None);
        for _ in 0..200 {
            self.tick(None);
            if self.core.mode() == Mode::Hold {
                break;
            }
        }
        assert_eq!(self.core.mode(), Mode::Hold);
        assert_eq!(self.event(events::ACTIVATE), None);
        self.tick(None);
        assert_eq!(self.core.mode(), Mode::Active);
    }
}

fn policy_cmd(robot: &RobotSpec, joint: usize) -> JointCommand {
    let mut target = robot.stand_q.clone();
    target[joint] += 0.5;
    let proportional = robot.stand_kp.iter().map(|gain| gain * 0.1).collect();
    let derivative = robot.stand_kd.iter().map(|gain| gain * 0.5).collect();
    JointCommand::new(target, proportional, derivative)
}

#[test]
fn hold_preserves_torque_instead_of_position_when_gains_change() {
    let mut rig = Rig::new();
    rig.to_active();
    let joint = rig.g.index_of("right_ankle_pitch_joint").unwrap();
    rig.hal.lock().q = Some(rig.g.stand_q.clone());
    let policy = policy_cmd(&rig.g, joint);
    let written = rig.tick(Some(&policy)).unwrap();
    let actual = rig.core.state().unwrap().q[joint];
    let previous_torque = written.kp[joint] * (written.q[joint] - actual);
    assert_eq!(rig.event(events::HOLD), None);
    let first = rig.core.command(None, rig.t, (rig.t * 1e9).round() as i64).unwrap();
    let next_torque = first.kp[joint] * (first.q[joint] - actual);
    assert!((next_torque - previous_torque).abs() < 1e-9, "{previous_torque} -> {next_torque}");
    assert!((first.q[joint] - written.q[joint]).abs() > 0.1);
    assert!((first.q[joint] - actual).abs() > 0.01);
}

#[test]
fn hold_preserves_velocity_and_feedforward_contributions() {
    let mut rig = Rig::new();
    rig.to_active();
    let joint = rig.g.index_of("right_ankle_pitch_joint").unwrap();
    rig.hal.lock().q = Some(rig.g.stand_q.clone());
    let mut velocity = vec![0.0; rig.g.num_joints()];
    velocity[joint] = -0.3;
    rig.hal.lock().dq = Some(velocity.clone());
    let mut policy = policy_cmd(&rig.g, joint);
    policy.dq[joint] = 0.2;
    policy.tau_ff[joint] = 2.0;
    let written = rig.tick(Some(&policy)).unwrap();
    let actual = rig.core.state().unwrap().q[joint];
    let previous_torque = written.kp[joint] * (written.q[joint] - actual)
        + written.kd[joint] * (written.dq[joint] - velocity[joint])
        + written.tau_ff[joint];
    assert_eq!(rig.event(events::HOLD), None);
    let first = rig.core.command(None, rig.t, (rig.t * 1e9).round() as i64).unwrap();
    let next_torque = first.kp[joint] * (first.q[joint] - actual) - first.kd[joint] * velocity[joint];
    assert!((next_torque - previous_torque).abs() < 1e-9, "{previous_torque} -> {next_torque}");
}

#[test]
fn hold_handover_never_preserves_torque_above_motor_effort() {
    let mut rig = Rig::new();
    rig.to_active();
    let joint = rig.g.index_of("right_ankle_pitch_joint").unwrap();
    rig.hal.lock().q = Some(rig.g.stand_q.clone());
    let mut policy = policy_cmd(&rig.g, joint);
    policy.kp[joint] = rig.g.stand_kp[joint];
    rig.tick(Some(&policy));
    let actual = rig.core.state().unwrap().q[joint];
    assert_eq!(rig.event(events::HOLD), None);
    let first = rig.core.command(None, rig.t, (rig.t * 1e9).round() as i64).unwrap();
    let torque = first.kp[joint] * (first.q[joint] - actual);
    assert!((torque - rig.g.effort_limit[joint]).abs() < 1e-9);
}

#[test]
fn default_hold_keeps_the_original_measured_pose_behavior() {
    assert!(!GuardConfig::default().hold_torque_continuity);
    let mut rig = Rig::with_continuity(false);
    rig.to_active();
    let joint = rig.g.index_of("right_ankle_pitch_joint").unwrap();
    rig.hal.lock().q = Some(rig.g.stand_q.clone());
    let policy = policy_cmd(&rig.g, joint);
    rig.tick(Some(&policy));
    let actual = rig.core.state().unwrap().q[joint];
    assert_eq!(rig.event(events::HOLD), None);
    let first = rig.core.command(None, rig.t, (rig.t * 1e9).round() as i64).unwrap();
    assert_eq!(first.q[joint], actual);
}

/// With no prior command (e.g. a PASSIVE -> STANDUP on boot), the ramp still starts
/// from the measured pose: the fix must not change that path.
#[test]
fn stand_ramp_falls_back_to_measured_pose_without_a_prior_command() {
    let mut r = Rig::new();
    // No ACTIVE tick ever wrote a command; last_cmd is None.
    r.hal.lock().q = Some(r.g.stand_q.clone());
    assert_eq!(r.event(events::STANDUP), None);
    let first = r.tick(None).unwrap();
    let j = r.g.index_of("left_knee_joint").unwrap();
    assert!((first.q[j] - r.g.stand_q[j]).abs() < 1e-6);
}
