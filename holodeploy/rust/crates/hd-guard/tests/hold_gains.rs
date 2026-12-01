//! STANDUP / HOLD gains (`GuardCore::set_controller_gains`, `guard.hold_gains`):
//! the guard stands up with the stiff stand gains, blends to the controller's own
//! gains at the end of the ramp and holds with them, so HOLD -> ACTIVE switches
//! neither gains nor target. Motivated by the G1 jerking on every activation
//! (2026-09-30): HOLD kp 300-350 on the legs -> SONIC kp 99 / 43 on the first ACTIVE
//! tick (a 3-7x kp drop in one tick).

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
    fn new(cfg: GuardConfig) -> Self {
        let g = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
        let hal = NullHal::new(&g).lockstep(true);
        let probe = hal.probe();
        let mut core = GuardCore::new(g.clone(), Box::new(hal), g.stand_q.clone(), cfg).unwrap();
        core.start().unwrap();
        let mut r = Self { core, hal: probe, g, t: 0.0 };
        r.tick(None);
        r
    }

    /// SONIC-like controller gains: well below the stand gains, per joint.
    fn ctrl_gains(&self) -> (Vec<f64>, Vec<f64>) {
        let kp = self.g.stand_kp.iter().enumerate().map(|(i, k)| k * (0.1 + 0.01 * i as f64)).collect();
        let kd = self.g.stand_kd.iter().map(|k| k * 0.5).collect();
        (kp, kd)
    }

    /// One tick; `policy` = the controller command while ACTIVE.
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

    /// STANDUP until HOLD; returns every STANDUP command.
    fn stand(&mut self) -> Vec<JointCommand> {
        assert_eq!(self.event(events::STANDUP), None);
        let mut cmds = vec![];
        for _ in 0..200 {
            let c = self.tick(None).unwrap();
            if self.core.mode() == Mode::Hold {
                return cmds;
            }
            cmds.push(c);
        }
        panic!("no HOLD");
    }
}

fn monotone(seq: &[Vec<f64>], from: &[f64], to: &[f64]) {
    for j in 0..from.len() {
        let dir = (to[j] - from[j]).signum();
        for w in seq.windows(2) {
            assert!((w[1][j] - w[0][j]) * dir >= -1e-12, "joint {j}: {} -> {}", w[0][j], w[1][j]);
        }
    }
}

#[test]
fn standup_blends_to_controller_gains_and_holds_with_them() {
    let mut r = Rig::new(GuardConfig::default());
    let (kp, kd) = r.ctrl_gains();
    r.core.set_controller_gains(&kp, &kd).unwrap();
    let cmds = r.stand();
    let (sp, sd) = (r.g.stand_kp.clone(), r.g.stand_kd.clone());
    // stiff start: stand gains until 60 % of the 3 s ramp
    let n0 = (0.6 * 3.0 / DT) as usize - 1;
    for c in &cmds[..n0] {
        assert_eq!((&c.kp, &c.kd), (&sp, &sd));
    }
    // then a monotone blend towards the controller gains
    let kps: Vec<Vec<f64>> = cmds.iter().map(|c| c.kp.clone()).collect();
    let kds: Vec<Vec<f64>> = cmds.iter().map(|c| c.kd.clone()).collect();
    monotone(&kps, &sp, &kp);
    monotone(&kds, &sd, &kd);
    let mid = &cmds[(0.8 * 3.0 / DT) as usize].kp;
    assert!((0..kp.len()).all(|j| mid[j] < sp[j] && mid[j] > kp[j]), "mid-blend {mid:?}");
    let last = cmds.last().unwrap();
    assert!((0..kp.len()).all(|j| (last.kp[j] - kp[j]).abs() < 1e-2 * sp[j]), "end of ramp {:?}", last.kp);
    // HOLD: exactly the controller gains, target = controller default pose
    for _ in 0..50 {
        let c = r.tick(None).unwrap();
        assert_eq!((&c.kp, &c.kd), (&kp, &kd));
        assert_eq!(c.q, r.core.target_q());
    }
}

#[test]
fn first_active_tick_has_the_last_hold_gains() {
    let mut r = Rig::new(GuardConfig::default());
    let (kp, kd) = r.ctrl_gains();
    r.core.set_controller_gains(&kp, &kd).unwrap();
    r.stand();
    let hold = r.tick(None).unwrap();
    assert_eq!(r.event(events::ACTIVATE), None);
    assert_eq!(r.core.mode(), Mode::Active);
    // a controller commanding its own gains (SONIC: kps * motor_kp_scale)
    let mut q = r.core.target_q().to_vec();
    q[3] += 0.02;
    let policy = JointCommand::new(q, kp.clone(), kd.clone());
    let act = r.tick(Some(&policy)).unwrap();
    assert_eq!((&act.kp, &act.kd), (&hold.kp, &hold.kd));
}

#[test]
fn without_controller_gains_the_stand_gains_are_kept() {
    // no policy ever said Hello with gains
    let mut r = Rig::new(GuardConfig::default());
    assert!(r.core.controller_gains().is_none());
    for c in r.stand() {
        assert_eq!((&c.kp, &c.kd), (&r.g.stand_kp, &r.g.stand_kd));
    }
    let c = r.tick(None).unwrap();
    assert_eq!((&c.kp, &c.kd), (&r.g.stand_kp, &r.g.stand_kd));
    // guard.hold_gains: stand ignores known controller gains
    let mut r = Rig::new(GuardConfig { hold_gains: "stand".into(), ..GuardConfig::default() });
    let (kp, kd) = r.ctrl_gains();
    r.core.set_controller_gains(&kp, &kd).unwrap();
    for c in r.stand() {
        assert_eq!(c.kp, r.g.stand_kp);
    }
    for _ in 0..60 {
        assert_eq!(r.tick(None).unwrap().kp, r.g.stand_kp);
    }
}

#[test]
fn controller_gains_arriving_in_hold_are_blended_in() {
    // guard-only standup (remote start), the policy connects in HOLD
    let mut r = Rig::new(GuardConfig::default());
    r.stand();
    assert_eq!(r.tick(None).unwrap().kp, r.g.stand_kp);
    let (kp, kd) = r.ctrl_gains();
    r.core.set_controller_gains(&kp, &kd).unwrap();
    let mut kps = vec![];
    for _ in 0..50 {
        kps.push(r.tick(None).unwrap().kp);
    }
    // no step: the blend starts at the stand gains and lands on the controller gains
    assert_eq!(kps[0], r.g.stand_kp);
    monotone(&kps, &r.g.stand_kp, &kp);
    let steps = kps.windows(2).flat_map(|w| (0..w[0].len()).map(move |j| (w[1][j] - w[0][j]).abs()));
    let max_step = steps.fold(0.0, f64::max);
    assert!(max_step < 0.05 * 350.0, "per-tick kp step {max_step}");
    assert_ne!(kps[49], kp); // 49 ticks < gain_blend_s (1.0 s)
    let c = r.tick(None).unwrap();
    assert_eq!((&c.kp, &c.kd), (&kp, &kd));
    // the same gains again (reconnect): nothing to blend
    r.core.set_controller_gains(&kp, &kd).unwrap();
    assert_eq!(r.tick(None).unwrap().kp, kp);
}

#[test]
fn lost_policy_keeps_the_controller_gains() {
    let mut r = Rig::new(GuardConfig::default());
    let (kp, kd) = r.ctrl_gains();
    r.core.set_controller_gains(&kp, &kd).unwrap();
    r.stand();
    r.tick(None);
    let t = r.t;
    assert!(r.core.policy_problem(t, "policy lost: disconnected").is_none());
    assert!(r.core.latch().is_some());
    for _ in 0..100 {
        let c = r.tick(None).unwrap();
        assert_eq!(r.core.mode(), Mode::Hold);
        assert_eq!((&c.kp, &c.kd), (&kp, &kd));
    }
    // damp, then a guard-only re-stand: stiff start again, last known gains at the end
    assert_eq!(r.event(events::DAMP), None);
    r.tick(None);
    let cmds = r.stand();
    assert_eq!(cmds[0].kp, r.g.stand_kp);
    assert_eq!(r.tick(None).unwrap().kp, kp);
}

#[test]
fn stand_torque_limit_still_applies_with_controller_gains() {
    let safety = serde_yaml::from_str("{stand_torque_limit_scale: 1.0}").unwrap();
    let mut r = Rig::new(GuardConfig { safety: Some(safety), ..GuardConfig::default() });
    let (kp, kd) = r.ctrl_gains();
    r.core.set_controller_gains(&kp, &kd).unwrap();
    r.stand();
    // a blocked knee far from the HOLD target: kp (q* - q) above the rated effort
    let knee = r.g.index_of("left_knee_joint").unwrap();
    let mut q = r.core.target_q().to_vec();
    q[knee] -= 3.0 * r.g.effort_limit[knee] / kp[knee];
    r.hal.lock().q = Some(q);
    let c = r.tick(None).unwrap();
    assert!(r.core.torque_limited_joints() >= 1);
    assert!(c.kp[knee] < kp[knee] && c.kp[knee] > 0.0);
}

#[test]
fn invalid_controller_gains_and_settings_are_rejected() {
    let mut r = Rig::new(GuardConfig::default());
    let (kp, kd) = r.ctrl_gains();
    let with = |v: &[f64], i: usize, x: f64| {
        let mut v = v.to_vec();
        v[i] = x;
        v
    };
    for (p, d, why) in [
        (kp[..28].to_vec(), kd.clone(), "joints"),
        (with(&kp, 3, f64::NAN), kd.clone(), "outside"),
        (with(&kp, 3, 0.0), kd.clone(), "outside"),
        (with(&kp, 3, 1e4), kd.clone(), "outside"),
        (kp.clone(), with(&kd, 3, -1.0), "outside"),
        (kp.clone(), with(&kd, 3, f64::INFINITY), "outside"),
    ] {
        let e = r.core.set_controller_gains(&p, &d).unwrap_err().to_string();
        assert!(e.contains(why), "{e}");
    }
    assert!(r.core.controller_gains().is_none());
    let g = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
    for cfg in [
        GuardConfig { hold_gains: "soft".into(), ..GuardConfig::default() },
        GuardConfig { stand_gain_blend_start: 1.0, ..GuardConfig::default() },
        GuardConfig { gain_blend_s: -1.0, ..GuardConfig::default() },
    ] {
        let hal = Box::new(NullHal::new(&g));
        assert!(GuardCore::new(g.clone(), hal, g.stand_q.clone(), cfg).is_err());
    }
}
