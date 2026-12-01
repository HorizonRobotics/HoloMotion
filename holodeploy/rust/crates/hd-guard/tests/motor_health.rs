//! Guard motor supervision (`GuardCore::motor_health`, `guard.motor_*`): a lockstep
//! NullHal reports motor enable state / error flags like the G1 motion board does.
//! Motivated by a gantry test (2026-09-30): after a board-side fault all 29 motors
//! reported mode 0 and waist_pitch motorstate 0x200 while the guard kept sending HOLD
//! stand gains -- the robot hung limp and a re-enable would have snapped to the target.

use hd_core::{events, RobotSpec};
use hd_guard::{GuardConfig, GuardCore, Mode, NullHal, NullHalProbe};

const DT: f64 = 0.02;

struct Rig {
    core: GuardCore,
    hal: NullHalProbe,
    t: f64,
    n: usize,
    waist_pitch: usize,
}

impl Rig {
    fn new(cfg: GuardConfig) -> Self {
        let g = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
        let hal = NullHal::new(&g).lockstep(true);
        let probe = hal.probe();
        let n = g.num_joints();
        let waist_pitch = g.index_of("waist_pitch_joint").unwrap();
        {
            // a real board, healthy: all motors enabled, no errors
            let mut p = probe.lock();
            p.motor_mode = Some(vec![1; n]);
            p.motor_error = Some(vec![0; n]);
            p.motor_voltage = Some(vec![52.0; n]);
        }
        let mut core = GuardCore::new(g.clone(), Box::new(hal), g.stand_q.clone(), cfg).unwrap();
        core.start().unwrap();
        let mut r = Self { core, hal: probe, t: 0.0, n, waist_pitch };
        r.tick();
        r
    }

    fn tick(&mut self) {
        self.t += DT;
        self.core.step(DT);
        let now_ns = (self.t * 1e9).round() as i64;
        self.core.read_state();
        self.core.check(now_ns, self.t);
        if self.core.mode() != Mode::Active {
            self.core.command(None, self.t, now_ns);
        }
    }

    fn ticks(&mut self, seconds: f64) {
        for _ in 0..(seconds / DT).round() as usize {
            self.tick();
        }
    }

    fn event(&mut self, ev: &str) -> Option<String> {
        let out = self.core.handle_event(ev, self.t, Ok(()));
        out.refused
    }

    fn stand(&mut self) {
        assert_eq!(self.event(events::STANDUP), None);
        self.ticks(3.2);
        assert_eq!(self.core.mode(), Mode::Hold);
    }

    fn set_disabled(&mut self, joints: &[usize]) {
        let mut p = self.hal.lock();
        let m = p.motor_mode.as_mut().unwrap();
        m.iter_mut().for_each(|x| *x = 1);
        joints.iter().for_each(|&j| m[j] = 0);
    }

    fn set_error(&mut self, j: usize, flags: u32) {
        self.hal.lock().motor_error.as_mut().unwrap()[j] = flags;
    }
}

#[test]
fn healthy_board_stands_and_activates() {
    let mut r = Rig::new(GuardConfig::default());
    r.stand();
    r.ticks(1.0);
    assert_eq!(r.event(events::ACTIVATE), None);
    assert_eq!(r.core.mode(), Mode::Active);
    let h = r.core.motor_health();
    assert!(h.reported && h.ok());
    assert_eq!(h.min_voltage, 52.0);
    assert_eq!(r.core.motor_faults(), 0);
}

#[test]
fn all_motors_disabled_in_hold_damps_and_latches() {
    let mut r = Rig::new(GuardConfig::default());
    r.stand();
    let all: Vec<usize> = (0..r.n).collect();
    r.set_disabled(&all);
    r.ticks(0.1); // below motor_disabled_timeout_s (0.2)
    assert_eq!(r.core.mode(), Mode::Hold);
    r.ticks(0.2);
    assert_eq!(r.core.mode(), Mode::Estop);
    let latch = r.core.latch().unwrap().to_string();
    assert!(latch.contains("motors disabled by the motion board"), "{latch}");
    assert!(latch.contains(&format!("({} joints)", r.n)), "{latch}");
    assert_eq!(r.core.motor_faults(), 1);
    // damping (kp = 0), never stand gains, while latched
    let cmd = r.core.last_cmd().unwrap();
    assert!(cmd.kp.iter().all(|&k| k == 0.0));
    // activation stays blocked
    r.ticks(2.5);
    assert_eq!(r.core.mode(), Mode::Passive);
    assert!(r.event(events::ACTIVATE).unwrap().contains("activate ignored in PASSIVE"));
}

#[test]
fn brief_disable_at_standup_is_tolerated() {
    // after a lowcmd gap the board reports mode 0 until the first command re-enables it
    let mut r = Rig::new(GuardConfig::default());
    let all: Vec<usize> = (0..r.n).collect();
    r.set_disabled(&all);
    r.ticks(1.0); // PASSIVE: disabled motors are normal, no fault
    assert_eq!(r.core.mode(), Mode::Passive);
    assert_eq!(r.event(events::STANDUP), None);
    r.ticks(0.1);
    r.set_disabled(&[]);
    r.ticks(3.2);
    assert_eq!(r.core.mode(), Mode::Hold);
    assert_eq!(r.core.motor_faults(), 0);
}

#[test]
fn motor_error_refuses_standup_and_faults_while_standing() {
    let mut r = Rig::new(GuardConfig::default());
    let w = r.waist_pitch;
    r.set_error(w, 0x200);
    r.tick(); // the guard sees the board's flags with the next lowstate
    let refused = r.event(events::STANDUP).unwrap();
    assert!(refused.contains("standup refused: motor error: waist_pitch_joint=0x200"), "{refused}");
    assert_eq!(r.core.mode(), Mode::Passive);
    // clear -> stands; error while standing -> fault after motor_error_timeout_s
    r.set_error(w, 0);
    r.tick();
    r.stand();
    r.set_error(w, 0x200);
    r.tick(); // a single-sample glitch is tolerated
    assert_eq!(r.core.mode(), Mode::Hold);
    r.ticks(0.12);
    assert_eq!(r.core.mode(), Mode::Estop);
    assert!(r.core.latch().unwrap().contains("motor error: waist_pitch_joint=0x200"));
}

#[test]
fn activate_refused_with_a_disabled_motor() {
    let mut r = Rig::new(GuardConfig::default());
    r.stand();
    let w = r.waist_pitch;
    r.set_disabled(&[w]);
    r.tick();
    let refused = r.event(events::ACTIVATE).unwrap();
    assert!(refused.contains("motors disabled: waist_pitch_joint"), "{refused}");
    assert_eq!(r.core.mode(), Mode::Hold);
}

#[test]
fn activate_from_damping_is_reported() {
    let mut r = Rig::new(GuardConfig::default());
    r.event(events::DAMP);
    r.tick();
    assert_eq!(r.core.mode(), Mode::Damping);
    let refused = r.event(events::ACTIVATE).unwrap();
    assert!(refused.contains("activate ignored in DAMPING: stand up first"), "{refused}");
    assert_eq!(r.core.mode(), Mode::Damping);
}

#[test]
fn error_mask_and_disable_switch() {
    let mut r = Rig::new(GuardConfig { motor_error_mask: !0x200, ..GuardConfig::default() });
    r.set_error(r.waist_pitch, 0x200); // masked out
    r.tick();
    r.stand();
    r.ticks(0.5);
    assert_eq!(r.core.mode(), Mode::Hold);

    let mut r = Rig::new(GuardConfig { motor_check: false, ..GuardConfig::default() });
    let all: Vec<usize> = (0..r.n).collect();
    r.set_error(r.waist_pitch, 0x200);
    r.tick();
    r.stand();
    r.set_disabled(&all);
    r.ticks(0.5);
    assert_eq!(r.core.mode(), Mode::Hold);
}

#[test]
fn simulation_without_motor_health_is_unaffected() {
    let mut r = Rig::new(GuardConfig::default());
    {
        let mut p = r.hal.lock();
        p.motor_mode = None;
        p.motor_error = None;
        p.motor_voltage = None;
    }
    r.tick();
    assert!(!r.core.motor_health().reported);
    r.stand();
    r.ticks(1.0);
    assert_eq!(r.event(events::ACTIVATE), None);
    assert_eq!(r.core.mode(), Mode::Active);
}

#[test]
fn mode_check_off_ignores_mode_but_keeps_error_flags() {
    // SONIC's MuJoCo DDS simulator reports mode 0 for every motor
    let mut r = Rig::new(GuardConfig { motor_mode_check: false, ..GuardConfig::default() });
    let all: Vec<usize> = (0..r.n).collect();
    r.set_disabled(&all);
    r.tick();
    r.stand();
    r.ticks(1.0);
    assert_eq!(r.event(events::ACTIVATE), None);
    assert_eq!(r.core.mode(), Mode::Active);
    // error flags are still supervised
    let w = r.waist_pitch;
    r.set_error(w, 0x200);
    r.ticks(0.2);
    assert_eq!(r.core.mode(), Mode::Estop);
    assert!(r.core.latch().unwrap().contains("motor error: waist_pitch_joint=0x200"));
}
