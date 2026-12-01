//! Guard checks added for the Orin/Thor two-host deployment
//! (claw/architecture/history/holomotion_orin_thor_design.md, W5), on a lockstep NullHal:
//! * a second lowcmd writer on the bus while the guard commands the robot -> fault +
//!   latch; in PASSIVE it blocks STANDUP for 1 s (HoloMotion UNKNOWN_LOWCMD_PUBLISHER);
//! * battery: STANDUP / ACTIVATE refused below `guard.battery_min_soc`, a running robot
//!   is never damped for a low battery; `battery_required` refuses without a report.

use hd_core::{events, BatteryState, RobotSpec};
use hd_guard::{GuardConfig, GuardCore, Mode, NullHal, NullHalProbe};

const DT: f64 = 0.02;

struct Rig {
    core: GuardCore,
    hal: NullHalProbe,
    t: f64,
}

impl Rig {
    fn new(cfg: GuardConfig) -> Self {
        let g = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
        let hal = NullHal::new(&g).lockstep(true);
        let probe = hal.probe();
        let mut core = GuardCore::new(g.clone(), Box::new(hal), g.stand_q.clone(), cfg).unwrap();
        core.start().unwrap();
        let mut r = Self { core, hal: probe, t: 0.0 };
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
        self.core.handle_event(ev, self.t, Ok(())).refused
    }

    fn stand(&mut self) {
        assert_eq!(self.event(events::STANDUP), None);
        self.ticks(3.2);
        assert_eq!(self.core.mode(), Mode::Hold);
    }

    fn battery(&mut self, soc: f64) {
        self.hal.lock().battery = Some(BatteryState { soc_pct: soc, voltage_v: 50.0, stamp_ns: 0 });
    }
}

#[test]
fn foreign_lowcmd_in_hold_faults_and_latches() {
    let mut r = Rig::new(GuardConfig::default());
    r.stand();
    r.hal.lock().foreign = 3;
    r.tick();
    assert!(matches!(r.core.mode(), Mode::Damping | Mode::Estop), "mode {:?}", r.core.mode());
    let latch = r.core.latch().expect("latched").to_string();
    assert!(latch.contains("another process is publishing lowcmd"), "{latch}");
    assert_eq!(r.core.foreign_lowcmd(), (3, 1));
    // more foreign samples while already damped + latched: no fault storm
    r.hal.lock().foreign = 50;
    r.ticks(0.2);
    assert_eq!(r.core.foreign_lowcmd(), (50, 1));
}

#[test]
fn foreign_lowcmd_while_active_faults() {
    let mut r = Rig::new(GuardConfig::default());
    r.stand();
    assert_eq!(r.event(events::ACTIVATE), None);
    assert_eq!(r.core.mode(), Mode::Active);
    r.hal.lock().foreign = 1;
    r.tick();
    assert_ne!(r.core.mode(), Mode::Active);
    assert!(r.core.latch().is_some());
}

#[test]
fn foreign_lowcmd_in_passive_blocks_standup_for_one_second() {
    let mut r = Rig::new(GuardConfig::default());
    r.hal.lock().foreign = 5;
    r.tick();
    assert_eq!(r.core.mode(), Mode::Passive, "no fault while not commanding");
    let why = r.event(events::STANDUP).expect("refused");
    assert!(why.contains("another process is publishing lowcmd"), "{why}");
    r.ticks(1.1);
    assert_eq!(r.event(events::STANDUP), None, "allowed once the bus is quiet");
}

#[test]
fn foreign_lowcmd_check_can_be_disabled() {
    let mut r = Rig::new(GuardConfig { foreign_lowcmd_check: false, ..GuardConfig::default() });
    r.stand();
    r.hal.lock().foreign = 3;
    r.ticks(0.2);
    assert_eq!(r.core.mode(), Mode::Hold);
}

#[test]
fn low_battery_refuses_standup_and_activate_but_never_damps() {
    let mut r = Rig::new(GuardConfig::default());
    r.battery(15.0);
    r.tick();
    let why = r.event(events::STANDUP).expect("refused");
    assert!(why.contains("battery 15 %"), "{why}");
    r.battery(60.0);
    r.tick();
    r.stand();
    r.battery(18.0);
    r.tick();
    let why = r.event(events::ACTIVATE).unwrap_or_default();
    assert_eq!(r.core.mode(), Mode::Hold, "activate refused: {why}");
    assert!(why.contains("battery"), "{why}");
    // a standing / running robot keeps going (the operator decides)
    r.ticks(1.0);
    assert_eq!(r.core.mode(), Mode::Hold);
    assert!(r.core.latch().is_none());
}

#[test]
fn battery_unknown_is_allowed_unless_required() {
    let mut r = Rig::new(GuardConfig::default());
    r.stand(); // no battery report at all
    let mut r = Rig::new(GuardConfig { battery_required: true, ..GuardConfig::default() });
    let why = r.event(events::STANDUP).expect("refused");
    assert!(why.contains("no battery report"), "{why}");
    r.battery(80.0);
    r.tick();
    r.stand();
}

#[test]
fn stale_battery_report_counts_as_missing() {
    let mut r = Rig::new(GuardConfig { battery_required: true, ..GuardConfig::default() });
    // a report stamped 10 s in the past (rig clock starts at 0, so stamp it ahead)
    r.ticks(11.0);
    r.hal.lock().battery = Some(BatteryState { soc_pct: 80.0, voltage_v: 50.0, stamp_ns: 1 });
    r.tick();
    let why = r.event(events::STANDUP).expect("refused");
    assert!(why.contains("no battery report"), "{why}");
}

#[test]
fn tilted_body_refuses_activation() {
    let mut r = Rig::new(GuardConfig::default());
    r.stand();
    // 0.30 rad about x (robot hanging askew on the gantry)
    let h = 0.15f64;
    r.hal.lock().base_quat = [h.cos(), h.sin(), 0.0, 0.0];
    r.tick();
    let why = r.event(events::ACTIVATE).unwrap_or_default();
    assert_eq!(r.core.mode(), Mode::Hold, "activate must be refused: {why}");
    assert!(why.contains("body tilted 0.30 rad"), "{why}");
    // level again (0.10 rad): allowed
    let h = 0.05f64;
    r.hal.lock().base_quat = [h.cos(), 0.0, h.sin(), 0.0];
    r.tick();
    assert_eq!(r.event(events::ACTIVATE), None);
    assert_eq!(r.core.mode(), Mode::Active);
}

#[test]
fn tilt_gate_can_be_disabled() {
    let mut r = Rig::new(GuardConfig { activate_max_tilt_rad: 0.0, ..GuardConfig::default() });
    r.stand();
    let h = 0.15f64;
    r.hal.lock().base_quat = [h.cos(), h.sin(), 0.0, 0.0];
    r.tick();
    assert_eq!(r.event(events::ACTIVATE), None);
    assert_eq!(r.core.mode(), Mode::Active);
}
