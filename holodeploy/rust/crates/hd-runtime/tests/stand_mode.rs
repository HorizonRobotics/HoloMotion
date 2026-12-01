//! `stand` sub-mode: HOLD -> ACTIVE on the controller's standing reference without a
//! ready reference source, stand <-> teleop inside ACTIVE, and the existing gates.
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};
use parking_lot::Mutex;
use hd_core::{events, CommandSource, RobotSpec, RobotState, SourceOutput, SourceRole};
use hd_runtime::{testing::{MockController, MockProbe}, CommandArbiter, ControlLoop, Mode, NullHal, ScriptedSource};

struct Gate(Arc<AtomicBool>, Arc<Mutex<Vec<String>>>);
impl CommandSource for Gate {
    fn name(&self) -> &str { "xr" }
    fn role(&self) -> SourceRole { SourceRole::Human }
    fn poll(&mut self, _: Option<&RobotState>, _: i64) -> SourceOutput { SourceOutput::default() }
    fn activation_ready(&self) -> Result<(), String> {
        if self.0.load(Ordering::Relaxed) { Ok(()) } else { Err("tracking unavailable".into()) }
    }
    fn notify_fsm(&mut self, mode: &str) { self.1.lock().push(mode.into()); }
}

struct Sys { lp: ControlLoop, probe: MockProbe, ready: Arc<AtomicBool>, seen: Arc<Mutex<Vec<String>>> }

/// Robot stood up into HOLD (t = 0.1 standup, 200 ticks), reference source not ready.
fn hold() -> Sys {
    let robot = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
    let controller = MockController::for_robot(&robot, 50.0);
    let probe = controller.probe();
    let ready = Arc::new(AtomicBool::new(false));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sources: Vec<Box<dyn CommandSource>> = vec![
        Box::new(ScriptedSource::from_value("remote",
            &serde_yaml::from_str("{steps: [{t: 0.1, events: [standup]}]}").unwrap()).unwrap()),
        Box::new(Gate(ready.clone(), seen.clone())),
    ];
    let arbiter = CommandArbiter::for_sources(&serde_yaml::from_str("{}").unwrap(), &sources).unwrap();
    let mut lp = ControlLoop::new(robot.clone(), Box::new(NullHal::new(&robot).lockstep(true)),
        Box::new(controller), sources, arbiter, None,
        &serde_yaml::from_str("{verbose: false}").unwrap()).unwrap();
    ticks(&mut lp, 200);
    assert_eq!(lp.mode(), Mode::Hold);
    Sys { lp, probe, ready, seen }
}
fn ticks(lp: &mut ControlLoop, n: usize) { for _ in 0..n { lp.tick(); } }
fn post(lp: &mut ControlLoop, ev: &str) { lp.handle().post(ev); ticks(lp, 1); }

#[test]
fn stand_from_hold_needs_no_reference_and_teleop_needs_the_normal_gates() {
    let Sys { mut lp, probe, ready, seen } = hold();
    post(&mut lp, events::ACTIVATE);
    assert_eq!(lp.mode(), Mode::Hold, "teleop activation still needs a ready source");
    post(&mut lp, events::STAND);
    assert_eq!(lp.mode(), Mode::Active);
    assert!(probe.lock().stand && lp.status().stand);
    assert_eq!(probe.lock().resets, 1);
    assert_eq!(seen.lock().last().map(String::as_str), Some("STAND"));
    ticks(&mut lp, 10);
    let steps = probe.lock().steps;
    assert!(steps >= 10, "the controller runs in stand");

    post(&mut lp, events::ACTIVATE); // stand -> teleop: source not ready
    assert!(probe.lock().stand && lp.status().stand);
    ready.store(true, Ordering::Relaxed);
    post(&mut lp, events::ACTIVATE);
    assert_eq!(lp.mode(), Mode::Active);
    assert!(!probe.lock().stand && !lp.status().stand);
    assert_eq!(probe.lock().resets, 1, "stand <-> teleop keeps the activation");
    assert_eq!(seen.lock().last().map(String::as_str), Some("ACTIVE"));

    post(&mut lp, events::STAND); // teleop -> stand
    assert!(probe.lock().stand && lp.status().stand);
    assert_eq!(probe.lock().resets, 1);
}

#[test]
fn leaving_active_clears_stand_and_a_later_activate_is_teleop() {
    let Sys { mut lp, probe, ready, .. } = hold();
    post(&mut lp, events::STAND);
    assert!(lp.status().stand);
    post(&mut lp, events::HOLD);
    assert!(!lp.status().stand, "leaving ACTIVE (via the STANDUP ramp) clears stand");
    ticks(&mut lp, 200);
    assert_eq!(lp.mode(), Mode::Hold);
    ready.store(true, Ordering::Relaxed);
    post(&mut lp, events::ACTIVATE);
    assert_eq!(lp.mode(), Mode::Active);
    assert!(!probe.lock().stand && !lp.status().stand);
}

#[test]
fn stand_is_refused_without_controller_support_and_by_protective_events() {
    let Sys { mut lp, probe, .. } = hold();
    probe.lock().stand_unsupported = Some("controller has no stand mode".into());
    post(&mut lp, events::STAND);
    assert_eq!(lp.mode(), Mode::Hold);
    assert_eq!(probe.lock().resets, 0);
    probe.lock().stand_unsupported = None;
    lp.handle().post(events::STAND);
    lp.handle().post(events::DAMP);
    ticks(&mut lp, 1);
    assert_eq!(lp.mode(), Mode::Damping);
    assert!(!lp.status().stand);
    post(&mut lp, events::STAND);
    assert_eq!(lp.mode(), Mode::Damping, "stand is not a standup");
}

#[test]
fn a_stand_request_the_controller_cannot_serve_in_teleop_falls_back_to_hold() {
    let Sys { mut lp, probe, ready, .. } = hold();
    ready.store(true, Ordering::Relaxed);
    post(&mut lp, events::ACTIVATE);
    assert_eq!(lp.mode(), Mode::Active);
    probe.lock().stand_unsupported = Some("no stand reference".into());
    post(&mut lp, events::STAND); // e.g. the operator source's frozen-reference request
    assert_ne!(lp.mode(), Mode::Active, "never stays frozen in ACTIVE");
    assert!(!lp.status().stand);
}
