//! Source readiness must gate remote/HTTP events and never queue an input fault
//! for automatic activation when the headset recovers.
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};
use hd_core::{events, CommandSource, RobotSpec, RobotState, SourceOutput, SourceRole};
use hd_runtime::{testing::{MockController, MockProbe}, CommandArbiter, ControlLoop, Mode, NullHal, ScriptedSource};

struct Gate(Arc<AtomicBool>);
impl CommandSource for Gate {
    fn name(&self) -> &str { "xr" }
    fn role(&self) -> SourceRole { SourceRole::Human }
    fn poll(&mut self, _: Option<&RobotState>, _: i64) -> SourceOutput { SourceOutput::default() }
    fn activation_ready(&self) -> Result<(), String> {
        if self.0.load(Ordering::Relaxed) { Ok(()) } else { Err("tracking unavailable".into()) }
    }
}
fn system(script: &str, ready: Arc<AtomicBool>) -> ControlLoop {
    system_with_probe(script, ready).0
}
fn system_with_probe(script: &str, ready: Arc<AtomicBool>) -> (ControlLoop, MockProbe) {
    let robot = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
    let controller = MockController::for_robot(&robot, 50.0);
    let probe = controller.probe();
    let sources: Vec<Box<dyn CommandSource>> = vec![
        Box::new(ScriptedSource::from_value("remote", &serde_yaml::from_str(script).unwrap()).unwrap()),
        Box::new(Gate(ready)),
    ];
    let arbiter = CommandArbiter::for_sources(&serde_yaml::from_str("{}").unwrap(), &sources).unwrap();
    let lp = ControlLoop::new(robot.clone(), Box::new(NullHal::new(&robot).lockstep(true)),
        Box::new(controller), sources, arbiter, None,
        &serde_yaml::from_str("{verbose: false, activate_wait_s: 10}").unwrap()).unwrap();
    (lp, probe)
}
fn ticks(lp: &mut ControlLoop, n: usize) { for _ in 0..n { lp.tick(); } }

#[test]
fn all_activation_paths_require_ready_input_and_recovery_is_not_activation() {
    let ready = Arc::new(AtomicBool::new(false));
    let mut lp = system("{steps: [{t: 0.1, events: [standup]}, {t: 3.5, events: [activate]}]}", ready.clone());
    ticks(&mut lp, 200);
    assert_eq!(lp.mode(), Mode::Hold);
    ready.store(true, Ordering::Relaxed);
    ticks(&mut lp, 25);
    assert_eq!(lp.mode(), Mode::Hold); // rejected input is not deferred
    lp.handle().post(events::ACTIVATE);
    ticks(&mut lp, 1);
    assert_eq!(lp.mode(), Mode::Active);
    ready.store(false, Ordering::Relaxed);
    lp.handle().post(events::DAMP);
    lp.handle().post(events::STANDUP);
    lp.handle().post(events::ACTIVATE);
    ticks(&mut lp, 1);
    assert_eq!(lp.mode(), Mode::Damping);
}

#[test]
fn source_damp_wins_over_same_tick_remote_activate_in_either_order() {
    for events in ["[damp, standup, activate]", "[activate, standup, damp]"] {
        let mut lp = system(&format!("{{steps: [{{t: 0.1, events: [standup]}}, {{t: 3.5, events: {events}}}]}}"),
            Arc::new(AtomicBool::new(true)));
        ticks(&mut lp, 200);
        assert_eq!(lp.mode(), Mode::Damping);
    }
}

#[test]
fn tracking_loss_cancels_activation_pending_controller_warmup() {
    let ready = Arc::new(AtomicBool::new(true));
    let (mut lp, probe) = system_with_probe(
        "{steps: [{t: 0.1, events: [standup]}, {t: 3.5, events: [activate]}]}", ready.clone());
    probe.lock().not_ready = Some("warming up".into());
    ticks(&mut lp, 200);
    assert_eq!(lp.mode(), Mode::Hold);
    ready.store(false, Ordering::Relaxed);
    ticks(&mut lp, 1); // cancels the controller's deferred activate
    probe.lock().not_ready = None;
    ready.store(true, Ordering::Relaxed);
    ticks(&mut lp, 20);
    assert_eq!(lp.mode(), Mode::Hold);
    assert_eq!(probe.lock().resets, 0);
    lp.handle().post(events::ACTIVATE);
    ticks(&mut lp, 1);
    assert_eq!(lp.mode(), Mode::Active);
}
