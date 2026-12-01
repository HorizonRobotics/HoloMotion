use anyhow::Result;
use hd_core::{events, CommandSource, RobotSpec};
use hd_runtime::{
    testing::{MockController, MockProbe}, CommandArbiter, ControlLoop, LoopConfig, Mode, NullHal,
    ScriptedSource,
};

fn build(duration: f64) -> Result<(ControlLoop, MockProbe)> {
    let robot = RobotSpec::load("robots/unitree_g1.yaml")?;
    let controller = MockController::for_robot(&robot, 50.0);
    let probe = controller.probe();
    let source = ScriptedSource::from_value(
        "script",
        &serde_yaml::from_str(
            "{steps: [{t: 0.2, events: [standup]}, {t: 3.5, events: [activate], velocity: [0.2, 0.1, 0.3]}]}",
        )?,
    )?;
    let sources: Vec<Box<dyn CommandSource>> = vec![Box::new(source)];
    let arbiter = CommandArbiter::for_sources(&serde_yaml::Value::Null, &sources)?;
    let config = LoopConfig { hold_prepare_s: duration, verbose: false, ..LoopConfig::default() };
    let control = ControlLoop::with_config(
        robot.clone(), Box::new(NullHal::new(&robot).lockstep(true)), Box::new(controller),
        sources, arbiter, None, config,
    )?;
    Ok((control, probe))
}

fn ticks(control: &mut ControlLoop, count: usize) {
    for _ in 0..count {
        control.tick();
    }
}

fn active() -> (ControlLoop, MockProbe) {
    let (mut control, probe) = build(0.4).unwrap();
    ticks(&mut control, 200);
    assert_eq!(control.mode(), Mode::Active);
    (control, probe)
}

fn post(control: &mut ControlLoop, event: &str) {
    control.handle().post(event);
    ticks(control, 1);
}

#[test]
fn hold_prepares_once_then_really_stops_policy_in_guard_hold() {
    let (mut control, probe) = active();
    post(&mut control, events::HOLD);
    assert_eq!(control.mode(), Mode::Active);
    assert!(control.status().stand);
    assert!(probe.lock().stand);
    ticks(&mut control, 15);
    post(&mut control, events::HOLD);
    ticks(&mut control, 6);
    assert_eq!(control.mode(), Mode::Standup);
    assert!(!control.status().stand);
    let steps = probe.lock().steps;
    ticks(&mut control, 200);
    assert_eq!(control.mode(), Mode::Hold);
    assert_eq!(probe.lock().steps, steps);
}

#[test]
fn hold_preparation_neutralizes_sticks_on_the_request_tick() {
    for already_standing in [false, true] {
        let (mut control, probe) = active();
        if already_standing {
            post(&mut control, events::STAND);
            ticks(&mut control, 1);
        }
        assert_eq!(probe.lock().last_frame.as_ref().unwrap().velocity, Some([0.2, 0.1, 0.3]));
        post(&mut control, events::HOLD);
        for _ in 0..10 {
            assert_eq!(probe.lock().last_frame.as_ref().unwrap().velocity, Some([0.; 3]));
            ticks(&mut control, 1);
        }
    }
}

#[test]
fn protective_events_are_immediate_and_cancel_pending_hold() {
    for (event, expected) in [
        (events::DAMP, Mode::Damping),
        (events::ESTOP, Mode::Estop),
        (events::ZERO_TORQUE, Mode::Passive),
    ] {
        let (mut control, _) = active();
        post(&mut control, events::HOLD);
        post(&mut control, event);
        assert_eq!(control.mode(), expected);
        ticks(&mut control, 30);
        assert_eq!(control.mode(), expected);
    }
}

#[test]
fn protective_event_on_deadline_tick_wins_over_pending_hold() {
    let (mut control, _) = active();
    post(&mut control, events::HOLD);
    ticks(&mut control, 19);
    post(&mut control, events::ESTOP);
    assert_eq!(control.mode(), Mode::Estop);
}

#[test]
fn activate_cancels_pending_hold_and_restores_teleop() {
    let (mut control, probe) = active();
    post(&mut control, events::HOLD);
    post(&mut control, events::ACTIVATE);
    ticks(&mut control, 30);
    assert_eq!(control.mode(), Mode::Active);
    assert!(!control.status().stand);
    assert!(!probe.lock().stand);
}

#[test]
fn refused_activate_does_not_cancel_pending_hold() {
    let (mut control, probe) = active();
    post(&mut control, events::HOLD);
    probe.lock().not_ready = Some("tracking unavailable".into());
    post(&mut control, events::ACTIVATE);
    ticks(&mut control, 30);
    assert_eq!(control.mode(), Mode::Standup);
}

#[test]
fn unsupported_preparation_falls_back_to_guard_hold() {
    let (mut control, probe) = active();
    probe.lock().stand_unsupported = Some("unsupported".into());
    post(&mut control, events::HOLD);
    assert_eq!(control.mode(), Mode::Standup);
}

#[test]
fn policy_failure_during_preparation_keeps_the_original_fault_path() {
    let (mut control, probe) = active();
    post(&mut control, events::HOLD);
    probe.lock().fail_step = true;
    ticks(&mut control, 1);
    assert_eq!(control.mode(), Mode::Estop);
}

#[test]
fn invalid_preparation_durations_are_rejected() {
    for duration in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(build(duration).is_err());
    }
    let config = LoopConfig::from_value(&serde_yaml::from_str("hold_prepare_s: invalid").unwrap());
    assert!(build(config.hold_prepare_s).is_err());
}
