use std::sync::{Arc, Mutex};

use anyhow::{ensure, Result};
use hd_core::{
    events, CommandFrame, CommandSource, Controller, ControllerInfo, JointCommand, RobotSpec,
    RobotState, SourceOutput, SourceRole,
};
use hd_runtime::{
    testing::{MockController, MockProbe},
    CommandArbiter, ControlLoop, LoopConfig, Mode, NullHal, ScriptedSource,
};

struct Bank {
    inner: MockController,
    ids: Vec<String>,
    selected: usize,
    selection: Arc<Mutex<String>>,
}

impl Controller for Bank {
    fn info(&self) -> ControllerInfo {
        self.inner.info()
    }
    fn policy_ids(&self) -> &[String] {
        &self.ids
    }
    fn selected_policy(&self) -> Option<&str> {
        Some(&self.ids[self.selected])
    }
    fn select_policy(&mut self, id: &str, _state: &RobotState) -> Result<()> {
        let probe = self.inner.probe();
        let probe = probe.lock();
        ensure!(probe.stand && probe.not_ready.is_none(), "not settled");
        self.selected = self
            .ids
            .iter()
            .position(|candidate| candidate == id)
            .unwrap();
        *self.selection.lock().unwrap() = id.into();
        Ok(())
    }
    fn load(&mut self) -> Result<()> {
        self.inner.load()
    }
    fn reset(&mut self, state: &RobotState) -> Result<()> {
        self.inner.reset(state)
    }
    fn activation_ready(&mut self, state: &RobotState) -> std::result::Result<(), String> {
        self.inner.activation_ready(state)
    }
    fn stand_ready(&mut self, state: &RobotState) -> std::result::Result<(), String> {
        self.inner.stand_ready(state)
    }
    fn set_stand(&mut self, on: bool) {
        self.inner.set_stand(on);
    }
    fn step(&mut self, state: &RobotState, frame: &CommandFrame) -> Result<JointCommand> {
        self.inner.step(state, frame)
    }
}

struct Source {
    script: ScriptedSource,
    ids: Vec<String>,
    selection: Arc<Mutex<String>>,
    fail: Arc<Mutex<bool>>,
}

impl CommandSource for Source {
    fn name(&self) -> &str {
        "session"
    }
    fn role(&self) -> SourceRole {
        SourceRole::Human
    }
    fn policy_ids(&self) -> &[String] {
        &self.ids
    }
    fn select_policy(&mut self, id: &str) -> Result<()> {
        ensure!(!*self.fail.lock().unwrap(), "injected source failure");
        *self.selection.lock().unwrap() = id.into();
        Ok(())
    }
    fn poll(&mut self, state: Option<&RobotState>, now: i64) -> SourceOutput {
        self.script.poll(state, now)
    }
}

struct Fixture {
    control: ControlLoop,
    probe: MockProbe,
    controller_id: Arc<Mutex<String>>,
    source_id: Arc<Mutex<String>>,
    fail_source: Arc<Mutex<bool>>,
}

fn ticks(control: &mut ControlLoop, count: usize) {
    for _ in 0..count {
        control.tick();
    }
}

fn active() -> Fixture {
    let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
    let inner = MockController::for_robot(&robot, 50.);
    let probe = inner.probe();
    let controller_id = Arc::new(Mutex::new("transformer".into()));
    let source_id = Arc::new(Mutex::new("transformer".into()));
    let fail_source = Arc::new(Mutex::new(false));
    let ids = vec!["transformer".into(), "mlp".into()];
    let controller = Bank {
        inner,
        ids: ids.clone(),
        selected: 0,
        selection: controller_id.clone(),
    };
    let script = ScriptedSource::from_value(
        "session",
        &serde_yaml::from_str(
            "{steps: [{t: 0.2, events: [standup]}, {t: 3.5, events: [activate]}]}",
        )
        .unwrap(),
    )
    .unwrap();
    let sources: Vec<Box<dyn CommandSource>> = vec![Box::new(Source {
        script,
        ids,
        selection: source_id.clone(),
        fail: fail_source.clone(),
    })];
    let arbiter = CommandArbiter::for_sources(&serde_yaml::Value::Null, &sources).unwrap();
    let config = LoopConfig {
        hold_prepare_s: 0.4,
        activate_wait_s: 0.5,
        verbose: false,
        ..LoopConfig::default()
    };
    let mut control = ControlLoop::with_config(
        robot.clone(),
        Box::new(NullHal::new(&robot).lockstep(true)),
        Box::new(controller),
        sources,
        arbiter,
        None,
        config,
    )
    .unwrap();
    ticks(&mut control, 200);
    assert_eq!(control.mode(), Mode::Active);
    Fixture {
        control,
        probe,
        controller_id,
        source_id,
        fail_source,
    }
}

fn post(control: &mut ControlLoop, events: &[&str]) {
    for event in events {
        control.handle().post(event);
    }
    ticks(control, 1);
}

#[test]
fn eof_keeps_process_active_in_walking_and_model_selection_requires_separate_activation() {
    let mut fixture = active();
    post(&mut fixture.control, &["select_policy/mlp"]);
    assert_eq!(*fixture.controller_id.lock().unwrap(), "transformer");
    post(&mut fixture.control, &[events::SESSION_CLIP_FINISHED]);
    assert_eq!(fixture.control.mode(), Mode::Active);
    assert!(fixture.control.status().stand);
    assert!(fixture.probe.lock().stand);
    post(
        &mut fixture.control,
        &["select_policy/mlp", events::ACTIVATE],
    );
    assert_eq!(*fixture.controller_id.lock().unwrap(), "mlp");
    assert_eq!(*fixture.source_id.lock().unwrap(), "mlp");
    assert!(fixture.control.status().stand);
    post(&mut fixture.control, &[events::ACTIVATE]);
    assert!(!fixture.control.status().stand);
    assert_eq!(fixture.control.mode(), Mode::Active);
    post(&mut fixture.control, &[events::SESSION_CLIP_FINISHED]);
    assert!(fixture.control.status().stand);
    post(&mut fixture.control, &["select_policy/transformer"]);
    assert_eq!(*fixture.controller_id.lock().unwrap(), "transformer");
}

#[test]
fn protective_events_and_hold_win_over_eof_selection_and_activation_in_either_order() {
    for event in [
        events::DAMP,
        events::ESTOP,
        events::ZERO_TORQUE,
        events::HOLD,
    ] {
        for reverse in [false, true] {
            let mut fixture = active();
            let mut events = vec![
                events::SESSION_CLIP_FINISHED,
                "select_policy/mlp",
                events::ACTIVATE,
                event,
            ];
            if reverse {
                events.reverse();
            }
            post(&mut fixture.control, &events);
            assert_eq!(*fixture.controller_id.lock().unwrap(), "transformer");
            if event == events::HOLD {
                ticks(&mut fixture.control, 220);
                assert_eq!(fixture.control.mode(), Mode::Hold);
            } else {
                assert_ne!(fixture.control.mode(), Mode::Active);
            }
        }
    }
}

#[test]
fn unsettled_walker_refuses_selection_and_a_source_mismatch_faults() {
    let mut fixture = active();
    post(&mut fixture.control, &[events::STAND]);
    fixture.probe.lock().not_ready = Some("decelerating".into());
    post(&mut fixture.control, &["select_policy/mlp"]);
    assert_eq!(*fixture.controller_id.lock().unwrap(), "transformer");
    fixture.probe.lock().not_ready = None;
    *fixture.fail_source.lock().unwrap() = true;
    post(&mut fixture.control, &["select_policy/mlp"]);
    assert_ne!(fixture.control.mode(), Mode::Active);
    assert_eq!(*fixture.source_id.lock().unwrap(), "transformer");
}

#[test]
fn selection_cancels_old_pending_activation_before_it_can_fire() {
    let mut fixture = active();
    post(&mut fixture.control, &[events::HOLD]);
    ticks(&mut fixture.control, 220);
    assert_eq!(fixture.control.mode(), Mode::Hold);
    fixture.probe.lock().not_ready = Some("preparing".into());
    post(&mut fixture.control, &[events::ACTIVATE]);
    assert_eq!(fixture.control.mode(), Mode::Hold);
    fixture.probe.lock().not_ready = None;
    post(&mut fixture.control, &["select_policy/mlp"]);
    ticks(&mut fixture.control, 30);
    assert_eq!(fixture.control.mode(), Mode::Hold);
    assert_eq!(*fixture.controller_id.lock().unwrap(), "transformer");
}
