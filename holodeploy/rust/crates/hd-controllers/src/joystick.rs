use std::collections::BTreeMap;

use anyhow::{anyhow, ensure, Result};
use hd_core::config::ValueExt;
use hd_core::{CommandFrame, Controller, ControllerInfo, JointCommand, RobotState, Telemetry};
use serde_yaml::Value;

pub fn walking_config(config: &Value) -> Result<Option<Value>> {
    let Some(walking) = config.at("joystick").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    ensure!(
        walking.is_mapping(),
        "controller.joystick must be a mapping"
    );
    if !walking.bool_or("enabled", true) {
        return Ok(None);
    }
    ensure!(
        walking.at("joystick").is_none(),
        "nested joystick controllers are forbidden"
    );
    ensure!(
        walking.str_or("kind", "") == "supermimic_transformer",
        "joystick walking currently requires the validated supermimic_transformer adapter"
    );
    ensure!(
        walking
            .at("stand_walk")
            .is_some_and(|value| value.is_mapping() && value.bool_or("enabled", true)),
        "joystick controller requires enabled stand_walk"
    );
    let mut walking = walking.clone();
    for key in ["providers", "allow_cpu_fallback", "require_pinned_sha256"] {
        if walking.at(key).is_none() {
            if let Some(value) = config.at(key) {
                walking[key] = value.clone();
            }
        }
    }
    Ok(Some(walking))
}

pub struct JoystickController {
    primary: Box<dyn Controller>,
    walking: Box<dyn Controller>,
    primary_kind: String,
    walking_kind: String,
    walk_mode: bool,
    switching: bool,
    blend_from: Option<JointCommand>,
    last_command: Option<JointCommand>,
    blend_tick: usize,
    blend_steps: usize,
    velocity: [f64; 3],
    neutral_rearm: bool,
    awaiting_neutral: bool,
}

impl JoystickController {
    pub fn new(
        primary: Box<dyn Controller>,
        walking: Box<dyn Controller>,
        blend_s: f64,
    ) -> Result<Self> {
        let primary_info = primary.info();
        let walking_info = walking.info();
        ensure!(
            primary_info.control_hz.is_finite()
                && primary_info.control_hz > 0.
                && primary_info.control_hz == walking_info.control_hz,
            "joystick and primary controller rates must be positive, finite and match"
        );
        ensure!(
            primary_info.default_q.len() == walking_info.default_q.len(),
            "joystick and primary joint counts must match"
        );
        ensure!(
            blend_s.is_finite() && (0.2..=3.0).contains(&blend_s),
            "joystick transition_s must be finite and in [0.2, 3.0]"
        );
        Ok(Self {
            primary,
            walking,
            primary_kind: primary_info.kind,
            walking_kind: walking_info.kind,
            walk_mode: false,
            switching: false,
            blend_from: None,
            last_command: None,
            blend_tick: 0,
            blend_steps: (blend_s * primary_info.control_hz).ceil() as usize,
            velocity: [0.; 3],
            neutral_rearm: false,
            awaiting_neutral: false,
        })
    }

    pub fn require_neutral_rearm(&mut self) { self.neutral_rearm = true; }

    fn current(&self) -> &dyn Controller {
        if self.walk_mode {
            self.walking.as_ref()
        } else {
            self.primary.as_ref()
        }
    }

    fn neutral(&self) -> bool {
        self.velocity
            .iter()
            .all(|value| value.is_finite() && value.abs() < 1e-4)
    }

    fn begin_switch(&mut self, state: &RobotState) -> Result<()> {
        self.blend_from = Some(self.last_command.clone().unwrap_or_else(|| {
            let info = self.primary.info();
            JointCommand::new(state.q.clone(), info.kp, info.kd)
        }));
        if self.walk_mode {
            self.walking.reset(state)?;
            self.walking
                .stand_ready(state)
                .map_err(|why| anyhow!(why))?;
            self.walking.set_stand(true);
        } else {
            self.primary.reset(state)?;
        }
        self.blend_tick = 0;
        self.switching = false;
        Ok(())
    }
}

fn blend_command(previous: &JointCommand, next: &mut JointCommand, weight: f64) -> Result<()> {
    let joints = previous.q.len();
    for command in [previous, &*next] {
        for values in [
            &command.q,
            &command.dq,
            &command.kp,
            &command.kd,
            &command.tau_ff,
        ] {
            ensure!(
                values.len() == joints && values.iter().all(|value| value.is_finite()),
                "invalid joystick transition command"
            );
        }
        ensure!(
            command
                .kp
                .iter()
                .chain(&command.kd)
                .all(|value| *value >= 0.),
            "negative joystick transition gains"
        );
    }
    if weight == 0. {
        next.clone_from(previous);
        return Ok(());
    }
    for joint in 0..joints {
        let kp = (1. - weight) * previous.kp[joint] + weight * next.kp[joint];
        let kd = (1. - weight) * previous.kd[joint] + weight * next.kd[joint];
        next.q[joint] = if kp > 0. {
            ((1. - weight) * previous.kp[joint] * previous.q[joint]
                + weight * next.kp[joint] * next.q[joint])
                / kp
        } else {
            next.q[joint]
        };
        next.dq[joint] = if kd > 0. {
            ((1. - weight) * previous.kd[joint] * previous.dq[joint]
                + weight * next.kd[joint] * next.dq[joint])
                / kd
        } else {
            next.dq[joint]
        };
        next.kp[joint] = kp;
        next.kd[joint] = kd;
        next.tau_ff[joint] = (1. - weight) * previous.tau_ff[joint] + weight * next.tau_ff[joint];
    }
    Ok(())
}

impl Controller for JoystickController {
    fn policy_ids(&self) -> &[String] { self.primary.policy_ids() }
    fn selected_policy(&self) -> Option<&str> { self.primary.selected_policy() }
    fn select_policy(&mut self, id: &str, state: &RobotState) -> Result<()> {
        ensure!(self.walk_mode && !self.switching && self.blend_from.is_none()
            && !self.awaiting_neutral && self.neutral(), "stop walking, center sticks and finish the transition before selecting a policy");
        self.walking.activation_ready(state).map_err(|why| anyhow!(why))?;
        self.primary.select_policy(id, state)
    }
    fn info(&self) -> ControllerInfo {
        let mut info = self.primary.info();
        let walking = self.walking.info();
        info.model_files.extend(
            walking
                .model_files
                .into_iter()
                .map(|(key, value)| (format!("joystick.{key}"), value)),
        );
        info.model_sha256.extend(
            walking
                .model_sha256
                .into_iter()
                .map(|(key, value)| (format!("joystick.{key}"), value)),
        );
        info
    }

    fn load(&mut self) -> Result<()> {
        self.primary.load()?;
        self.walking.load()?;
        let primary = self.primary.info();
        let walking = self.walking.info();
        ensure!(
            primary.control_hz == walking.control_hz
                && primary.default_q.len() == walking.default_q.len(),
            "loaded joystick and primary controller rates/joint counts must match"
        );
        if self.neutral_rearm {
            let state = RobotState::at_pose(&walking.default_q);
            self.walking.reset(&state)?;
            self.walking.stand_ready(&state).map_err(|why| anyhow!(why))?;
            self.walking.set_stand(true);
            for _ in 0..10 {
                let command = self.walking.step(&state, &CommandFrame::default())?;
                ensure!(command.q.iter().chain(&command.dq).chain(&command.kp)
                    .chain(&command.kd).chain(&command.tau_ff).all(|value| value.is_finite()),
                    "non-finite joystick warmup output");
            }
            self.walking.reset(&state)?;
        }
        Ok(())
    }

    fn reset(&mut self, state: &RobotState) -> Result<()> {
        self.primary.reset(state)?;
        self.walking.reset(state)?;
        self.walk_mode = false;
        self.switching = false;
        self.blend_from = None;
        self.last_command = None;
        self.blend_tick = self.blend_steps;
        self.velocity = [0.; 3];
        self.awaiting_neutral = false;
        Ok(())
    }

    fn prepare(&mut self, state: &RobotState) {
        self.primary.prepare(state);
    }

    fn observe_command(&mut self, frame: &CommandFrame) {
        self.velocity = frame.velocity.unwrap_or([0.; 3]);
        self.primary.observe_command(frame);
        if self.walk_mode {
            self.walking.observe_command(frame);
        }
    }

    fn activation_ready(&mut self, state: &RobotState) -> std::result::Result<(), String> {
        if self.walk_mode {
            if self.switching || self.blend_from.is_some() || self.awaiting_neutral || !self.neutral() {
                return Err(
                    "center sticks and finish the joystick transition before tracking".into(),
                );
            }
            self.walking.activation_ready(state)?;
        }
        self.primary.activation_ready(state)
    }

    fn stand_ready(&mut self, state: &RobotState) -> std::result::Result<(), String> {
        if !self.walk_mode && (self.switching || self.blend_from.is_some()) {
            return Err("controller transition is still in progress".into());
        }
        self.walking.stand_ready(state)
    }

    fn set_stand(&mut self, on: bool) {
        if on != self.walk_mode {
            self.walk_mode = on;
            self.switching = true;
            self.awaiting_neutral = on && self.neutral_rearm;
        }
    }

    fn step(&mut self, state: &RobotState, frame: &CommandFrame) -> Result<JointCommand> {
        if self.switching {
            self.begin_switch(state)?;
        }
        if self.awaiting_neutral && self.blend_from.is_none() && self.neutral() {
            self.awaiting_neutral = false;
        }
        let mut walking_frame;
        let frame = if self.walk_mode && (self.blend_from.is_some() || self.awaiting_neutral) {
            walking_frame = frame.clone();
            walking_frame.velocity = Some([0.; 3]);
            &walking_frame
        } else {
            frame
        };
        let current = if self.walk_mode {
            &mut self.walking
        } else {
            &mut self.primary
        };
        current.observe_command(frame);
        let mut command = current.step(state, frame)?;
        if let Some(previous) = &self.blend_from {
            let fraction = (self.blend_tick as f64 / self.blend_steps as f64).min(1.);
            blend_command(
                previous,
                &mut command,
                fraction * fraction * (3. - 2. * fraction),
            )?;
            if self.blend_tick >= self.blend_steps {
                self.blend_from = None;
            }
            self.blend_tick += 1;
        }
        self.last_command = Some(command.clone());
        Ok(command)
    }

    fn telemetry(&self) -> BTreeMap<String, Telemetry> {
        let mut telemetry = self.current().telemetry();
        if let Some(id) = self.primary.selected_policy() {
            telemetry.insert("selected_policy".into(), Telemetry::Str(id.into()));
            telemetry.insert("joystick_awaiting_neutral".into(), Telemetry::I64(self.awaiting_neutral as i64));
        }
        telemetry.insert(
            "joystick_mode".into(),
            Telemetry::I64(self.walk_mode as i64),
        );
        telemetry.insert(
            "joystick_transition".into(),
            Telemetry::I64((self.switching || self.blend_from.is_some()) as i64),
        );
        telemetry.insert(
            "execution_controller".into(),
            Telemetry::Str(
                if self.walk_mode {
                    &self.walking_kind
                } else {
                    &self.primary_kind
                }
                .clone(),
            ),
        );
        telemetry
    }

    fn reference_qpos(&self) -> Option<&[f32]> {
        self.current().reference_qpos()
    }
    fn reference_identity(&self) -> hd_core::ReferenceIdentity {
        self.current().reference_identity()
    }
    fn execution_trace(&self) -> hd_core::actions::ControllerTrace<'_> {
        self.current().execution_trace()
    }
    fn feedback(&self) -> BTreeMap<String, Vec<f64>> {
        self.current().feedback()
    }

    fn close(&mut self) {
        self.primary.close();
        self.walking.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Calls {
        resets: usize,
        steps: usize,
        velocity: Option<[f64; 3]>,
        ready: bool,
    }

    struct Fake {
        command: JointCommand,
        calls: Arc<Mutex<Calls>>,
    }

    impl Controller for Fake {
        fn info(&self) -> ControllerInfo {
            ControllerInfo {
                capabilities: Default::default(),
                name: "fake".into(),
                kind: "fake".into(),
                control_hz: 50.,
                default_q: vec![0.; 2],
                kp: self.command.kp.clone(),
                kd: self.command.kd.clone(),
                model_files: BTreeMap::from([("policy".into(), "fake.onnx".into())]),
                model_sha256: BTreeMap::from([("policy".into(), "pin".into())]),
                compatible_robots: vec![],
            }
        }
        fn load(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset(&mut self, _: &RobotState) -> Result<()> {
            self.calls.lock().unwrap().resets += 1;
            Ok(())
        }
        fn step(&mut self, _: &RobotState, frame: &CommandFrame) -> Result<JointCommand> {
            let mut calls = self.calls.lock().unwrap();
            calls.steps += 1;
            calls.velocity = frame.velocity;
            Ok(self.command.clone())
        }
        fn stand_ready(&mut self, _: &RobotState) -> std::result::Result<(), String> {
            Ok(())
        }
        fn activation_ready(&mut self, _: &RobotState) -> std::result::Result<(), String> {
            if self.calls.lock().unwrap().ready {
                Ok(())
            } else {
                Err("not ready".into())
            }
        }
    }

    fn setup() -> (JoystickController, Arc<Mutex<Calls>>, Arc<Mutex<Calls>>) {
        let primary_calls = Arc::new(Mutex::new(Calls {
            ready: true,
            ..Default::default()
        }));
        let walking_calls = Arc::new(Mutex::new(Calls {
            ready: true,
            ..Default::default()
        }));
        let primary = Box::new(Fake {
            command: JointCommand::new(vec![0.1; 2], vec![40.; 2], vec![2.; 2]),
            calls: primary_calls.clone(),
        });
        let walking = Box::new(Fake {
            command: JointCommand::new(vec![0.4; 2], vec![60.; 2], vec![3.; 2]),
            calls: walking_calls.clone(),
        });
        (
            JoystickController::new(primary, walking, 0.2).unwrap(),
            primary_calls,
            walking_calls,
        )
    }

    #[test]
    fn only_selected_controller_steps_and_switches_reset_target_memory() {
        let (mut controller, primary, walking) = setup();
        let state = RobotState::at_pose(&[0.; 2]);
        let frame = CommandFrame::default();
        controller.reset(&state).unwrap();
        let previous = controller.step(&state, &frame).unwrap();
        controller.set_stand(true);
        let entry = controller.step(&state, &frame).unwrap();
        assert_eq!(entry.q, previous.q);
        assert_eq!(entry.kp, previous.kp);
        for _ in 0..10 {
            controller.step(&state, &frame).unwrap();
        }
        assert_eq!(primary.lock().unwrap().steps, 1);
        assert_eq!(walking.lock().unwrap().steps, 11);
        assert_eq!(walking.lock().unwrap().resets, 2);
        controller.activation_ready(&state).unwrap();
        let previous = controller.last_command.clone().unwrap();
        controller.set_stand(false);
        let entry = controller.step(&state, &frame).unwrap();
        assert_eq!(entry.q, previous.q);
        assert_eq!(entry.kp, previous.kp);
        assert_eq!(primary.lock().unwrap().resets, 2);
        assert_eq!(controller.info().model_files.len(), 2);
        assert_eq!(controller.info().model_sha256["joystick.policy"], "pin");
    }

    #[test]
    fn transition_zeroes_motion_and_reentry_requires_neutral_and_both_gates() {
        let (mut controller, primary, walking) = setup();
        let state = RobotState::at_pose(&[0.; 2]);
        let mut frame = CommandFrame {
            velocity: Some([0.2, 0., 0.]),
            ..Default::default()
        };
        controller.reset(&state).unwrap();
        controller.set_stand(true);
        for _ in 0..11 {
            controller.observe_command(&frame);
            assert!(controller.activation_ready(&state).is_err());
            controller.step(&state, &frame).unwrap();
            assert_eq!(walking.lock().unwrap().velocity, Some([0.; 3]));
        }
        controller.step(&state, &frame).unwrap();
        assert_eq!(walking.lock().unwrap().velocity, frame.velocity);
        assert!(controller.activation_ready(&state).is_err());
        frame.velocity = None;
        controller.observe_command(&frame);
        walking.lock().unwrap().ready = false;
        assert!(controller.activation_ready(&state).is_err());
        walking.lock().unwrap().ready = true;
        primary.lock().unwrap().ready = false;
        assert!(controller.activation_ready(&state).is_err());
        primary.lock().unwrap().ready = true;
        controller.activation_ready(&state).unwrap();
        controller.reset(&state).unwrap();
        assert!(!controller.walk_mode);
        assert!(controller.last_command.is_none());
    }

    #[test]
    fn blending_is_linear_in_pd_torque_not_in_position_and_gain_products() {
        let mut previous = JointCommand::new(vec![0.1], vec![40.], vec![2.]);
        previous.dq[0] = 0.3;
        previous.tau_ff[0] = 1.;
        let mut next = JointCommand::new(vec![0.6], vec![80.], vec![3.]);
        next.dq[0] = -0.1;
        next.tau_ff[0] = 2.;
        let torque = |command: &JointCommand| {
            command.kp[0] * (command.q[0] - 0.4)
                + command.kd[0] * (command.dq[0] - 0.7)
                + command.tau_ff[0]
        };
        let expected = 0.7 * torque(&previous) + 0.3 * torque(&next);
        blend_command(&previous, &mut next, 0.3).unwrap();
        assert!((torque(&next) - expected).abs() < 1e-12);
        next.q[0] = f64::NAN;
        assert!(blend_command(&previous, &mut next, 0.3).is_err());
    }

    #[test]
    fn session_rearm_requires_centered_sticks_after_blend_before_walking() {
        let (mut controller, _, walking) = setup();
        controller.require_neutral_rearm();
        let state = RobotState::at_pose(&[0.; 2]);
        let mut frame = CommandFrame { velocity: Some([0.2, 0., 0.]), ..Default::default() };
        controller.reset(&state).unwrap();
        controller.set_stand(true);
        for _ in 0..30 {
            controller.observe_command(&frame);
            controller.step(&state, &frame).unwrap();
            assert_eq!(walking.lock().unwrap().velocity, Some([0.; 3]));
            assert!(controller.activation_ready(&state).is_err());
            assert!(controller.select_policy("mlp", &state).is_err());
        }
        frame.velocity = None;
        controller.observe_command(&frame);
        controller.step(&state, &frame).unwrap();
        controller.activation_ready(&state).unwrap();
        frame.velocity = Some([0.2, 0., 0.]);
        controller.observe_command(&frame);
        controller.step(&state, &frame).unwrap();
        assert_eq!(walking.lock().unwrap().velocity, frame.velocity);
    }

    #[test]
    fn walking_config_inherits_provider_without_allowing_recursive_or_static_walker() {
        let mut config: Value = serde_yaml::from_str("providers: tensorrt\nallow_cpu_fallback: false\njoystick:\n  kind: supermimic_transformer\n  stand_walk: {library: gait.yaml}").unwrap();
        let walking = walking_config(&config).unwrap().unwrap();
        assert_eq!(walking["providers"], Value::from("tensorrt"));
        assert_eq!(walking["allow_cpu_fallback"], Value::from(false));
        config["joystick"]["stand_walk"]["enabled"] = Value::from(false);
        assert!(walking_config(&config).is_err());
        config["joystick"]["enabled"] = Value::from(false);
        assert!(walking_config(&config).unwrap().is_none());
        config["joystick"]["enabled"] = Value::from(true);
        config["joystick"]["joystick"] = Value::Null;
        assert!(walking_config(&config).is_err());
    }
}
