#[cfg(feature = "onnx")]
use std::collections::BTreeMap;
use std::collections::BTreeSet;

use anyhow::{anyhow, ensure, Result};
use hd_core::config::{expand_env, load_yaml, ValueExt};
#[cfg(feature = "onnx")]
use hd_core::{
    CommandFrame, Controller, ControllerInfo, JointCommand, RobotSpec, RobotState, Telemetry,
};
use serde_yaml::Value;

pub struct Entry {
    pub id: String,
    pub controller: Value,
    pub clip: Value,
}

pub fn entries(config: &Value) -> Result<Vec<Entry>> {
    let catalog = expand_env(&load_yaml(config.str_or("catalog", ""))?);
    ensure!(
        catalog.i64_or("version", 0) == 1,
        "session catalog requires version: 1"
    );
    let policies = catalog
        .at("policies")
        .and_then(Value::as_sequence)
        .ok_or_else(|| anyhow!("session catalog requires a policies list"))?;
    ensure!(
        (1..=6).contains(&policies.len()),
        "session requires 1..6 preloaded policies"
    );
    let mut ids = BTreeSet::new();
    let mut result = Vec::new();
    for policy in policies {
        let id = policy.str_or("id", "");
        ensure!(
            !id.is_empty()
                && id.len() <= 48
                && id
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'),
            "invalid session policy id"
        );
        ensure!(
            ids.insert(id.to_string()),
            "duplicate session policy id: {id}"
        );
        let mut controller = policy
            .at("controller")
            .cloned()
            .ok_or_else(|| anyhow!("{id}: missing controller"))?;
        ensure!(
            matches!(
                controller.str_or("kind", ""),
                "supermimic_mlp" | "supermimic_transformer"
            ),
            "{id}: only SuperMimic policies are supported"
        );
        ensure!(
            controller.at("joystick").is_none(),
            "{id}: nested joystick is not allowed"
        );
        for key in [
            "providers",
            "allow_cpu_fallback",
            "require_pinned_sha256",
            "control_hz",
        ] {
            if let Some(value) = config.at(key) {
                controller[key] = value.clone();
            }
        }
        ensure!(
            controller.f64_or("control_hz", 50.) == 50.,
            "session requires 50 Hz"
        );
        let clip = policy
            .at("clip")
            .cloned()
            .ok_or_else(|| anyhow!("{id}: missing pinned clip"))?;
        ensure!(
            clip.at("clip")
                .and_then(Value::as_str)
                .is_some_and(|path| !path.is_empty())
                && clip.str_or("sha256", "").len() == 64
                && clip
                    .str_or("sha256", "")
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit()),
            "{id}: clip path and SHA-256 are required"
        );
        result.push(Entry {
            id: id.into(),
            controller,
            clip,
        });
    }
    let initial = config.str_or("initial_policy", "");
    ensure!(
        result.iter().any(|entry| entry.id == initial),
        "initial_policy is not in the session catalog"
    );
    Ok(result)
}

#[cfg(feature = "onnx")]
pub struct PolicyBank {
    ids: Vec<String>,
    policies: Vec<Box<dyn Controller>>,
    warmup_frames: Vec<CommandFrame>,
    selected: usize,
    info: ControllerInfo,
}

#[cfg(feature = "onnx")]
impl PolicyBank {
    pub fn new(robot: &RobotSpec, config: &Value) -> Result<Self> {
        let entries = entries(config)?;
        let mut policies = Vec::new();
        let mut warmup_frames = Vec::new();
        let mut ids = Vec::new();
        for entry in entries {
            let manifest = load_yaml(entry.controller.str_or("manifest", ""))?;
            let default_q: Vec<f64> = serde_yaml::from_value(manifest["default_q"].clone())?;
            ensure!(default_q.len() == 29, "invalid session warmup pose");
            warmup_frames.push(crate::supermimic::static_frame(&default_q, 0));
            policies.push(crate::create_single_controller(robot, &entry.controller)?);
            ids.push(entry.id);
        }
        let selected = ids
            .iter()
            .position(|id| id == config.str_or("initial_policy", ""))
            .unwrap();
        let mut bank = Self {
            ids,
            policies,
            warmup_frames,
            selected,
            info: ControllerInfo::default(),
        };
        bank.refresh_info()?;
        Ok(bank)
    }

    fn refresh_info(&mut self) -> Result<()> {
        let mut info = self.policies[0].info();
        info.name = "supermimic_session".into();
        info.kind = "supermimic_session".into();
        info.model_files.clear();
        info.model_sha256.clear();
        for (id, policy) in self.ids.iter().zip(&self.policies) {
            let member = policy.info();
            ensure!(
                member.control_hz == 50.
                    && member.default_q == info.default_q
                    && member.kp == info.kp
                    && member.kd == info.kd,
                "{id}: session members must share rate, default pose and PD gains"
            );
            info.model_files.extend(
                member
                    .model_files
                    .into_iter()
                    .map(|(key, value)| (format!("policies.{id}.{key}"), value)),
            );
            info.model_sha256.extend(
                member
                    .model_sha256
                    .into_iter()
                    .map(|(key, value)| (format!("policies.{id}.{key}"), value)),
            );
        }
        self.info = info;
        Ok(())
    }
}

#[cfg(feature = "onnx")]
impl Controller for PolicyBank {
    fn info(&self) -> ControllerInfo {
        self.info.clone()
    }
    fn policy_ids(&self) -> &[String] {
        &self.ids
    }
    fn selected_policy(&self) -> Option<&str> {
        Some(&self.ids[self.selected])
    }
    fn select_policy(&mut self, id: &str, _state: &RobotState) -> Result<()> {
        self.selected = self
            .ids
            .iter()
            .position(|entry| entry == id)
            .ok_or_else(|| anyhow!("unknown policy: {id}"))?;
        Ok(())
    }
    fn load(&mut self) -> Result<()> {
        for (policy, frame) in self.policies.iter_mut().zip(&self.warmup_frames) {
            policy.load()?;
            let state = RobotState::at_pose(&policy.info().default_q);
            policy.reset(&state)?;
            policy.observe_command(frame);
            for _ in 0..10 {
                let command = policy.step(&state, frame)?;
                ensure!(
                    command
                        .q
                        .iter()
                        .chain(&command.dq)
                        .chain(&command.kp)
                        .chain(&command.kd)
                        .chain(&command.tau_ff)
                        .all(|value| value.is_finite()),
                    "non-finite session warmup output"
                );
            }
            policy.reset(&state)?;
        }
        self.refresh_info()
    }
    fn reset(&mut self, state: &RobotState) -> Result<()> {
        self.policies[self.selected].reset(state)
    }
    fn observe_command(&mut self, frame: &CommandFrame) {
        self.policies[self.selected].observe_command(frame);
    }
    fn prepare(&mut self, state: &RobotState) {
        self.policies[self.selected].prepare(state);
    }
    fn activation_ready(&mut self, state: &RobotState) -> std::result::Result<(), String> {
        self.policies[self.selected].activation_ready(state)
    }
    fn step(&mut self, state: &RobotState, frame: &CommandFrame) -> Result<JointCommand> {
        self.policies[self.selected].step(state, frame)
    }
    fn telemetry(&self) -> BTreeMap<String, Telemetry> {
        let mut values = self.policies[self.selected].telemetry();
        values.insert(
            "selected_policy".into(),
            Telemetry::Str(self.ids[self.selected].clone()),
        );
        values
    }
    fn reference_qpos(&self) -> Option<&[f32]> {
        self.policies[self.selected].reference_qpos()
    }
    fn reference_identity(&self) -> hd_core::ReferenceIdentity {
        self.policies[self.selected].reference_identity()
    }
    fn execution_trace(&self) -> hd_core::actions::ControllerTrace<'_> {
        self.policies[self.selected].execution_trace()
    }
    fn feedback(&self) -> BTreeMap<String, Vec<f64>> {
        self.policies[self.selected].feedback()
    }
    fn close(&mut self) {
        for policy in &mut self.policies {
            policy.close();
        }
    }
}
