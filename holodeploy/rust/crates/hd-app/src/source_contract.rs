//! Explicit producer contracts and event-only sources at the composition boundary.
use anyhow::{ensure, Result};
use hd_core::config::ValueExt;
use hd_core::{
    ActionSpec, CommandSource, PolicyObservation, RobotSpec, RobotState, SourceOutput, SourceRole,
};
use serde_yaml::Value;
use std::collections::BTreeMap;

pub fn events_only(cfg: &Value) -> bool {
    cfg.bool_or("events_only", false)
        || (matches!(cfg.str_or("kind", ""), "remote" | "keyboard")
            && !cfg.bool_or("locomotion", true))
        // headset controller buttons only (FSM / toggle events, never a frame)
        || (cfg.str_or("kind", "") == "operator_xr" && cfg.str_or("mode", "") == "buttons")
        || (cfg.str_or("kind", "") == "scripted"
            && cfg
                .at("steps")
                .and_then(Value::as_sequence)
                .is_some_and(|steps| {
                    steps.iter().all(|s| {
                        s.as_mapping().is_some_and(|m| {
                            m.keys().all(|k| matches!(k.as_str(), Some("t" | "events")))
                        })
                    })
                }))
}
pub fn wrap(inner: Box<dyn CommandSource>, cfg: &Value) -> Result<Box<dyn CommandSource>> {
    let spec = cfg
        .get("action_spec")
        .map(ActionSpec::from_value)
        .transpose()?;
    if let (Some(expected), Some(actual)) = (&spec, inner.action_spec()) {
        expected.accepts(actual)?;
    }
    let events_only = events_only(cfg);
    ensure!(
        !events_only || spec.is_none(),
        "event-only source cannot declare a body action_spec"
    );
    if spec.is_none() && !events_only {
        return Ok(inner);
    }
    Ok(Box::new(ConfiguredSource {
        inner,
        spec,
        events_only,
        required: cfg.bool_or("required_for_activation", false),
        last_error: Some("waiting for a valid declared action".into()),
    }))
}
struct ConfiguredSource {
    inner: Box<dyn CommandSource>,
    spec: Option<ActionSpec>,
    events_only: bool,
    required: bool,
    last_error: Option<String>,
}
impl CommandSource for ConfiguredSource {
    fn action_spec(&self) -> Option<&ActionSpec> {
        self.spec.as_ref()
    }
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn role(&self) -> SourceRole {
        self.inner.role()
    }
    fn start(&mut self) -> Result<()> {
        self.inner.start()
    }
    fn stop(&mut self) {
        self.inner.stop()
    }
    fn poll(&mut self, state: Option<&RobotState>, now: i64) -> SourceOutput {
        let mut out = self.inner.poll(state, now);
        if self.events_only {
            out.frame = None;
            out.active = false;
            out.engaged = false;
            return out;
        }
        let spec = self.spec.as_ref().unwrap();
        let result = if let Some(frame) = &out.frame {
            frame
                .action
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("declared source returned a legacy frame"))
                .and_then(|a| spec.accepts(&a.spec).and_then(|_| a.validate(now)))
        } else {
            Err(anyhow::anyhow!("no fresh declared action"))
        };
        self.last_error = result.err().map(|e| e.to_string());
        if let Some(error) = &self.last_error {
            out.frame = None;
            out.active = false;
            out.engaged = false;
            out.events.retain(|e| {
                [
                    hd_core::events::ESTOP,
                    hd_core::events::DAMP,
                    hd_core::events::ZERO_TORQUE,
                ]
                .contains(&e.as_str())
            });
            out.info.insert("action_contract".into(), error.clone());
        }
        out
    }
    fn validate_robot(&self, robot: &RobotSpec) -> Result<()> {
        self.inner.validate_robot(robot)
    }
    fn activation_ready(&self) -> std::result::Result<(), String> {
        if self.required {
            if let Some(e) = &self.last_error {
                return Err(e.clone());
            }
        }
        self.inner.activation_ready()
    }
    fn publish_feedback(&mut self, v: &BTreeMap<String, Vec<f64>>) {
        self.inner.publish_feedback(v)
    }
    fn notify_fsm(&mut self, v: &str) {
        self.inner.notify_fsm(v)
    }
    fn notify_refused(&mut self, v: &str) {
        self.inner.notify_refused(v)
    }
    fn observe(&mut self, v: &PolicyObservation) {
        self.inner.observe(v)
    }
    fn request_reset(&mut self) {
        self.last_error = Some("waiting for action after reset".into());
        self.inner.request_reset()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hd_core::CommandFrame;

    struct LegacyEventSource;
    impl CommandSource for LegacyEventSource {
        fn name(&self) -> &str {
            "events"
        }
        fn role(&self) -> SourceRole {
            SourceRole::Human
        }
        fn poll(&mut self, _: Option<&RobotState>, _: i64) -> SourceOutput {
            SourceOutput {
                frame: Some(CommandFrame::default()),
                active: true,
                engaged: true,
                events: vec![hd_core::events::ACTIVATE.into()],
                ..Default::default()
            }
        }
    }

    #[test]
    fn event_only_keyboard_and_remote_never_acquire_actuator_ownership() {
        for kind in ["keyboard", "remote"] {
            let cfg = serde_yaml::from_str(&format!("kind: {kind}\nlocomotion: false")).unwrap();
            let mut source = wrap(Box::new(LegacyEventSource), &cfg).unwrap();
            let output = source.poll(None, 10);
            assert!(output.frame.is_none());
            assert!(!output.active && !output.engaged);
            assert_eq!(output.events, [hd_core::events::ACTIVATE]);
        }
    }

    #[test]
    fn operator_buttons_mode_is_event_only() {
        let v = |y: &str| serde_yaml::from_str::<Value>(y).unwrap();
        assert!(events_only(&v("{kind: operator_xr, mode: buttons}")));
        assert!(!events_only(&v("{kind: operator_xr, mode: holomotion}")));
        assert!(!events_only(&v("{kind: operator_xr}")));
    }
}
