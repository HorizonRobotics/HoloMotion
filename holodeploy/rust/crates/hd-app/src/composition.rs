//! Compatibility checks before constructors, model loading or transport startup.
use anyhow::{anyhow, bail, ensure, Context, Result};
use hd_core::config::ValueExt;
use hd_core::{
    ActionAdapter, ActionSpec, CommandSource, ControllerCapabilities, ControllerInfo, RobotSpec,
};
use serde_yaml::Value;

fn controller_compatibility(cfg: &Value, robot: &RobotSpec) -> Result<()> {
    if let Some(names) = cfg
        .at("controller.compatible_robots")
        .and_then(Value::as_sequence)
    {
        ensure!(
            names.is_empty()
                || names
                    .iter()
                    .any(|v| v.as_str() == Some(&robot.name) || v.as_str() == Some(&robot.family)),
            "controller is not compatible with robot '{}'",
            robot.name
        );
    }
    Ok(())
}

/// Configuration-only validation used by plan/validate. Custom implementations
/// declare controller.capabilities.inputs; executable factories are injected separately.
pub fn validate_profile_composition(cfg: &Value) -> Result<()> {
    let robot = RobotSpec::from_value(
        cfg.at("robot")
            .ok_or_else(|| anyhow!("profile has no robot"))?,
    )?;
    validate_asset_manifests(cfg)?;
    controller_compatibility(cfg, &robot)?;
    let cc = cfg
        .at("controller")
        .ok_or_else(|| anyhow!("profile has no controller"))?;
    let caps = match hd_controllers::builtin_capabilities(&robot, cc) {
        Ok(c) => c,
        Err(e) if cc.at("capabilities.inputs").is_some() => {
            let _ = e;
            declared_capabilities(cc.at("capabilities").unwrap())?
        }
        Err(e) => return Err(e),
    };
    let hz = cc.f64_or("control_hz", 50.0);
    validate(cfg, &robot, &caps, hz, false)
}

pub fn declared_capabilities(v: &Value) -> Result<ControllerCapabilities> {
    let inputs = v
        .at("inputs")
        .and_then(Value::as_sequence)
        .ok_or_else(|| anyhow!("controller.capabilities.inputs must be a list"))?;
    Ok(ControllerCapabilities {
        inputs: inputs
            .iter()
            .map(ActionSpec::from_consumer_value)
            .collect::<Result<_>>()?,
        accepts_legacy: v.bool_or("accepts_legacy", false),
    })
}

pub fn validate_composition(cfg: &Value, robot: &RobotSpec, info: &ControllerInfo) -> Result<()> {
    validate_with_dependencies(cfg, robot, info, false)
}

pub fn validate_with_dependencies(
    cfg: &Value,
    robot: &RobotSpec,
    info: &ControllerInfo,
    injected_observation: bool,
) -> Result<()> {
    validate_asset_manifests(cfg)?;
    controller_compatibility(cfg, robot)?;
    ensure!(
        info.compatible_robots.is_empty()
            || info
                .compatible_robots
                .iter()
                .any(|name| name == &robot.name || name == &robot.family),
        "controller implementation is not compatible with robot '{}'",
        robot.name
    );
    for (name, values) in [
        ("default_q", &info.default_q),
        ("kp", &info.kp),
        ("kd", &info.kd),
    ] {
        ensure!(
            values.is_empty()
                || (values.len() == robot.num_joints() && values.iter().all(|v| v.is_finite())),
            "controller {name} must be finite and match robot joint count"
        );
    }
    for input in &info.capabilities.inputs {
        input.validate(true)?;
        ensure!(
            input.robot == robot.name && input.joint_names == robot.joint_names,
            "controller input contract robot or joint order mismatch"
        );
    }
    validate(
        cfg,
        robot,
        &info.capabilities,
        info.control_hz,
        injected_observation,
    )
}

fn validate(
    cfg: &Value,
    robot: &RobotSpec,
    caps: &ControllerCapabilities,
    hz: f64,
    _injected_observation: bool,
) -> Result<()> {
    ensure!(
        hz.is_finite() && hz > 0.0,
        "controller control_hz must be positive and finite"
    );
    let effective = cfg.f64_or("runtime.control_hz", hz);
    ensure!(effective.is_finite() && (effective - hz).abs() < 1e-6,
        "runtime.control_hz={effective} differs from controller rate {hz}; use an explicit resampling controller");
    let controller_kind = cfg.str_or("controller.kind", "");
    let joystick = hd_controllers::joystick::walking_config(&cfg["controller"])?;
    if controller_kind == "supermimic_session" {
        ensure!(joystick.is_some(), "session requires an independent joystick controller");
        hd_controllers::session::entries(&cfg["controller"])?;
        let sources = cfg.at("sources").and_then(Value::as_mapping).ok_or_else(|| anyhow!("session requires sources"))?;
        let session_sources: Vec<_> = sources.values().filter(|source| source.str_or("kind", "") == "supermimic_session_clip").collect();
        ensure!(session_sources.len() == 1, "session requires exactly one session clip source");
        let source = session_sources[0];
        ensure!(hd_core::config::resolve_path(source.str_or("catalog", "")) == hd_core::config::resolve_path(cfg.str_or("controller.catalog", ""))
            && source.str_or("initial_policy", "") == cfg.str_or("controller.initial_policy", ""),
            "session controller and clips must use the same catalog and initial policy");
        ensure!(source.at("action_spec").is_none() && !crate::source_contract::events_only(source), "session clip cannot be wrapped as a different action contract");
        ensure!(!source.str_or("menu_socket", "").is_empty(), "session requires menu_socket");
    }
    if let Some(walking) = &joystick {
        ensure!(walking.f64_or("control_hz", 50.) == hz, "joystick controller rate mismatch");
        if let Some(names) = walking.at("compatible_robots").and_then(Value::as_sequence) {
            ensure!(names.iter().any(|name| name.as_str() == Some(&robot.name) || name.as_str() == Some(&robot.family)),
                "joystick controller is not compatible with robot '{}'", robot.name);
        }
    }
    if let Some(sources) = cfg.at("sources").and_then(Value::as_mapping) {
        for (name, source) in sources {
            if source.is_null() {
                continue;
            }
            let name = name.as_str().unwrap_or("<invalid>");
            let kind = source.str_or("kind", "");
            ensure!(!kind.is_empty(), "source '{name}' lacks kind");
            if let Some(spec) = source.at("action_spec") {
                let producer =
                    ActionSpec::from_value(spec).with_context(|| format!("source '{name}'"))?;
                ensure!(
                    producer.robot == robot.name && producer.joint_names == robot.joint_names,
                    "source '{name}' action robot or joint order mismatch"
                );
                if caps.accepts(&producer).is_err() {
                    let adapted = declared_adapter_outputs(cfg, &producer)?;
                    ensure!(adapted.iter().any(|s| caps.accepts(s).is_ok()),
                        "source '{name}': no compatible controller input for {}; select an explicit ActionAdapter",
                        producer.schema);
                }
            } else {
                // Built-in legacy protocols have known semantics. Event-only remote
                // sources remain usable with any controller.
                match kind {
                    _ if crate::source_contract::events_only(source) => {},
                    "policy_client" if source.at("cameras").is_some() => anyhow::bail!("source '{name}': camera ObservationProvider is not supported by this body-only deployment"),
                    "operator_xr" => {
                        let mode = source.str_or("mode", "sonic");
                        ensure!(matches!((mode, controller_kind),
                            ("sonic", "sonic") | ("holomotion", "holomotion_motion") | ("holomotion", "holomotion_link") | ("holomotion", "holomotion_v21_flow")),
                            "source '{name}' operator_xr mode '{mode}' is incompatible with controller '{controller_kind}'; select a command adapter");
                    }
                    "sonic_zmq" => ensure!(controller_kind == "sonic",
                        "source '{name}' emits SONIC commands but controller is '{controller_kind}'"),
                    "supermimic_session_clip" => ensure!(controller_kind == "supermimic_session", "session source requires a session controller"),
                    "supermimic_clip" | "supermimic_live" => {
                        ensure!(matches!(controller_kind, "supermimic_mlp" | "supermimic_transformer" | "supermimic_heft" | "holomotion_1_5"),
                            "source '{name}' requires a SuperMimic controller");
                        if kind == "supermimic_live" {
                            crate::supermimic_live::SuperMimicLiveConfig::from_value(name, source)?;
                        }
                    }
                    "holomotion_clip" | "zmq_reference" => ensure!(
                        caps.inputs.iter().any(|s| s.schema == hd_core::JOINT_REFERENCE_SCHEMA)
                            && !matches!(controller_kind, "supermimic_mlp" | "supermimic_transformer" | "supermimic_heft" | "holomotion_1_5"),
                        "source '{name}' needs a joint-reference controller"),
                    "remote" | "keyboard" if source.bool_or("locomotion", true) => {
                        // HoloMotion walks on the sticks' `velocity` in its stand sub-mode
                        let stand_walk = matches!(controller_kind, "holomotion_motion" | "holomotion_link" | "holomotion_v21_flow" | "supermimic_mlp" | "supermimic_transformer" | "supermimic_heft" | "holomotion_1_5")
                            && cfg.at("controller.stand_walk").is_some_and(|w| !w.is_null() && w.bool_or("enabled", true));
                        ensure!(controller_kind == "sonic" || stand_walk || joystick.is_some(),
                            "source '{name}' emits SONIC locomotion; disable locomotion for event-only use or select an adapter");
                    }
                    _ => ensure!(caps.accepts_legacy,
                        "source '{name}' must declare action_spec for this controller"),
                }
            }
        }
    }
    Ok(())
}

fn declared_adapter_outputs(cfg: &Value, producer: &ActionSpec) -> Result<Vec<ActionSpec>> {
    let mut out = vec![];
    if let Some(adapters) = cfg.at("action_adapters").and_then(Value::as_sequence) {
        for a in adapters {
            let input = ActionSpec::from_consumer_value(
                a.at("input_spec")
                    .ok_or_else(|| anyhow!("adapter lacks input_spec"))?,
            )?;
            let output = ActionSpec::from_value(
                a.at("output_spec")
                    .ok_or_else(|| anyhow!("adapter lacks output_spec"))?,
            )?;
            if input.accepts(producer).is_ok() {
                out.push(output);
            }
        }
    }
    Ok(out)
}

/// Validate contracts exposed by constructed or injected sources. Configuration
/// validation cannot inspect `extra_sources` or factory-provided implementations.
pub fn validate_source_contracts(
    robot: &RobotSpec,
    caps: &ControllerCapabilities,
    sources: &[Box<dyn CommandSource>],
    adapters: &[Box<dyn ActionAdapter>],
) -> Result<()> {
    for source in sources {
        let Some(spec) = source.action_spec() else {
            continue;
        };
        spec.validate(false)
            .with_context(|| format!("source '{}' action contract", source.name()))?;
        ensure!(
            spec.robot == robot.name && spec.joint_names == robot.joint_names,
            "source '{}' action robot or joint order mismatch",
            source.name()
        );
        ensure!(
            caps.accepts(spec).is_ok()
                || adapters.iter().any(|a| a.input_spec().accepts(spec).is_ok()
                    && caps.accepts(a.output_spec()).is_ok()),
            "source '{}': action {} has no compatible controller input or executable adapter",
            source.name(),
            spec.schema
        );
    }
    Ok(())
}

/// Check actual injected adapters against the plan. Metadata alone never creates
/// an executable conversion; every conversion must exist in the composition root.
pub fn validate_adapters(
    cfg: &Value,
    caps: &ControllerCapabilities,
    adapters: &[Box<dyn ActionAdapter>],
) -> Result<()> {
    for adapter in adapters {
        adapter.input_spec().validate(true)?;
        caps.accepts(adapter.output_spec())?;
    }
    if let Some(declared) = cfg.at("action_adapters").and_then(Value::as_sequence) {
        for item in declared {
            let input = ActionSpec::from_consumer_value(
                item.at("input_spec")
                    .ok_or_else(|| anyhow!("adapter lacks input_spec"))?,
            )?;
            let output = ActionSpec::from_value(
                item.at("output_spec")
                    .ok_or_else(|| anyhow!("adapter lacks output_spec"))?,
            )?;
            ensure!(
                adapters
                    .iter()
                    .any(|a| a.input_spec() == &input && a.output_spec() == &output),
                "declared adapter {} -> {} has no injected implementation",
                input.schema,
                output.schema
            );
        }
    }
    if let Some(sources) = cfg.at("sources").and_then(Value::as_mapping) {
        for (_, source) in sources {
            let Some(v) = source.at("action_spec") else {
                continue;
            };
            let spec = ActionSpec::from_value(v)?;
            if caps.accepts(&spec).is_err()
                && !adapters.iter().any(|a| {
                    a.input_spec().accepts(&spec).is_ok() && caps.accepts(a.output_spec()).is_ok()
                })
            {
                bail!(
                    "action {} has no executable adapter to the controller",
                    spec.schema
                );
            }
        }
    }
    Ok(())
}


/// Explicit manifests supplement the existing weight pins; they never replace them.
pub fn asset_manifests(cfg: &Value) -> Result<Vec<(String, hd_core::AssetManifest)>> {
    let mut out = vec![];
    if let Some(v) = cfg.at("controller.assets").filter(|v| !v.is_null()) {
        out.push(("controller".into(), serde_yaml::from_value(v.clone())?));
    }
    if let Some(sources) = cfg.at("sources").and_then(Value::as_mapping) {
        for (name, source) in sources {
            if let Some(v) = source.get("assets").filter(|v| !v.is_null()) {
                out.push((
                    format!("source.{}", name.as_str().unwrap_or("?")),
                    serde_yaml::from_value(v.clone())?,
                ));
            }
        }
    }
    Ok(out)
}
fn validate_asset_manifests(cfg: &Value) -> Result<()> {
    for (owner, m) in asset_manifests(cfg)? {
        m.validate().with_context(|| format!("{owner} assets"))?;
        if owner == "controller" {
            ensure!(
                m.location == hd_core::AssetLocation::Local,
                "controller assets must be local"
            );
        }
    }
    Ok(())
}
pub fn verify_local_assets(cfg: &Value) -> Result<()> {
    for (owner, m) in asset_manifests(cfg)? {
        m.verify_local(&std::env::current_dir()?)
            .with_context(|| format!("{owner} assets"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_source_mismatch_fails_without_models_or_transport() {
        let mut cfg = crate::load_profile("profiles/sim_holomotion_v2.yaml", &[]).unwrap();
        cfg["controller"]["kind"] = Value::from("hold");
        cfg["sources"] = serde_yaml::from_str("{pico: {kind: sonic_zmq}}").unwrap();
        assert!(validate_profile_composition(&cfg)
            .unwrap_err()
            .to_string()
            .contains("SONIC"));
        cfg["sources"] =
            serde_yaml::from_str("{remote: {kind: remote, locomotion: false}}").unwrap();
        assert!(validate_profile_composition(&cfg).is_ok());
    }

    #[test]
    fn remote_sticks_need_sonic_or_the_holomotion_stand_walk() {
        let mut cfg = crate::load_profile("profiles/real_g1_backpack_holomotion_operator.yaml", &[]).unwrap();
        assert_eq!(cfg["sources"]["remote"]["locomotion"], Value::from(true));
        assert!(validate_profile_composition(&cfg).is_ok());
        cfg["controller"]["stand_walk"]["enabled"] = Value::from(false);
        assert!(validate_profile_composition(&cfg).unwrap_err().to_string().contains("SONIC locomotion"));
    }

    #[test]
    fn holomotion_v2_operator_profile_is_compatible() {
        // v2 uses the shared joystick controller; the operator_xr sidecar pipeline
        // must remain accepted for the primary link tracker.
        let cfg = crate::load_profile("profiles/real_g1_holomotion_v2_operator.yaml", &[]).unwrap();
        assert_eq!(cfg["sources"]["operator"]["mode"], Value::from("holomotion"));
        assert_eq!(cfg["sources"]["remote"]["locomotion"], Value::from(true));
        assert!(validate_profile_composition(&cfg).is_ok());
    }

    #[test]
    fn implementation_metadata_is_checked_even_when_profile_is_compatible() {
        let cfg = crate::load_profile("profiles/sim_holomotion_v2.yaml", &[]).unwrap();
        let robot = RobotSpec::from_value(cfg.at("robot").unwrap()).unwrap();
        let mut info = ControllerInfo {
            control_hz: 50.0,
            compatible_robots: vec!["different_robot".into()],
            capabilities: ControllerCapabilities {
                accepts_legacy: true,
                inputs: vec![],
            },
            ..Default::default()
        };
        assert!(validate_composition(&cfg, &robot, &info)
            .unwrap_err()
            .to_string()
            .contains("implementation"));
        info.compatible_robots = vec![robot.family.clone()];
        info.default_q = vec![0.0];
        assert!(validate_composition(&cfg, &robot, &info)
            .unwrap_err()
            .to_string()
            .contains("default_q"));
        info.default_q.clear();
        let mut input = ActionSpec::joint_targets(&robot, 20_000_000);
        input.joint_names.swap(0, 1);
        info.capabilities.inputs.push(input);
        assert!(validate_composition(&cfg, &robot, &info)
            .unwrap_err()
            .to_string()
            .contains("joint order"));
    }

    #[test]
    fn camera_name_cannot_be_silently_ignored() {
        let mut cfg = crate::load_profile("profiles/sim_holomotion_v2.yaml", &[]).unwrap();
        cfg["sources"] =
            serde_yaml::from_str("{learner: {kind: policy_client, cameras: [head_left]}}").unwrap();
        assert!(validate_profile_composition(&cfg)
            .unwrap_err()
            .to_string()
            .contains("ObservationProvider"));
    }
}
