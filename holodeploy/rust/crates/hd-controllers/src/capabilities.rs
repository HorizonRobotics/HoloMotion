//! Pure configuration inspection; never loads a model or opens a transport.
use anyhow::{bail, ensure, Result};
use hd_core::config::ValueExt;
use hd_core::{ActionSpec, ControllerCapabilities, RobotSpec};
use serde_yaml::Value;

pub fn builtin_capabilities(robot: &RobotSpec, cfg: &Value) -> Result<ControllerCapabilities> {
    let hz = cfg.f64_or("control_hz", 50.);
    ensure!(
        hz.is_finite() && hz > 0.,
        "control_hz must be positive and finite"
    );
    let dt = (1e9 / hz).round() as i64;
    let mut inputs = Vec::new();
    match cfg.str_or("kind", "") {
        "hold" if cfg.bool_or("follow_reference", true) => {
            inputs.push(ActionSpec::joint_targets(robot, dt));
            inputs.push(ActionSpec::joint_reference(robot, 0, dt));
        }
        "hold" => {}
        "supermimic_mlp"
        | "supermimic_transformer"
        | "supermimic_heft"
        | "holomotion_1_5"
        | "supermimic_session" => {
            ensure!(hz == 50., "SuperMimic requires 50 Hz");
            let mut spec = ActionSpec::joint_reference(robot, 1, dt);
            spec.channels.push("root".into());
            inputs.push(spec);
        }
        "onnx_tracker" => {
            let terms: Vec<&str> = cfg
                .at("observations")
                .and_then(Value::as_sequence)
                .into_iter()
                .flatten()
                .filter_map(|v| v.at("term").and_then(Value::as_str))
                .collect();
            if terms.contains(&"velocity_command") {
                inputs.push(ActionSpec::velocity(robot, dt));
            }
            if terms
                .iter()
                .any(|s| matches!(*s, "ref_dof_pos" | "ref_dof_pos_rel"))
            {
                inputs.push(ActionSpec::joint_targets(robot, dt));
                inputs.push(ActionSpec::joint_reference(robot, 0, dt));
            } else if terms.contains(&"ref_dof_vel") {
                let mut spec = ActionSpec::joint_reference(robot, 0, dt);
                spec.channels.push("velocities".into());
                inputs.push(spec);
            }
            if terms.contains(&"ref_dof_vel") {
                for spec in &mut inputs {
                    if spec.schema == hd_core::JOINT_REFERENCE_SCHEMA
                        && !spec.channels.iter().any(|c| c == "velocities")
                    {
                        spec.channels.push("velocities".into());
                    }
                }
                inputs.retain(|s| s.schema != hd_core::JOINT_TARGETS_SCHEMA);
            }
        }
        "holomotion_motion" | "holomotion_link" => {
            let fps = cfg.f64_or("reference_fps", 50.);
            ensure!(
                fps.is_finite() && fps > 0.,
                "reference_fps must be positive and finite"
            );
            let mut spec = ActionSpec::joint_reference(robot, 13, dt);
            spec.reference_dt_ns = Some((1e9 / fps).round() as i64);
            spec.channels.push("root".into());
            inputs.push(spec);
        }
        "holomotion_v21_flow" => {
            let fps = cfg.f64_or("reference_fps", 50.);
            ensure!(
                (hz - 50.).abs() < 1e-6 && (fps - 50.).abs() < 1e-6,
                "HoloMotion v2.1 Flow requires 50 Hz control_hz and 50 Hz reference_fps"
            );
            let mut spec = ActionSpec::joint_reference(robot, 13, dt);
            spec.reference_dt_ns = Some((1e9 / fps).round() as i64);
            spec.channels.push("root".into());
            inputs.push(spec);
        }
        "sonic" => {
            inputs.push(ActionSpec::joint_targets(robot, dt));
            inputs.push(ActionSpec::joint_reference(robot, 0, dt));
            if let Some(sha) = cfg
                .at("sha256")
                .and_then(|v| v.at("decoder"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                let s = ActionSpec::sonic_latent(robot, dt, sha);
                s.validate(true)?;
                inputs.push(s);
            }
        }
        other => bail!("unknown controller kind {other}"),
    }
    Ok(ControllerCapabilities {
        inputs,
        accepts_legacy: true,
    })
}
