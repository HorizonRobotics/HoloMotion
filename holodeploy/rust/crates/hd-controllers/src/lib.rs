//! Controllers and the controller factory (port of `python/holodeploy/controllers`).
//!
//! * [`HoldController`] (`kind: hold`) - model-free PD hold of a pose / incoming reference
//! * [`OnnxTrackerController`] (`kind: onnx_tracker`) - generic single-network ONNX policy
//! * [`HoloMotionController`] (`kind: holomotion_motion`) - HoloMotion v1.4.1 motion tracking
//! * [`HoloMotionLinkController`] (`kind: holomotion_link`) - HoloMotion v2.0 link motion tracking
//! * [`HoloMotionV21FlowController`] (`kind: holomotion_v21_flow`) - HoloMotion v2.1 Flow-BFM motion tracking
//!
//! [`create_controller`] dispatches on the `kind` key of the controller config.

use anyhow::{anyhow, bail, Result};
use hd_core::config::ValueExt;
use hd_core::{Controller, RobotSpec};
use serde_yaml::Value;

pub mod capabilities;
#[cfg(any(feature = "holomotion", feature = "onnx"))]
pub mod gait;
pub use capabilities::builtin_capabilities;
pub mod hold;
pub mod joystick;
pub mod session;
#[cfg(feature = "holomotion")]
pub mod holomotion;
#[cfg(feature = "holomotion")]
pub mod holomotion_link;
#[cfg(feature = "holomotion")]
pub mod holomotion_v21_flow;
#[cfg(any(feature = "holomotion", feature = "onnx"))]
pub mod rope_rollover;
#[cfg(feature = "onnx")]
pub mod onnx_tracker;
#[cfg(feature = "onnx")]
pub mod supermimic;

pub use hold::HoldController;
#[cfg(feature = "holomotion")]
pub use holomotion::HoloMotionController;
#[cfg(feature = "holomotion")]
pub use holomotion_link::HoloMotionLinkController;
#[cfg(feature = "holomotion")]
pub use holomotion_v21_flow::HoloMotionV21FlowController;
#[cfg(feature = "onnx")]
pub use onnx_tracker::OnnxTrackerController;

/// Controller kinds known to [`create_controller`].
pub const CONTROLLER_KINDS: [&str; 10] = [
    "onnx_tracker",
    "hold",
    "holomotion_motion",
    "holomotion_link",
    "holomotion_v21_flow",
    "supermimic_mlp",
    "supermimic_transformer",
    "supermimic_heft",
    "holomotion_1_5",
    "supermimic_session",
];

/// Build a controller from the `controller:` section of a profile.
pub fn create_controller(robot: &RobotSpec, cfg: &Value) -> Result<Box<dyn Controller>> {
    let session = cfg.str_or("kind", "") == "supermimic_session";
    if session && joystick::walking_config(cfg)?.is_none() {
        bail!("supermimic_session requires the independent joystick controller");
    }
    let primary = create_single_controller(robot, cfg)?;
    match joystick::walking_config(cfg)? {
        Some(walking) => {
            let blend_s = walking.f64_or("transition_s", 1.0);
            let walking = create_single_controller(robot, &walking)?;
            let mut controller = joystick::JoystickController::new(primary, walking, blend_s)?;
            if session {
                controller.require_neutral_rearm();
            }
            Ok(Box::new(controller))
        }
        None => Ok(primary),
    }
}

fn create_single_controller(robot: &RobotSpec, cfg: &Value) -> Result<Box<dyn Controller>> {
    let kind = cfg
        .at("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("controller config needs `kind`"))?;
    Ok(match kind {
        #[cfg(feature = "onnx")]
        "onnx_tracker" => Box::new(OnnxTrackerController::new(robot, cfg)?),
        #[cfg(not(feature = "onnx"))]
        "onnx_tracker" => bail!("controller onnx_tracker requires the hd-controllers onnx feature"),
        "hold" => Box::new(HoldController::new(robot, cfg)?),
        #[cfg(feature = "onnx")]
        "supermimic_session" => Box::new(session::PolicyBank::new(robot, cfg)?),
        #[cfg(not(feature = "onnx"))]
        "supermimic_session" => {
            bail!("controller supermimic_session requires the hd-controllers onnx feature")
        }
        #[cfg(feature = "onnx")]
        "supermimic_mlp"
        | "supermimic_transformer"
        | "supermimic_heft"
        | "holomotion_1_5" => Box::new(supermimic::SuperMimicController::new(robot, cfg)?),
        #[cfg(feature = "holomotion")]
        "holomotion_motion" => Box::new(HoloMotionController::new(robot, cfg)?),
        #[cfg(not(feature = "holomotion"))]
        "holomotion_motion" => {
            bail!("controller holomotion_motion requires the hd-controllers holomotion feature")
        }
        #[cfg(feature = "holomotion")]
        "holomotion_link" => Box::new(HoloMotionLinkController::new(robot, cfg)?),
        #[cfg(not(feature = "holomotion"))]
        "holomotion_link" => {
            bail!("controller holomotion_link requires the hd-controllers holomotion feature")
        }
        #[cfg(feature = "holomotion")]
        "holomotion_v21_flow" => Box::new(HoloMotionV21FlowController::new(robot, cfg)?),
        #[cfg(not(feature = "holomotion"))]
        "holomotion_v21_flow" => {
            bail!("controller holomotion_v21_flow requires the hd-controllers holomotion feature")
        }
        other => bail!(
            "unknown controller '{other}' (known: {})",
            CONTROLLER_KINDS.join(", ")
        ),
    })
}

/// Base-class checks shared by every controller (Python `Controller.__init__`):
/// returns the controller name (`name`, default `kind`) after verifying
/// `compatible_robots` (robot name or family must be listed when the key is set).
pub(crate) fn common_init(robot: &RobotSpec, cfg: &Value, kind: &str) -> Result<String> {
    let name = cfg.str_or("name", kind).to_string();
    let compat = compatible_robots(cfg);
    if !compat.is_empty() && !compat.contains(&robot.name) && !compat.contains(&robot.family) {
        bail!(
            "controller '{name}' is not declared compatible with robot '{}' (compatible: {compat:?})",
            robot.name
        );
    }
    Ok(name)
}

pub(crate) fn compatible_robots(cfg: &Value) -> Vec<String> {
    cfg.at("compatible_robots")
        .and_then(Value::as_sequence)
        .map(|s| {
            s.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

/// Float vector from a YAML scalar (broadcast to `n`) or sequence (must have `n` values).
pub(crate) fn f32_vec(v: &Value, n: usize, what: &str) -> Result<Vec<f32>> {
    if let Some(x) = hd_core::config::as_f64(v) {
        return Ok(vec![x as f32; n]);
    }
    let s = v
        .as_sequence()
        .ok_or_else(|| anyhow!("{what}: expected a number or a list"))?;
    let out: Vec<f32> = s
        .iter()
        .map(|x| {
            hd_core::config::as_f64(x)
                .map(|f| f as f32)
                .ok_or_else(|| anyhow!("{what}: non-numeric value"))
        })
        .collect::<Result<_>>()?;
    match out.len() {
        1 => Ok(vec![out[0]; n]),
        l if l == n => Ok(out),
        l => bail!("{what}: expected {n} values, got {l}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factory_supports_a_different_robot_without_model_dependencies() {
        let mut joints = Vec::new();
        for name in ["shoulder", "elbow", "wrist"] {
            joints.push(
                serde_yaml::from_str::<Value>(&format!(
                    "name: {name}\nq_min: -2\nq_max: 2\neffort: 10\nstand_kp: 4\nstand_kd: 1"
                ))
                .unwrap(),
            );
        }
        let mut cfg: Value =
            serde_yaml::from_str("name: three_joint_arm\nfamily: test_arm").unwrap();
        cfg["joints"] = Value::Sequence(joints);
        let robot = RobotSpec::from_value(&cfg).unwrap();
        let hold = serde_yaml::from_str("kind: hold").unwrap();
        let mut controller = create_controller(&robot, &hold).unwrap();
        let state = hd_core::RobotState::at_pose(&[0.0, 0.0, 0.0]);
        controller.reset(&state).unwrap();
        let frame = hd_core::CommandFrame {
            joint_reference: Some(hd_core::Array2::new(1, 3, vec![0.1, 0.2, 0.3])),
            ..Default::default()
        };
        let command = controller.step(&state, &frame).unwrap();
        for (got, want) in command.q.iter().zip([0.1, 0.2, 0.3]) {
            assert!((got - want).abs() < 1e-6);
        }
        for (kind, available) in [
            ("onnx_tracker", cfg!(feature = "onnx")),
            ("holomotion_motion", cfg!(feature = "holomotion")),
            ("holomotion_v21_flow", cfg!(feature = "holomotion")),
        ] {
            if !available {
                let model_cfg = serde_yaml::from_str(&format!("kind: {kind}")).unwrap();
                let error = create_controller(&robot, &model_cfg).err().unwrap();
                assert!(
                    error.to_string().contains("requires the hd-controllers"),
                    "{error}"
                );
            }
        }
    }

    #[cfg(all(feature = "onnx", feature = "holomotion"))]
    #[test]
    fn factory_dispatch() {
        let robot = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
        let hold: Value = serde_yaml::from_str("kind: hold\nname: h").unwrap();
        let c = create_controller(&robot, &hold).unwrap();
        assert_eq!(
            (c.info().kind.as_str(), c.info().name.as_str()),
            ("hold", "h")
        );
        let tr: Value = serde_yaml::from_str(
            "kind: onnx_tracker\nmodel: x.onnx\nobservations: [{term: dof_pos}]",
        )
        .unwrap();
        assert_eq!(
            create_controller(&robot, &tr).unwrap().info().kind,
            "onnx_tracker"
        );
        let bad: Value = serde_yaml::from_str("kind: nope").unwrap();
        assert!(create_controller(&robot, &bad)
            .err()
            .unwrap()
            .to_string()
            .contains("unknown controller"));
        let e = create_controller(
            &robot,
            &serde_yaml::from_str("kind: hold\ncompatible_robots: [h1]").unwrap(),
        );
        assert!(e.is_err());
        // the repository controller configs build
        for f in [
            "controllers/hold_stand.yaml",
            "controllers/holomotion_v141.yaml",
            "controllers/holomotion_v141_backpack.yaml",
            "controllers/holomotion_v2.yaml",
            "controllers/holomotion_v21.yaml",
        ] {
            let cfg = hd_core::config::load_profile(f, &[]).unwrap();
            let c = create_controller(&robot, &cfg).unwrap_or_else(|e| panic!("{f}: {e:#}"));
            assert!(!c.info().kp.is_empty());
        }
    }
}
