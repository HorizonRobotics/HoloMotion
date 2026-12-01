#![cfg(feature = "onnx")]

use std::path::PathBuf;

use hd_controllers::supermimic::{static_frame, SuperMimicController};
use hd_core::{math::quat_from_yaw, Controller, RobotSpec, RobotState, Telemetry};

fn controller(kind: &str) -> Option<SuperMimicController> {
    let Some(artifacts) = std::env::var_os("SUPERMIMIC_ARTIFACTS") else {
        eprintln!("skipping model regression: set SUPERMIMIC_ARTIFACTS");
        return None;
    };
    let root = PathBuf::from(artifacts).join(kind);
    let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
    let config = serde_yaml::to_value(serde_json::json!({
        "kind": format!("supermimic_{kind}"),
        "manifest": root.join("manifest.json"),
        "model": root.join("policy.onnx"),
        "providers": std::env::var("SUPERMIMIC_TEST_PROVIDERS").unwrap_or("cpu".into()),
        "stand_walk": {
            "library": "assets/gaits/holomotion_stand_walk.yaml",
            "max_vx": 0.25, "max_vy": 0.15, "max_wz": 0.3,
            "accel": 0.3, "yaw_accel": 0.6,
        },
    }))
    .unwrap();
    let mut controller = SuperMimicController::new(&robot, &config).unwrap();
    controller.load().unwrap();
    Some(controller)
}

#[test]
fn walk_waits_for_stand_ramp_and_requires_stopping_before_tracking() {
    for kind in ["mlp", "transformer"] {
        let Some(mut controller) = controller(kind) else {
            continue;
        };
        let state = RobotState::at_pose(&controller.info().default_q);
        let mut frame = static_frame(&state.q, state.stamp_ns);
        frame.velocity = Some([0.2, 0., 0.2]);
        controller.stand_ready(&state).unwrap();
        controller.reset(&state).unwrap();
        controller.set_stand(true);
        for _ in 0..50 {
            controller.step(&state, &frame).unwrap();
            assert_eq!(
                controller.telemetry()["stand_walk"],
                Telemetry::Vec(vec![0.; 3])
            );
        }
        for _ in 0..100 {
            assert!(controller
                .step(&state, &frame)
                .unwrap()
                .q
                .iter()
                .all(|value| value.is_finite()));
        }
        assert!(controller.activation_ready(&state).is_err());
        frame.velocity = None;
        for _ in 0..100 {
            controller.observe_command(&frame);
            controller.step(&state, &frame).unwrap();
        }
        controller.activation_ready(&state).unwrap();
        controller.set_stand(false);
        controller.step(&state, &frame).unwrap();
        assert_eq!(controller.telemetry()["stand"], Telemetry::I64(0));
    }
}

#[test]
fn walking_targets_are_invariant_to_startup_heading() {
    for kind in ["mlp", "transformer"] {
        let Some(mut controller) = controller(kind) else {
            continue;
        };
        let mut state = RobotState::at_pose(&controller.info().default_q);
        let mut frame = static_frame(&state.q, state.stamp_ns);
        frame.velocity = Some([0.2, 0.1, 0.2]);
        let mut baseline = Vec::new();
        for degrees in [0_f64, 90., -90., 180.] {
            state.base_quat = quat_from_yaw(degrees.to_radians());
            controller.reset(&state).unwrap();
            controller.stand_ready(&state).unwrap();
            controller.set_stand(true);
            for tick in 0..150 {
                let targets = controller.step(&state, &frame).unwrap().q;
                if degrees == 0. {
                    baseline.push(targets);
                } else {
                    for (actual, expected) in targets.iter().zip(&baseline[tick]) {
                        assert!(
                            (actual - expected).abs() < 1e-4,
                            "{kind} yaw={degrees} tick={tick}"
                        );
                    }
                }
            }
        }
    }
}
