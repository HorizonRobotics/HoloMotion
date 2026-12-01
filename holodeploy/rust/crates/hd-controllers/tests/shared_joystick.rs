#![cfg(feature = "onnx")]

use std::path::PathBuf;

use hd_controllers::{create_controller, supermimic::static_frame};
use hd_core::{RobotSpec, RobotState, Telemetry};

#[test]
fn shared_walking_loads_both_pinned_models_and_switches_without_command_jump() {
    let Some(artifacts) = std::env::var_os("SUPERMIMIC_ARTIFACTS") else {
        eprintln!("skipping model regression: set SUPERMIMIC_ARTIFACTS");
        return;
    };
    let root = PathBuf::from(artifacts);
    let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
    for kind in ["mlp", "transformer"] {
        let config = serde_yaml::to_value(serde_json::json!({
            "kind": format!("supermimic_{kind}"),
            "manifest": root.join(kind).join("manifest.json"),
            "model": root.join(kind).join("policy.onnx"),
            "require_pinned_sha256": true,
            "providers": std::env::var("SUPERMIMIC_TEST_PROVIDERS").unwrap_or("cpu".into()),
            "joystick": {
                "kind": "supermimic_transformer",
                "manifest": root.join("transformer/manifest.json"),
                "model": root.join("transformer/policy.onnx"),
                "stand_walk": {
                    "library": "assets/gaits/holomotion_stand_walk.yaml",
                    "max_vx": 0.25, "max_vy": 0.15, "max_wz": 0.3,
                }
            }
        }))
        .unwrap();
        let mut controller = create_controller(&robot, &config).unwrap();
        controller.load().unwrap();
        assert_eq!(controller.info().model_sha256.len(), 2);
        let state = RobotState::at_pose(&controller.info().default_q);
        let mut frame = static_frame(&state.q, state.stamp_ns);
        controller.reset(&state).unwrap();
        controller.observe_command(&frame);
        controller.activation_ready(&state).unwrap();
        let previous = controller.step(&state, &frame).unwrap();
        controller.stand_ready(&state).unwrap();
        controller.set_stand(true);
        let entry = controller.step(&state, &frame).unwrap();
        assert_eq!(entry.q, previous.q);
        assert_eq!(entry.kp, previous.kp);
        frame.velocity = Some([0., 0.15, 0.]);
        for _ in 0..150 {
            controller.observe_command(&frame);
            let command = controller.step(&state, &frame).unwrap();
            assert!(command.q.iter().all(|value| value.is_finite()));
        }
        assert_eq!(
            controller.telemetry()["execution_controller"],
            Telemetry::Str("supermimic_transformer".into())
        );
        assert!(controller.activation_ready(&state).is_err());
        frame.velocity = None;
        for _ in 0..100 {
            controller.observe_command(&frame);
            controller.step(&state, &frame).unwrap();
        }
        controller.activation_ready(&state).unwrap();
        let previous = controller.step(&state, &frame).unwrap();
        controller.set_stand(false);
        let entry = controller.step(&state, &frame).unwrap();
        assert_eq!(entry.q, previous.q);
        assert_eq!(entry.kp, previous.kp);
        assert_eq!(
            controller.telemetry()["execution_controller"],
            Telemetry::Str(format!("supermimic_{kind}"))
        );
        for _ in 0..60 {
            assert!(controller
                .step(&state, &frame)
                .unwrap()
                .q
                .iter()
                .all(|value| value.is_finite()));
        }
        controller.close();
    }
}
