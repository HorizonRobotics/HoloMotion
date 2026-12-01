#![cfg(feature = "onnx")]

use std::path::PathBuf;

use hd_controllers::{create_controller, supermimic::static_frame};
use hd_core::{RobotSpec, RobotState, Telemetry};
use serde_json::json;

#[test]
fn all_preloaded_policies_switch_without_reloading_walker_and_reset_on_activation() {
    let Some(artifacts) = std::env::var_os("SUPERMIMIC_ARTIFACTS") else {
        eprintln!("skipping real-model regression: set SUPERMIMIC_ARTIFACTS");
        return;
    };
    let root = PathBuf::from(artifacts);
    let directory = tempfile::tempdir().unwrap();
    let catalog = directory.path().join("catalog.json");
    let entries: Vec<_> = [
        ("transformer", "transformer", "transformer"),
        ("mlp", "mlp", "mlp"),
        ("dr_mlp", "paper_dr_mlp", "mlp"),
        ("dr_trans", "paper_dr_transformer", "transformer"),
        ("amp_mlp", "amp_mlp", "mlp"),
        ("amp_trans", "amp_transformer", "transformer"),
    ].into_iter().map(|(id, path, kind)| json!({
        "id": id,
        "controller": {"kind": format!("supermimic_{kind}"), "manifest": root.join(path).join("manifest.json"), "model": root.join(path).join("policy.onnx"), "intra_op_threads": 2},
        "clip": {"clip": "checked-by-source.npz", "sha256": "a".repeat(64)}
    })).collect();
    std::fs::write(
        &catalog,
        json!({"version": 1, "policies": entries}).to_string(),
    )
    .unwrap();
    let config = serde_yaml::to_value(json!({
        "kind": "supermimic_session", "catalog": catalog, "initial_policy": "transformer",
        "require_pinned_sha256": true, "providers": "cpu",
        "joystick": {
            "kind": "supermimic_transformer", "manifest": root.join("transformer/manifest.json"),
            "model": root.join("transformer/policy.onnx"), "intra_op_threads": 2,
            "stand_walk": {"library": "assets/gaits/holomotion_stand_walk.yaml"}
        }
    }))
    .unwrap();
    let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
    let mut controller = create_controller(&robot, &config).unwrap();
    controller.load().unwrap();
    let info = controller.info();
    assert_eq!(info.model_sha256.len(), 7);
    let state = RobotState::at_pose(&info.default_q);
    let mut frame = static_frame(&state.q, 0);
    controller.reset(&state).unwrap();
    controller.observe_command(&frame);
    let mut previous = controller.step(&state, &frame).unwrap();
    for id in controller.policy_ids().to_vec() {
        controller.stand_ready(&state).unwrap();
        controller.set_stand(true);
        frame.velocity = Some([0.2, 0., 0.]);
        controller.observe_command(&frame);
        let entry = controller.step(&state, &frame).unwrap();
        assert_eq!(entry, previous);
        for _ in 0..80 {
            controller.observe_command(&frame);
            controller.step(&state, &frame).unwrap();
        }
        assert!(controller.select_policy(&id, &state).is_err());
        frame.velocity = None;
        for _ in 0..100 {
            controller.observe_command(&frame);
            controller.step(&state, &frame).unwrap();
        }
        let walking = controller.telemetry();
        controller.select_policy(&id, &state).unwrap();
        assert_eq!(controller.selected_policy(), Some(id.as_str()));
        assert_eq!(
            controller.telemetry()["execution_controller"],
            Telemetry::Str("supermimic_transformer".into())
        );
        assert_eq!(controller.telemetry()["step_idx"], walking["step_idx"]);
        controller.observe_command(&frame);
        controller.activation_ready(&state).unwrap();
        previous = controller.step(&state, &frame).unwrap();
        controller.set_stand(false);
        let entry = controller.step(&state, &frame).unwrap();
        assert_eq!(entry, previous);
        assert_eq!(controller.telemetry()["step_idx"], Telemetry::I64(1));
        for _ in 0..60 {
            controller.observe_command(&frame);
            previous = controller.step(&state, &frame).unwrap();
            assert!(previous.q.iter().all(|value| value.is_finite()));
        }
        assert_eq!(controller.info().model_sha256, info.model_sha256);
    }
    controller.close();
}
