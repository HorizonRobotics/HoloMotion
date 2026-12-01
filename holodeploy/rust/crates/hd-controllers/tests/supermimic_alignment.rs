#![cfg(feature = "onnx")]

use std::path::PathBuf;

use hd_controllers::supermimic::{static_frame, SuperMimicController, REFERENCE_KEY};
use hd_core::math::{quat_from_yaw, quat_to_tan_norm};
use hd_core::{CommandFrame, Controller, RobotSpec, RobotState, Telemetry};

fn controller() -> Option<SuperMimicController> {
    let Some(artifacts) = std::env::var_os("SUPERMIMIC_ARTIFACTS") else {
        eprintln!("skipping model regression: set SUPERMIMIC_ARTIFACTS");
        return None;
    };
    let root = PathBuf::from(artifacts).join("transformer");
    let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
    let config = serde_yaml::to_value(serde_json::json!({
        "kind": "supermimic_transformer",
        "manifest": root.join("manifest.json"),
        "model": root.join("policy.onnx"),
        "providers": std::env::var("SUPERMIMIC_TEST_PROVIDERS").unwrap_or("cpu".into()),
    }))
    .unwrap();
    let mut controller = SuperMimicController::new(&robot, &config).unwrap();
    controller.load().unwrap();
    Some(controller)
}

fn observation(controller: &SuperMimicController) -> Vec<f64> {
    match controller.telemetry().remove("obs").unwrap() {
        Telemetry::Vec(values) => values,
        _ => panic!("missing observation vector"),
    }
}

fn assert_yaw_error(controller: &SuperMimicController, expected: f64) {
    let observation = observation(controller);
    assert!((observation[39] - expected.sin()).abs() < 1e-5);
    assert!((observation[40] - expected.cos()).abs() < 1e-5);
}

fn turn_reference(frame: &mut CommandFrame, yaw: f64) {
    let quaternion = quat_from_yaw(yaw);
    frame.root_reference.as_mut().unwrap().data[3..7].copy_from_slice(&quaternion);
    let reference = frame.extras.get_mut(REFERENCE_KEY).unwrap();
    reference[769] = yaw.sin();
    reference[770] = yaw.cos();
    for rotation in reference[1274..].chunks_exact_mut(6) {
        rotation.copy_from_slice(&quat_to_tan_norm(quaternion));
    }
}

#[test]
fn startup_and_reactivation_are_heading_invariant() {
    let Some(mut controller) = controller() else {
        return;
    };
    let mut state = RobotState::at_pose(&controller.info().default_q);
    let frame = static_frame(&state.q, state.stamp_ns);
    let mut baseline = Vec::new();
    controller.reset(&state).unwrap();
    for _ in 0..8 {
        baseline.push(controller.step(&state, &frame).unwrap().q);
    }
    for degrees in [-180_f64, -90., -45., 45., 90., 180.] {
        state.base_quat = quat_from_yaw(degrees.to_radians());
        controller.reset(&state).unwrap();
        for expected in &baseline {
            let actual = controller.step(&state, &frame).unwrap();
            for (actual, expected) in actual.q.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "yaw={degrees}: {actual} vs {expected}"
                );
            }
            assert_yaw_error(&controller, 0.);
        }
    }
}

#[test]
fn alignment_preserves_turns_and_robot_heading_error_until_reset() {
    let Some(mut controller) = controller() else {
        return;
    };
    let mut state = RobotState::at_pose(&controller.info().default_q);
    state.base_quat = quat_from_yaw(1.2);
    let mut frame = static_frame(&state.q, state.stamp_ns);
    controller.reset(&state).unwrap();
    controller.step(&state, &frame).unwrap();
    assert_yaw_error(&controller, 0.);
    turn_reference(&mut frame, 0.3);
    controller.step(&state, &frame).unwrap();
    assert_yaw_error(&controller, 0.3);
    state.base_quat = quat_from_yaw(1.4);
    controller.step(&state, &frame).unwrap();
    assert_yaw_error(&controller, 0.1);
    controller.reset(&state).unwrap();
    controller.step(&state, &frame).unwrap();
    assert_yaw_error(&controller, 0.);
}

#[test]
fn prepared_stand_survives_reset_and_live_entry_recaptures_heading() {
    let Some(mut controller) = controller() else {
        return;
    };
    let mut state = RobotState::at_pose(&controller.info().default_q);
    state.base_quat = quat_from_yaw(std::f64::consts::FRAC_PI_2);
    controller.stand_ready(&state).unwrap();
    controller.reset(&state).unwrap();
    controller.set_stand(true);
    for _ in 0..4 {
        controller.step(&state, &CommandFrame::default()).unwrap();
        assert_yaw_error(&controller, 0.);
    }
    let mut frame = static_frame(&state.q, state.stamp_ns);
    turn_reference(&mut frame, -0.7);
    controller.set_stand(false);
    controller.step(&state, &frame).unwrap();
    assert_yaw_error(&controller, 0.);
    turn_reference(&mut frame, -0.4);
    controller.step(&state, &frame).unwrap();
    assert_yaw_error(&controller, 0.3);
    controller.stand_ready(&state).unwrap();
    controller.set_stand(true);
    for _ in 0..60 {
        controller.step(&state, &CommandFrame::default()).unwrap();
    }
    assert_yaw_error(&controller, 0.3);
}
