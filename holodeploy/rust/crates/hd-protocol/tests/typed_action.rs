//! The protocol remains independent of G1 dimensions and model SDKs.
use hd_core::{ActionEnvelope, ActionPayload, ActionSpec, CommandFrame, RobotSpec};
use hd_protocol::codec::{
    arrays_to_frame_checked, flat_to_msg, frame_to_arrays, msg_to_flat, packb, unpackb,
};
use hd_protocol::ndarray::NdArray;

fn robot() -> RobotSpec {
    let mut config: serde_yaml::Value =
        serde_yaml::from_str("name: test_arm\nfamily: test").unwrap();
    config["joints"] = serde_yaml::Value::Sequence(
        ["shoulder", "elbow", "wrist"]
            .into_iter()
            .map(|name| {
                serde_yaml::from_str(&format!(
                    "name: {name}\nq_min: -2\nq_max: 2\neffort: 10\nstand_kp: 4\nstand_kd: 1"
                ))
                .unwrap()
            })
            .collect(),
    );
    RobotSpec::from_value(&config).unwrap()
}

#[test]
fn three_joint_action_preserves_explicit_contract_and_exact_int64_deadline() {
    let robot = robot();
    let stamp = 9_007_199_254_740_993;
    let action = ActionEnvelope {
        spec: ActionSpec::joint_targets(&robot, 20_000_000),
        stamp_ns: stamp,
        valid_until_ns: stamp + 100_000_000,
        payload: ActionPayload::JointTargets(vec![0.125, -0.5, 0.75]),
    };
    let mut frame = CommandFrame::idle("external_brain");
    frame.stamp_ns = stamp;
    frame.action = Some(action.clone());
    let bytes = packb(&flat_to_msg(&frame_to_arrays(&frame, false)));
    let arrays = msg_to_flat(&unpackb(&bytes).unwrap()).unwrap();
    let decoded = arrays_to_frame_checked(&arrays, "wire").unwrap();
    assert_eq!(decoded.action.as_ref(), Some(&action));
    assert_eq!(decoded.action.as_ref().unwrap().spec.shape, [3]);
    let mut wrong_order = action.spec.clone();
    wrong_order.joint_names.swap(0, 1);
    assert!(wrong_order.accepts(&decoded.action.unwrap().spec).is_err());
    let mut invalid = arrays.clone();
    invalid.insert(
        "action_payload".into(),
        NdArray::from_f32(&[2], &[0.125, -0.5]),
    );
    assert!(arrays_to_frame_checked(&invalid, "wire").is_err());
}

#[test]
fn future_link_windows_and_task_context_roundtrip_without_flattening_semantics() {
    use hd_core::{ActionContext, TaskContext, TrajectoryAnchor, TrajectorySpec};
    let r = robot();
    let spec = ActionSpec::rigid_body_trajectory(
        &r,
        20_000_000,
        TrajectorySpec {
            link_names: vec!["left".into(), "right".into()],
            sample_offsets_ns: vec![0, 30_000_000],
            control_modes: vec!["pose".into(), "disabled".into()],
            anchor: TrajectoryAnchor::ExecutionRoot,
        },
    );
    let stamp = 9_007_199_254_740_993;
    let mut poses = vec![0.; 28];
    for p in poses.chunks_exact_mut(7) {
        p[3] = 1.;
    }
    let f = CommandFrame {
        action: Some(ActionEnvelope {
            spec,
            stamp_ns: stamp,
            valid_until_ns: stamp + 100_000_000,
            payload: ActionPayload::RigidBodyTrajectory(poses),
        }),
        action_context: Some(ActionContext {
            version: 1,
            generation: 4,
            request_seq: 8,
            observation_stamp_ns: stamp,
            task: Some(TaskContext {
                version: 1,
                id: "pick".into(),
                revision: 3,
                instruction: "pick object".into(),
            }),
            sample_index: 0,
            chunk_len: 1,
        }),
        ..Default::default()
    };
    let encoded = frame_to_arrays(&f, true);
    let decoded = arrays_to_frame_checked(&encoded, "test").unwrap();
    assert_eq!(decoded.action, f.action);
    assert_eq!(decoded.action_context, f.action_context);
    let mut bad = encoded.clone();
    bad.remove("action_context_len");
    assert!(arrays_to_frame_checked(&bad, "test").is_err());
}
