use hd_core::{ActionEnvelope, ActionPayload, ActionSpec, CommandFrame, RobotSpec};
use hd_protocol::{
    codec::{arrays_to_frame_checked, flat_to_msg, frame_to_arrays, msg_to_flat},
    ndarray::{DType, NdArray},
};

fn arrays() -> hd_protocol::ndarray::FlatArrays {
    let r = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
    let f = CommandFrame {
        action: Some(ActionEnvelope {
            spec: ActionSpec::joint_targets(&r, 20_000_000),
            stamp_ns: 9_007_199_254_740_993,
            valid_until_ns: 9_007_199_354_740_993,
            payload: ActionPayload::JointTargets(vec![0.5; r.num_joints()]),
        }),
        ..Default::default()
    };
    frame_to_arrays(&f, true)
}
#[test]
fn missing_or_invalid_declared_envelope_never_falls_back_to_legacy() {
    for name in [
        "action_valid",
        "action_spec",
        "action_spec_len",
        "action_stamp_ns",
        "action_valid_until_ns",
        "action_payload",
    ] {
        let mut d = arrays();
        d.remove(name);
        assert!(arrays_to_frame_checked(&d, "untrusted").is_err(), "{name}");
    }
    let mut d = arrays();
    d.insert(
        "action_stamp_ns".into(),
        NdArray::from_f64(&[1], &[9_007_199_254_740_993.]),
    );
    assert!(arrays_to_frame_checked(&d, "untrusted").is_err());
    let mut d = arrays();
    d.insert(
        "action_payload".into(),
        NdArray::from_f32(&[29], &[f32::NAN; 29]),
    );
    assert!(arrays_to_frame_checked(&d, "untrusted").is_err());
    let mut d = arrays();
    d.insert("action_valid".into(), NdArray::from_i64(&[1], &[1]));
    assert!(arrays_to_frame_checked(&d, "untrusted").is_err());
}
#[test]
fn malformed_typed_arrays_and_shape_overflow_are_reported() {
    let mut wire = flat_to_msg(&arrays());
    if let hd_protocol::codec::MsgValue::Map(map) = &mut wire {
        map.iter_mut()
            .find(|(k, _)| k.as_str() == Some("action_valid"))
            .unwrap()
            .1 = "invalid".into();
    }
    assert!(msg_to_flat(&wire).is_err());
    assert!(NdArray::from_raw(DType::F64, vec![usize::MAX, 2], vec![]).is_err());
}
