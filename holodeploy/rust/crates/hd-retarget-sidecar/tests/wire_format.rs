//! Wire format: byte-identical reference packets (Python golden), skeleton packets as
//! holodeploy-rs encodes them, validation.

use hd_protocol::holomotion_ref::{pack_message, unpack_message, WireField};
use hd_protocol::teleop::SkeletonMsg;
use hd_retarget_sidecar::synth;
use hd_retarget_sidecar::wire::{
    decode_skeleton, encode_reference, RefMeta, REFERENCE_TOPIC, SKELETON_TOPIC,
};

/// `golden_packet()` of python/tests/test_retarget_sidecar.py.
#[test]
#[allow(clippy::approx_constant)] // 0.7071068 (Python literal) != FRAC_1_SQRT_2 in f32
fn reference_packet_matches_python_golden_bytes() {
    let mut q = [0f64; 36];
    for (i, v) in q.iter_mut().enumerate() {
        // np.linspace(-1, 1, 36).astype(np.float32)
        *v = (-1.0 + 2.0 * i as f64 / 35.0) as f32 as f64;
    }
    q[..3].copy_from_slice(&[0.1f32 as f64, -0.2f32 as f64, 0.79f32 as f64]);
    q[3..7].copy_from_slice(&[0.7071068f32 as f64, 0.0, 0.0, 0.7071068f32 as f64]);
    let meta = RefMeta {
        frame_index: 1234,
        timestamp_realtime: 1.7e9 + 0.25,
        timestamp_monotonic: 4321.5,
        retarget_ms: 0.625,
        source_frame_seq: 987,
        source_age_ms: 12.5,
    };
    let pkt = encode_reference(&q, &meta, REFERENCE_TOPIC.as_bytes());
    let golden = std::fs::read(
        hd_core::config::repo_root().join("python/tests/fixtures/retarget/reference_qpos_golden.bin"),
    )
    .unwrap();
    assert_eq!(pkt, golden);
}

fn msg(seq: i64) -> SkeletonMsg {
    SkeletonMsg {
        body_poses: synth::standing_pose(std::f64::consts::PI),
        frame_seq: seq,
        sample_t_ns: 5,
        mono_ns: 6,
        coordinate_space: 2,
        tracking_valid: true,
        analog: [[0.1, 0.5, 0.0, 0.0], [0.2, 1.0, 0.0, 0.0]],
    }
}

#[test]
fn decodes_holodeploy_rs_skeleton_packets() {
    let m = msg(77);
    let f = decode_skeleton(
        &m.encode(SKELETON_TOPIC.as_bytes()),
        SKELETON_TOPIC.as_bytes(),
        100.0,
    )
    .unwrap();
    assert_eq!(f.body_poses, m.body_poses);
    assert_eq!(
        (
            f.frame_seq,
            f.sample_t_ns,
            f.mono_ns,
            f.coordinate_space,
            f.tracking_valid
        ),
        (77, 5, 6, 2, true)
    );
    // tracking lost heartbeat: zero poses are accepted unchecked
    let hb = SkeletonMsg {
        body_poses: [[0.0; 7]; 24],
        tracking_valid: false,
        ..msg(78)
    };
    let f = decode_skeleton(
        &hb.encode(SKELETON_TOPIC.as_bytes()),
        SKELETON_TOPIC.as_bytes(),
        100.0,
    )
    .unwrap();
    assert!(!f.tracking_valid);
}

fn skel(fields: Vec<WireField>) -> Vec<u8> {
    pack_message(SKELETON_TOPIC.as_bytes(), &fields).unwrap()
}

fn poses(edit: impl Fn(&mut [[f32; 7]; 24])) -> WireField {
    let mut b = synth::standing_pose(std::f64::consts::PI);
    edit(&mut b);
    WireField::f32("body_poses", &[24, 7], b.iter().flatten().copied())
}

#[test]
fn skeleton_validation() {
    let seq = || WireField::i64("frame_seq", &[1], [1]);
    let t = SKELETON_TOPIC.as_bytes();
    // minimal packet: defaults tracking_valid=1, coordinate_space=0
    let f = decode_skeleton(&skel(vec![poses(|_| {}), seq()]), t, 100.0).unwrap();
    assert_eq!(
        (f.coordinate_space, f.tracking_valid, f.mono_ns),
        (0, true, 0)
    );
    // f64 poses are accepted
    let b = synth::standing_pose(std::f64::consts::PI);
    let f64_poses = WireField::f64(
        "body_poses",
        &[24, 7],
        b.iter().flatten().map(|v| *v as f64),
    );
    assert!(decode_skeleton(&skel(vec![f64_poses, seq()]), t, 100.0).is_ok());
    let bad = [
        skel(vec![poses(|_| {})]),                        // no frame_seq
        skel(vec![poses(|b| b[3][1] = f32::NAN), seq()]), // NaN
        skel(vec![poses(|b| b[0][0] = 150.0), seq()]),    // out of range
        skel(vec![poses(|b| b[5][3..].copy_from_slice(&[0.0; 4])), seq()]), // zero quaternion
        skel(vec![
            poses(|_| {}),
            seq(),
            WireField::u8("coordinate_space", &[1], [7]),
        ]),
        skel(vec![
            WireField::f32("body_poses", &[24, 6], vec![0.0; 144]),
            seq(),
        ]),
        skel(vec![
            poses(|_| {}),
            WireField::i64("frame_seq", &[2], [1, 2]),
        ]),
    ];
    for (i, p) in bad.iter().enumerate() {
        assert!(
            decode_skeleton(p, t, 100.0).is_err(),
            "bad packet {i} accepted"
        );
    }
    // NaN poses are fine when tracking is invalid
    let lost = skel(vec![
        poses(|b| b[3][1] = f32::NAN),
        seq(),
        WireField::u8("tracking_valid", &[1], [0]),
    ]);
    assert!(!decode_skeleton(&lost, t, 100.0).unwrap().tracking_valid);
    // wrong topic
    assert!(decode_skeleton(&msg(1).encode(b"other"), t, 100.0).is_err());
}

#[test]
fn reference_round_trip() {
    let mut q: [f64; 36] = std::array::from_fn(|i| i as f64 * 0.01);
    q[3..7].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
    let meta = RefMeta {
        frame_index: 9,
        timestamp_realtime: 1.0,
        timestamp_monotonic: 2.0,
        retarget_ms: 0.03,
        source_frame_seq: 4,
        source_age_ms: 7.0,
    };
    let pkt = encode_reference(&q, &meta, REFERENCE_TOPIC.as_bytes());
    let p = hd_protocol::holomotion_ref::decode(&pkt, REFERENCE_TOPIC.as_bytes()).unwrap();
    assert_eq!(p.frame_index, Some(9));
    assert!((p.qpos[35] - 0.35).abs() < 1e-6);
    let names: Vec<String> = unpack_message(&pkt, REFERENCE_TOPIC.as_bytes())
        .unwrap()
        .into_iter()
        .map(|f| f.name)
        .collect();
    assert_eq!(
        names,
        [
            "reference_qpos",
            "frame_index",
            "timestamp_realtime",
            "timestamp_monotonic",
            "retarget_ms",
            "source_frame_seq",
            "source_age_ms"
        ]
    );
}
