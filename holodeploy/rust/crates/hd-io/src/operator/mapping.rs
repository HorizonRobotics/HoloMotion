//! XR ingress validation. Model and robot mapping lives in hd-adapters.
use anyhow::{ensure, Result};
pub use hd_adapters::sonic_vr::{Calibration, G1Kinematics};
use hd_core::math::quat_normalize;
use hd_core::Pose;
use operator_xr::{xr_state::TrackedPose, XrStateFrame};

pub fn checked_pose(pose: &TrackedPose) -> Result<Pose> {
    ensure!(
        pose.valid
            && pose
                .position
                .iter()
                .chain(&pose.rotation)
                .all(|v| v.is_finite()),
        "invalid or non-finite tracking pose"
    );
    let [x, y, z, w] = pose.rotation;
    let norm = x * x + y * y + z * z + w * w;
    ensure!((norm - 1.0).abs() < 0.05, "non-unit tracking quaternion");
    Ok(Pose {
        pos: pose.position,
        quat: quat_normalize([w, x, y, z]),
    })
}

/// Same joint indices and rotations as SONIC's _process_3pt_pose. The SDK
/// preserves PICO's pico_bd_24 wire order; do not use a guessed SMPL permutation.
pub fn body_targets(frame: &XrStateFrame, coordinate_space: &str) -> Result<[Pose; 3]> {
    ensure!(frame.schema_version == 1, "unsupported XR schema");
    ensure!(
        frame.coordinate_space == coordinate_space,
        "unexpected coordinate_space"
    );
    let body = frame
        .body
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("body tracking missing"))?;
    ensure!(
        body.active && body.joint_set == "pico_bd_24" && body.joints.len() == 24,
        "expected active pico_bd_24 body tracking"
    );
    // Validate the whole skeleton, including duplicate/missing indices.
    let mut poses = [Pose::default(); 24];
    let mut seen = [false; 24];
    for joint in &body.joints {
        let i = joint.joint as usize;
        ensure!(
            i < 24 && !seen[i] && joint.tracked,
            "invalid body joint layout/tracking"
        );
        seen[i] = true;
        poses[i] = checked_pose(&joint.pose)?;
    }
    hd_adapters::sonic_vr::body_targets(&poses)
}

#[cfg(test)]
mod tests {
    use super::*;
    use operator_xr::xr_state::{BodyState, TrackedJoint};
    #[test]
    fn upstream_sonic_and_mujoco_reference() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/data/operator_reference.json")).unwrap();
        let fk = G1Kinematics::load().unwrap();
        for c in fixtures["fk"].as_array().unwrap() {
            let q: Vec<f64> = serde_json::from_value(c["q"].clone()).unwrap();
            let actual = fk.poses(&q).unwrap();
            for (i, p) in actual.into_iter().enumerate() {
                let pos: [f64; 3] =
                    serde_json::from_value(c["expected"][i]["pos"].clone()).unwrap();
                let quat: [f64; 4] =
                    serde_json::from_value(c["expected"][i]["quat"].clone()).unwrap();
                for (a, e) in p.pos.into_iter().zip(pos) {
                    assert!((a - e).abs() < 1e-10);
                }
                let dot: f64 = p.quat.iter().zip(quat).map(|(a, b)| a * b).sum();
                assert!((dot.abs() - 1.0).abs() < 1e-10);
            }
        }
        for c in fixtures["raw"].as_array().unwrap() {
            let body: Vec<[f64; 7]> = serde_json::from_value(c["body"].clone()).unwrap();
            let frame = XrStateFrame {
                body: Some(BodyState {
                    active: true,
                    joint_set: "pico_bd_24".into(),
                    sample_timestamp_ns: 1,
                    body_flags: 0,
                    joints: body
                        .iter()
                        .enumerate()
                        .map(|(i, p)| TrackedJoint {
                            joint: i as u16,
                            tracked: true,
                            flags: 3,
                            radius_m: 0.0,
                            pose: TrackedPose {
                                valid: true,
                                position: [p[0], p[1], p[2]],
                                rotation: [p[3], p[4], p[5], p[6]],
                                ..TrackedPose::default()
                            },
                        })
                        .collect(),
                }),
                ..XrStateFrame::default()
            };
            let actual = body_targets(&frame, "openxr_stage").unwrap();
            for (i, p) in actual.into_iter().enumerate() {
                let e: [f64; 7] = serde_json::from_value(c["expected"][i].clone()).unwrap();
                for (a, b) in p.pos.into_iter().zip(&e[..3]) {
                    assert!((a - b).abs() < 3e-6, "{a} != {b}");
                }
                let dot: f64 = p.quat.iter().zip(&e[3..]).map(|(a, b)| a * b).sum();
                assert!((dot.abs() - 1.0).abs() < 3e-6, "{dot}");
            }
        }
    }
}
