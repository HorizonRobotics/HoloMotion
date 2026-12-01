//! Synthetic PICO standing pose (`python/holodeploy/retarget/synth.py` `standing_pose`):
//! a generic adult skeleton (pelvis 0.93 m) in A-pose, facing -z, y up, quaternions xyzw,
//! joint frames reported as `G * Ry(180)`. Used for the startup warm-up / self-check.

use hd_retarget::math::{Quat, Vec3};
use hd_retarget::BodyPoses;

const PARENTS: [i32; 24] = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21,
];
/// Bone offsets from the parent joint, SMPL model frame (x left, y up, z forward), m.
const OFFSETS: [[f64; 3]; 24] = [
    [0.0, 0.0, 0.0],
    [0.06, -0.09, 0.0],
    [-0.06, -0.09, 0.0],
    [0.0, 0.11, -0.02],
    [0.04, -0.38, 0.0],
    [-0.04, -0.38, 0.0],
    [0.0, 0.13, 0.0],
    [-0.01, -0.40, -0.04],
    [0.01, -0.40, -0.04],
    [0.0, 0.05, 0.02],
    [0.02, -0.06, 0.12],
    [-0.02, -0.06, 0.12],
    [0.0, 0.21, -0.03],
    [0.08, 0.12, -0.01],
    [-0.08, 0.12, -0.01],
    [0.0, 0.09, 0.05],
    [0.12, 0.04, -0.02],
    [-0.12, 0.04, -0.02],
    [0.26, -0.01, -0.02],
    [-0.26, -0.01, -0.02],
    [0.25, 0.01, 0.0],
    [-0.25, 0.01, 0.0],
    [0.08, -0.01, -0.01],
    [-0.08, -0.01, -0.01],
];
const PELVIS_HEIGHT: f64 = 0.93;
const LEFT_SHOULDER: usize = 16;
const RIGHT_SHOULDER: usize = 17;
const LEFT_FOOT: usize = 10;
const RIGHT_FOOT: usize = 11;

fn axis_angle(axis: [f64; 3], angle: f64) -> Quat {
    Quat::from_axis_angle(Vec3::new(axis[0], axis[1], axis[2]), angle)
}

/// A-pose stand, `heading` = yaw about +y (pi = facing -z, OpenXR forward).
pub fn standing_pose(heading: f64) -> BodyPoses {
    let mut local = [Quat::IDENTITY; 24];
    let arms_down = 70f64.to_radians();
    local[LEFT_SHOULDER] = axis_angle([0.0, 0.0, 1.0], -arms_down);
    local[RIGHT_SHOULDER] = axis_angle([0.0, 0.0, 1.0], arms_down);
    let yaw = axis_angle([0.0, 1.0, 0.0], heading);
    let ry180 = axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI);
    let mut glob = [Quat::IDENTITY; 24];
    let mut pos = [Vec3::ZERO; 24];
    for j in 0..24 {
        let p = PARENTS[j];
        if p < 0 {
            glob[j] = yaw * local[j];
            pos[j] = Vec3::new(0.0, PELVIS_HEIGHT, 0.0);
        } else {
            let p = p as usize;
            glob[j] = glob[p] * local[j];
            let o = OFFSETS[j];
            pos[j] = pos[p] + glob[p].rotate(Vec3::new(o[0], o[1], o[2]));
        }
    }
    let floor = pos[LEFT_FOOT].y.min(pos[RIGHT_FOOT].y) as f32;
    let mut out = [[0f32; 7]; 24];
    for j in 0..24 {
        let q = (glob[j] * ry180).normalized();
        out[j] = [
            pos[j].x as f32,
            pos[j].y as f32 - floor,
            pos[j].z as f32,
            q.x as f32,
            q.y as f32,
            q.z as f32,
            q.w as f32,
        ];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    /// Frame 0 of the golden `stand_wave_squat` clip is `synth.standing_pose()`.
    #[test]
    fn matches_python_standing_pose() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../hd-retarget/tests/golden/data/holoretarget_v141.json");
        let g: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let b = base64::engine::general_purpose::STANDARD
            .decode(g["scenarios"][0]["frames"][0]["body"].as_str().unwrap())
            .unwrap();
        let py: Vec<f32> = b
            .chunks(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let ours = standing_pose(std::f64::consts::PI);
        for (j, row) in ours.iter().enumerate() {
            for (k, v) in row.iter().enumerate() {
                let w = py[j * 7 + k];
                // quaternion sign is free; compare the row up to sign below
                if k < 3 {
                    assert!((v - w).abs() < 1e-6, "joint {j} [{k}]: {v} vs {w}");
                }
            }
            let dot: f32 = (3..7).map(|k| row[k] * py[j * 7 + k]).sum();
            assert!((dot.abs() - 1.0).abs() < 1e-6, "joint {j} rotation");
        }
    }
}
