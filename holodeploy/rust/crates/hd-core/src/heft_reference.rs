//! Canonical reference packet for the four-frame HEFT-style policy.
use crate::math::{quat_rotate_inverse, quat_to_matrix};

pub const KEY: &str = "supermimic_heft_reference_v1";
pub const RELEASE_KEY: &str = "holomotion_1_5_reference_v1";
pub const RELEASE_STRIDE: usize = 5;
pub const LAYOUTS: [(usize, &str); 2] = [(1, KEY), (RELEASE_STRIDE, RELEASE_KEY)];
pub const DIM: usize = 177;

pub fn frame_offset(index: usize, stride: usize) -> usize {
    1 + index * stride
}
pub type Pose = [f64; 36];

/// Current root rotation, then four 50 Hz future records.
/// Each record stores current-reference-frame displacement, target world
/// rotation, target joints in SDK order, and target root height.
pub fn pack(current: &Pose, future: &[Pose; 4]) -> Vec<f64> {
    let quat: [f64; 4] = current[3..7].try_into().unwrap();
    let mut result = Vec::with_capacity(DIM);
    result.extend(quat_to_matrix(quat).into_iter().flatten());
    for target in future {
        let delta = std::array::from_fn(|i| target[i] - current[i]);
        result.extend(quat_rotate_inverse(quat, delta));
        result.extend(
            quat_to_matrix(target[3..7].try_into().unwrap())
                .into_iter()
                .flatten(),
        );
        result.extend_from_slice(&target[7..]);
        result.push(target[2]);
    }
    debug_assert_eq!(result.len(), DIM);
    result
}

/// Reject malformed rotations or packets inconsistent with the current pose.
pub fn valid(packet: &[f64], root: &[f64]) -> bool {
    if packet.len() != DIM || root.len() != 7 || !packet.iter().chain(root).all(|v| v.is_finite()) {
        return false;
    }
    let quat: [f64; 4] = root[3..7].try_into().unwrap();
    if (quat.iter().map(|v| v * v).sum::<f64>() - 1.).abs() > 0.01 {
        return false;
    }
    let expected = quat_to_matrix(quat);
    if expected
        .into_iter()
        .flatten()
        .zip(&packet[..9])
        .any(|(a, b)| (a - b).abs() > 0.01)
    {
        return false;
    }
    for i in 0..4 {
        let row = &packet[9 + 42 * i..9 + 42 * (i + 1)];
        let m = &row[3..12];
        for a in 0..3 {
            for b in 0..3 {
                let dot = (0..3).map(|k| m[k * 3 + a] * m[k * 3 + b]).sum::<f64>();
                let wanted = if a == b { 1. } else { 0. };
                if (dot - wanted).abs() > 0.01 {
                    return false;
                }
            }
        }
        let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6]);
        if (det - 1.).abs() > 0.01 {
            return false;
        }
        let height =
            root[2] + expected[2][0] * row[0] + expected[2][1] * row[1] + expected[2][2] * row[2];
        if (height - row[41]).abs() > 0.01 {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_reference_keeps_consecutive_frames_and_height() {
        let mut current = [0.; 36];
        current[2] = 0.8;
        current[3] = 1.;
        let future = std::array::from_fn(|i| {
            let mut pose = current;
            pose[0] = (i + 1) as f64;
            pose[7] = (i + 1) as f64 * 0.1;
            pose
        });
        let values = pack(&current, &future);
        assert_eq!(values.len(), DIM);
        assert!(valid(&values, &current[..7]));
        let mut invalid = values.clone();
        invalid[12] = 2.;
        assert!(!valid(&invalid, &current[..7]));
        assert_eq!(&values[..9], &[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
        for i in 0..4 {
            let row = &values[9 + 42 * i..9 + 42 * (i + 1)];
            assert_eq!(row[0], (i + 1) as f64);
            assert_eq!(row[12], (i + 1) as f64 * 0.1);
            assert_eq!(row[41], 0.8);
        }
    }

    #[test]
    fn displacement_uses_full_current_reference_rotation() {
        let mut current = [0.; 36];
        current[3] = std::f64::consts::FRAC_1_SQRT_2;
        current[6] = std::f64::consts::FRAC_1_SQRT_2;
        let mut next = current;
        next[0] = 1.;
        let packet = pack(&current, &[next; 4]);
        assert!(packet[9].abs() < 1e-12);
        assert!((packet[10] + 1.).abs() < 1e-12);
    }

    #[test]
    fn packet_matches_python_training_reference() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/heft_reference.json")).unwrap();
        let poses = fixture["pose"].as_array().unwrap();
        let pose = |i: usize| -> Pose {
            let values = poses[i].as_array().unwrap();
            std::array::from_fn(|j| values[j].as_f64().unwrap())
        };
        let current = pose(0);
        let future = std::array::from_fn(|i| pose(i + 1));
        let packet = pack(&current, &future);
        let expected = fixture["reference"].as_array().unwrap();
        assert_eq!(packet.len(), expected.len());
        for (actual, value) in packet.iter().zip(expected) {
            assert!((actual - value.as_f64().unwrap()).abs() < 2e-6);
        }
        assert!(valid(&packet, &current[..7]));
    }
}
