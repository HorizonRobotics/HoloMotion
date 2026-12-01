use anyhow::{ensure, Result};
use hd_core::math::{
    gravity_in_body, heading_quat, quat_conj, quat_mul, quat_normalize, quat_rotate,
    quat_rotate_inverse, quat_to_tan_norm, slerp, yaw_from_quat,
};
use std::sync::Arc;

use super::{walk::WalkingReference, REFERENCE_DIM};
use crate::gait::StandWalk;

type Pose = [f64; 36];

pub(super) struct StandRamp {
    knots: Vec<(usize, Pose)>,
    target: Pose,
    blend_s: f64,
    pub tick: usize,
    heft_stride: Option<usize>,
    walk: Option<WalkingReference>,
}

fn orientation(pose: &Pose) -> [f64; 4] {
    pose[3..7].try_into().unwrap()
}

fn interpolate(first: &Pose, last: &Pose, fraction: f64) -> Pose {
    let mut pose =
        std::array::from_fn(|index| first[index] + (last[index] - first[index]) * fraction);
    pose[3..7].copy_from_slice(&slerp(orientation(first), orientation(last), fraction));
    pose
}

fn quaternion_from_columns(columns: &[f32]) -> Result<[f64; 4]> {
    let first = [columns[0] as f64, columns[2] as f64, columns[4] as f64];
    let second = [columns[1] as f64, columns[3] as f64, columns[5] as f64];
    let norm = |values: [f64; 3]| values.iter().map(|value| value * value).sum::<f64>();
    ensure!(
        (norm(first) - 1.).abs() < 0.01
            && (norm(second) - 1.).abs() < 0.01
            && first
                .iter()
                .zip(second)
                .map(|(left, right)| left * right)
                .sum::<f64>()
                .abs()
                < 0.01,
        "invalid standing-entry reference rotation"
    );
    let third = [
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    ];
    let matrix = [
        [first[0], second[0], third[0]],
        [first[1], second[1], third[1]],
        [first[2], second[2], third[2]],
    ];
    let candidates = [
        1. + matrix[0][0] + matrix[1][1] + matrix[2][2],
        1. + matrix[0][0] - matrix[1][1] - matrix[2][2],
        1. - matrix[0][0] + matrix[1][1] - matrix[2][2],
        1. - matrix[0][0] - matrix[1][1] + matrix[2][2],
    ];
    let index = (0..4)
        .max_by(|left, right| candidates[*left].total_cmp(&candidates[*right]))
        .unwrap();
    let components = match index {
        0 => [
            candidates[0],
            matrix[2][1] - matrix[1][2],
            matrix[0][2] - matrix[2][0],
            matrix[1][0] - matrix[0][1],
        ],
        1 => [
            matrix[2][1] - matrix[1][2],
            candidates[1],
            matrix[1][0] + matrix[0][1],
            matrix[0][2] + matrix[2][0],
        ],
        2 => [
            matrix[0][2] - matrix[2][0],
            matrix[1][0] + matrix[0][1],
            candidates[2],
            matrix[2][1] + matrix[1][2],
        ],
        _ => [
            matrix[1][0] - matrix[0][1],
            matrix[0][2] + matrix[2][0],
            matrix[2][1] + matrix[1][2],
            candidates[3],
        ],
    };
    Ok(quat_normalize(components))
}

impl StandRamp {
    pub fn new(
        pose: &[f32],
        reference: &[f32],
        default: &[f64],
        height: f64,
        blend_s: f64,
    ) -> Result<Self> {
        ensure!(
            pose.len() == 36 && reference.len() == REFERENCE_DIM && default.len() == 29,
            "invalid standing-entry reference layout"
        );
        let current: Pose = std::array::from_fn(|index| pose[index] as f64);
        ensure!(
            (orientation(&current)
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                - 1.)
                .abs()
                < 0.01,
            "invalid standing-entry root quaternion"
        );
        let mut target = current;
        target[2] = height;
        target[3..7].copy_from_slice(&heading_quat(orientation(&current)));
        target[7..].copy_from_slice(default);
        let mut knots = vec![(0, current)];
        for future in 0..10 {
            let goal = &reference[future * 73..(future + 1) * 73];
            let offset = quat_rotate(
                heading_quat(orientation(&current)),
                [goal[0] as f64, goal[1] as f64, goal[2] as f64],
            );
            let mut next = current;
            for axis in 0..3 {
                next[axis] += offset[axis];
            }
            next[3..7].copy_from_slice(&quaternion_from_columns(
                &reference[730 + 544 + future * 6..730 + 544 + (future + 1) * 6],
            )?);
            for joint in 0..29 {
                next[7 + joint] = goal[15 + joint] as f64;
            }
            knots.push((1 + future * 2, next));
        }
        Ok(Self {
            knots,
            target,
            blend_s,
            tick: 0,
            heft_stride: None,
            walk: None,
        })
    }

    pub fn new_heft(
        pose: &[f32],
        reference: &[f32],
        default: &[f64],
        height: f64,
        blend_s: f64,
        stride: usize,
    ) -> Result<Self> {
        ensure!(
            pose.len() == 36
                && reference.len() == hd_core::heft_reference::DIM
                && default.len() == 29,
            "invalid HEFT standing reference"
        );
        let current: Pose = std::array::from_fn(|i| pose[i] as f64);
        ensure!(
            (orientation(&current).iter().map(|v| v * v).sum::<f64>() - 1.).abs() < 0.01,
            "invalid HEFT root quaternion"
        );
        let mut target = current;
        target[2] = height;
        target[3..7].copy_from_slice(&heading_quat(orientation(&current)));
        target[7..].copy_from_slice(default);
        let mut knots = vec![(0, current)];
        for future in 0..4 {
            let record = &reference[9 + future * 42..9 + (future + 1) * 42];
            let delta = quat_rotate(
                orientation(&current),
                [record[0] as f64, record[1] as f64, record[2] as f64],
            );
            let mut next = current;
            for i in 0..3 {
                next[i] += delta[i];
            }
            let m = &record[3..12];
            next[3..7].copy_from_slice(&quaternion_from_columns(&[
                m[0], m[1], m[3], m[4], m[6], m[7],
            ])?);
            for j in 0..29 {
                next[7 + j] = record[12 + j] as f64;
            }
            ensure!(
                (next[2] - record[41] as f64).abs() < 0.01,
                "HEFT reference height mismatch"
            );
            knots.push((hd_core::heft_reference::frame_offset(future, stride), next));
        }
        Ok(Self {
            knots,
            target,
            blend_s,
            tick: 0,
            heft_stride: Some(stride),
            walk: None,
        })
    }

    pub fn enable_walk(&mut self, gait: Arc<StandWalk>, order: &[usize], heading_offset: f64) {
        self.walk = Some(WalkingReference::new(
            gait,
            order,
            self.target,
            heading_offset,
        ));
    }

    pub fn observe_velocity(&mut self, velocity: Option<[f64; 3]>) {
        if let Some(walk) = &mut self.walk {
            walk.observe_velocity(velocity);
        }
    }

    pub fn tracking_ready(&self) -> bool {
        self.walk
            .as_ref()
            .is_none_or(|walk| self.tick as f64 >= 50. * self.blend_s && walk.stopped())
    }

    pub fn walk_velocity(&self) -> Option<[f64; 3]> {
        self.walk.as_ref().map(WalkingReference::velocity)
    }

    pub fn walk_window(&self) -> Option<&[[f64; 36]; 22]> {
        self.walk.as_ref().and_then(|walk| walk.window.as_ref())
    }

    fn sample(&self, frame: usize) -> Pose {
        if let Some(window) = self.walk.as_ref().and_then(|walk| walk.window.as_ref()) {
            return window[frame + 1 - self.tick];
        }
        let base = self
            .knots
            .windows(2)
            .find_map(|pair| {
                let [(start, first), (end, last)] = pair else {
                    unreachable!()
                };
                (frame <= *end).then(|| {
                    interpolate(first, last, (frame - start) as f64 / (end - start) as f64)
                })
            })
            .unwrap_or(self.knots.last().unwrap().1);
        let fraction = (frame as f64 / (50. * self.blend_s)).clamp(0., 1.);
        let weight = fraction * fraction * (3. - 2. * fraction);
        interpolate(&base, &self.target, weight).map(|value| (value as f32) as f64)
    }

    fn kinematics(&self, frame: usize, canonical: bool) -> ([f64; 3], [f64; 3], [f64; 29]) {
        let low = self.sample(frame.saturating_sub(1));
        let high = self.sample(frame + 1);
        let current = self.sample(frame);
        let dt = if !canonical && frame == 0 { 0.02 } else { 0.04 };
        let linear = std::array::from_fn(|axis| (high[axis] - low[axis]) / dt);
        let mut rotation =
            quat_normalize(quat_mul(orientation(&high), quat_conj(orientation(&low))));
        if rotation[0] < 0. {
            rotation = rotation.map(|value| -value);
        }
        let magnitude = rotation[1..]
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let scale = if magnitude > 1e-7 {
            2. * magnitude.atan2(rotation[0]) / magnitude
        } else {
            2.
        };
        let angular = std::array::from_fn(|axis| rotation[axis + 1] * scale / dt);
        let joints = std::array::from_fn(|joint| (high[7 + joint] - low[7 + joint]) / dt);
        (
            quat_rotate_inverse(orientation(&current), linear),
            quat_rotate_inverse(orientation(&current), angular),
            joints,
        )
    }

    pub fn fill(
        &mut self,
        reference: &mut [f32],
        pose: &mut [f32],
        velocity: Option<[f64; 3]>,
        robot_yaw: f64,
    ) {
        self.observe_velocity(velocity);
        if self.tick as f64 >= 50. * self.blend_s {
            if let Some(walk) = &mut self.walk {
                walk.advance(robot_yaw);
            }
        }
        let current = self.sample(self.tick);
        for (output, value) in pose.iter_mut().zip(current) {
            *output = value as f32;
        }
        if let Some(stride) = self.heft_stride {
            let future = std::array::from_fn(|i| {
                self.sample(self.tick + hd_core::heft_reference::frame_offset(i, stride))
            });
            for (output, value) in reference
                .iter_mut()
                .zip(hd_core::heft_reference::pack(&current, &future))
            {
                *output = value as f32;
            }
            self.tick += 1;
            return;
        }
        reference.fill(0.);
        let current_quat = orientation(&current);
        let heading = heading_quat(current_quat);
        let mut template = vec![0.; 604];
        template[..3].copy_from_slice(&gravity_in_body(current_quat));
        let (linear, angular, _) = self.kinematics(self.tick, true);
        template[3..6].copy_from_slice(&linear);
        template[6..9].copy_from_slice(&angular);
        template[9..38].copy_from_slice(&current[7..]);
        template[38] = current[2];
        template[39] = yaw_from_quat(current_quat).sin();
        template[40] = yaw_from_quat(current_quat).cos();
        template[43] = -1.;
        for future in 0..10 {
            let offset = 1 + future * 2;
            let index = self.tick + offset;
            let next = self.sample(index);
            let quaternion = orientation(&next);
            let delta = quat_rotate_inverse(
                heading,
                std::array::from_fn(|axis| next[axis] - current[axis]),
            );
            let rotation = quat_to_tan_norm(quat_mul(quat_conj(heading), quaternion));
            let (linear, angular, joints) = self.kinematics(index, false);
            let mut goal = [0.; 73];
            goal[..3].copy_from_slice(&delta);
            goal[3..9].copy_from_slice(&rotation);
            goal[9..12].copy_from_slice(&linear);
            goal[12..15].copy_from_slice(&angular);
            goal[15..44].copy_from_slice(&next[7..]);
            goal[44..].copy_from_slice(&joints.map(|value| value * 0.1));
            for (output, value) in reference[future * 73..(future + 1) * 73]
                .iter_mut()
                .zip(goal)
            {
                *output = value as f32;
            }
            template[134 + future * 29..134 + (future + 1) * 29].copy_from_slice(&next[7..]);
            template[424 + future] = next[2];
            template[434 + future * 3..434 + (future + 1) * 3]
                .copy_from_slice(&gravity_in_body(quaternion));
            let (linear, angular, _) = self.kinematics(index, true);
            let span = (offset as f32 + 2.) / 50. - offset as f32 / 50.;
            let scale = (0.04f32 / span) as f64;
            template[464 + future * 3..464 + (future + 1) * 3]
                .copy_from_slice(&linear.map(|value| value * scale));
            template[494 + future * 3..494 + (future + 1) * 3]
                .copy_from_slice(&angular.map(|value| value * scale));
            let yaw_delta = yaw_from_quat(quaternion) - yaw_from_quat(current_quat);
            template[524 + future * 2] = yaw_delta.sin();
            template[525 + future * 2] = yaw_delta.cos();
            template[544 + future * 6..544 + (future + 1) * 6]
                .copy_from_slice(&quat_to_tan_norm(quaternion));
        }
        for (output, value) in reference[730..].iter_mut().zip(template) {
            *output = value as f32;
        }
        self.tick += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supermimic::static_frame;

    #[test]
    fn heft_stand_preserves_reference_contract() {
        let default = [0.1; 29];
        let mut current = [0.; 36];
        current[2] = 0.8;
        current[3] = 1.;
        current[7..].copy_from_slice(&default);
        let mut future = [current; 4];
        for (i, pose) in future.iter_mut().enumerate() {
            pose[0] = (i + 1) as f64 * 0.01;
        }
        let reference = hd_core::heft_reference::pack(&current, &future);
        let mut ramp = StandRamp::new_heft(
            &current.map(|v| v as f32),
            &reference.iter().map(|v| *v as f32).collect::<Vec<_>>(),
            &default,
            0.793,
            1.0,
            1,
        )
        .unwrap();
        let mut output = vec![0.; hd_core::heft_reference::DIM];
        let mut pose = vec![0.; 36];
        ramp.fill(&mut output, &mut pose, None, 0.);
        assert!(output.iter().all(|x| x.is_finite()));
        assert_eq!(output.len(), hd_core::heft_reference::DIM);
        assert!((output[9] - 0.01).abs() < 1e-3);
    }

    #[test]
    fn heft_walk_preserves_four_frame_packet_and_stopping_gate() {
        let robot = hd_core::RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let default = robot.stand_q.clone();
        let mut pose = [0.; 36];
        pose[2] = 0.793;
        pose[3] = 1.;
        pose[7..].copy_from_slice(&default);
        let packet = hd_core::heft_reference::pack(&pose, &[pose; 4]);
        let mut ramp = StandRamp::new_heft(&pose.map(|value| value as f32),
            &packet.iter().map(|value| *value as f32).collect::<Vec<_>>(), &default, 0.793, 1., 1).unwrap();
        let config: serde_yaml::Value = serde_yaml::from_str(
            "{library: assets/gaits/holomotion_stand_walk.yaml, max_vx: 0.25}"
        ).unwrap();
        let gait = crate::gait::from_config(Some(&config), &robot.joint_names).unwrap().unwrap();
        ramp.enable_walk(Arc::new(gait), &(0..29).collect::<Vec<_>>(), 0.);
        let mut packet = vec![0.; hd_core::heft_reference::DIM];
        let mut current = vec![0.; 36];
        for tick in 0..150 {
            ramp.fill(&mut packet, &mut current, Some([0.2, 0., 0.]), 0.);
            assert!(hd_core::heft_reference::valid(&packet.iter().map(|value| *value as f64).collect::<Vec<_>>(),
                &current[..7].iter().map(|value| *value as f64).collect::<Vec<_>>()));
            if tick < 50 { assert_eq!(ramp.walk_velocity(), Some([0.; 3])); }
        }
        assert!(!ramp.tracking_ready());
        assert!(packet[9] > 0.);
        for _ in 0..150 { ramp.fill(&mut packet, &mut current, None, 0.); }
        assert!(ramp.tracking_ready());
        assert_eq!(ramp.walk_velocity(), Some([0.; 3]));
    }

    #[test]
    fn rotations_roundtrip_at_half_turns() {
        for quaternion in [
            [1., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., 0.],
            [0., 0., 0., 1.],
            [0.5, 0.5, 0.5, 0.5],
        ] {
            let columns = quat_to_tan_norm(quaternion).map(|value| value as f32);
            let actual = quaternion_from_columns(&columns).unwrap();
            assert!(
                (actual
                    .iter()
                    .zip(quaternion)
                    .map(|(left, right)| left * right)
                    .sum::<f64>()
                    .abs()
                    - 1.)
                    .abs()
                    < 1e-6
            );
        }
        assert!(quaternion_from_columns(&[0.; 6]).is_err());
    }

    #[test]
    fn stand_is_bounded_and_matches_static_contract() {
        let target = [0.1; 29];
        let frame = static_frame(&[0.4; 29], 0);
        let mut pose = vec![0., 0., 0.7, 1., 0., 0., 0.];
        pose.extend([0.4; 29]);
        let mut features = frame.extras[super::super::REFERENCE_KEY]
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>();
        let mut ramp = StandRamp::new(&pose, &features, &target, 0.793, 1.).unwrap();
        ramp.fill(&mut features, &mut pose, None, 0.);
        assert_eq!(pose[7], 0.4);
        assert!(features[15] < 0.4 && features[15] > 0.1);
        for _ in 0..70 {
            ramp.fill(&mut features, &mut pose, None, 0.);
        }
        let expected = static_frame(&target, 0);
        for (actual, expected) in features
            .iter()
            .zip(&expected.extras[super::super::REFERENCE_KEY])
        {
            assert!(
                (*actual as f64 - expected).abs() < 1e-6,
                "{actual} vs {expected}"
            );
        }
    }
}
