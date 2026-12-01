//! Diagnostics for non-actuating preflight checks.

use hd_core::RobotSpec;

/// Describe measured positions outside the configured inclusive limits.
/// Include the hardware motor index so an operator can compare raw DDS readings.
/// Non-finite or missing measurements must never pass the position check.
pub fn joint_position_failures(robot: &RobotSpec, q: &[f64]) -> Vec<String> {
    (0..robot.num_joints())
        .filter_map(|i| {
            let name = &robot.joint_names[i];
            let motor = robot.motor_index[i];
            let lo = robot.q_min[i];
            let hi = robot.q_max[i];
            let Some(&angle) = q.get(i) else {
                return Some(format!("{name} (motor {motor}): position missing"));
            };
            if !angle.is_finite() {
                return Some(format!("{name} (motor {motor}): non-finite q={angle}"));
            }
            if angle >= lo && angle <= hi {
                return None;
            }
            let excess = if angle < lo { lo - angle } else { angle - hi };
            Some(format!(
                "{name} (motor {motor}): q={angle:.6} rad ({:.3} deg), limits=[{lo:.6}, {hi:.6}] rad ([{:.3}, {:.3}] deg), outside by {excess:.6} rad ({:.3} deg)",
                angle.to_degrees(), lo.to_degrees(), hi.to_degrees(), excess.to_degrees()
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_actual_motor_position_limits_and_excess() {
        let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let mut q = robot.stand_q.clone();
        q[11] = -0.3;
        let failures = joint_position_failures(&robot, &q);
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0], "right_ankle_roll_joint (motor 11): q=-0.300000 rad (-17.189 deg), limits=[-0.261800, 0.261800] rad ([-15.000, 15.000] deg), outside by 0.038200 rad (2.189 deg)");
        q[11] = 0.3;
        assert!(joint_position_failures(&robot, &q)[0].contains("q=0.300000 rad"));
        assert!(joint_position_failures(&robot, &q)[0].contains("outside by 0.038200 rad"));
    }

    #[test]
    fn inclusive_limits_pass_but_non_finite_and_missing_readings_fail() {
        let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        assert!(joint_position_failures(&robot, &robot.q_min).is_empty());
        assert!(joint_position_failures(&robot, &robot.q_max).is_empty());
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut q = robot.stand_q.clone();
            q[11] = invalid;
            let failures = joint_position_failures(&robot, &q);
            assert_eq!(failures.len(), 1);
            assert!(failures[0].contains("right_ankle_roll_joint (motor 11): non-finite"));
        }
        let failures = joint_position_failures(&robot, &robot.stand_q[..28]);
        assert_eq!(failures.len(), 1);
        assert!(failures[0].contains("right_wrist_yaw_joint (motor 28): position missing"));
    }
}
