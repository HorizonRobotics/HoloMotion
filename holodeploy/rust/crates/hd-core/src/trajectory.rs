//! Named rigid-body target windows. Offsets are relative to ActionEnvelope.stamp_ns.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

pub const RIGID_BODY_TRAJECTORY_SCHEMA: &str = "humanoid.rigid_body_trajectory";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectorySpec {
    pub link_names: Vec<String>,
    /// Exact offsets; nonuniform future sampling is supported without resampling.
    pub sample_offsets_ns: Vec<i64>,
    /// One mode per link. A controller must explicitly accept this ordered list.
    pub control_modes: Vec<String>,
    pub anchor: TrajectoryAnchor,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryAnchor {
    /// Absolute world targets, including observation-relative targets decoded by the brain.
    World,
    /// Targets relative to the current root; the controller transforms using live state.
    ExecutionRoot,
}
impl TrajectorySpec {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.link_names.is_empty()
                && self.link_names.len() <= 256
                && self
                    .link_names
                    .iter()
                    .enumerate()
                    .all(|(i, n)| !n.is_empty() && !self.link_names[..i].contains(n)),
            "trajectory link names must be nonempty and unique"
        );
        ensure!(
            !self.sample_offsets_ns.is_empty()
                && self.sample_offsets_ns.len() <= 1024
                && self.sample_offsets_ns[0] >= 0
                && self.sample_offsets_ns.windows(2).all(|w| w[0] < w[1]),
            "trajectory offsets must be nonnegative and strictly increasing"
        );
        ensure!(
            self.control_modes.len() == self.link_names.len()
                && self.control_modes.iter().all(|m| matches!(
                    m.as_str(),
                    "pose" | "position" | "orientation" | "disabled"
                )),
            "trajectory requires an explicit supported control mode per link"
        );
        Ok(())
    }
    pub fn coordinate_frame(&self) -> &'static str {
        match self.anchor {
            TrajectoryAnchor::World => "world",
            TrajectoryAnchor::ExecutionRoot => "execution_root",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ActionEnvelope, ActionPayload, ActionSpec, RobotSpec};
    fn spec() -> ActionSpec {
        ActionSpec::rigid_body_trajectory(
            &RobotSpec::load("robots/unitree_g1.yaml").unwrap(),
            20_000_000,
            TrajectorySpec {
                link_names: vec!["wrist_left".into(), "wrist_right".into()],
                sample_offsets_ns: vec![0, 20_000_000, 70_000_000],
                control_modes: vec!["pose".into(), "position".into()],
                anchor: TrajectoryAnchor::World,
            },
        )
    }
    #[test]
    fn exact_link_offset_anchor_mode_contract_is_checked() {
        let s = spec();
        s.validate(false).unwrap();
        for mutation in 0..4 {
            let mut other = s.clone();
            let t = other.trajectory.as_mut().unwrap();
            match mutation {
                0 => t.link_names.reverse(),
                1 => t.sample_offsets_ns[1] += 1,
                2 => t.control_modes[0] = "position".into(),
                _ => {
                    t.anchor = TrajectoryAnchor::ExecutionRoot;
                    other.coordinate_frame = "execution_root".into();
                }
            }
            assert!(s.accepts(&other).is_err());
        }
        let mut missing = s.clone();
        missing.trajectory = None;
        assert!(missing.validate(false).is_err());
        let mut repeated = s.clone();
        repeated.trajectory.as_mut().unwrap().sample_offsets_ns = vec![0, 0, 1];
        assert!(repeated.validate(false).is_err());
    }
    #[test]
    fn poses_require_unit_quaternions_and_finite_values() {
        let mut values = vec![0.; 42];
        for p in values.chunks_exact_mut(7) {
            p[3] = 1.;
        }
        let action = ActionEnvelope {
            spec: spec(),
            stamp_ns: 100,
            valid_until_ns: 200,
            payload: ActionPayload::RigidBodyTrajectory(values),
        };
        action.validate(100).unwrap();
        let mut bad = action.clone();
        if let ActionPayload::RigidBodyTrajectory(v) = &mut bad.payload {
            v[3] = 0.;
        }
        assert!(bad.validate(100).is_err());
        let mut bad = action.clone();
        if let ActionPayload::RigidBodyTrajectory(v) = &mut bad.payload {
            v[0] = f64::NAN;
        }
        assert!(bad.validate(100).is_err());
        let mut bad = action.clone();
        bad.stamp_ns = i64::MAX - 100;
        bad.valid_until_ns = i64::MAX;
        assert!(bad.validate(bad.stamp_ns).is_err());
    }
}
