//! Link forward kinematics for the HoloMotion v2.0 link observation.
//!
//! Loads `holomotion_link_fk.json` (the 14 command links of the G1 29-DoF asset)
//! and computes pelvis-local link poses from absolute joint angles. Mirrors
//! `holomotion/src/motion_tracking/link_fk.py` (`SharedLinkFK`): the root link
//! (`pelvis`) is always at position zero with identity orientation, and the
//! input joint order is the robot order (`RobotSpec.joint_names`).
//!
//! The JSON embeds `fk` test vectors (absolute `q` -> expected 14 poses) that
//! the unit tests use to pin the numeric contract against HoloMotion.

use anyhow::{ensure, Result};
use hd_core::math::{quat_mul, quat_normalize, quat_rotate};
use hd_core::{Pose, RobotSpec};
use serde::Deserialize;

#[derive(Clone, Deserialize)]
struct Joint {
    index: usize,
    axis: [f64; 3],
    #[serde(default)]
    pivot: [f64; 3],
}

#[derive(Clone, Deserialize)]
struct Step {
    pos: [f64; 3],
    quat: [f64; 4],
    #[serde(default)]
    joints: Vec<Joint>,
}

#[derive(Clone, Deserialize)]
struct Chain {
    steps: Vec<Step>,
    #[serde(default)]
    offset: [f64; 3],
}

#[cfg(test)]
#[derive(Clone, Deserialize)]
struct PoseJson {
    pos: [f64; 3],
    quat: [f64; 4],
}

#[cfg(test)]
#[derive(Clone, Deserialize)]
struct FkCase {
    q: Vec<f64>,
    expected: Vec<PoseJson>,
}

#[derive(Clone, Deserialize)]
struct Raw {
    joint_names: Vec<String>,
    link_names: Vec<String>,
    chains: Vec<Chain>,
    #[serde(default)]
    #[cfg(test)]
    fk: Vec<FkCase>,
}

#[inline]
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + b[i])
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

#[inline]
fn compose(a: Pose, b: Pose) -> Pose {
    Pose {
        pos: add(a.pos, quat_rotate(a.quat, b.pos)),
        quat: quat_mul(a.quat, b.quat),
    }
}

#[inline]
fn identity() -> Pose {
    Pose {
        pos: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
    }
}

/// 14-link G1 forward kinematics, pelvis-local.
pub struct LinkKinematics {
    joint_names: Vec<String>,
    pub link_names: Vec<String>,
    chains: Vec<Chain>,
}

impl LinkKinematics {
    pub fn load() -> Result<Self> {
        let raw: Raw = serde_json::from_str(include_str!("holomotion_link_fk.json"))?;
        ensure!(
            raw.chains.len() == raw.link_names.len(),
            "link FK chains ({}) must match link_names ({})",
            raw.chains.len(),
            raw.link_names.len()
        );
        ensure!(
            raw.link_names.first().map(String::as_str) == Some("pelvis"),
            "link FK link_names must start with `pelvis`"
        );
        Ok(Self {
            joint_names: raw.joint_names,
            link_names: raw.link_names,
            chains: raw.chains,
        })
    }

    pub fn num_joints(&self) -> usize {
        self.joint_names.len()
    }

    pub fn validate_robot(&self, robot: &RobotSpec) -> Result<()> {
        ensure!(
            self.joint_names == robot.joint_names,
            "link FK requires the G1 29-joint robot order"
        );
        Ok(())
    }

    /// Pelvis-local pose of every command link, in `link_names` order.
    ///
    /// `q` must be ABSOLUTE joint angles in robot order (finite). The root link
    /// (`pelvis`) is returned at position zero / identity orientation.
    pub fn local_poses(&self, q: &[f64]) -> Result<Vec<Pose>> {
        ensure!(
            q.len() == self.joint_names.len() && q.iter().all(|v| v.is_finite()),
            "link FK requires finite G1 measured joints"
        );
        let mut out = Vec::with_capacity(self.chains.len());
        for chain in &self.chains {
            let mut pose = identity();
            for step in &chain.steps {
                pose = compose(
                    pose,
                    Pose {
                        pos: step.pos,
                        quat: step.quat,
                    },
                );
                for j in &step.joints {
                    let angle = q[j.index] * 0.5;
                    let rot = [
                        angle.cos(),
                        j.axis[0] * angle.sin(),
                        j.axis[1] * angle.sin(),
                        j.axis[2] * angle.sin(),
                    ];
                    pose = compose(
                        pose,
                        Pose {
                            pos: sub(j.pivot, quat_rotate(rot, j.pivot)),
                            quat: rot,
                        },
                    );
                }
            }
            pose = compose(
                pose,
                Pose {
                    pos: chain.offset,
                    ..identity()
                },
            );
            pose.quat = quat_normalize(pose.quat);
            out.push(pose);
        }
        Ok(out)
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    fn pose_near(a: &Pose, b: &PoseJson) -> bool {
        a.pos.iter().zip(&b.pos).all(|(x, y)| near(*x, *y))
            && a.quat.iter().zip(&b.quat).all(|(x, y)| near(*x, *y))
    }

    #[test]
    fn fk_matches_embedded_holomotion_vectors() {
        let fk = LinkKinematics::load().unwrap();
        let raw: Raw = serde_json::from_str(include_str!("holomotion_link_fk.json")).unwrap();
        assert!(!raw.fk.is_empty(), "holomotion_link_fk.json must embed fk vectors");
        assert_eq!(fk.link_names.len(), 14);
        assert_eq!(fk.num_joints(), 29);
        for case in &raw.fk {
            assert_eq!(case.q.len(), 29);
            assert_eq!(case.expected.len(), 14);
            let got = fk.local_poses(&case.q).unwrap();
            for (a, b) in got.iter().zip(&case.expected) {
                assert!(
                    pose_near(a, b),
                    "q={:?}\ngot  pos {:?}\nwant pos {:?}",
                    case.q,
                    a.pos,
                    b.pos
                );
            }
        }
    }

    #[test]
    fn pelvis_is_always_identity() {
        let fk = LinkKinematics::load().unwrap();
        let q = vec![0.123; 29];
        let poses = fk.local_poses(&q).unwrap();
        assert_eq!(poses[0].pos, [0.0; 3]);
        assert_eq!(poses[0].quat, [1.0, 0.0, 0.0, 0.0]);
    }
}
