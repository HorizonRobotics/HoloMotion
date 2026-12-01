//! SONIC three-point basis conversion and G1 calibration. No XR SDK or transport.
//! Inputs are validated poses in declared PICO 24-joint order, in wxyz format.
use anyhow::{bail, ensure, Result};
use hd_core::math::{quat_conj, quat_mul, quat_normalize, quat_rotate};
use hd_core::{Pose, RobotSpec, Vr3Point};
use serde::Deserialize;

const S: f64 = std::f64::consts::FRAC_1_SQRT_2;
// Legacy SONIC Q = [[-1,0,0],[0,0,1],[0,1,0]], a proper rotation.
const BASIS: [f64; 4] = [0.0, 0.0, S, S];
const OFFSETS: [[f64; 4]; 4] = [
    [S, 0.0, 0.0, -S],
    [S, S, 0.0, 0.0],
    [0.0, 0.0, -S, S],
    [S, 0.0, 0.0, -S],
];

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn compose(a: Pose, b: Pose) -> Pose {
    Pose {
        pos: add(a.pos, quat_rotate(a.quat, b.pos)),
        quat: quat_mul(a.quat, b.quat),
    }
}
fn identity() -> Pose {
    Pose {
        pos: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
    }
}

/// Convert a checked PICO skeleton to pelvis-relative SONIC wrist/neck targets.
pub fn body_targets(poses: &[Pose; 24]) -> Result<[Pose; 3]> {
    ensure!(
        poses
            .iter()
            .all(|p| p.pos.iter().chain(&p.quat).all(|v| v.is_finite())
                && (p.quat.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 0.05),
        "SONIC body mapping requires finite poses with unit quaternions"
    );
    let mut points = [identity(); 4];
    for (dst, index) in [0, 22, 23, 12].into_iter().enumerate() {
        let p = poses[index];
        points[dst] = Pose {
            pos: quat_rotate(BASIS, p.pos),
            quat: quat_mul(
                quat_mul(quat_mul(BASIS, p.quat), quat_conj(BASIS)),
                OFFSETS[dst],
            ),
        };
    }
    let root = points[0];
    Ok(std::array::from_fn(|i| {
        let p = points[i + 1];
        Pose {
            pos: quat_rotate(quat_conj(root.quat), sub(p.pos, root.pos)),
            quat: quat_mul(quat_conj(root.quat), p.quat),
        }
    }))
}

#[derive(Clone, Deserialize)]
struct Joint {
    index: usize,
    axis: [f64; 3],
    pivot: [f64; 3],
}
#[derive(Clone, Deserialize)]
struct Step {
    pos: [f64; 3],
    quat: [f64; 4],
    joints: Vec<Joint>,
}
#[derive(Clone, Deserialize)]
struct Chain {
    steps: Vec<Step>,
    offset: [f64; 3],
}
#[derive(Clone, Deserialize)]
pub struct G1Kinematics {
    joint_names: Vec<String>,
    chains: Vec<Chain>,
}

impl G1Kinematics {
    pub fn load() -> Result<Self> {
        Ok(serde_json::from_str(include_str!("g1_fk.json"))?)
    }
    pub fn validate_robot(&self, robot: &RobotSpec) -> Result<()> {
        ensure!(
            self.joint_names == robot.joint_names,
            "operator_xr FK requires the G1 29-joint robot order"
        );
        Ok(())
    }
    pub fn poses(&self, q: &[f64]) -> Result<[Pose; 3]> {
        ensure!(
            q.len() == self.joint_names.len() && q.iter().all(|v| v.is_finite()),
            "FK requires finite G1 measured joints"
        );
        if self.chains.len() != 3 {
            bail!("FK model must have three chains");
        }
        let mut out = [identity(); 3];
        for (index, chain) in self.chains.iter().enumerate() {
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
            out[index] = compose(
                pose,
                Pose {
                    pos: chain.offset,
                    ..identity()
                },
            );
        }
        Ok(out)
    }
}

#[derive(Clone)]
pub struct Calibration {
    neck_inverse: [f64; 4],
    wrist_offsets: [[f64; 3]; 2],
    wrist_rotations: [[f64; 4]; 2],
}

impl Calibration {
    /// Initial ABXY against zero-joint FK; subsequent VR entry uses measured FK
    /// while retaining the initial neck heading, as in ThreePointPose.
    pub fn capture(raw: [Pose; 3], fk: [Pose; 3], previous: Option<&Self>) -> Self {
        let neck_inverse = previous
            .map(|p| p.neck_inverse)
            .unwrap_or_else(|| quat_conj(raw[2].quat));
        Self {
            neck_inverse,
            wrist_offsets: std::array::from_fn(|i| {
                sub(quat_rotate(neck_inverse, raw[i].pos), fk[i].pos)
            }),
            wrist_rotations: std::array::from_fn(|i| {
                quat_mul(fk[i].quat, quat_conj(quat_mul(neck_inverse, raw[i].quat)))
            }),
        }
    }
    pub fn apply(&self, raw: [Pose; 3]) -> Vr3Point {
        let wrist = |i: usize| Pose {
            pos: sub(
                quat_rotate(self.neck_inverse, raw[i].pos),
                self.wrist_offsets[i],
            ),
            quat: quat_normalize(quat_mul(
                self.wrist_rotations[i],
                quat_mul(self.neck_inverse, raw[i].quat),
            )),
        };
        let quat = quat_normalize(quat_mul(self.neck_inverse, raw[2].quat));
        let mut pos = quat_rotate(quat, [0.0, 0.0, 0.35]);
        pos[2] += 0.05;
        Vr3Point {
            left_wrist: wrist(0),
            right_wrist: wrist(1),
            head: Pose { pos, quat },
        }
    }
}
