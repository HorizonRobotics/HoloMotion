//! Output packing, a port of `_gpu_targets._pack_reference_qpos_kernel`: keep each hinge on
//! the 2*pi branch inside its limits nearest the previous output, clamp, limit the per-call
//! step, write the projected joints back into the IK state (warm start) and make the root
//! quaternion sign-continuous.

use crate::math::Quat;
use crate::{DOF_DIM, QPOS_DIM};

const TWO_PI: f64 = std::f64::consts::TAU;

#[derive(Clone, Debug)]
pub struct Projector {
    lower: [f64; DOF_DIM],
    upper: [f64; DOF_DIM],
    mask: [bool; DOF_DIM],
    mid: [f64; DOF_DIM],
    max_joint_step: f64,
    prev_dof: [f64; DOF_DIM],
    prev_root: Quat,
    has_prev: bool,
}

impl Projector {
    /// `lower`/`upper`: the 29 hinge limits in output order.
    pub fn new(lower: &[f64], upper: &[f64], max_joint_step: f64) -> Self {
        let mut p = Projector {
            lower: [0.0; DOF_DIM],
            upper: [0.0; DOF_DIM],
            mask: [false; DOF_DIM],
            mid: [0.0; DOF_DIM],
            max_joint_step,
            prev_dof: [0.0; DOF_DIM],
            prev_root: Quat::new(0.0, 0.0, 0.0, 0.0),
            has_prev: false,
        };
        for i in 0..DOF_DIM {
            let (lo, hi) = (lower[i], upper[i]);
            p.lower[i] = lo;
            p.upper[i] = hi;
            p.mask[i] = lo.is_finite() && hi.is_finite() && hi > lo && (hi - lo) < 1e6;
            if p.mask[i] {
                p.mid[i] = 0.5 * (lo + hi);
            }
        }
        p
    }

    pub fn reset(&mut self) {
        self.prev_dof = [0.0; DOF_DIM];
        self.prev_root = Quat::new(0.0, 0.0, 0.0, 0.0);
        self.has_prev = false;
    }

    /// Previous output (for teacher-forced tests / resuming): `None` = first frame.
    pub fn set_previous(&mut self, prev: Option<&[f32; QPOS_DIM]>) {
        match prev {
            None => self.reset(),
            Some(q) => {
                for i in 0..DOF_DIM {
                    self.prev_dof[i] = q[7 + i] as f64;
                }
                self.prev_root = Quat::new(q[3] as f64, q[4] as f64, q[5] as f64, q[6] as f64);
                self.has_prev = true;
            }
        }
    }

    /// Pack `joint_q` (newton layout, 36 coords) into `[root xyz, root quat wxyz, 29 dof]`;
    /// the projected hinge values are written back into `joint_q`.
    pub fn pack(&mut self, joint_q: &mut [f64]) -> [f32; QPOS_DIM] {
        let mut out = [0f32; QPOS_DIM];
        for i in 0..DOF_DIM {
            let q = joint_q[7 + i];
            let mut v = q;
            if self.mask[i] {
                let r = if self.has_prev {
                    self.prev_dof[i]
                } else {
                    self.mid[i]
                };
                let nearest_k = ((r - q) / TWO_PI).round();
                let min_k = ((self.lower[i] - q) / TWO_PI).ceil();
                let max_k = ((self.upper[i] - q) / TWO_PI).floor();
                let k = if min_k <= max_k {
                    nearest_k.max(min_k).min(max_k)
                } else {
                    nearest_k
                };
                v = (q + k * TWO_PI).max(self.lower[i]).min(self.upper[i]);
            }
            if self.has_prev && self.max_joint_step > 0.0 {
                let d = (v - self.prev_dof[i])
                    .max(-self.max_joint_step)
                    .min(self.max_joint_step);
                v = self.prev_dof[i] + d;
                if self.mask[i] {
                    v = v.max(self.lower[i]).min(self.upper[i]);
                }
            }
            self.prev_dof[i] = v;
            joint_q[7 + i] = v;
            out[7 + i] = v as f32;
        }
        for k in 0..3 {
            out[k] = joint_q[k] as f32;
        }
        let mut root = Quat::new(joint_q[6], joint_q[3], joint_q[4], joint_q[5]).normalized();
        if self.has_prev && root.dot(self.prev_root) < 0.0 {
            root = -root;
        }
        self.prev_root = root;
        out[3..7].copy_from_slice(&root.to_wxyz().map(|x| x as f32));
        self.has_prev = true;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q36(dofs: &[f64]) -> Vec<f64> {
        let mut q = vec![0.0; 36];
        q[6] = 1.0;
        q[7..7 + dofs.len()].copy_from_slice(dofs);
        q
    }

    #[test]
    fn wraps_clamps_and_rate_limits() {
        let lo = [-1.0; DOF_DIM];
        let hi = [2.0; DOF_DIM];
        let mut p = Projector::new(&lo, &hi, 0.5);
        // first frame: 2*pi branch nearest the mid point, no rate limit
        let mut q = q36(&[0.5 + TWO_PI, 3.0, -0.2 - TWO_PI]);
        let out = p.pack(&mut q);
        assert!((out[7] - 0.5).abs() < 1e-6);
        assert_eq!(out[8], 2.0); // 3.0 has no in-limit equivalent -> clamped
        assert!((out[9] + 0.2).abs() < 1e-6);
        assert!((q[7] - 0.5).abs() < 1e-12, "projection is written back");
        // second frame: step limited to 0.5 rad from the previous output
        let mut q = q36(&[1.9, -1.0, -0.2]);
        let out = p.pack(&mut q);
        assert!((out[7] - 1.0).abs() < 1e-6);
        assert!((out[8] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn root_quat_sign_continuity() {
        let mut p = Projector::new(&[-1.0; DOF_DIM], &[1.0; DOF_DIM], 0.5);
        let mut q = q36(&[]);
        q[3..7].copy_from_slice(&[0.0, 0.0, 0.6, 0.8]);
        let a = p.pack(&mut q);
        q[3..7].copy_from_slice(&[0.0, 0.0, -0.6, -0.8]);
        let b = p.pack(&mut q);
        assert_eq!(&a[3..7], &b[3..7]);
        assert!((a[3] - 0.8).abs() < 1e-6, "wxyz output");
    }
}
