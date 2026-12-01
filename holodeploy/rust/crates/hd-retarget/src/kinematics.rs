//! Articulated kinematic tree in newton's layout: one joint per body (joint `i` moves body
//! `i`), joints in topological order, `joint_q` coordinates (FREE = 7: `p, q_xyzw`) and
//! `joint_qd` dofs (FREE = 6: linear, angular; REVOLUTE = 1).
//!
//! Mirrors `newton._src.solvers.featherstone.kernels` (`jcalc_transform`, `jcalc_motion`,
//! `jcalc_integrate`) and the IK optimizer's two-pass FK, for the joint types the G1 MJCF
//! uses (free, hinge, fixed).

use crate::math::{Quat, Transform, Twist, Vec3};

/// newton's limit for unlimited axes (the free joint): `|limit| = 1e10`.
pub const UNLIMITED: f64 = 1.0e10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointKind {
    Free,
    Revolute,
    Fixed,
}

impl JointKind {
    pub fn coord_count(self) -> usize {
        match self {
            JointKind::Free => 7,
            JointKind::Revolute => 1,
            JointKind::Fixed => 0,
        }
    }
    pub fn dof_count(self) -> usize {
        match self {
            JointKind::Free => 6,
            JointKind::Revolute => 1,
            JointKind::Fixed => 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Joint {
    /// Joint name (MJCF joint name; the body name for fixed joints).
    pub name: String,
    /// Name of the child body this joint moves.
    pub body: String,
    pub kind: JointKind,
    pub parent: Option<usize>,
    /// Joint frame in the parent body frame.
    pub x_p: Transform,
    /// Joint frame in the child body frame.
    pub x_c: Transform,
    /// Revolute axis in the joint frame (unit).
    pub axis: Vec3,
    pub q_start: usize,
    pub qd_start: usize,
}

#[derive(Clone, Debug)]
pub struct KinematicModel {
    pub joints: Vec<Joint>,
    pub coord_count: usize,
    pub dof_count: usize,
    /// Initial `joint_q` (newton `model.joint_q`).
    pub q0: Vec<f64>,
    /// Per-dof limits (newton `joint_limit_lower/upper`, float32-rounded like newton's).
    pub limit_lower: Vec<f64>,
    pub limit_upper: Vec<f64>,
    /// Coordinate index of each dof (newton IK `dof_to_coord`).
    pub dof_to_coord: Vec<usize>,
}

impl KinematicModel {
    pub fn body_count(&self) -> usize {
        self.joints.len()
    }

    pub fn body_index(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.body == name)
    }

    /// Names of the revolute joints in coordinate order.
    pub fn revolute_names(&self) -> Vec<String> {
        self.joints
            .iter()
            .filter(|j| j.kind == JointKind::Revolute)
            .map(|j| j.name.clone())
            .collect()
    }

    /// Dofs that move `body` (newton objectives' `affects_dof`), ascending.
    pub fn ancestor_dofs(&self, body: usize) -> Vec<usize> {
        let mut dofs = Vec::new();
        let mut j = Some(body);
        while let Some(i) = j {
            let jt = &self.joints[i];
            dofs.extend(jt.qd_start..jt.qd_start + jt.kind.dof_count());
            j = jt.parent;
        }
        dofs.sort_unstable();
        dofs
    }

    fn joint_transform(&self, j: &Joint, q: &[f64]) -> Transform {
        let c = j.q_start;
        match j.kind {
            JointKind::Revolute => Transform::new(Vec3::ZERO, Quat::from_axis_angle(j.axis, q[c])),
            JointKind::Free => Transform::new(
                Vec3::new(q[c], q[c + 1], q[c + 2]),
                Quat::new(q[c + 6], q[c + 3], q[c + 4], q[c + 5]),
            ),
            JointKind::Fixed => Transform::IDENTITY,
        }
    }

    /// World transform of every body.
    pub fn forward_kinematics(&self, q: &[f64], body: &mut [Transform]) {
        for (i, j) in self.joints.iter().enumerate() {
            let local = j.x_p.mul(&self.joint_transform(j, q)).mul(&j.x_c.inverse());
            body[i] = match j.parent {
                Some(p) => body[p].mul(&local),
                None => local,
            };
        }
    }

    /// World-frame motion subspace column of every dof (`jcalc_motion` with
    /// `X_sc = body_q[parent] * X_p`).
    pub fn motion_subspace(&self, body: &[Transform], s: &mut [Twist]) {
        for j in &self.joints {
            let x = match j.parent {
                Some(p) => body[p].mul(&j.x_p),
                None => j.x_p,
            };
            let d = j.qd_start;
            match j.kind {
                JointKind::Revolute => s[d] = Twist::transformed(&x, Vec3::ZERO, j.axis),
                JointKind::Free => {
                    for k in 0..3 {
                        s[d + k] = Twist::transformed(&x, Vec3::unit(k), Vec3::ZERO);
                        s[d + 3 + k] = Twist::transformed(&x, Vec3::ZERO, Vec3::unit(k));
                    }
                }
                JointKind::Fixed => {}
            }
        }
    }

    /// The IK optimizer's `_integrate_dq`: `jcalc_integrate` with `joint_qd = delta`,
    /// `joint_qdd = 0`, `dt = step` (newton passes the LM update as a velocity).
    pub fn integrate(&self, q: &[f64], delta: &[f64], step: f64, out: &mut [f64]) {
        out.copy_from_slice(q);
        for j in &self.joints {
            let (c, d) = (j.q_start, j.qd_start);
            match j.kind {
                JointKind::Revolute => out[c] = q[c] + delta[d] * step,
                JointKind::Free => {
                    let v = Vec3::new(delta[d], delta[d + 1], delta[d + 2]);
                    let w = Vec3::new(delta[d + 3], delta[d + 4], delta[d + 5]);
                    let p = Vec3::new(q[c], q[c + 1], q[c + 2]);
                    let r = Quat::new(q[c + 6], q[c + 3], q[c + 4], q[c + 5]);
                    let p_new = p + (v + w.cross(p)) * step;
                    let drdt = (Quat::new(0.0, w.x, w.y, w.z) * r).scale(0.5);
                    let r_new = r + drdt.scale(step);
                    // wp.normalize: no epsilon guard needed for a near-unit quaternion
                    let r_new = r_new.scale(1.0 / r_new.norm());
                    out[c..c + 3].copy_from_slice(&p_new.to_array());
                    out[c + 3..c + 7].copy_from_slice(&r_new.to_xyzw());
                }
                JointKind::Fixed => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mjcf;

    fn model() -> KinematicModel {
        mjcf::parse(crate::BUILTIN_MJCF).unwrap()
    }

    /// Finite-difference check of the motion subspace: moving dof `d` by `eps` along its
    /// integration rule moves every descendant body point by `eps * (v + w x p)`.
    #[test]
    fn motion_subspace_matches_finite_differences() {
        let m = model();
        let mut q = m.q0.clone();
        for (i, x) in q.iter_mut().enumerate().skip(7) {
            *x = 0.3 * ((i as f64) * 0.7).sin();
        }
        q[3..7].copy_from_slice(&Quat::new(0.9, 0.1, -0.2, 0.3).normalized().to_xyzw());
        let nb = m.body_count();
        let mut body = vec![Transform::IDENTITY; nb];
        let mut s = vec![Twist::default(); m.dof_count];
        m.forward_kinematics(&q, &mut body);
        m.motion_subspace(&body, &mut s);
        let eps = 1e-7;
        let mut qp = vec![0.0; m.coord_count];
        let mut bp = vec![Transform::IDENTITY; nb];
        for d in 0..m.dof_count {
            let mut delta = vec![0.0; m.dof_count];
            delta[d] = eps;
            m.integrate(&q, &delta, 1.0, &mut qp);
            m.forward_kinematics(&qp, &mut bp);
            for b in 0..nb {
                if !m.ancestor_dofs(b).contains(&d) {
                    let moved =
                        (body[b].p - bp[b].p).norm() + (body[b].q.dot(bp[b].q).abs() - 1.0).abs();
                    assert!(moved < 1e-12, "dof {d} moved unrelated body {b}");
                    continue;
                }
                let pred = s[d].v + s[d].w.cross(body[b].p);
                let fd = (bp[b].p - body[b].p) * (1.0 / eps);
                assert!(
                    (pred - fd).norm() < 1e-5,
                    "dof {d} body {b}: {pred:?} vs {fd:?}"
                );
                let dq = bp[b].q * body[b].q.conj();
                let w_fd = dq.vec() * (2.0 / eps * dq.w.signum());
                assert!((s[d].w - w_fd).norm() < 1e-5, "dof {d} body {b} omega");
            }
        }
    }
}
