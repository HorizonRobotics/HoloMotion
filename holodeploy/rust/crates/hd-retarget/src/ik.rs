//! Levenberg-Marquardt IK, a port of newton 1.0 `IKOptimizerLM` (`jacobian_mode=ANALYTIC`)
//! with `IKObjectivePosition`, `IKObjectiveRotation` and `IKObjectiveJointLimit`.
//!
//! Faithfully reproduced newton details (they change results, keep them):
//! * residual layout: position objectives, then rotation objectives, then one joint-limit
//!   row per dof; `cost = sum(r^2)` (no 1/2) but `pred = 0.5 * d.(lambda d - g)`;
//! * joint-limit Jacobian is `+-w` for `q >= hi` / `q <= lo` (inclusive) while the residual
//!   uses `max(0, q - hi)` - a joint sitting exactly on its limit gets a `w^2` damping term;
//! * `lambda` restarts at `lambda_initial` on every `solve`; accept => `lambda / factor`
//!   (unclamped), reject => `clamp(lambda * factor)`;
//! * the update is integrated with `dt = step_size` as a velocity (`q += step * delta`);
//! * iterations > 0 reuse the FK of the last *proposal* for the Jacobian (newton's shared
//!   `body_q` buffer), even when that proposal was rejected.
//!
//! The Jacobian is stored per objective over the dofs that can move its link only, and
//! `J^T J` is accumulated sparsely; no allocation happens after construction.

use crate::kinematics::{JointKind, KinematicModel};
use crate::math::{Quat, Transform, Twist, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct LmParams {
    pub iterations: usize,
    pub step_size: f64,
    pub lambda_initial: f64,
    pub lambda_factor: f64,
    pub lambda_min: f64,
    pub lambda_max: f64,
    pub rho_min: f64,
}

impl Default for LmParams {
    /// HoloRetarget's `IKSolver(lambda_initial=0.1)` with newton's other defaults.
    fn default() -> Self {
        LmParams {
            iterations: 1,
            step_size: 0.75,
            lambda_initial: 0.1,
            lambda_factor: 2.0,
            lambda_min: 1e-5,
            lambda_max: 1e10,
            rho_min: 1e-3,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolveStats {
    /// LM iterations run / accepted.
    pub iterations: u32,
    pub accepted: u32,
    /// `sum(r^2)` at the seed and at the returned configuration.
    pub cost_initial: f64,
    pub cost_final: f64,
    /// The linear solve failed (non-finite or non-positive pivot); the step was rejected.
    pub solve_failed: bool,
}

#[derive(Clone, Debug)]
pub struct PositionObjective {
    pub body: usize,
    pub offset: Vec3,
    pub weight: f64,
    pub dofs: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct RotationObjective {
    pub body: usize,
    pub weight: f64,
    pub dofs: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
struct LimitRow {
    dof: usize,
    coord: usize,
    lower: f64,
    upper: f64,
}

#[derive(Clone, Debug)]
pub struct IkSolver {
    pub pos: Vec<PositionObjective>,
    pub rot: Vec<RotationObjective>,
    pub limit_weight: f64,
    limits: Vec<LimitRow>,
    ndof: usize,
    nres: usize,
    // workspace
    body: Vec<Transform>,
    s: Vec<Twist>,
    r: Vec<f64>,
    r_prop: Vec<f64>,
    /// Per position/rotation objective: 3 rows x `dofs.len()`, row-major.
    jac: Vec<Vec<f64>>,
    a: Vec<f64>,
    g: Vec<f64>,
    delta: Vec<f64>,
    q_prop: Vec<f64>,
}

impl IkSolver {
    pub fn new(
        model: &KinematicModel,
        pos: Vec<PositionObjective>,
        rot: Vec<RotationObjective>,
        limit_weight: f64,
    ) -> Self {
        let ndof = model.dof_count;
        let mut limits = Vec::new();
        if limit_weight > 0.0 {
            for j in &model.joints {
                if j.kind == JointKind::Fixed {
                    continue;
                }
                for d in j.qd_start..j.qd_start + j.kind.dof_count() {
                    let (lower, upper) = (model.limit_lower[d], model.limit_upper[d]);
                    // newton: "treat huge ranges as no limit"
                    if upper - lower > 9.9e5 {
                        continue;
                    }
                    limits.push(LimitRow {
                        dof: d,
                        coord: model.dof_to_coord[d],
                        lower,
                        upper,
                    });
                }
            }
        }
        let nres = 3 * pos.len() + 3 * rot.len() + if limit_weight > 0.0 { ndof } else { 0 };
        let jac = pos
            .iter()
            .map(|o| vec![0.0; 3 * o.dofs.len()])
            .chain(rot.iter().map(|o| vec![0.0; 3 * o.dofs.len()]))
            .collect();
        IkSolver {
            pos,
            rot,
            limit_weight,
            limits,
            ndof,
            nres,
            body: vec![Transform::IDENTITY; model.body_count()],
            s: vec![Twist::default(); ndof],
            r: vec![0.0; nres],
            r_prop: vec![0.0; nres],
            jac,
            a: vec![0.0; ndof * ndof],
            g: vec![0.0; ndof],
            delta: vec![0.0; ndof],
            q_prop: vec![0.0; model.coord_count],
        }
    }

    pub fn residual_count(&self) -> usize {
        self.nres
    }

    /// Body transforms of the last FK evaluation (the final proposal).
    pub fn bodies(&self) -> &[Transform] {
        &self.body
    }

    fn residuals(
        &self,
        q: &[f64],
        body: &[Transform],
        tpos: &[Vec3],
        trot: &[Quat],
        r: &mut [f64],
    ) {
        let mut o = 0;
        for (k, obj) in self.pos.iter().enumerate() {
            let e = tpos[k] - body[obj.body].point(obj.offset);
            r[o..o + 3].copy_from_slice(&(e * obj.weight).to_array());
            o += 3;
        }
        for (k, obj) in self.rot.iter().enumerate() {
            let actual = body[obj.body].q;
            let target = trot[k];
            let mut err = actual * target.conj();
            if actual.dot(target) < 0.0 {
                err = -err;
            }
            let v = err.vec();
            let vn = v.norm();
            let aa = if vn > 1e-8 {
                v * (2.0 * vn.atan2(err.w) / vn)
            } else {
                v * 2.0
            };
            r[o..o + 3].copy_from_slice(&(aa * obj.weight).to_array());
            o += 3;
        }
        if self.limit_weight > 0.0 {
            r[o..o + self.ndof].iter_mut().for_each(|x| *x = 0.0);
            for l in &self.limits {
                let x = q[l.coord];
                let viol = (x - l.upper).max(0.0) + (l.lower - x).max(0.0);
                r[o + l.dof] = self.limit_weight * viol;
            }
        }
    }

    /// Fill the sparse Jacobian at (`q`, `self.body`) and accumulate `A = J^T J + lambda I`,
    /// `g = J^T r`.
    fn normal_equations(&mut self, q: &[f64], lambda: f64) {
        let n = self.ndof;
        self.a.iter_mut().for_each(|x| *x = 0.0);
        self.g.iter_mut().for_each(|x| *x = 0.0);
        let mut o = 0;
        for (k, obj) in self.pos.iter().enumerate() {
            let ee = self.body[obj.body].point(obj.offset);
            let jk = &mut self.jac[k];
            let m = obj.dofs.len();
            for (c, &d) in obj.dofs.iter().enumerate() {
                let t = self.s[d];
                let v = (t.v + t.w.cross(ee)) * (-obj.weight);
                jk[c] = v.x;
                jk[m + c] = v.y;
                jk[2 * m + c] = v.z;
            }
            accumulate(
                &mut self.a,
                &mut self.g,
                n,
                &obj.dofs,
                jk,
                &self.r[o..o + 3],
            );
            o += 3;
        }
        let np = self.pos.len();
        for (k, obj) in self.rot.iter().enumerate() {
            let jk = &mut self.jac[np + k];
            let m = obj.dofs.len();
            for (c, &d) in obj.dofs.iter().enumerate() {
                let w = self.s[d].w * obj.weight;
                jk[c] = w.x;
                jk[m + c] = w.y;
                jk[2 * m + c] = w.z;
            }
            accumulate(
                &mut self.a,
                &mut self.g,
                n,
                &obj.dofs,
                jk,
                &self.r[o..o + 3],
            );
            o += 3;
        }
        if self.limit_weight > 0.0 {
            for l in &self.limits {
                let x = q[l.coord];
                let jd = if x >= l.upper {
                    self.limit_weight
                } else if x <= l.lower {
                    -self.limit_weight
                } else {
                    0.0
                };
                self.a[l.dof * n + l.dof] += jd * jd;
                self.g[l.dof] += jd * self.r[o + l.dof];
            }
        }
        for i in 0..n {
            for j in 0..i {
                self.a[i * n + j] = self.a[j * n + i];
            }
            self.a[i * n + i] += lambda;
        }
    }

    /// Run `params.iterations` LM iterations from `q` (in place).
    pub fn solve(
        &mut self,
        model: &KinematicModel,
        q: &mut [f64],
        tpos: &[Vec3],
        trot: &[Quat],
        params: &LmParams,
    ) -> SolveStats {
        let mut stats = SolveStats::default();
        let mut lambda = params.lambda_initial;
        let mut cost = 0.0;
        for it in 0..params.iterations.max(1) {
            if it == 0 {
                model.forward_kinematics(q, &mut self.body);
                let mut r = std::mem::take(&mut self.r);
                self.residuals(q, &self.body, tpos, trot, &mut r);
                self.r = r;
                cost = sum_sq(&self.r);
                stats.cost_initial = cost;
            }
            model.motion_subspace(&self.body, &mut self.s);
            self.normal_equations(q, lambda);
            stats.iterations += 1;
            let ok = cholesky_solve(&mut self.a, &self.g, &mut self.delta, self.ndof);
            if !ok {
                stats.solve_failed = true;
                lambda =
                    (lambda * params.lambda_factor).clamp(params.lambda_min, params.lambda_max);
                continue;
            }
            let pred: f64 = 0.5
                * self
                    .delta
                    .iter()
                    .zip(&self.g)
                    .map(|(d, g)| d * (lambda * d - g))
                    .sum::<f64>();
            model.integrate(q, &self.delta, params.step_size, &mut self.q_prop);
            model.forward_kinematics(&self.q_prop, &mut self.body);
            let mut rp = std::mem::take(&mut self.r_prop);
            self.residuals(&self.q_prop, &self.body, tpos, trot, &mut rp);
            self.r_prop = rp;
            let cost_prop = sum_sq(&self.r_prop);
            let rho = (cost - cost_prop) / (pred + 1e-8);
            if rho >= params.rho_min {
                q.copy_from_slice(&self.q_prop);
                std::mem::swap(&mut self.r, &mut self.r_prop);
                cost = cost_prop;
                lambda /= params.lambda_factor;
                stats.accepted += 1;
            } else {
                lambda =
                    (lambda * params.lambda_factor).clamp(params.lambda_min, params.lambda_max);
            }
        }
        stats.cost_final = cost;
        stats
    }
}

fn sum_sq(r: &[f64]) -> f64 {
    r.iter().map(|x| x * x).sum()
}

/// `A[dofs, dofs] += J^T J` (upper triangle) and `g[dofs] += J^T r` for a 3-row block.
fn accumulate(a: &mut [f64], g: &mut [f64], n: usize, dofs: &[usize], j: &[f64], r: &[f64]) {
    let m = dofs.len();
    for row in 0..3 {
        let jr = &j[row * m..(row + 1) * m];
        for (c, &dc) in dofs.iter().enumerate() {
            let x = jr[c];
            if x == 0.0 {
                continue;
            }
            g[dc] += x * r[row];
            // dofs are ascending, so (dc, dofs[c2 >= c]) is the upper triangle
            for (c2, &dc2) in dofs.iter().enumerate().skip(c) {
                a[dc * n + dc2] += x * jr[c2];
            }
        }
    }
}

/// Solve `A x = -g` for SPD `A` (n x n, row-major; destroyed). Returns false when the
/// factorisation fails.
fn cholesky_solve(a: &mut [f64], g: &[f64], x: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        let ljj = d.sqrt();
        a[j * n + j] = ljj;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / ljj;
        }
    }
    for i in 0..n {
        let mut s = -g[i];
        for k in 0..i {
            s -= a[i * n + k] * x[k];
        }
        x[i] = s / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for k in i + 1..n {
            s -= a[k * n + i] * x[k];
        }
        x[i] = s / a[i * n + i];
    }
    x.iter().all(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solves_spd_system() {
        let n = 4;
        let m = [
            4.0, 1.0, 0.5, 0.0, 1.0, 3.0, 0.2, 0.1, 0.5, 0.2, 2.0, 0.3, 0.0, 0.1, 0.3, 1.5,
        ];
        let g = [1.0, -2.0, 0.5, 3.0];
        let mut a = m.to_vec();
        let mut x = vec![0.0; n];
        assert!(cholesky_solve(&mut a, &g, &mut x, n));
        for i in 0..n {
            let ax: f64 = (0..n).map(|k| m[i * n + k] * x[k]).sum();
            assert!((ax + g[i]).abs() < 1e-12);
        }
        let mut bad = vec![1.0, 2.0, 2.0, 1.0];
        assert!(!cholesky_solve(&mut bad, &[1.0, 1.0], &mut [0.0; 2], 2));
    }
}
