//! Quaternion helpers (wxyz, Hamilton). Numerically mirrors
//! `python/holodeploy/core/math3d.py` so observations match to ~1e-12.

use crate::types::{Quat, Vec3};

#[inline]
pub fn quat_normalize(q: Quat) -> Quat {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-12);
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

#[inline]
pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    let [aw, ax, ay, az] = a;
    let [bw, bx, by, bz] = b;
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]
}

#[inline]
pub fn quat_conj(q: Quat) -> Quat {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Rotate `v` by `q`: `v + w t + u x t`, `t = 2 u x v` (same as the Python port).
#[inline]
pub fn quat_rotate(q: Quat, v: Vec3) -> Vec3 {
    let u = [q[1], q[2], q[3]];
    let w = q[0];
    let c = cross(u, v);
    let t = [2.0 * c[0], 2.0 * c[1], 2.0 * c[2]];
    let ut = cross(u, t);
    [v[0] + w * t[0] + ut[0], v[1] + w * t[1] + ut[1], v[2] + w * t[2] + ut[2]]
}

#[inline]
pub fn quat_rotate_inverse(q: Quat, v: Vec3) -> Vec3 {
    quat_rotate(quat_conj(q), v)
}

/// Rotation matrix (row-major) of a (normalised) quaternion.
pub fn quat_to_matrix(q: Quat) -> [[f64; 3]; 3] {
    let [w, x, y, z] = quat_normalize(q);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// 6-D rotation: first two matrix columns, row-major `[r00, r01, r10, r11, r20, r21]`.
pub fn quat_to_tan_norm(q: Quat) -> [f64; 6] {
    let m = quat_to_matrix(q);
    [m[0][0], m[0][1], m[1][0], m[1][1], m[2][0], m[2][1]]
}

#[inline]
pub fn yaw_from_quat(q: Quat) -> f64 {
    let [w, x, y, z] = q;
    (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z))
}

#[inline]
pub fn quat_from_yaw(yaw: f64) -> Quat {
    [(yaw / 2.0).cos(), 0.0, 0.0, (yaw / 2.0).sin()]
}

/// Yaw-only component of `q`.
#[inline]
pub fn heading_quat(q: Quat) -> Quat {
    quat_from_yaw(yaw_from_quat(q))
}

#[inline]
pub fn heading_quat_inv(q: Quat) -> Quat {
    quat_from_yaw(-yaw_from_quat(q))
}

/// Unit gravity direction in the body frame of `q`.
#[inline]
pub fn gravity_in_body(q: Quat) -> Vec3 {
    quat_rotate_inverse(q, [0.0, 0.0, -1.0])
}

/// Spherical interpolation, shortest path; mirrors the Python `slerp`.
pub fn slerp(q0: Quat, q1: Quat, t: f64) -> Quat {
    let q0 = quat_normalize(q0);
    let mut q1 = quat_normalize(q1);
    let mut dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
    if dot < 0.0 {
        q1 = [-q1[0], -q1[1], -q1[2], -q1[3]];
        dot = -dot;
    }
    if dot > 0.9995 {
        return quat_normalize([
            q0[0] + t * (q1[0] - q0[0]),
            q0[1] + t * (q1[1] - q0[1]),
            q0[2] + t * (q1[2] - q0[2]),
            q0[3] + t * (q1[3] - q0[3]),
        ]);
    }
    let theta = dot.clamp(-1.0, 1.0).acos();
    let s = theta.sin();
    let a = ((1.0 - t) * theta).sin() / s;
    let b = (t * theta).sin() / s;
    [a * q0[0] + b * q1[0], a * q0[1] + b * q1[1], a * q0[2] + b * q1[2], a * q0[3] + b * q1[3]]
}

/// Tilt angle (rad) between body z and world z.
pub fn tilt_angle(q: Quat) -> f64 {
    let g = gravity_in_body(q);
    (-g[2]).clamp(-1.0, 1.0).acos()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotate_and_yaw() {
        let q = quat_from_yaw(std::f64::consts::FRAC_PI_2);
        let v = quat_rotate(q, [1.0, 0.0, 0.0]);
        assert!((v[0]).abs() < 1e-12 && (v[1] - 1.0).abs() < 1e-12);
        assert!((yaw_from_quat(q) - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        let g = gravity_in_body([1.0, 0.0, 0.0, 0.0]);
        assert_eq!(g, [0.0, 0.0, -1.0]);
        // zero quaternion -> (0,0,+1) like the C++ StateLogger padding? (no: our
        // formula gives v); the SONIC history pads gravity explicitly.
        let s = slerp([1.0, 0.0, 0.0, 0.0], q, 0.5);
        assert!((yaw_from_quat(s) - std::f64::consts::FRAC_PI_4).abs() < 1e-9);
        assert!(tilt_angle([1.0, 0.0, 0.0, 0.0]).abs() < 1e-12);
    }
}
