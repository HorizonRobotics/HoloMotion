//! Small f64 vector / quaternion / rigid-transform algebra (Hamilton quaternions, wxyz
//! storage; `Transform` = newton/warp `wp.transform`: `x' = p + q * x`).

use std::ops::{Add, AddAssign, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Vec3 = Vec3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Vec3 { x, y, z }
    }
    pub fn unit(axis: usize) -> Self {
        let mut v = [0.0; 3];
        v[axis] = 1.0;
        Vec3::new(v[0], v[1], v[2])
    }
    pub fn dot(self, o: Vec3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl AddAssign for Vec3 {
    fn add_assign(&mut self, o: Vec3) {
        *self = *self + o;
    }
}
impl Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f64> for Vec3 {
    type Output = Vec3;
    fn mul(self, s: f64) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Neg for Vec3 {
    type Output = Vec3;
    fn neg(self) -> Vec3 {
        Vec3::new(-self.x, -self.y, -self.z)
    }
}

/// Quaternion `w + xi + yj + zk`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Default for Quat {
    fn default() -> Self {
        Quat::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Quat = Quat {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    pub const fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Quat { w, x, y, z }
    }
    /// From `[x, y, z, w]` (newton / PICO order).
    pub fn from_xyzw(a: [f64; 4]) -> Self {
        Quat::new(a[3], a[0], a[1], a[2])
    }
    pub fn from_axis_angle(axis: Vec3, angle: f64) -> Self {
        let (s, c) = (0.5 * angle).sin_cos();
        Quat::new(c, axis.x * s, axis.y * s, axis.z * s)
    }
    pub fn vec(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }
    pub fn dot(self, o: Quat) -> f64 {
        self.w * o.w + self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn conj(self) -> Quat {
        Quat::new(self.w, -self.x, -self.y, -self.z)
    }
    /// Normalised, with the warp kernels' `max(norm, 1e-8)` guard.
    pub fn normalized(self) -> Quat {
        self.scale(1.0 / self.norm().max(1e-8))
    }
    pub fn scale(self, s: f64) -> Quat {
        Quat::new(self.w * s, self.x * s, self.y * s, self.z * s)
    }
    /// `q * v * q^-1` for a unit quaternion (same algebra as `wp.quat_rotate`).
    pub fn rotate(self, v: Vec3) -> Vec3 {
        let u = self.vec();
        v * (2.0 * self.w * self.w - 1.0) + u.cross(v) * (2.0 * self.w) + u * (2.0 * u.dot(v))
    }
    pub fn to_xyzw(self) -> [f64; 4] {
        [self.x, self.y, self.z, self.w]
    }
    pub fn to_wxyz(self) -> [f64; 4] {
        [self.w, self.x, self.y, self.z]
    }
}

impl Mul for Quat {
    type Output = Quat;
    fn mul(self, b: Quat) -> Quat {
        let a = self;
        Quat::new(
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        )
    }
}

impl Neg for Quat {
    type Output = Quat;
    fn neg(self) -> Quat {
        self.scale(-1.0)
    }
}

impl Add for Quat {
    type Output = Quat;
    fn add(self, o: Quat) -> Quat {
        Quat::new(self.w + o.w, self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

/// Rigid transform `x' = p + q * x`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Transform {
    pub p: Vec3,
    pub q: Quat,
}

impl Transform {
    pub const IDENTITY: Transform = Transform {
        p: Vec3::ZERO,
        q: Quat::IDENTITY,
    };

    pub const fn new(p: Vec3, q: Quat) -> Self {
        Transform { p, q }
    }
    /// From newton's `[px, py, pz, qx, qy, qz, qw]`.
    pub fn from_newton(a: &[f64]) -> Self {
        Transform::new(
            Vec3::new(a[0], a[1], a[2]),
            Quat::new(a[6], a[3], a[4], a[5]),
        )
    }
    pub fn mul(&self, o: &Transform) -> Transform {
        Transform::new(self.p + self.q.rotate(o.p), self.q * o.q)
    }
    pub fn inverse(&self) -> Transform {
        let qi = self.q.conj();
        Transform::new(-qi.rotate(self.p), qi)
    }
    pub fn point(&self, x: Vec3) -> Vec3 {
        self.p + self.q.rotate(x)
    }
}

/// A spatial motion vector in newton's convention: `v` = linear velocity of the point at
/// the world origin, `w` = angular velocity (both in world coordinates).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Twist {
    pub v: Vec3,
    pub w: Vec3,
}

impl Twist {
    /// `transform_twist(X, (v, w))`: rotate into the parent frame, shift the reference
    /// point to the origin.
    pub fn transformed(x: &Transform, v: Vec3, w: Vec3) -> Twist {
        let w = x.q.rotate(w);
        Twist {
            v: x.q.rotate(v) + x.p.cross(w),
            w,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).norm() < 1e-12
    }

    #[test]
    fn rotate_matches_sandwich_product() {
        let q = Quat::new(0.3, -0.5, 0.7, 0.2).normalized();
        let v = Vec3::new(0.4, -1.2, 2.5);
        let s = q * Quat::new(0.0, v.x, v.y, v.z) * q.conj();
        assert!(close(q.rotate(v), s.vec()));
    }

    #[test]
    fn transform_inverse_roundtrip() {
        let t = Transform::new(
            Vec3::new(1.0, -2.0, 0.5),
            Quat::new(0.9, 0.1, -0.3, 0.2).normalized(),
        );
        let x = Vec3::new(0.3, 0.2, -0.7);
        assert!(close(t.inverse().point(t.point(x)), x));
        let i = t.mul(&t.inverse());
        assert!(close(i.p, Vec3::ZERO));
        assert!((i.q.w.abs() - 1.0).abs() < 1e-12);
    }
}
