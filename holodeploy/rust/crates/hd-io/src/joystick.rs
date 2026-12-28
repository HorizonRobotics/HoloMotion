//! Stick axes -> planner locomotion commands / velocities (port of `teleop/joystick.py`).

use hd_core::LocomotionCommand;
use serde_yaml::Value;

use crate::util::cfg_f64;

/// Integrates yaw from the turn axis and emits planner commands. Movement/facing are
/// in the planner world (zero yaw at activation), like SONIC's `YawAccumulator`.
#[derive(Clone, Debug)]
pub struct LocomotionMapper {
    pub dt: f64,
    pub max_speed: f64,
    pub max_lateral_speed: f64,
    pub yaw_rate: f64,
    pub deadzone: f64,
    pub slow_walk_below: f64,
    pub yaw: f64,
    pub mode_override: Option<i32>,
    pub height: f64,
}

impl Default for LocomotionMapper {
    fn default() -> Self {
        Self::new(0.02, 1.5, 1.2, 0.1, 0.8)
    }
}

impl LocomotionMapper {
    pub fn new(dt: f64, max_speed: f64, yaw_rate: f64, deadzone: f64, slow_walk_below: f64) -> Self {
        Self { dt, max_speed, max_lateral_speed: 0.5, yaw_rate, deadzone, slow_walk_below, yaw: 0.0, mode_override: None, height: -1.0 }
    }

    /// From a `mapper:` mapping (keys `dt, max_speed, max_lateral_speed, yaw_rate, deadzone, slow_walk_below`),
    /// starting from `base` defaults.
    pub fn from_value(cfg: Option<&Value>, base: LocomotionMapper) -> Self {
        let Some(c) = cfg.filter(|c| c.is_mapping()) else { return base };
        let mut mapper = Self::new(
            cfg_f64(c, "dt", base.dt),
            cfg_f64(c, "max_speed", base.max_speed),
            cfg_f64(c, "yaw_rate", base.yaw_rate),
            cfg_f64(c, "deadzone", base.deadzone),
            cfg_f64(c, "slow_walk_below", base.slow_walk_below),
        );
        mapper.max_lateral_speed = cfg_f64(c, "max_lateral_speed", base.max_lateral_speed);
        mapper
    }

    pub fn reset(&mut self) {
        self.yaw = 0.0;
    }

    fn dz(&self, v: f64) -> f64 {
        if v.abs() < self.deadzone {
            0.0
        } else {
            (v - self.deadzone.copysign(v)) / (1.0 - self.deadzone)
        }
    }

    /// One tick: `forward` (+ = forward), `lateral` (+ = right), `turn` (+ = right).
    pub fn update(&mut self, forward: f64, lateral: f64, turn: f64) -> LocomotionCommand {
        let (fwd, lat, trn) = (self.dz(forward), self.dz(lateral), self.dz(turn));
        self.yaw -= trn * self.yaw_rate * self.dt; // stick right = turn right
        let facing = [self.yaw.cos(), self.yaw.sin(), 0.0];
        let mag = fwd.hypot(lat).min(1.0);
        if mag < 1e-3 {
            let mode = self.mode_override.unwrap_or(0);
            return LocomotionCommand {
                mode,
                movement: [0.0; 3],
                facing,
                speed: if mode == 0 { 0.0 } else { -1.0 },
                height: self.height,
            };
        }
        let m = mag.max(1e-6);
        let local = [fwd / m, -lat / m]; // stick right = move right (-y)
        let (c, s) = (self.yaw.cos(), self.yaw.sin());
        let movement = [c * local[0] - s * local[1], s * local[0] + c * local[1], 0.0];
        let speed = mag * self.max_speed;
        let mode = self.mode_override.unwrap_or(if speed < self.slow_walk_below { 1 } else { 2 });
        LocomotionCommand { mode, movement, facing, speed, height: self.height }
    }

    /// `[vx, vy, yaw_rate]` velocity command (float32 precision like Python).
    pub fn velocity(&self, forward: f64, lateral: f64, turn: f64) -> [f64; 3] {
        [
            (self.dz(forward) * self.max_speed) as f32 as f64,
            (-self.dz(lateral) * self.max_lateral_speed) as f32 as f64,
            (-self.dz(turn) * self.yaw_rate) as f32 as f64,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapper() {
        let mut m = LocomotionMapper::default();
        let idle = m.update(0.05, 0.0, 0.0);
        assert_eq!((idle.mode, idle.speed), (0, 0.0));
        let w = m.update(1.0, 0.0, 0.0);
        assert_eq!(w.mode, 2);
        assert!((w.speed - 1.5).abs() < 1e-9 && (w.movement[0] - 1.0).abs() < 1e-9);
        let r = m.update(0.0, 1.0, 0.0);
        assert!(r.movement[1] < -0.99); // right = -y
        m.update(0.0, 0.0, 1.0);
        assert!(m.yaw < 0.0);
    }
}
