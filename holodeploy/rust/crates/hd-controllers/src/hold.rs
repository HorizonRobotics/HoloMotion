//! Model-free controller: PD hold of a fixed pose (or of an incoming joint reference).
//! Port of `controllers/hold.py`.
//!
//! Useful as a smoke-test controller, a harness for new robots and a fallback. It
//! does *not* balance a floating-base robot; use it suspended or in simulation with
//! `sim.fix_base: true`.

use anyhow::{bail, Result};
use hd_core::config::ValueExt;
use hd_core::{CommandFrame, Controller, ControllerInfo, JointCommand, RobotSpec, RobotState};
use serde_yaml::Value;

use crate::{common_init, compatible_robots, f32_vec};

/// `kind: hold` - keys `q`, `kp`, `kd` (default: robot stand pose / gains),
/// `follow_reference` (default true), `control_hz` (default 50).
pub struct HoldController {
    name: String,
    nj: usize,
    capabilities: hd_core::ControllerCapabilities,
    q_hold: Vec<f64>,
    kp: Vec<f64>,
    kd: Vec<f64>,
    follow_reference: bool,
    control_hz: f64,
    compatible: Vec<String>,
}

fn f32s(v: &[f64]) -> Vec<f64> {
    v.iter().map(|&x| x as f32 as f64).collect()
}

impl HoldController {
    pub fn new(robot: &RobotSpec, cfg: &Value) -> Result<Self> {
        let name = common_init(robot, cfg, "hold")?;
        let n = robot.num_joints();
        let get = |key: &str, d: &[f64]| -> Result<Vec<f64>> {
            match cfg.at(key) {
                Some(v) => Ok(f32_vec(v, n, key)?.into_iter().map(f64::from).collect()),
                None => Ok(f32s(d)),
            }
        };
        Ok(Self {
            name,
            nj: n,
            capabilities: crate::capabilities::builtin_capabilities(robot, cfg)?,
            q_hold: get("q", &robot.stand_q)?,
            kp: get("kp", &robot.stand_kp)?,
            kd: get("kd", &robot.stand_kd)?,
            follow_reference: cfg.bool_or("follow_reference", true),
            control_hz: cfg.f64_or("control_hz", 50.0),
            compatible: compatible_robots(cfg),
        })
    }
}

impl Controller for HoldController {
    fn info(&self) -> ControllerInfo {
        ControllerInfo {
            name: self.name.clone(),
            capabilities: self.capabilities.clone(),
            kind: "hold".into(),
            control_hz: self.control_hz,
            default_q: self.q_hold.clone(),
            kp: self.kp.clone(),
            kd: self.kd.clone(),
            compatible_robots: self.compatible.clone(),
            ..Default::default()
        }
    }

    fn load(&mut self) -> Result<()> {
        Ok(())
    }

    fn reset(&mut self, _state: &RobotState) -> Result<()> {
        Ok(())
    }

    fn step(&mut self, _state: &RobotState, frame: &CommandFrame) -> Result<JointCommand> {
        let q = match (&frame.joint_reference, self.follow_reference) {
            (Some(r), true) => {
                if r.rows == 0
                    || r.cols != self.nj
                    || r.rows.checked_mul(r.cols) != Some(r.data.len())
                    || !r.data.iter().all(|x| x.is_finite())
                {
                    bail!(
                        "joint_reference must be T x {}, got {} x {}",
                        self.nj,
                        r.rows,
                        r.cols
                    );
                }
                f32s(&r.data[..self.nj])
            }
            _ => self.q_hold.clone(),
        };
        Ok(JointCommand::new(q, self.kp.clone(), self.kd.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hd_core::Array2;

    #[test]
    fn holds_and_follows() {
        let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let mut c =
            HoldController::new(&robot, &serde_yaml::from_str("kind: hold\nkp: 50").unwrap())
                .unwrap();
        let st = RobotState::at_pose(&robot.stand_q);
        c.reset(&st).unwrap();
        let cmd = c.step(&st, &CommandFrame::default()).unwrap();
        assert_eq!(cmd.q, f32s(&robot.stand_q));
        assert!(cmd.kp.iter().all(|&k| k == 50.0));
        assert_eq!(cmd.kd, f32s(&robot.stand_kd));
        let mut f = CommandFrame::default();
        let mut r = Array2::zeros(2, 29);
        r.row_mut(0)[3] = 0.3;
        f.joint_reference = Some(r);
        assert_eq!(c.step(&st, &f).unwrap().q[3], 0.3f32 as f64);
        let mut c = HoldController::new(
            &robot,
            &serde_yaml::from_str("kind: hold\nfollow_reference: false").unwrap(),
        )
        .unwrap();
        assert_eq!(
            c.step(&st, &f).unwrap().q[3],
            robot.stand_q[3] as f32 as f64
        );
        assert!(HoldController::new(
            &robot,
            &serde_yaml::from_str("kind: hold\nq: [1, 2]").unwrap()
        )
        .is_err());
        assert_eq!(c.info().control_hz, 50.0);
    }
}
