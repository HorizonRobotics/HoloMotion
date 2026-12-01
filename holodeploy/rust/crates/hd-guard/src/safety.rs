//! Controller-independent safety supervisor (port of `runtime/safety.py`).
//!
//! State checks (-> ESTOP): stale proprioception, non-finite values, excessive
//! tilt, joint velocity above `dq_max * dq_limit_scale`. Command filter (always
//! applied before the HAL): finite check, joint-limit clamp, per-tick target step
//! clamp against the last commanded target, gain caps.

use hd_core::config::{as_bool, as_f64};
use hd_core::math::gravity_in_body;
use hd_core::{JointCommand, RobotSpec, RobotState};
use serde_yaml::Value;

/// Result of a state check or a command filter pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SafetyReport {
    pub fault: Option<String>,
    pub warnings: Vec<String>,
    pub clamped_joints: u32,
}

/// Resolved safety parameters. Keys (in `robot.safety`, overridable by
/// `runtime.safety`) and defaults are identical to Python.
#[derive(Clone, Debug, PartialEq)]
pub struct SafetyConfig {
    /// `max_tilt_rad` (1.0)
    pub max_tilt: f64,
    /// `lowstate_timeout_s` (0.1)
    pub state_timeout: f64,
    /// `max_target_step_rad` (default OFF = infinity, decided 2026-09-29 after the sim
    /// data showed the 0.35 clamp acting on 34 % of SONIC ticks). A number enables it
    /// for all joints; a mapping / list per group / joint (see `max_step_spec`).
    pub max_step: f64,
    /// `step_stats_threshold_rad` (0.35): threshold for the "would have clipped"
    /// statistics recorded while the clamp is off (or below its per-joint value)
    pub step_stats_threshold: f64,
    /// `position_limit_margin` (0.0)
    pub position_limit_margin: f64,
    /// `position_limit_scale` (1.0): clamp to `mid +- scale * half_range` of `q_min/q_max`
    /// (HoloMotion `main_node` uses 2.0), then shrink by `position_limit_margin`
    pub position_limit_scale: f64,
    /// `position_limit_scale` given per joint group / joint (same forms as
    /// `max_target_step_rad`); overrides `position_limit_scale` where given.
    pub position_limit_scale_spec: Option<Value>,
    /// `dq_limit_scale` (1.5)
    pub dq_limit_scale: f64,
    /// `max_kp` (500)
    pub max_kp: f64,
    /// `max_kd` (50)
    pub max_kd: f64,
    /// `check_tilt` (true)
    pub check_tilt: bool,
    /// `max_target_step_rad` given per joint group / joint (mapping `{legs, waist,
    /// arms, <joint_name>: rad}` or a list with one value per joint); overrides
    /// `max_step` where given. Resolved per joint by [`SafetySupervisor::new`].
    pub max_step_spec: Option<Value>,
    /// `stand_torque_limit_scale` (None = off): STANDUP / HOLD commands whose PD torque
    /// `kp (q_des - q) - kd dq` would exceed `effort * scale` get kp and kd scaled down
    /// by the same factor (HoloMotion `limitTorqueWithCustomGains`).
    pub stand_torque_limit_scale: Option<f64>,
}

impl SafetyConfig {
    /// `{**robot.safety, **overrides}` then typed lookup with defaults.
    pub fn resolve(robot_safety: &Value, overrides: Option<&Value>) -> Self {
        let get = |k: &str| -> Option<&Value> {
            overrides
                .and_then(|o| o.as_mapping())
                .and_then(|m| m.get(k))
                .or_else(|| robot_safety.as_mapping().and_then(|m| m.get(k)))
        };
        let f = |k: &str, d: f64| get(k).and_then(as_f64).unwrap_or(d);
        let step = get("max_target_step_rad");
        Self {
            max_tilt: f("max_tilt_rad", 1.0),
            state_timeout: f("lowstate_timeout_s", 0.1),
            max_step: step.and_then(as_f64).filter(|x| *x > 0.0).unwrap_or(f64::INFINITY),
            step_stats_threshold: f("step_stats_threshold_rad", 0.35),
            max_step_spec: step.filter(|v| v.is_mapping() || v.is_sequence()).cloned(),
            stand_torque_limit_scale: get("stand_torque_limit_scale").and_then(as_f64).filter(|x| *x > 0.0),
            position_limit_margin: f("position_limit_margin", 0.0),
            position_limit_scale: get("position_limit_scale").and_then(as_f64).filter(|x| *x > 0.0).unwrap_or(1.0),
            position_limit_scale_spec: get("position_limit_scale").filter(|v| v.is_mapping() || v.is_sequence()).cloned(),
            dq_limit_scale: f("dq_limit_scale", 1.5),
            max_kp: f("max_kp", 500.0),
            max_kd: f("max_kd", 50.0),
            check_tilt: get("check_tilt").and_then(as_bool).unwrap_or(true),
        }
    }
}

/// Safety supervisor bound to one robot.
#[derive(Clone, Debug)]
pub struct SafetySupervisor {
    pub cfg: SafetyConfig,
    pub joint_names: Vec<String>,
    pub damping_kd: Vec<f64>,
    pub q_lo: Vec<f64>,
    pub q_hi: Vec<f64>,
    pub dq_limit: Vec<f64>,
    /// per-joint target step clamp (rad / tick)
    pub max_step_joint: Vec<f64>,
    pub effort_limit: Vec<f64>,
    last_q: Option<Vec<f64>>,
}

/// Joint group of a G1-style joint name: `legs` (hip/knee/ankle), `waist`, `arms`.
pub fn joint_group(name: &str) -> &'static str {
    if name.contains("waist") || name.contains("torso") {
        "waist"
    } else if ["hip", "knee", "ankle"].iter().any(|k| name.contains(k)) {
        "legs"
    } else {
        "arms"
    }
}

fn resolve_steps(robot: &RobotSpec, default: f64, spec: Option<&Value>) -> Vec<f64> {
    let n = robot.num_joints();
    let mut out = vec![default; n];
    match spec {
        Some(Value::Sequence(s)) if s.len() == n => {
            for (o, v) in out.iter_mut().zip(s) {
                if let Some(x) = as_f64(v) {
                    *o = x;
                }
            }
        }
        Some(Value::Sequence(s)) => {
            log::error!("max_target_step_rad list has {} values, robot has {n} joints; using {default}", s.len());
        }
        Some(Value::Mapping(m)) => {
            for (i, name) in robot.joint_names.iter().enumerate() {
                let by_name = m.get(name.as_str()).and_then(as_f64);
                let by_group = m.get(joint_group(name)).and_then(as_f64);
                if let Some(x) = by_name.or(by_group) {
                    out[i] = x;
                }
            }
        }
        _ => {}
    }
    out
}

impl SafetySupervisor {
    /// `overrides` is the `runtime.safety` mapping (may be `None`).
    pub fn new(robot: &RobotSpec, overrides: Option<&Value>) -> Self {
        let cfg = SafetyConfig::resolve(&robot.safety, overrides);
        let m = cfg.position_limit_margin;
        let scale: Vec<f64> = resolve_steps(robot, cfg.position_limit_scale, cfg.position_limit_scale_spec.as_ref())
            .into_iter()
            .map(|s| if s > 0.0 { s } else { 1.0 })
            .collect();
        let lim = |sign: f64| -> Vec<f64> {
            robot.q_min.iter().zip(&robot.q_max).zip(&scale)
                .map(|((lo, hi), s)| 0.5 * (lo + hi) + sign * (s * 0.5 * (hi - lo) - m))
                .collect()
        };
        Self {
            joint_names: robot.joint_names.clone(),
            damping_kd: robot.damping_kd.clone(),
            q_lo: lim(-1.0),
            q_hi: lim(1.0),
            dq_limit: robot.dq_max.iter().map(|x| x * cfg.dq_limit_scale).collect(),
            max_step_joint: resolve_steps(robot, cfg.max_step, cfg.max_step_spec.as_ref()),
            effort_limit: robot.effort_limit.clone(),
            cfg,
            last_q: None,
        }
    }

    /// Per-tick step clamp threshold (rad; infinity = off).
    pub fn max_step(&self) -> f64 {
        self.cfg.max_step
    }

    /// Forget the last commanded target (next filter clamps against the measured pose).
    pub fn reset(&mut self) {
        self.last_q = None;
    }

    /// Last commanded target used as the step-clamp reference.
    pub fn last_q(&self) -> Option<&[f64]> {
        self.last_q.as_deref()
    }

    /// Check proprioception. `active` enables the tilt and joint-velocity checks.
    pub fn check_state(&self, st: Option<&RobotState>, now_ns: i64, active: bool) -> SafetyReport {
        let mut rep = SafetyReport::default();
        let Some(st) = st else {
            rep.fault = Some("no robot state".into());
            return rep;
        };
        let age = (now_ns - st.stamp_ns) as f64 * 1e-9;
        if age > self.cfg.state_timeout {
            rep.fault = Some(format!("robot state stale ({:.0} ms)", age * 1e3));
            return rep;
        }
        let fields: [(&str, &[f64]); 4] = [
            ("q", &st.q),
            ("dq", &st.dq),
            ("base_quat_wxyz", &st.base_quat),
            ("base_gyro", &st.base_gyro),
        ];
        for (name, v) in fields {
            if !v.iter().all(|x| x.is_finite()) {
                rep.fault = Some(format!("non-finite {name}"));
                return rep;
            }
        }
        if active && self.cfg.check_tilt {
            let g = gravity_in_body(st.base_quat);
            let tilt = (-g[2]).clamp(-1.0, 1.0).acos();
            if tilt > self.cfg.max_tilt {
                rep.fault = Some(format!(
                    "tilt {:.0} deg > {:.0}",
                    tilt.to_degrees(),
                    self.cfg.max_tilt.to_degrees()
                ));
                return rep;
            }
        }
        if active {
            let n = st.dq.len().min(self.dq_limit.len());
            let over = (0..n).any(|i| st.dq[i].abs() > self.dq_limit[i]);
            if over {
                // argmax of |dq| / limit (first maximum, like numpy)
                let mut j = 0;
                let mut best = f64::NEG_INFINITY;
                for i in 0..n {
                    let r = st.dq[i].abs() / self.dq_limit[i];
                    if r > best {
                        best = r;
                        j = i;
                    }
                }
                rep.fault =
                    Some(format!("joint velocity {}={:.1} rad/s", self.joint_names[j], st.dq[j]));
            }
        }
        rep
    }

    /// Filter a command before it reaches the HAL. Non-finite targets/gains are
    /// replaced by pure damping and reported as a fault.
    pub fn filter_command(&mut self, cmd: &JointCommand, st: &RobotState) -> (JointCommand, SafetyReport) {
        let mut rep = SafetyReport::default();
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        if !(finite(&cmd.q) && finite(&cmd.kp) && finite(&cmd.kd)) {
            rep.fault = Some("non-finite joint command".into());
            return (JointCommand::damping(&self.damping_kd, None), rep);
        }
        let n = self.q_lo.len();
        if [cmd.q.len(), cmd.kp.len(), cmd.kd.len(), st.q.len()].iter().any(|&l| l != n) {
            // Python would raise on the shape mismatch; never forward such a command.
            rep.fault = Some(format!("joint command size mismatch (expected {n} joints)"));
            return (JointCommand::damping(&self.damping_kd, None), rep);
        }
        let mut out = cmd.clone();
        let ref_q: &[f64] = self.last_q.as_deref().unwrap_or(&st.q);
        let mut last = Vec::with_capacity(n);
        let mut clamped = 0u32;
        #[allow(clippy::needless_range_loop)] // parallel arrays
        for i in 0..n {
            let active = cmd.kp[i] > 0.0;
            if active {
                let step = self.max_step_joint[i];
                let lo = self.q_lo[i].max(ref_q[i] - step);
                let hi = self.q_hi[i].min(ref_q[i] + step);
                // numpy clip semantics: minimum(maximum(x, lo), hi)
                let q = cmd.q[i].max(lo).min(hi);
                if (q - cmd.q[i]).abs() > 1e-6 {
                    clamped += 1;
                }
                out.q[i] = q;
                last.push(q);
            } else {
                last.push(st.q[i]);
            }
            out.kp[i] = cmd.kp[i].clamp(0.0, self.cfg.max_kp);
            out.kd[i] = cmd.kd[i].clamp(0.0, self.cfg.max_kd);
        }
        rep.clamped_joints = clamped;
        self.last_q = Some(last);
        (out, rep)
    }
}

impl SafetySupervisor {
    /// Torque limit for guard-generated STANDUP / HOLD commands (see
    /// [`SafetyConfig::stand_torque_limit_scale`]). Returns the number of joints whose
    /// gains were scaled; no-op when the limit is off.
    pub fn limit_stand_torque(&self, cmd: &mut JointCommand, st: &RobotState) -> u32 {
        let Some(scale) = self.cfg.stand_torque_limit_scale else { return 0 };
        let n = cmd.q.len().min(st.q.len()).min(self.effort_limit.len());
        let mut limited = 0;
        for i in 0..n {
            let tau = cmd.kp[i] * (cmd.q[i] - st.q[i]) + cmd.kd[i] * (cmd.dq[i] - st.dq[i]) + cmd.tau_ff[i];
            let max = self.effort_limit[i] * scale;
            if tau.abs() > max && tau.abs() > 1e-6 && max > 0.0 {
                let f = max / tau.abs();
                cmd.kp[i] *= f;
                cmd.kd[i] *= f;
                limited += 1;
            }
        }
        limited
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g1() -> RobotSpec {
        RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap()
    }

    fn state(g: &RobotSpec) -> RobotState {
        let mut s = RobotState::at_pose(&g.stand_q);
        s.base_acc = [0.0; 3];
        s
    }

    #[test]
    fn safety_state_faults() {
        let g = g1();
        let s = SafetySupervisor::new(&g, None);
        assert!(s.check_state(Some(&state(&g)), 0, true).fault.is_none());
        assert!(s.check_state(Some(&state(&g)), 1_000_000_000, true).fault.unwrap().contains("stale"));
        let mut tilted = state(&g);
        tilted.base_quat = [0.5, 0.866, 0.0, 0.0];
        assert!(s.check_state(Some(&tilted), 0, true).fault.unwrap().contains("tilt"));
        assert!(s.check_state(Some(&tilted), 0, false).fault.is_none());
        let mut nan = state(&g);
        nan.q = vec![f64::NAN; 29];
        assert!(s.check_state(Some(&nan), 0, false).fault.unwrap().contains("non-finite"));
        let mut fast = state(&g);
        fast.dq[3] = 100.0;
        let f = s.check_state(Some(&fast), 0, true).fault.unwrap();
        assert_eq!(f, "joint velocity left_knee_joint=100.0 rad/s");
        assert_eq!(s.check_state(None, 0, false).fault.unwrap(), "no robot state");
    }

    #[test]
    fn safety_filter_clamps() {
        let g = g1();
        let ov: Value = serde_yaml::from_str("{max_target_step_rad: 0.35}").unwrap();
        let mut s = SafetySupervisor::new(&g, Some(&ov));
        let st = state(&g);
        let mut q = st.q.clone();
        q[3] += 2.0; // big knee jump
        q[0] = 10.0; // beyond limit
        let (cmd, rep) = s.filter_command(&JointCommand::new(q, vec![50.0; 29], vec![1.0; 29]), &st);
        assert!(rep.clamped_joints >= 2);
        assert!((cmd.q[3] - st.q[3]).abs() <= s.max_step() + 1e-6);
        // default: step clamp OFF, joint limits still clamp
        let mut off = SafetySupervisor::new(&g, None);
        assert!(off.max_step().is_infinite());
        let mut q = st.q.clone();
        q[3] += 2.0;
        q[0] = 10.0;
        let (c, _) = off.filter_command(&JointCommand::new(q.clone(), vec![50.0; 29], vec![1.0; 29]), &st);
        assert_eq!(c.q[3], q[3]);
        assert!(c.q[0] <= g.q_max[0]);
        assert!(cmd.q[0] <= g.q_max[0]);
        let (bad, rep) =
            s.filter_command(&JointCommand::new(vec![f64::NAN; 29], vec![1.0; 29], vec![1.0; 29]), &st);
        assert!(rep.fault.is_some() && bad.kp.iter().all(|&k| k == 0.0));
    }

    #[test]
    fn position_limit_scale_widens_about_the_mid_range() {
        let g = g1();
        let one = SafetySupervisor::new(&g, None);
        let ov: Value = serde_yaml::from_str("{position_limit_scale: 2.0}").unwrap();
        let mut two = SafetySupervisor::new(&g, Some(&ov));
        let ap = 4; // left_ankle_pitch [-0.873, 0.524]
        assert!((one.q_lo[ap] - g.q_min[ap]).abs() < 1e-12 && (one.q_hi[ap] - g.q_max[ap]).abs() < 1e-12);
        let (mid, half) = (0.5 * (g.q_min[ap] + g.q_max[ap]), 0.5 * (g.q_max[ap] - g.q_min[ap]));
        assert!((two.q_lo[ap] - (mid - 2.0 * half)).abs() < 1e-12 && (two.q_hi[ap] - (mid + 2.0 * half)).abs() < 1e-12);
        let st = state(&g);
        let mut q = st.q.clone();
        q[ap] = g.q_max[ap] + 0.3; // policy pushing past the hard limit: kept
        q[0] = 10.0; // still clamped
        let (c, rep) = two.filter_command(&JointCommand::new(q.clone(), vec![50.0; 29], vec![1.0; 29]), &st);
        assert_eq!(c.q[ap], q[ap]);
        assert!(rep.clamped_joints == 1 && c.q[0] <= two.q_hi[0]);
        // per joint: ankle roll 4x, the rest of the legs 2x, arms / waist default 1x
        let ov: Value = serde_yaml::from_str("{position_limit_scale: {legs: 2.0, left_ankle_roll_joint: 4.0}}").unwrap();
        let per = SafetySupervisor::new(&g, Some(&ov));
        let half = |i: usize| 0.5 * (per.q_hi[i] - per.q_lo[i]) / (0.5 * (g.q_max[i] - g.q_min[i]));
        assert!((half(5) - 4.0).abs() < 1e-9 && (half(11) - 2.0).abs() < 1e-9 && (half(4) - 2.0).abs() < 1e-9);
        assert!((half(12) - 1.0).abs() < 1e-9 && (half(20) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn per_group_steps_and_stand_torque_limit() {
        let g = g1();
        let ov: Value = serde_yaml::from_str("{max_target_step_rad: {legs: 0.5, arms: 0.2, left_knee_joint: 0.6}, stand_torque_limit_scale: 1.0}").unwrap();
        let mut s = SafetySupervisor::new(&g, Some(&ov));
        assert_eq!(s.max_step_joint[0], 0.5); // left_hip_pitch: legs
        assert_eq!(s.max_step_joint[3], 0.6); // left_knee: by name
        assert!(s.max_step_joint[12].is_infinite()); // waist: not given -> off
        assert_eq!(s.max_step_joint[20], 0.2); // arm
        let st = state(&g);
        let mut q = st.q.clone();
        q[20] += 1.0;
        q[3] += 1.0;
        let (c, _) = s.filter_command(&JointCommand::new(q.clone(), vec![50.0; 29], vec![1.0; 29]), &st);
        assert!((c.q[20] - st.q[20] - 0.2).abs() < 1e-9 && (c.q[3] - st.q[3] - 0.6).abs() < 1e-9);
        // knee: kp 300 * 1.0 rad = 300 Nm > 139 Nm effort -> gains scaled to 139 Nm
        let mut cmd = JointCommand::new(q, vec![300.0; 29], vec![10.0; 29]);
        let n = s.limit_stand_torque(&mut cmd, &st);
        assert!(n >= 2);
        let tau = cmd.kp[3] * 1.0;
        assert!((tau - g.effort_limit[3]).abs() < 1e-6, "tau {tau}");
        assert!((cmd.kd[3] / cmd.kp[3] - 10.0 / 300.0).abs() < 1e-12, "kp/kd ratio kept");
        assert_eq!(cmd.kp[0], 300.0, "unaffected joint");
        // off by default
        let s0 = SafetySupervisor::new(&g, None);
        let mut c0 = JointCommand::new(st.q.iter().map(|x| x + 1.0).collect(), vec![300.0; 29], vec![10.0; 29]);
        assert_eq!(s0.limit_stand_torque(&mut c0, &st), 0);
        assert!(s0.max_step_joint.iter().all(|x| x.is_infinite()));
    }

    #[test]
    fn overrides_and_gain_caps() {
        let g = g1();
        let ov: Value = serde_yaml::from_str("{max_kp: 100, max_target_step_rad: 0.1}").unwrap();
        let mut s = SafetySupervisor::new(&g, Some(&ov));
        assert_eq!(s.cfg.max_step, 0.1);
        assert_eq!(s.cfg.state_timeout, 0.1); // from robot yaml
        let st = state(&g);
        let (c, _) = s.filter_command(&JointCommand::new(st.q.clone(), vec![300.0; 29], vec![80.0; 29]), &st);
        assert!(c.kp.iter().all(|&k| k == 100.0) && c.kd.iter().all(|&k| k == 50.0));
    }
}
