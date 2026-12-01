//! Generic single-network ONNX policy with a declarative observation list
//! (port of `controllers/onnx_tracker.py`).
//!
//! Covers the common IsaacLab / HoloMotion export style: one float input built from
//! concatenated proprioceptive + command terms with optional history, outputting joint
//! position offsets: `q_target = default_q + action_scale * action`.
//!
//! Joint metadata may come from the YAML or from ONNX `metadata_props`
//! (`joint_names`, `default_joint_pos`, `action_scale`, `joint_stiffness`,
//! `joint_damping` as CSV - the HoloMotion export convention). YAML wins.
//!
//! ```yaml
//! kind: onnx_tracker
//! name: my_velocity_policy
//! model: models/velocity/policy.onnx
//! control_hz: 50
//! metadata_from_onnx: true
//! history_layout: term_major      # term_major | time_major
//! observations:
//!   - {term: velocity_command, scale: [2.0, 2.0, 0.25], history: 5}
//!   - {term: base_ang_vel, scale: 0.25, history: 5}
//!   - {term: projected_gravity, history: 5}
//!   - {term: dof_pos, history: 5}             # q - default, policy joint order
//!   - {term: dof_vel, scale: 0.05, history: 5}
//!   - {term: last_action, history: 5}
//!   - {term: ref_dof_pos, frames: [0, 5, 10]} # from CommandFrame.joint_reference
//! ```
//!
//! Terms: `velocity_command`, `base_ang_vel`, `projected_gravity`, `dof_pos`,
//! `dof_pos_abs`, `dof_vel`, `last_action`, `ref_dof_pos`, `ref_dof_pos_rel`,
//! `ref_dof_vel`, `vr_3point`, `constant`.
//!
//! Numerics follow the Python implementation, which works in float32 throughout
//! (robot arrays, state, observation vector, action).

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{anyhow, bail, Result};
use hd_core::config::{as_f64, expand_env, resolve_path, ValueExt};
use hd_core::math::gravity_in_body;
use hd_core::{
    CommandFrame, Controller, ControllerInfo, JointCommand, RobotSpec, RobotState, Telemetry,
};
use hd_infer::{InferOptions, OnnxModel, Providers};
use serde_yaml::Value;

use crate::{common_init, compatible_robots, f32_vec};

/// Observation term kinds.
#[derive(Clone, Debug, PartialEq)]
pub enum TermKind {
    VelocityCommand,
    BaseAngVel,
    ProjectedGravity,
    DofPos,
    DofPosAbs,
    DofVel,
    LastAction,
    RefDofPos,
    RefDofPosRel,
    RefDofVel,
    Vr3Point,
    Constant(Vec<f32>),
}

impl TermKind {
    fn parse(t: &Value) -> Result<Self> {
        let name = t
            .at("term")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("observation entry needs `term`"))?;
        Ok(match name {
            "velocity_command" => Self::VelocityCommand,
            "base_ang_vel" => Self::BaseAngVel,
            "projected_gravity" => Self::ProjectedGravity,
            "dof_pos" => Self::DofPos,
            "dof_pos_abs" => Self::DofPosAbs,
            "dof_vel" => Self::DofVel,
            "last_action" => Self::LastAction,
            "ref_dof_pos" => Self::RefDofPos,
            "ref_dof_pos_rel" => Self::RefDofPosRel,
            "ref_dof_vel" => Self::RefDofVel,
            "vr_3point" => Self::Vr3Point,
            "constant" => {
                let v = t
                    .at("value")
                    .ok_or_else(|| anyhow!("constant term needs `value`"))?;
                let vals = match v.as_sequence() {
                    Some(s) => s
                        .iter()
                        .map(|x| as_f64(x).map(|f| f as f32))
                        .collect::<Option<Vec<_>>>(),
                    None => as_f64(v).map(|f| vec![f as f32]),
                };
                Self::Constant(vals.ok_or_else(|| anyhow!("constant term: non-numeric value"))?)
            }
            other => bail!("unknown observation term '{other}'"),
        })
    }
}

/// One configured observation term plus its history ring.
#[derive(Clone, Debug)]
struct ObsTerm {
    kind: TermKind,
    history: usize,
    frames: Vec<usize>,
    scale: Vec<f32>,
    clip: Option<f64>,
    dim: usize,
    ring: Vec<f32>,
    len: usize,
    head: usize,
    cur: Vec<f32>,
}

impl ObsTerm {
    fn parse(t: &Value) -> Result<Self> {
        let kind = TermKind::parse(t)?;
        let history = t.i64_or("history", 1);
        if history < 1 {
            bail!("observation history must be >= 1");
        }
        let frames = match t.at("frames").and_then(Value::as_sequence) {
            Some(s) => s
                .iter()
                .map(|x| {
                    x.as_u64()
                        .map(|v| v as usize)
                        .ok_or_else(|| anyhow!("frames must be non-negative integers"))
                })
                .collect::<Result<_>>()?,
            None => vec![0],
        };
        let scale = match t.at("scale") {
            None => vec![1.0],
            Some(v) => match v.as_sequence() {
                Some(s) => s
                    .iter()
                    .map(|x| {
                        as_f64(x)
                            .map(|f| f as f32)
                            .ok_or_else(|| anyhow!("scale: non-numeric"))
                    })
                    .collect::<Result<_>>()?,
                None => vec![as_f64(v).ok_or_else(|| anyhow!("scale: non-numeric"))? as f32],
            },
        };
        let clip = t.at("clip").and_then(as_f64).filter(|c| *c != 0.0);
        Ok(Self {
            kind,
            history: history as usize,
            frames,
            scale,
            clip,
            dim: 0,
            ring: vec![],
            len: 0,
            head: 0,
            cur: vec![],
        })
    }

    fn dim_for(&self, n: usize) -> usize {
        match &self.kind {
            TermKind::VelocityCommand | TermKind::BaseAngVel | TermKind::ProjectedGravity => 3,
            TermKind::DofPos | TermKind::DofPosAbs | TermKind::DofVel | TermKind::LastAction => n,
            TermKind::Vr3Point => 21,
            TermKind::RefDofPos | TermKind::RefDofPosRel | TermKind::RefDofVel => {
                n * self.frames.len()
            }
            TermKind::Constant(v) => v.len(),
        }
    }

    fn reset(&mut self, n: usize) -> Result<()> {
        self.dim = self.dim_for(n);
        if self.scale.len() != 1 && self.scale.len() != self.dim {
            bail!(
                "scale has {} values for a {}-D term",
                self.scale.len(),
                self.dim
            );
        }
        self.ring = vec![0.0; self.history * self.dim];
        self.cur = vec![0.0; self.dim];
        self.len = 0;
        self.head = 0;
        Ok(())
    }

    /// Push `self.cur` (IsaacLab style: an empty history is padded with the first sample).
    fn push(&mut self) {
        let d = self.dim;
        if self.len == 0 {
            for h in 0..self.history {
                self.ring[h * d..(h + 1) * d].copy_from_slice(&self.cur);
            }
            self.len = self.history;
            self.head = 0;
        } else {
            self.ring[self.head * d..(self.head + 1) * d].copy_from_slice(&self.cur);
            self.head = (self.head + 1) % self.history;
        }
    }

    /// i-th history entry, oldest first.
    fn entry(&self, i: usize) -> &[f32] {
        let k = (self.head + i) % self.history;
        &self.ring[k * self.dim..(k + 1) * self.dim]
    }
}

fn copy3(out: &mut [f32], v: [f64; 3]) {
    for (o, x) in out.iter_mut().zip(v) {
        *o = x as f32;
    }
}

fn csv(s: &str) -> Result<Vec<f32>> {
    s.replace(' ', "")
        .split(',')
        .filter(|v| !v.is_empty())
        .map(|v| {
            v.parse::<f64>()
                .map(|f| f as f32)
                .map_err(|_| anyhow!("bad CSV value '{v}'"))
        })
        .collect()
}

/// `kind: onnx_tracker` controller.
pub struct OnnxTrackerController {
    name: String,
    robot: RobotSpec,
    cfg: Value,
    model_path: PathBuf,
    providers: Providers,
    control_hz: f64,
    time_major: bool,
    sha: Option<String>,
    metadata_from_onnx: bool,
    action_clip: Option<f64>,
    compatible: Vec<String>,
    model: Option<OnnxModel>,
    terms: Vec<ObsTerm>,
    // joint configuration
    policy_joints: Vec<String>,
    p2r: Vec<usize>,
    default_p: Vec<f32>,
    scale_p: Vec<f32>,
    kp_p: Vec<f32>,
    kd_p: Vec<f32>,
    default_r: Vec<f32>,
    kp_r: Vec<f32>,
    kd_r: Vec<f32>,
    // runtime buffers
    last_action: Vec<f32>,
    obs: Vec<f32>,
    action: Vec<f32>,
    q_p: Vec<f32>,
}

impl OnnxTrackerController {
    pub fn new(robot: &RobotSpec, raw: &Value) -> Result<Self> {
        let name = common_init(robot, raw, "onnx_tracker")?;
        let cfg = expand_env(raw);
        let model = cfg
            .at("model")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("{name}: `model` is required"))?;
        let providers = match cfg.at("providers") {
            Some(Value::String(s)) => Providers::parse(s)?,
            _ => Providers::Cpu,
        };
        let terms: Vec<ObsTerm> = match cfg.at("observations").and_then(Value::as_sequence) {
            Some(s) if !s.is_empty() => s.iter().map(ObsTerm::parse).collect::<Result<_>>()?,
            _ => bail!("{name}: 'observations' must list at least one term"),
        };
        let layout = cfg.str_or("history_layout", "term_major");
        let time_major = match layout {
            "term_major" => false,
            "time_major" => true,
            other => bail!("{name}: history_layout must be term_major | time_major, got '{other}'"),
        };
        let mut s = Self {
            name,
            robot: robot.clone(),
            model_path: resolve_path(model),
            providers,
            control_hz: cfg.f64_or("control_hz", 50.0),
            time_major,
            sha: cfg
                .at("sha256")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(String::from),
            metadata_from_onnx: cfg.bool_or("metadata_from_onnx", true),
            action_clip: cfg.at("action_clip").and_then(as_f64).filter(|c| *c != 0.0),
            compatible: compatible_robots(&cfg),
            cfg,
            model: None,
            terms,
            policy_joints: vec![],
            p2r: vec![],
            default_p: vec![],
            scale_p: vec![],
            kp_p: vec![],
            kd_p: vec![],
            default_r: vec![],
            kp_r: vec![],
            kd_r: vec![],
            last_action: vec![],
            obs: vec![],
            action: vec![],
            q_p: vec![],
        };
        s.configure_joints(&BTreeMap::new())?;
        Ok(s)
    }

    fn configure_joints(&mut self, meta: &BTreeMap<String, String>) -> Result<()> {
        let r = &self.robot;
        let cfg = &self.cfg;
        let names: Vec<String> = match cfg
            .at("joint_names")
            .and_then(Value::as_sequence)
            .filter(|s| !s.is_empty())
        {
            Some(s) => s
                .iter()
                .map(|x| {
                    x.as_str()
                        .map(String::from)
                        .ok_or_else(|| anyhow!("joint_names must be strings"))
                })
                .collect::<Result<_>>()?,
            None => match meta.get("joint_names") {
                Some(m) => m
                    .split(',')
                    .filter(|n| !n.is_empty())
                    .map(String::from)
                    .collect(),
                None => r.joint_names.clone(),
            },
        };
        let p2r = r.indices(&names)?;
        let n = names.len();
        let robot_f32 = |v: &[f64]| -> Vec<f32> { p2r.iter().map(|&i| v[i] as f32).collect() };
        // cfg key > ONNX metadata > default; `exact` = no scalar broadcast (Python reshape(n))
        let pick =
            |key: &str, meta_key: &str, default: Vec<f32>, exact: bool| -> Result<Vec<f32>> {
                let v = if let Some(v) = cfg.at(key) {
                    f32_vec(v, n, key)?
                } else if let Some(m) = meta.get(meta_key) {
                    let v = csv(m)?;
                    match v.len() {
                        1 if !exact => vec![v[0]; n],
                        l if l == n => v,
                        l => bail!("metadata '{meta_key}': expected {n} values, got {l}"),
                    }
                } else {
                    default
                };
                if exact && cfg.at(key).is_some_and(|x| x.as_sequence().is_none()) {
                    bail!("{key}: expected {n} values");
                }
                Ok(v)
            };
        self.default_p = pick(
            "default_q",
            "default_joint_pos",
            robot_f32(&r.stand_q),
            true,
        )?;
        self.scale_p = pick("action_scale", "action_scale", vec![0.25; n], false)?;
        self.kp_p = pick("kp", "joint_stiffness", robot_f32(&r.stand_kp), false)?;
        self.kd_p = pick("kd", "joint_damping", robot_f32(&r.stand_kd), false)?;
        // joints not driven by the policy are held at the robot stand pose
        self.default_r = r.stand_q.iter().map(|&v| v as f32).collect();
        self.kp_r = r.stand_kp.iter().map(|&v| v as f32).collect();
        self.kd_r = r.stand_kd.iter().map(|&v| v as f32).collect();
        for (k, &i) in p2r.iter().enumerate() {
            self.default_r[i] = self.default_p[k];
            self.kp_r[i] = self.kp_p[k];
            self.kd_r[i] = self.kd_p[k];
        }
        self.policy_joints = names;
        self.p2r = p2r;
        Ok(())
    }

    /// Observation vector size for the current joint configuration.
    ///
    /// Term-major: `sum(dim * history)`. Time-major stacks `max(history)` frames of
    /// every term (shorter histories repeat their newest entry), i.e.
    /// `max(history) * sum(dim)`. (The Python load-time check always uses the
    /// term-major formula, so a time-major list with unequal histories passes `load()`
    /// there and fails at the first inference; here it is rejected by `load()`.)
    pub fn obs_dim(&self) -> usize {
        let n = self.policy_joints.len();
        if self.time_major {
            let hmax = self.terms.iter().map(|t| t.history).max().unwrap_or(1);
            hmax * self.terms.iter().map(|t| t.dim_for(n)).sum::<usize>()
        } else {
            self.terms.iter().map(|t| t.dim_for(n) * t.history).sum()
        }
    }

    pub fn policy_joints(&self) -> &[String] {
        &self.policy_joints
    }

    /// Observation fed to the network in the last `step()`.
    pub fn last_obs(&self) -> &[f32] {
        &self.obs
    }

    fn reset_buffers(&mut self) -> Result<()> {
        let n = self.policy_joints.len();
        for t in &mut self.terms {
            t.reset(n)?;
        }
        self.last_action = vec![0.0; n];
        self.action = vec![0.0; n];
        self.q_p = vec![0.0; n];
        self.obs = vec![0.0; self.obs_dim()];
        Ok(())
    }

    fn compute_term(
        &self,
        t: &ObsTerm,
        st: &RobotState,
        f: &CommandFrame,
        out: &mut [f32],
    ) -> Result<()> {
        let n = self.policy_joints.len();
        let q = &self.q_p;
        match &t.kind {
            TermKind::VelocityCommand => {
                let v = f.velocity.unwrap_or([0.0; 3]);
                copy3(out, v);
            }
            TermKind::BaseAngVel => {
                copy3(out, st.base_gyro);
            }
            TermKind::ProjectedGravity => {
                // Python: gravity of the float32 quaternion, in float64, then float32
                let bq = st.base_quat.map(|x| x as f32 as f64);
                copy3(out, gravity_in_body(bq));
            }
            TermKind::DofPos => {
                for k in 0..n {
                    out[k] = q[k] - self.default_p[k];
                }
            }
            TermKind::DofPosAbs => out.copy_from_slice(q),
            TermKind::DofVel => {
                for (k, &i) in self.p2r.iter().enumerate() {
                    out[k] = st.dq[i] as f32;
                }
            }
            TermKind::LastAction => out.copy_from_slice(&self.last_action),
            TermKind::RefDofPos | TermKind::RefDofPosRel | TermKind::RefDofVel => {
                let vel = t.kind == TermKind::RefDofVel;
                let src = if vel {
                    &f.joint_velocity_reference
                } else {
                    &f.joint_reference
                };
                let nr = self.robot.num_joints();
                for (fi, &fr) in t.frames.iter().enumerate() {
                    let o = &mut out[fi * n..(fi + 1) * n];
                    match src {
                        None => {
                            if vel {
                                o.fill(0.0);
                            } else {
                                o.copy_from_slice(q);
                            }
                        }
                        Some(a) => {
                            if a.data.is_empty() || a.data.len() % nr != 0 {
                                bail!("joint reference must be T x {nr}");
                            }
                            let rows = a.data.len() / nr;
                            let row = &a.data[fr.min(rows - 1) * nr..];
                            for (k, &i) in self.p2r.iter().enumerate() {
                                o[k] = row[i] as f32;
                            }
                        }
                    }
                    if t.kind == TermKind::RefDofPosRel {
                        for (x, d) in o.iter_mut().zip(&self.default_p) {
                            *x -= d;
                        }
                    }
                }
            }
            TermKind::Vr3Point => match &f.vr_3point {
                None => out.fill(0.0),
                Some(v) => {
                    for (o, x) in out.iter_mut().zip(v.to_array()) {
                        *o = x as f32;
                    }
                }
            },
            TermKind::Constant(v) => out.copy_from_slice(v),
        }
        for (k, o) in out.iter_mut().enumerate() {
            let s = if t.scale.len() == 1 {
                t.scale[0]
            } else {
                t.scale[k]
            };
            *o *= s;
            if let Some(c) = t.clip {
                *o = (*o as f64).clamp(-c, c) as f32;
            }
        }
        Ok(())
    }
}

impl Controller for OnnxTrackerController {
    fn info(&self) -> ControllerInfo {
        let mut model_files = BTreeMap::new();
        model_files.insert("policy".into(), self.model_path.display().to_string());
        let mut model_sha256 = BTreeMap::new();
        if let Some(s) = &self.sha {
            model_sha256.insert("policy".into(), s.clone());
        }
        let f = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<_>>();
        ControllerInfo {
            name: self.name.clone(),
            capabilities: crate::capabilities::builtin_capabilities(&self.robot, &self.cfg)
                .expect("validated controller config"),
            kind: "onnx_tracker".into(),
            control_hz: self.control_hz,
            default_q: f(&self.default_r),
            kp: f(&self.kp_r),
            kd: f(&self.kd_r),
            model_files,
            model_sha256,
            compatible_robots: self.compatible.clone(),
        }
    }

    fn load(&mut self) -> Result<()> {
        let opts = InferOptions {
            providers: self.providers,
            expected_sha256: self.sha.clone(),
            allow_cpu_fallback: self.cfg.bool_or("allow_cpu_fallback", false),
            ..Default::default()
        };
        let model = OnnxModel::load(&self.model_path, &opts)?;
        let meta = model.metadata();
        if self.metadata_from_onnx && !meta.is_empty() {
            self.configure_joints(&meta)?;
        }
        let dim = self.obs_dim();
        if model.input_dim(0) != dim {
            bail!(
                "{}: model expects {} inputs, observation list produces {dim}",
                self.name,
                model.input_dim(0)
            );
        }
        if model.output_dim(0) != self.policy_joints.len() {
            bail!(
                "{}: model outputs {} actions for {} joints",
                self.name,
                model.output_dim(0),
                self.policy_joints.len()
            );
        }
        self.model = Some(model);
        self.reset_buffers()
    }

    fn reset(&mut self, _state: &RobotState) -> Result<()> {
        if self.model.is_none() {
            self.load()?;
        }
        self.reset_buffers()
    }

    fn step(&mut self, state: &RobotState, frame: &CommandFrame) -> Result<JointCommand> {
        if self.model.is_none() {
            bail!("{}: not loaded", self.name);
        }
        for (k, &i) in self.p2r.iter().enumerate() {
            self.q_p[k] = state.q[i] as f32;
        }
        let mut terms = std::mem::take(&mut self.terms);
        let r = (|| -> Result<()> {
            for t in terms.iter_mut() {
                let mut cur = std::mem::take(&mut t.cur);
                self.compute_term(t, state, frame, &mut cur)?;
                t.cur = cur;
                t.push();
            }
            let mut o = 0;
            if self.time_major {
                let hmax = terms.iter().map(|t| t.history).max().unwrap_or(1);
                for i in 0..hmax {
                    for t in terms.iter() {
                        let e = t.entry(i.min(t.history - 1));
                        self.obs[o..o + e.len()].copy_from_slice(e);
                        o += e.len();
                    }
                }
            } else {
                for t in terms.iter() {
                    for i in 0..t.history {
                        let e = t.entry(i);
                        self.obs[o..o + e.len()].copy_from_slice(e);
                        o += e.len();
                    }
                }
            }
            Ok(())
        })();
        self.terms = terms;
        r?;
        let model = self.model.as_mut().unwrap();
        model.run1_into(&self.obs, &mut self.action)?;
        if !self.action.iter().all(|v| v.is_finite()) {
            bail!("{}: non-finite action", self.name);
        }
        if let Some(c) = self.action_clip {
            for a in self.action.iter_mut() {
                *a = (*a as f64).clamp(-c, c) as f32;
            }
        }
        self.last_action.copy_from_slice(&self.action);
        let mut q = self.default_r.clone();
        for (k, &i) in self.p2r.iter().enumerate() {
            q[i] = self.default_p[k] + self.scale_p[k] * self.action[k];
        }
        let f = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<_>>();
        Ok(JointCommand::new(f(&q), f(&self.kp_r), f(&self.kd_r)))
    }

    fn telemetry(&self) -> BTreeMap<String, Telemetry> {
        let mut t = BTreeMap::new();
        t.insert(
            "action_raw".into(),
            Telemetry::Vec(self.last_action.iter().map(|&x| x as f64).collect()),
        );
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_parsing() {
        assert_eq!(csv("0.1, 0.2,,0.3").unwrap(), vec![0.1, 0.2, 0.3]);
        assert!(csv("a,1").is_err());
    }

    #[test]
    fn term_dims_and_validation() {
        let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let cfg: Value = serde_yaml::from_str(
            "kind: onnx_tracker\nmodel: m.onnx\njoint_names: [left_knee_joint, right_knee_joint]\n\
             observations:\n  - {term: dof_pos, history: 3}\n  - {term: ref_dof_pos, frames: [0, 5]}\n\
             \x20 - {term: constant, value: [1, 2, 3]}\n  - {term: vr_3point}",
        )
        .unwrap();
        let c = OnnxTrackerController::new(&robot, &cfg).unwrap();
        assert_eq!(c.obs_dim(), 2 * 3 + 2 * 2 + 3 + 21);
        assert_eq!(c.p2r, vec![3, 9]);
        let bad: Value =
            serde_yaml::from_str("kind: onnx_tracker\nmodel: m.onnx\nobservations: [{term: foo}]")
                .unwrap();
        assert!(OnnxTrackerController::new(&robot, &bad).is_err());
        let bad: Value =
            serde_yaml::from_str("kind: onnx_tracker\nmodel: m.onnx\nobservations: []").unwrap();
        assert!(OnnxTrackerController::new(&robot, &bad).is_err());
        let bad: Value =
            serde_yaml::from_str("kind: onnx_tracker\nmodel: m.onnx\njoint_names: [nope]\nobservations: [{term: dof_pos}]").unwrap();
        assert!(OnnxTrackerController::new(&robot, &bad).is_err());
    }
}
