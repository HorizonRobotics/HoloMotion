//! Deterministic timeline of events/commands (tests, CI sim checks, demos);
//! port of `commands/scripted.py`.
//!
//! ```yaml
//! sources:
//!   script:
//!     kind: scripted
//!     role: human          # or policy
//!     steps:
//!       - {t: 0.0, events: [standup]}
//!       - {t: 3.5, events: [activate]}
//!       - {t: 5.0, locomotion: {mode: 2, movement: [1, 0, 0]}}
//!       - {t: 9.0, locomotion: {mode: 0}}
//! ```
//!
//! Step keys: `t`, `events`, `locomotion`, `velocity`, `vr_3point` (21 values
//! `[lw, rw, head positions (9), lw, rw, head wxyz (12)]` or `null`),
//! `joint_reference` (T x N list, or `null`), `mode`, `active`.
//! Time is measured from the first `poll`.

use anyhow::{anyhow, bail, Context, Result};
use hd_core::config::{as_bool, as_f64, ValueExt};
use hd_core::{
    Array2, CommandFrame, CommandSource, FrameEvents, FrameMode, LocomotionCommand, RobotState,
    SourceOutput, SourceRole, Vec3, Vr3Point,
};
use serde_yaml::Value;

/// One timeline step. `Some(None)` for `vr_3point`/`joint_reference` clears the channel.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScriptStep {
    pub t: f64,
    pub events: Vec<String>,
    pub locomotion: Option<LocomotionCommand>,
    pub velocity: Option<Vec3>,
    pub vr_3point: Option<Option<Vr3Point>>,
    pub joint_reference: Option<Option<Array2>>,
    pub mode: Option<FrameMode>,
    pub active: Option<bool>,
}

impl ScriptStep {
    /// Step at time `t` emitting `events`.
    pub fn events(t: f64, events: &[&str]) -> Self {
        Self { t, events: events.iter().map(|s| s.to_string()).collect(), ..Default::default() }
    }
}

fn flat_f64(v: &Value, out: &mut Vec<f64>) -> Result<()> {
    match v {
        Value::Sequence(s) => s.iter().try_for_each(|x| flat_f64(x, out)),
        other => {
            out.push(as_f64(other).ok_or_else(|| anyhow!("expected a number, got {other:?}"))?);
            Ok(())
        }
    }
}

fn vec3(v: &Value) -> Result<Vec3> {
    let mut xs = vec![];
    flat_f64(v, &mut xs)?;
    if xs.len() != 3 {
        bail!("expected 3 values, got {}", xs.len());
    }
    Ok([xs[0], xs[1], xs[2]])
}

impl ScriptStep {
    /// Parse one YAML step mapping.
    pub fn from_value(s: &Value) -> Result<Self> {
        let t = s.at("t").and_then(as_f64).ok_or_else(|| anyhow!("scripted step needs `t`"))?;
        let mut st = ScriptStep { t, ..Default::default() };
        if let Some(evs) = s.at("events").and_then(|e| e.as_sequence()) {
            st.events = evs.iter().filter_map(|e| e.as_str().map(String::from)).collect();
        }
        if let Some(lo) = s.at("locomotion") {
            st.locomotion = Some(LocomotionCommand {
                mode: lo.i64_or("mode", 0) as i32,
                movement: lo.at("movement").map(vec3).transpose()?.unwrap_or([0.0; 3]),
                facing: lo.at("facing").map(vec3).transpose()?.unwrap_or([1.0, 0.0, 0.0]),
                speed: lo.f64_or("speed", -1.0),
                height: lo.f64_or("height", -1.0),
            });
        }
        if let Some(v) = s.at("velocity") {
            st.velocity = Some(vec3(v).context("velocity")?);
        }
        if let Some(v) = s.at("vr_3point") {
            st.vr_3point = Some(if v.is_null() {
                None
            } else {
                let mut xs = vec![];
                flat_f64(v, &mut xs)?;
                if xs.len() != 21 {
                    bail!("vr_3point needs 21 values, got {}", xs.len());
                }
                Some(Vr3Point::from_array(&xs))
            });
        }
        if let Some(v) = s.at("joint_reference") {
            st.joint_reference = Some(match v {
                Value::Null => None,
                Value::Sequence(rows) if rows.iter().all(|r| r.is_sequence()) => {
                    let mut data = vec![];
                    flat_f64(v, &mut data)?;
                    let n = rows.len();
                    if n == 0 || data.len() % n != 0 {
                        bail!("joint_reference rows must have equal length");
                    }
                    Some(Array2::new(n, data.len() / n, data))
                }
                _ => {
                    let mut data = vec![];
                    flat_f64(v, &mut data)?;
                    Some(Array2::new(1, data.len(), data))
                }
            });
        }
        if let Some(m) = s.at("mode") {
            let name = m.as_str().ok_or_else(|| anyhow!("mode must be a string"))?;
            st.mode = Some(FrameMode::from_name(name).ok_or_else(|| anyhow!("unknown frame mode '{name}'"))?);
        }
        if let Some(a) = s.at("active") {
            st.active = Some(as_bool(a).ok_or_else(|| anyhow!("active must be a bool"))?);
        }
        Ok(st)
    }
}

/// Scripted command source.
pub struct ScriptedSource {
    name: String,
    role: SourceRole,
    steps: Vec<ScriptStep>,
    t0: Option<i64>,
    i: usize,
    frame: CommandFrame,
    active: bool,
    engaged: bool,
}

impl ScriptedSource {
    /// Steps are sorted by `t` (stable).
    pub fn new(name: &str, role: SourceRole, mut steps: Vec<ScriptStep>) -> Self {
        steps.sort_by(|a, b| a.t.total_cmp(&b.t));
        Self {
            name: name.to_string(),
            role,
            steps,
            t0: None,
            i: 0,
            frame: CommandFrame::idle(name),
            active: false,
            engaged: false,
        }
    }

    /// Build from a `kind: scripted` source config (`role`, `mode`, `steps`).
    pub fn from_value(name: &str, cfg: &Value) -> Result<Self> {
        let role = match cfg.str_or("role", "human") {
            "human" => SourceRole::Human,
            "policy" => SourceRole::Policy,
            r => bail!("source {name}: role must be human|policy, got {r}"),
        };
        let steps = cfg
            .at("steps")
            .and_then(|s| s.as_sequence())
            .map(|s| s.iter().map(ScriptStep::from_value).collect::<Result<Vec<_>>>())
            .transpose()
            .with_context(|| format!("source {name}: steps"))?
            .unwrap_or_default();
        let mut src = Self::new(name, role, steps);
        let mode = cfg.str_or("mode", "g1");
        src.frame.mode =
            FrameMode::from_name(mode).ok_or_else(|| anyhow!("source {name}: unknown mode '{mode}'"))?;
        Ok(src)
    }

    /// All steps consumed.
    pub fn finished(&self) -> bool {
        self.i >= self.steps.len()
    }
}

impl CommandSource for ScriptedSource {
    fn name(&self) -> &str {
        &self.name
    }

    fn role(&self) -> SourceRole {
        self.role
    }

    fn poll(&mut self, _state: Option<&RobotState>, now_ns: i64) -> SourceOutput {
        let t0 = *self.t0.get_or_insert(now_ns);
        let t = (now_ns - t0) as f64 * 1e-9;
        let mut events = vec![];
        while self.i < self.steps.len() && self.steps[self.i].t <= t + 1e-9 {
            let s = &self.steps[self.i];
            self.i += 1;
            events.extend(s.events.iter().cloned());
            if let Some(lo) = s.locomotion {
                self.frame.locomotion = Some(lo);
                self.active = true;
            }
            if let Some(v) = s.velocity {
                self.frame.velocity = Some(v);
            }
            if let Some(vr) = &s.vr_3point {
                self.frame.vr_3point = *vr;
                self.frame.mode = if vr.is_some() { FrameMode::Teleop } else { FrameMode::G1 };
                self.engaged = vr.is_some();
            }
            if let Some(jr) = &s.joint_reference {
                self.frame.joint_reference = jr.clone();
            }
            if let Some(m) = s.mode {
                self.frame.mode = m;
            }
            if let Some(a) = s.active {
                self.active = a;
            }
        }
        let mut f = self.frame.clone();
        f.events = FrameEvents::default();
        f.stamp_ns = now_ns;
        SourceOutput { frame: Some(f), events, active: self.active, engaged: self.engaged, ..Default::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_plays_steps() {
        let cfg: Value = serde_yaml::from_str(
            r#"
kind: scripted
role: policy
steps:
  - {t: 1.0, locomotion: {mode: 2, movement: [1, 0, 0]}, velocity: [0.5, 0, 0]}
  - {t: 0.0, events: [standup]}
  - {t: 2.0, vr_3point: [0,0,0, 1,0,0, 0,0,1, 1,0,0,0, 1,0,0,0, 1,0,0,0], joint_reference: [[1, 2], [3, 4]]}
  - {t: 3.0, vr_3point: null, mode: smpl, active: false}
"#,
        )
        .unwrap();
        let mut s = ScriptedSource::from_value("script", &cfg).unwrap();
        assert_eq!(s.role(), SourceRole::Policy);
        let o = s.poll(None, 100);
        assert_eq!(o.events, vec!["standup"]);
        assert!(!o.active);
        let o = s.poll(None, 100 + 1_000_000_000);
        assert!(o.active);
        assert_eq!(o.frame.as_ref().unwrap().locomotion.unwrap().mode, 2);
        assert_eq!(o.frame.as_ref().unwrap().velocity.unwrap(), [0.5, 0.0, 0.0]);
        let o = s.poll(None, 100 + 2_000_000_000);
        let f = o.frame.unwrap();
        assert!(o.engaged && f.mode == FrameMode::Teleop);
        assert_eq!(f.vr_3point.unwrap().right_wrist.pos, [1.0, 0.0, 0.0]);
        assert_eq!(f.joint_reference.unwrap().row(1), &[3.0, 4.0]);
        let o = s.poll(None, 100 + 3_000_000_000);
        assert!(!o.engaged && !o.active && o.frame.as_ref().unwrap().mode == FrameMode::Smpl);
        assert!(s.finished());
    }
}
