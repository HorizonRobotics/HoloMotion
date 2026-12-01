//! Command arbitration between human teleoperation and a learned policy (DAgger);
//! port of `commands/arbiter.py`.
//!
//! Operating modes:
//! * `teleop`: the operator drives; the recorder produces demonstrations.
//! * `policy`: the learned policy drives; the operator only supervises.
//! * `dagger`: the policy drives until the operator *takes over*; while
//!   intervening the human command drives and is recorded as the label, the
//!   policy keeps running in shadow. Handing back returns control (HG-DAgger).
//!
//! Takeover triggers (`takeover`): `engaged` (operator starts streaming, rising /
//! falling edge), `event` (`takeover` / `handback` / `takeover_toggle`) or `both`.
//!
//! Switches are cross-faded over `blend_s` for continuous channels (VR 3-point
//! poses, joint references, velocities, upper-body positions); discrete channels
//! switch immediately.

use std::collections::BTreeMap;
use std::fmt;

use anyhow::{bail, Result};
use hd_core::config::{as_f64, ValueExt};
use hd_core::math::slerp;
use hd_core::{
    events, CommandFrame, CommandSource, FrameMode, LocomotionCommand, Pose, SourceOutput,
    SourceRole, Vr3Point,
};
use serde_yaml::Value;

/// Who drives the robot this tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Actor {
    #[default]
    None,
    Human,
    Policy,
}

impl Actor {
    /// `none` | `human` | `policy`
    pub fn name(self) -> &'static str {
        match self {
            Actor::None => "none",
            Actor::Human => "human",
            Actor::Policy => "policy",
        }
    }
    /// Recording code: 0 none, 1 human, 2 policy.
    pub fn code(self) -> i8 {
        match self {
            Actor::None => 0,
            Actor::Human => 1,
            Actor::Policy => 2,
        }
    }
}

impl fmt::Display for Actor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Arbiter operating mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArbiterMode {
    Teleop,
    Policy,
    Dagger,
}

impl ArbiterMode {
    pub fn name(self) -> &'static str {
        match self {
            ArbiterMode::Teleop => "teleop",
            ArbiterMode::Policy => "policy",
            ArbiterMode::Dagger => "dagger",
        }
    }
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "teleop" => ArbiterMode::Teleop,
            "policy" => ArbiterMode::Policy,
            "dagger" => ArbiterMode::Dagger,
            other => bail!("arbiter.mode must be teleop|policy|dagger, got {other}"),
        })
    }
}

/// Takeover trigger (`arbiter.takeover`). Unknown strings behave like Python
/// (neither trigger enabled).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Takeover {
    Engaged,
    Event,
    Both,
    Disabled,
}

impl Takeover {
    pub fn parse(s: &str) -> Self {
        match s {
            "engaged" => Takeover::Engaged,
            "event" => Takeover::Event,
            "both" => Takeover::Both,
            _ => Takeover::Disabled,
        }
    }
    fn uses_engaged(self) -> bool {
        matches!(self, Takeover::Engaged | Takeover::Both)
    }
    fn uses_events(self) -> bool {
        matches!(self, Takeover::Event | Takeover::Both)
    }
}

/// Outcome of one arbitration step.
#[derive(Clone, Debug)]
pub struct Decision {
    /// command to execute
    pub frame: CommandFrame,
    pub actor: Actor,
    /// dagger mode, human driving while a policy proposal is available
    pub intervention: bool,
    pub human: Option<CommandFrame>,
    pub policy: Option<CommandFrame>,
    /// all source events of this tick, in source order
    pub events: Vec<String>,
    pub blend_alpha: f64,
    pub policy_available: bool,
    /// `source name -> info` for sources that reported info
    pub info: BTreeMap<String, BTreeMap<String, String>>,
    /// source index of the chosen human frame (None: no human source produced a frame)
    pub human_index: Option<usize>,
}

fn lerp(a: f64, b: f64, w: f64) -> f64 {
    (1.0 - w) * a + w * b
}

fn lerp_vec(a: &[f64], b: &[f64], w: f64) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| lerp(*x, *y, w)).collect()
}

fn lerp_pose(a: &Pose, b: &Pose, w: f64) -> Pose {
    Pose {
        pos: [
            lerp(a.pos[0], b.pos[0], w),
            lerp(a.pos[1], b.pos[1], w),
            lerp(a.pos[2], b.pos[2], w),
        ],
        quat: slerp(a.quat, b.quat, w),
    }
}

/// Blend continuous channels of `a` (w = 0) into `b` (w = 1); discrete channels
/// come from `b`.
pub fn blend_frames(a: &CommandFrame, b: &CommandFrame, w: f64) -> CommandFrame {
    let mut out = b.clone();
    // Typed actions are atomic unless their explicit adapter implements a
    // schema-specific transition. Never interpolate latent or unknown spaces.
    if w >= 1.0 || a.action.is_some() || b.action.is_some() {
        return out;
    }
    if let (Some(va), Some(vb)) = (&a.vr_3point, &b.vr_3point) {
        out.vr_3point = Some(Vr3Point {
            left_wrist: lerp_pose(&va.left_wrist, &vb.left_wrist, w),
            right_wrist: lerp_pose(&va.right_wrist, &vb.right_wrist, w),
            head: lerp_pose(&va.head, &vb.head, w),
        });
    }
    if let (Some(va), Some(vb)) = (a.velocity, b.velocity) {
        out.velocity = Some([
            lerp(va[0], vb[0], w),
            lerp(va[1], vb[1], w),
            lerp(va[2], vb[2], w),
        ]);
    }
    if let (Some(ja), Some(jb)) = (&a.joint_reference, &b.joint_reference) {
        if ja.rows == jb.rows && ja.cols == jb.cols {
            let mut j = jb.clone();
            j.data = lerp_vec(&ja.data, &jb.data, w);
            out.joint_reference = Some(j);
        }
    }
    // Python keeps the SONIC upper-body target in `extras["upper_body_position"]`;
    // hd-core has a dedicated field. Blend both representations.
    if let (Some(ua), Some(ub)) = (&a.upper_body_position, &b.upper_body_position) {
        if ua.len() == ub.len() {
            out.upper_body_position = Some(lerp_vec(ua, ub, w));
        }
    }
    const UBP: &str = "upper_body_position";
    if let (Some(ua), Some(ub)) = (a.extras.get(UBP), b.extras.get(UBP)) {
        if ua.len() == ub.len() {
            out.extras.insert(UBP.into(), lerp_vec(ua, ub, w));
        }
    }
    out
}

/// Arbitration configuration (`arbiter:` section).
#[derive(Clone, Debug)]
pub struct ArbiterConfig {
    pub mode: ArbiterMode,
    pub human_priority: Vec<String>,
    pub policy_source: Option<String>,
    pub takeover: Takeover,
    pub blend_s: f64,
}

impl ArbiterConfig {
    pub fn from_value(cfg: &Value) -> Result<Self> {
        let prio = cfg
            .at("human_priority")
            .and_then(|v| v.as_sequence())
            .map(|s| {
                s.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            mode: ArbiterMode::parse(cfg.str_or("mode", "teleop"))?,
            human_priority: prio,
            policy_source: cfg
                .at("policy_source")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(String::from),
            takeover: Takeover::parse(cfg.str_or("takeover", "both")),
            blend_s: cfg.at("blend_s").and_then(as_f64).unwrap_or(0.5),
        })
    }
}

/// Human/policy command arbiter. Sources are identified by their index in the
/// source list given at construction; `decide` takes their outputs in that order.
#[derive(Clone, Debug)]
pub struct CommandArbiter {
    pub mode: ArbiterMode,
    pub takeover: Takeover,
    pub blend_s: f64,
    pub intervening: bool,
    pub actor: Actor,
    names: Vec<String>,
    /// indices of human sources, in priority order
    human_idx: Vec<usize>,
    policy_idx: Option<usize>,
    policy_name: Option<String>,
    prev_engaged: bool,
    last_out: Option<CommandFrame>,
    blend_from: Option<CommandFrame>,
    blend_t0: i64,
}

impl CommandArbiter {
    /// `sources`: `(name, role)` in source order.
    pub fn new(cfg: &ArbiterConfig, sources: &[(String, SourceRole)]) -> Result<Self> {
        let names: Vec<String> = sources.iter().map(|(n, _)| n.clone()).collect();
        let idx_of = |n: &str| names.iter().position(|x| x == n);
        let mut human_idx: Vec<usize> = (0..sources.len())
            .filter(|&i| sources[i].1 == SourceRole::Human)
            .collect();
        if !cfg.human_priority.is_empty() {
            // listed names first (any role, like Python), then the remaining humans
            let mut ordered: Vec<usize> = cfg
                .human_priority
                .iter()
                .filter_map(|n| idx_of(n))
                .collect();
            ordered.extend(
                human_idx
                    .iter()
                    .copied()
                    .filter(|&i| !cfg.human_priority.contains(&names[i])),
            );
            human_idx = ordered;
        }
        let policy_name = cfg.policy_source.clone().or_else(|| {
            sources
                .iter()
                .find(|(_, r)| *r == SourceRole::Policy)
                .map(|(n, _)| n.clone())
        });
        if cfg.mode != ArbiterMode::Teleop && policy_name.is_none() {
            bail!("arbiter.mode={} needs a policy source", cfg.mode.name());
        }
        let policy_idx = policy_name.as_deref().and_then(idx_of);
        Ok(Self {
            mode: cfg.mode,
            takeover: cfg.takeover,
            blend_s: cfg.blend_s,
            intervening: false,
            actor: Actor::None,
            names,
            human_idx,
            policy_idx,
            policy_name,
            prev_engaged: false,
            last_out: None,
            blend_from: None,
            blend_t0: 0,
        })
    }

    /// Build from the `arbiter:` YAML section and the loop's sources.
    pub fn for_sources(cfg: &Value, sources: &[Box<dyn CommandSource>]) -> Result<Self> {
        let list: Vec<(String, SourceRole)> = sources
            .iter()
            .map(|s| (s.name().to_string(), s.role()))
            .collect();
        Self::new(&ArbiterConfig::from_value(cfg)?, &list)
    }

    /// Source names in the order `decide` expects outputs.
    pub fn source_names(&self) -> &[String] {
        &self.names
    }

    /// Configured policy source name (may not exist among the sources).
    pub fn policy_name(&self) -> Option<&str> {
        self.policy_name.as_deref()
    }

    /// Called when the controller (re)activates.
    pub fn reset(&mut self) {
        self.intervening = false;
        self.actor = Actor::None;
        self.blend_from = None;
        self.last_out = None;
    }

    /// Chosen human frame, its source index, and whether any human source is engaged.
    fn human<'a>(&self, outs: &'a [SourceOutput]) -> (Option<(usize, &'a CommandFrame)>, bool) {
        let mut engaged = false;
        let mut chosen = None;
        for &i in &self.human_idx {
            let Some(o) = outs.get(i) else { continue };
            let Some(f) = &o.frame else { continue };
            engaged |= o.engaged;
            if chosen.is_none() && (o.active || o.engaged) {
                chosen = Some((i, f));
            }
        }
        if chosen.is_none() {
            let frame = |i: usize| outs.get(i).and_then(|o| o.frame.as_ref()).map(|f| (i, f));
            chosen = self.human_idx.iter().find_map(|&i| frame(i));
        }
        (chosen, engaged)
    }

    /// Stand-walk velocity: the first human source in priority order whose frame has a
    /// non-zero `velocity` (e.g. VR sticks before the remote), else the first zero one.
    pub fn human_velocity(&self, outs: &[SourceOutput]) -> Option<hd_core::Vec3> {
        let mut zero = None;
        for v in self.human_idx.iter().filter_map(|&i| outs.get(i)?.frame.as_ref()?.velocity) {
            if v.iter().any(|x| *x != 0.0) {
                return Some(v);
            }
            zero.get_or_insert(v);
        }
        zero
    }

    /// One arbitration step. `outs[i]` is the output of source `i` (missing
    /// entries behave like an empty [`SourceOutput`]).
    pub fn decide(&mut self, outs: &[SourceOutput], now_ns: i64) -> Decision {
        let evs: Vec<String> = outs.iter().flat_map(|o| o.events.iter().cloned()).collect();
        let (human_choice, engaged) = self.human(outs);
        let human_index = human_choice.map(|(i, _)| i);
        let human = human_choice.map(|(_, f)| f);
        let policy = self
            .policy_idx
            .and_then(|i| outs.get(i))
            .filter(|o| o.active)
            .and_then(|o| o.frame.as_ref());
        let policy_ok = policy.is_some();

        // --- intervention state machine (dagger)
        if self.mode == ArbiterMode::Dagger {
            if self.takeover.uses_engaged() && engaged && !self.prev_engaged {
                self.intervening = true;
            }
            if self.takeover.uses_engaged() && !engaged && self.prev_engaged {
                self.intervening = false;
            }
            if self.takeover.uses_events() {
                for e in &evs {
                    match e.as_str() {
                        events::TAKEOVER => self.intervening = true,
                        events::HANDBACK => self.intervening = false,
                        events::TAKEOVER_TOGGLE => self.intervening = !self.intervening,
                        _ => {}
                    }
                }
            }
        }
        self.prev_engaged = engaged;

        let actor = match self.mode {
            ArbiterMode::Teleop => Actor::Human,
            ArbiterMode::Policy => {
                if policy_ok {
                    Actor::Policy
                } else {
                    Actor::None
                }
            }
            ArbiterMode::Dagger => {
                if self.intervening || !policy_ok {
                    Actor::Human
                } else {
                    Actor::Policy
                }
            }
        };
        let target = match actor {
            Actor::Human => human.cloned(),
            Actor::Policy => policy.cloned(),
            Actor::None => None,
        };
        let target = target.unwrap_or_else(|| {
            // safe idle: stand still, keep the last upper-body targets
            let mut t = CommandFrame::idle("arbiter");
            t.mode = FrameMode::G1;
            t.locomotion = Some(LocomotionCommand::default());
            if let Some(vr) = self.last_out.as_ref().and_then(|l| l.vr_3point) {
                t.vr_3point = Some(vr);
                t.mode = FrameMode::Teleop;
            }
            t
        });

        if actor != self.actor && self.blend_s > 0.0 {
            if let Some(last) = self.last_out.take() {
                if last.action.is_some() || target.action.is_some() {
                    self.blend_from = None;
                } else {
                    self.blend_from = Some(last);
                    self.blend_t0 = now_ns;
                }
            }
        }
        self.actor = actor;
        let mut alpha = 1.0;
        let mut out = target;
        if let Some(from) = &self.blend_from {
            alpha = (now_ns - self.blend_t0) as f64 * 1e-9 / self.blend_s;
            if alpha >= 1.0 {
                self.blend_from = None;
                alpha = 1.0;
            } else {
                out = blend_frames(from, &out, alpha);
            }
        }
        self.last_out = Some(out.clone());
        let info = self
            .names
            .iter()
            .zip(outs)
            .filter(|(_, o)| !o.info.is_empty())
            .map(|(n, o)| (n.clone(), o.info.clone()))
            .collect();
        Decision {
            frame: out,
            actor,
            intervention: self.mode == ArbiterMode::Dagger && actor == Actor::Human && policy_ok,
            human: human.cloned(),
            policy: policy.cloned(),
            events: evs,
            blend_alpha: alpha,
            policy_available: policy_ok,
            info,
            human_index,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hd_core::QUAT_IDENTITY;

    fn vr(x: f64) -> Vr3Point {
        let p = Pose {
            pos: [x, 0.0, 0.0],
            quat: QUAT_IDENTITY,
        };
        Vr3Point {
            left_wrist: p,
            right_wrist: p,
            head: p,
        }
    }

    fn out(frame: &CommandFrame, active: bool, engaged: bool, events: &[&str]) -> SourceOutput {
        SourceOutput {
            frame: Some(frame.clone()),
            active,
            engaged,
            events: events.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    /// Port of `python/tests/test_timeline_arbiter.py::test_dagger_takeover_handback_and_blend`.
    #[test]
    fn dagger_takeover_handback_and_blend() {
        let cfg: Value =
            serde_yaml::from_str("{mode: dagger, takeover: both, blend_s: 0.5}").unwrap();
        let srcs = vec![
            ("pico".to_string(), SourceRole::Human),
            ("learner".to_string(), SourceRole::Policy),
        ];
        let mut arb =
            CommandArbiter::new(&ArbiterConfig::from_value(&cfg).unwrap(), &srcs).unwrap();
        let hf = CommandFrame {
            mode: FrameMode::Teleop,
            vr_3point: Some(vr(1.0)),
            locomotion: Some(LocomotionCommand::default()),
            ..Default::default()
        };
        let pf = CommandFrame {
            mode: FrameMode::Teleop,
            vr_3point: Some(vr(0.0)),
            locomotion: Some(LocomotionCommand {
                mode: 2,
                ..Default::default()
            }),
            ..Default::default()
        };
        let pol = out(&pf, true, false, &[]);
        let d = arb.decide(&[out(&hf, false, false, &[]), pol.clone()], 0);
        assert!(d.actor == Actor::Policy && !d.intervention);
        // operator engages VR -> takeover, blended over 0.5 s
        let h = out(&hf, true, true, &[]);
        let d = arb.decide(&[h.clone(), pol.clone()], 250_000_000);
        assert!(d.actor == Actor::Human && d.intervention);
        assert_eq!(d.frame.locomotion.unwrap().mode, 0); // discrete channel switches immediately
        let d = arb.decide(&[h.clone(), pol.clone()], 500_000_000);
        let x = d.frame.vr_3point.unwrap().head.pos[0];
        assert!(0.3 < x && x < 0.7, "{x}");
        let d = arb.decide(&[h.clone(), pol.clone()], 1_000_000_000);
        assert_eq!(d.frame.vr_3point.unwrap().head.pos[0], 1.0);
        // toggle event hands back while still engaged
        let d = arb.decide(
            &[out(&hf, true, true, &["takeover_toggle"]), pol.clone()],
            1_100_000_000,
        );
        assert_eq!(d.actor, Actor::Policy);
        // policy disappears -> human drives, but that is not an intervention
        let d = arb.decide(&[h, SourceOutput::default()], 1_200_000_000);
        assert!(d.actor == Actor::Human && !d.intervention);
    }

    /// Port of `test_blend_frames_endpoints`.
    #[test]
    fn blend_frames_endpoints() {
        let a = CommandFrame {
            vr_3point: Some(vr(0.0)),
            velocity: Some([0.0; 3]),
            ..Default::default()
        };
        let b = CommandFrame {
            vr_3point: Some(vr(2.0)),
            velocity: Some([1.0; 3]),
            ..Default::default()
        };
        let m = blend_frames(&a, &b, 0.5);
        assert!((m.vr_3point.unwrap().head.pos[0] - 1.0).abs() < 1e-12);
        assert_eq!(m.velocity.unwrap(), [0.5; 3]);
        assert_eq!(blend_frames(&a, &b, 1.0), b);
    }

    #[test]
    fn policy_mode_idle_keeps_last_vr_and_priority() {
        let cfg: Value =
            serde_yaml::from_str("{mode: policy, human_priority: [b], blend_s: 0}").unwrap();
        let srcs = vec![
            ("a".to_string(), SourceRole::Human),
            ("b".to_string(), SourceRole::Human),
            ("p".to_string(), SourceRole::Policy),
        ];
        let mut arb =
            CommandArbiter::new(&ArbiterConfig::from_value(&cfg).unwrap(), &srcs).unwrap();
        let pf = CommandFrame {
            vr_3point: Some(vr(0.3)),
            ..Default::default()
        };
        let fa = CommandFrame {
            source: "a".into(),
            ..Default::default()
        };
        let fb = CommandFrame {
            source: "b".into(),
            ..Default::default()
        };
        let d = arb.decide(
            &[
                out(&fa, true, false, &[]),
                out(&fb, false, false, &[]),
                out(&pf, true, false, &[]),
            ],
            0,
        );
        assert_eq!(d.actor, Actor::Policy);
        // b has priority but is inactive -> a (active) is the human frame
        assert_eq!(d.human.unwrap().source, "a");
        let d = arb.decide(
            &[
                SourceOutput::default(),
                out(&fb, false, false, &[]),
                SourceOutput::default(),
            ],
            1,
        );
        assert_eq!(d.actor, Actor::None);
        assert_eq!(d.human.unwrap().source, "b");
        assert_eq!(d.frame.source, "arbiter");
        assert_eq!(d.frame.mode, FrameMode::Teleop);
        assert_eq!(d.frame.vr_3point.unwrap().head.pos[0], 0.3);
        assert!(CommandArbiter::new(
            &ArbiterConfig::from_value(&serde_yaml::from_str("{mode: dagger}").unwrap()).unwrap(),
            &srcs[..2]
        )
        .is_err());
    }

    #[test]
    fn human_velocity_prefers_the_first_moving_source() {
        let cfg: Value = serde_yaml::from_str("{mode: teleop, human_priority: [vr, remote]}").unwrap();
        let srcs = vec![("remote".to_string(), SourceRole::Human), ("vr".to_string(), SourceRole::Human)];
        let arb = CommandArbiter::new(&ArbiterConfig::from_value(&cfg).unwrap(), &srcs).unwrap();
        let f = |v: Option<[f64; 3]>| out(&CommandFrame { velocity: v, ..Default::default() }, false, false, &[]);
        let (remote, vr) = ([0.3, 0.0, 0.0], [0.0, 0.2, 0.0]);
        assert_eq!(arb.human_velocity(&[f(Some(remote)), f(Some(vr))]), Some(vr));
        assert_eq!(arb.human_velocity(&[f(Some(remote)), f(Some([0.0; 3]))]), Some(remote));
        assert_eq!(arb.human_velocity(&[f(Some(remote)), f(None)]), Some(remote));
        assert_eq!(arb.human_velocity(&[f(None), f(Some([0.0; 3]))]), Some([0.0; 3]));
        assert_eq!(arb.human_velocity(&[SourceOutput::default(), f(None)]), None);
    }
}
