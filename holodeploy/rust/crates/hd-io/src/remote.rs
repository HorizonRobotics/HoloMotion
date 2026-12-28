//! Unitree wireless remote -> operator events and locomotion (port of `teleop/remote.py`).
//!
//! The HAL decodes the 40-byte `wireless_remote` blob into `RemoteState`
//! ([`decode_wireless_remote`]); [`RemoteSource`] maps *rising edges* of button combos
//! to events. Default mapping:
//!
//! ```text
//! start  -> standup          A      -> activate
//! L1     -> damp             select -> estop
//! L2+R2  -> estop            R1     -> takeover_toggle (DAgger)
//! F1     -> episode_toggle   Y      -> reinit_heading
//! ```

use std::collections::HashSet;

use anyhow::Result;
use hd_core::{events, CommandFrame, CommandSource, FrameMode, RemoteState, RobotState, SourceOutput, SourceRole};
use serde_yaml::Value;

use crate::joystick::LocomotionMapper;
use crate::util::{cfg_bool, yaml_scalar_string};

/// Bit order of the `keys` field.
pub const BUTTONS: [&str; 16] =
    ["R1", "L1", "start", "select", "R2", "L2", "F1", "F2", "A", "B", "X", "Y", "up", "right", "down", "left"];

/// Default combo -> event bindings (insertion order matters for equal-length combos).
pub const DEFAULT_BINDINGS: [(&str, &str); 8] = [
    ("start", events::STANDUP),
    ("A", events::ACTIVATE),
    ("L1", events::DAMP),
    ("select", events::ESTOP),
    ("L2+R2", events::ESTOP),
    ("R1", events::TAKEOVER_TOGGLE),
    ("F1", events::EPISODE_TOGGLE),
    ("Y", events::REINIT_HEADING),
];

/// Decode Unitree `wireless_remote` (`uint8[40]`); shorter than 24 bytes -> idle.
pub fn decode_wireless_remote(raw: &[u8]) -> RemoteState {
    if raw.len() < 24 {
        return RemoteState::default();
    }
    let keys = u16::from_le_bytes([raw[2], raw[3]]);
    let f = |o: usize| f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as f64;
    let (lx, rx, ry, ly) = (f(4), f(8), f(12), f(20));
    let buttons = BUTTONS.iter().enumerate().filter(|(i, _)| keys & (1 << i) != 0).map(|(_, n)| n.to_string()).collect();
    RemoteState { buttons, lx, ly, rx, ry }
}

/// Encode a `RemoteState` into the 40-byte layout (tests / simulators).
pub fn encode_wireless_remote(r: &RemoteState) -> [u8; 40] {
    let mut b = [0u8; 40];
    let keys: u16 = BUTTONS.iter().enumerate().filter(|(_, n)| r.pressed(n)).map(|(i, _)| 1u16 << i).sum();
    b[2..4].copy_from_slice(&keys.to_le_bytes());
    for (o, v) in [(4, r.lx), (8, r.rx), (12, r.ry), (20, r.ly)] {
        b[o..o + 4].copy_from_slice(&(v as f32).to_le_bytes());
    }
    b
}

/// Rising-edge detection of button combos. Longer combos win over their sub-buttons
/// pressed in the same tick.
#[derive(Clone, Debug)]
pub struct ComboEdges {
    bindings: Vec<(Vec<String>, String)>,
    prev: HashSet<Vec<String>>,
}

impl ComboEdges {
    pub fn new<I, K, V>(bindings: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: Into<String>,
    {
        let mut b: Vec<(Vec<String>, String)> = bindings
            .into_iter()
            .map(|(k, v)| (k.as_ref().split('+').map(str::to_string).collect(), v.into()))
            .collect();
        b.sort_by_key(|(c, _)| std::cmp::Reverse(c.len())); // stable, like Python sorted
        Self { bindings: b, prev: HashSet::new() }
    }

    pub fn update(&mut self, buttons: &[String]) -> Vec<String> {
        let held = |b: &String| buttons.contains(b);
        let now: HashSet<Vec<String>> =
            self.bindings.iter().filter(|(c, _)| c.iter().all(held)).map(|(c, _)| c.clone()).collect();
        let mut out = Vec::new();
        let mut consumed: HashSet<&String> = HashSet::new();
        for (combo, ev) in &self.bindings {
            if now.contains(combo) && !self.prev.contains(combo) && !combo.iter().any(|b| consumed.contains(b)) {
                out.push(ev.clone());
                consumed.extend(combo.iter());
            }
        }
        self.prev = now;
        out
    }
}

/// `kind: remote` command source (keys `bindings`, `locomotion`, `mapper`).
pub struct RemoteSource {
    name: String,
    edges: ComboEdges,
    locomotion: bool,
    mapper: LocomotionMapper,
}

impl RemoteSource {
    pub fn new(name: &str, edges: ComboEdges, locomotion: bool, mapper: LocomotionMapper) -> Self {
        Self { name: name.into(), edges, locomotion, mapper }
    }

    pub fn from_value(name: &str, cfg: &Value) -> Result<Self> {
        let edges = match cfg.get("bindings").and_then(|b| b.as_mapping()).filter(|m| !m.is_empty()) {
            Some(m) => ComboEdges::new(
                m.iter().filter_map(|(k, v)| Some((yaml_scalar_string(k)?, yaml_scalar_string(v)?))),
            ),
            None => ComboEdges::new(DEFAULT_BINDINGS),
        };
        let mapper = LocomotionMapper::from_value(cfg.get("mapper"), LocomotionMapper::default());
        anyhow::ensure!(mapper.max_lateral_speed.is_finite() && mapper.max_lateral_speed >= 0.0, "invalid max_lateral_speed");
        Ok(Self::new(name, edges, cfg_bool(cfg, "locomotion", true), mapper))
    }
}

impl CommandSource for RemoteSource {
    fn name(&self) -> &str {
        &self.name
    }

    fn role(&self) -> SourceRole {
        SourceRole::Human
    }

    fn poll(&mut self, state: Option<&RobotState>, now_ns: i64) -> SourceOutput {
        let Some(state) = state else { return SourceOutput::default() };
        let r = &state.remote;
        let events = self.edges.update(&r.buttons);
        if events.iter().any(|e| e == events::ACTIVATE) {
            self.mapper.reset();
        }
        let frame = self.locomotion.then(|| CommandFrame {
            stamp_ns: now_ns,
            source: self.name.clone(),
            mode: FrameMode::G1,
            locomotion: Some(self.mapper.update(r.ly, r.lx, r.rx)),
            velocity: Some(self.mapper.velocity(r.ly, r.lx, r.rx)),
            ..Default::default()
        });
        let moving = r.ly.abs() + r.lx.abs() + r.rx.abs() > 0.1;
        SourceOutput { frame, events, active: moving, ..Default::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn decode_roundtrip() {
        let r = RemoteState { buttons: b(&["R1", "A", "left"]), lx: 0.5, ly: -0.25, rx: 0.125, ry: 1.0 };
        assert_eq!(decode_wireless_remote(&encode_wireless_remote(&r)), r);
        assert_eq!(decode_wireless_remote(&[0; 10]), RemoteState::default());
    }

    #[test]
    fn combo_edges() {
        let mut e = ComboEdges::new(DEFAULT_BINDINGS);
        assert_eq!(e.update(&b(&["A"])), vec!["activate"]);
        assert!(e.update(&b(&["A"])).is_empty()); // held
        assert_eq!(e.update(&b(&["L2", "R2"])), vec!["estop"]);
        let mut e = ComboEdges::new([("L1", "damp"), ("L1+R1", "estop")]);
        assert_eq!(e.update(&b(&["L1", "R1"])), vec!["estop"]); // combo consumes L1
    }

    #[test]
    fn lateral_profile() {
        let cfg: Value = serde_yaml::from_str(include_str!("../../../../configs/profiles/real_g1_holomotion_v21_operator.yaml")).unwrap();
        let mut s = RemoteSource::from_value("remote", &cfg["sources"]["remote"]).unwrap();
        let mut st = RobotState::at_pose(&[0.0; 29]);
        for (i, x) in [-1.0, 0.0, 1.0].into_iter().enumerate() {
            st.remote.lx = x;
            let v = s.poll(Some(&st), i as i64).frame.unwrap().velocity.unwrap();
            assert_eq!(v, [0.0, (-x * 0.6) as f32 as f64, 0.0]);
        }
        assert_eq!(LocomotionMapper::default().velocity(1.0, 1.0, 1.0), [1.5, -0.5, -1.2_f32 as f64]);
        let invalid: Value = serde_yaml::from_str("mapper: {max_lateral_speed: -0.1}").unwrap();
        assert!(RemoteSource::from_value("remote", &invalid).is_err());
    }

    #[test]
    fn source_from_cfg() {
        let cfg: Value = serde_yaml::from_str("kind: remote\nlocomotion: false\nbindings: {B: hold, L2+R2: estop}").unwrap();
        let mut s = RemoteSource::from_value("remote", &cfg).unwrap();
        let mut st = RobotState::at_pose(&[0.0; 3]);
        st.remote.buttons = b(&["B"]);
        let o = s.poll(Some(&st), 1);
        assert_eq!(o.events, vec!["hold"]);
        assert!(o.frame.is_none());
    }
}
