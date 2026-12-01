//! Replay the command stream of a recorded episode as a command source
//! (port of `python/holodeploy/commands/replay.py`).
//!
//! ```yaml
//! sources:
//!   replay:
//!     kind: replay
//!     episode: ~/holodeploy_data/episodes/20260928_101500_pick_123
//!     channel: human        # human | command | policy
//!     start_on: activate    # begin playback when the FSM is activated
//!     loop: false
//! ```
//!
//! Only ACTIVE ticks (`fsm == 4`) are replayed. The episode is loaded when the
//! source is built; `poll` only slices pre-loaded arrays.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use hd_core::config::ValueExt;
use hd_core::{CommandSource, RobotState, SourceOutput, SourceRole};
use hd_io::codec::arrays_to_frame;
use hd_io::recorder::load_episode;
use hd_io::FlatArrays;
use serde_yaml::Value;

pub struct ReplaySource {
    name: String,
    role: SourceRole,
    channels: FlatArrays,
    /// episode row of each replayed tick
    rows: Vec<usize>,
    i: usize,
    looping: bool,
    start_on_activate: bool,
    playing: bool,
}

impl ReplaySource {
    pub fn from_value(name: &str, cfg: &Value) -> Result<Self> {
        let role = match cfg.str_or("role", "human") {
            "human" => SourceRole::Human,
            "policy" => SourceRole::Policy,
            r => bail!("source {name}: role must be human|policy, got {r}"),
        };
        let ep = cfg
            .at("episode")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("source {name}: replay needs `episode`"))?;
        let ep = hd_core::config::expand_str(ep);
        let (_, data) = load_episode(Path::new(&ep)).with_context(|| format!("source {name}: loading {ep}"))?;
        let channel = cfg.at("channel").and_then(Value::as_str).unwrap_or("human");
        let mut prefix = format!("{channel}/");
        if !data.keys().any(|k| k.starts_with(&prefix)) {
            prefix = "command/".into();
        }
        let n_total = data
            .get("t_ns")
            .and_then(|a| a.shape.first().copied())
            .ok_or_else(|| anyhow!("{ep}: episode has no t_ns"))?;
        let rows: Vec<usize> = match data.get("fsm") {
            None => (0..n_total).collect(),
            Some(f) => f.to_f64_vec().iter().enumerate().filter(|(_, &m)| m == 4.0).map(|(i, _)| i).collect(),
        };
        if rows.is_empty() {
            bail!("{ep}: no ACTIVE ticks to replay");
        }
        let channels: FlatArrays = data
            .into_iter()
            .filter_map(|(k, v)| Some((k.strip_prefix(prefix.as_str())?.to_string(), v)))
            .collect();
        let start_on = cfg.at("start_on").and_then(Value::as_str);
        Ok(Self {
            name: name.to_string(),
            role,
            channels,
            rows,
            i: 0,
            looping: cfg.bool_or("loop", false),
            start_on_activate: start_on == Some("activate"),
            playing: start_on.is_none(),
        })
    }

    /// Number of replayable (ACTIVE) ticks.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

impl CommandSource for ReplaySource {
    fn name(&self) -> &str {
        &self.name
    }

    fn role(&self) -> SourceRole {
        self.role
    }

    fn poll(&mut self, _state: Option<&RobotState>, now_ns: i64) -> SourceOutput {
        if !self.playing {
            return SourceOutput::default();
        }
        let n = self.rows.len();
        if self.i >= n {
            if !self.looping {
                return SourceOutput { info: BTreeMap::from([("replay".into(), "done".into())]), ..Default::default() };
            }
            self.i = 0;
        }
        let row = self.rows[self.i];
        let d: FlatArrays =
            self.channels.iter().filter_map(|(k, v)| Some((k.clone(), v.index0(row).ok()?))).collect();
        let mut f = arrays_to_frame(&d, &self.name);
        f.stamp_ns = now_ns;
        self.i += 1;
        let engaged = f.vr_3point.is_some();
        SourceOutput {
            frame: Some(f),
            events: vec![],
            active: true,
            engaged,
            info: BTreeMap::from([("replay".into(), format!("{}/{}", self.i, n))]),
            ..Default::default()
        }
    }

    fn notify_fsm(&mut self, mode: &str) {
        if mode == "ACTIVE" && self.start_on_activate {
            self.playing = true;
            self.i = 0;
        }
    }
}
