//! Thread-safe handle to a (running) [`ControlLoop`](crate::ControlLoop):
//! event queue, stop flag and a status snapshot published by the control thread.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crossbeam_channel::{Receiver, Sender};
use hd_core::RuntimeHandle;
use parking_lot::Mutex;
use serde_json::{json, Value as Json};

use crate::rt::LatencySummary;

/// Message from a handle to the control thread (drained once per tick).
#[derive(Clone, Debug, PartialEq)]
pub enum LoopCommand {
    /// operator / episode event with payload (task, instruction, operator, outcome)
    Event { name: String, payload: BTreeMap<String, String> },
    /// label the last finished episode
    LabelLast(String),
}

/// Timing statistics published with the status.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TimingSnapshot {
    pub control_hz: f64,
    pub mean_step_ms: f64,
    /// `tick()` duration
    pub step: LatencySummary,
    /// wake-up lateness vs. the absolute deadline (realtime mode only)
    pub wake: LatencySummary,
    pub rt_priority: Option<i32>,
    pub cpus: Vec<usize>,
    pub rt_warnings: Vec<String>,
}

/// Status snapshot, same content as Python `ControlLoop.status()` (+ `timing`).
#[derive(Clone, Debug, PartialEq)]
pub struct StatusSnapshot {
    pub fsm: String,
    /// ACTIVE on the controller's standing reference (`stand` sub-mode)
    pub stand: bool,
    pub actor: String,
    pub intervention: bool,
    pub arbiter_mode: String,
    pub policy_available: bool,
    pub recording: bool,
    pub episode: Option<String>,
    pub episode_ticks: u64,
    pub last_episode: Option<String>,
    pub controller: String,
    pub ticks: u64,
    pub overruns: u64,
    pub max_step_ms: f64,
    pub last_fault: Option<String>,
    pub sources: BTreeMap<String, BTreeMap<String, String>>,
    pub running: bool,
    pub timing: TimingSnapshot,
    /// "embedded" | "process"
    pub guard_mode: String,
    /// guard safety latch (watchdog, remote e-stop, policy lost, ...)
    pub guard_latch: Option<String>,
    /// guard + HAL counters (refreshed ~1 Hz)
    pub guard: BTreeMap<String, f64>,
    /// controller target-step statistics while ACTIVE (`step_stats::StepStats::summary`)
    pub step_stats: BTreeMap<String, f64>,
    /// per source: `active`, `engaged` + `SourceOutput::telemetry` (~1 Hz); merged into
    /// `sources.<name>` of the JSON
    pub source_diag: BTreeMap<String, Json>,
    /// name of the human source the arbiter chose
    pub human_source: Option<String>,
    /// scalar `Controller::telemetry` while ACTIVE (~1 Hz; SONIC: `encoder_mode`, ...)
    pub controller_telemetry: BTreeMap<String, Json>,
    /// robot stream exporter counters (`seq`, `sent`, `dropped`, ...; ~1 Hz; empty = disabled)
    pub robot_stream: BTreeMap<String, f64>,
}

impl Default for StatusSnapshot {
    fn default() -> Self {
        Self {
            fsm: "PASSIVE".into(),
            stand: false,
            actor: "none".into(),
            intervention: false,
            arbiter_mode: "teleop".into(),
            policy_available: false,
            recording: false,
            episode: None,
            episode_ticks: 0,
            last_episode: None,
            controller: String::new(),
            ticks: 0,
            overruns: 0,
            max_step_ms: 0.0,
            last_fault: None,
            sources: BTreeMap::new(),
            running: false,
            timing: TimingSnapshot::default(),
            guard_mode: "embedded".into(),
            guard_latch: None,
            guard: BTreeMap::new(),
            step_stats: BTreeMap::new(),
            source_diag: BTreeMap::new(),
            human_source: None,
            controller_telemetry: BTreeMap::new(),
            robot_stream: BTreeMap::new(),
        }
    }
}

fn summary_json(s: &LatencySummary) -> Json {
    json!({
        "count": s.count, "mean_us": s.mean_us, "p50_us": s.p50_us, "p99_us": s.p99_us,
        "p999_us": s.p999_us, "max_us": s.max_us,
    })
}

impl StatusSnapshot {
    /// JSON object with the Python keys (`fsm`, `actor`, `intervention`,
    /// `arbiter_mode`, `policy_available`, `recording`, `episode`, `episode_ticks`,
    /// `last_episode`, `controller`, `ticks`, `overruns`, `max_step_ms`,
    /// `last_fault`, `sources`) plus `running` and `timing`. `sources.<name>` holds the
    /// source's string `info` plus `active`, `engaged` and its numeric telemetry
    /// (a telemetry key equal to an info key gets a `_code` suffix: `stream_mode` is the
    /// name, `stream_mode_code` the number).
    pub fn to_json(&self) -> Json {
        let t = &self.timing;
        let mut sources: serde_json::Map<String, Json> =
            self.sources.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        for (name, diag) in &self.source_diag {
            let e = sources.entry(name.clone()).or_insert_with(|| json!({}));
            if let (Some(e), Some(d)) = (e.as_object_mut(), diag.as_object()) {
                for (k, v) in d {
                    // a numeric twin of a string info key (`stream_mode`) -> `<key>_code`
                    let k = if e.contains_key(k) { format!("{k}_code") } else { k.clone() };
                    e.insert(k, v.clone());
                }
            }
        }
        json!({
            "fsm": self.fsm,
            "stand": self.stand,
            "actor": self.actor,
            "intervention": self.intervention,
            "arbiter_mode": self.arbiter_mode,
            "policy_available": self.policy_available,
            "recording": self.recording,
            "episode": self.episode,
            "episode_ticks": self.episode_ticks,
            "last_episode": self.last_episode,
            "controller": self.controller,
            "ticks": self.ticks,
            "overruns": self.overruns,
            "max_step_ms": (self.max_step_ms * 100.0).round() / 100.0,
            "last_fault": self.last_fault,
            "sources": sources,
            "human_source": self.human_source,
            "controller_telemetry": self.controller_telemetry,
            "running": self.running,
            "step_stats": self.step_stats,
            "robot_stream": self.robot_stream,
            "guard": {
                "mode": self.guard_mode,
                "latch": self.guard_latch,
                "stats": self.guard,
            },
            "timing": {
                "control_hz": t.control_hz,
                "mean_step_ms": t.mean_step_ms,
                "step": summary_json(&t.step),
                "wake": summary_json(&t.wake),
                "rt_priority": t.rt_priority,
                "cpus": t.cpus,
                "rt_warnings": t.rt_warnings,
            },
        })
    }
}

/// State shared between the loop and its handles.
#[derive(Debug)]
pub(crate) struct Shared {
    pub tx: Sender<LoopCommand>,
    pub stop: AtomicBool,
    pub status: Mutex<StatusSnapshot>,
    pub has_recorder: bool,
    pub episode_root: Mutex<Option<PathBuf>>,
}

impl Shared {
    pub fn new(has_recorder: bool) -> (Arc<Self>, Receiver<LoopCommand>) {
        let (tx, rx) = crossbeam_channel::unbounded();
        let s = Shared {
            tx,
            stop: AtomicBool::new(false),
            status: Mutex::new(StatusSnapshot::default()),
            has_recorder,
            episode_root: Mutex::new(None),
        };
        (Arc::new(s), rx)
    }
}

/// Cloneable, `Send + Sync` handle to a control loop (HTTP server, CLI, PyO3).
#[derive(Clone, Debug)]
pub struct LoopHandle {
    pub(crate) shared: Arc<Shared>,
}

impl LoopHandle {
    /// Queue an event (FSM, episode, DAgger, `reinit_heading`).
    pub fn post(&self, name: &str) {
        self.post_event(name, BTreeMap::new());
    }

    /// Latest status snapshot (updated every tick by the control thread).
    pub fn status(&self) -> StatusSnapshot {
        self.shared.status.lock().clone()
    }

    /// FSM mode name of the last tick.
    pub fn fsm(&self) -> String {
        self.shared.status.lock().fsm.clone()
    }

    /// True while the loop thread is inside `run`.
    pub fn running(&self) -> bool {
        self.shared.status.lock().running
    }

    pub fn stop_requested(&self) -> bool {
        self.shared.stop.load(Ordering::Acquire)
    }

    /// Set the episode root reported by [`RuntimeHandle::episode_root`].
    pub fn set_episode_root(&self, root: Option<PathBuf>) {
        *self.shared.episode_root.lock() = root;
    }
}

impl RuntimeHandle for LoopHandle {
    fn post_event(&self, name: &str, payload: BTreeMap<String, String>) {
        // the receiver lives as long as the loop; a send error only means it is gone
        let _ = self.shared.tx.send(LoopCommand::Event { name: name.to_string(), payload });
    }

    fn status_json(&self) -> String {
        self.status().to_json().to_string()
    }

    /// Queued to the control thread (applied on its next tick). Returns false
    /// when recording is disabled (HTTP 409 in the episode server).
    fn label_last(&self, outcome: &str) -> bool {
        if !self.shared.has_recorder {
            return false;
        }
        self.shared.tx.send(LoopCommand::LabelLast(outcome.to_string())).is_ok()
    }

    fn episode_root(&self) -> Option<PathBuf> {
        self.shared.episode_root.lock().clone()
    }

    fn request_stop(&self) {
        self.shared.stop.store(true, Ordering::Release);
    }
}
