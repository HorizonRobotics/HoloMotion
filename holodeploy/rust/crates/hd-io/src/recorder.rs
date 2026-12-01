//! Episode recorder (port of `collection/recorder.py`, schema `holodeploy.episode/2`).
//!
//! Layout (`contracts/episode_schema.md`):
//!
//! ```text
//! <root>/<YYYYmmdd_HHMMSS>_<task>_<nnn>/
//!     meta.json               robot / controller / model hashes / task / outcome
//!     ticks_000000.npz ...    control-rate chunks, dense arrays keyed "group/field"
//!     events.jsonl            episode_start/stop, fsm, operator, intervention_*
//! ```
//!
//! Recording never blocks the control thread: [`EpisodeRecorder::record`] appends to
//! an in-memory chunk; full chunks, events and meta updates are written by a writer
//! thread. Tick keys and dtypes are exactly those of Python `ControlLoop._record`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use crossbeam_channel::{unbounded, Sender};
use hd_core::{EpisodeSink, EpisodeStart, JointCommand, Telemetry, TickRecord};
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;

use crate::codec::{frame_to_arrays, state_to_arrays};
use crate::ndarray::{FlatArrays, NdArray};
use crate::npz::{read_npz, write_npz};
use crate::util::{cfg_f64, cfg_string, hostname, local_strftime, unix_ns, unix_s};

/// Schema identifier stored in `meta.json`.
pub const SCHEMA_VERSION: &str = "holodeploy.episode/2";

/// `meta.json` (field order identical to Python `EpisodeMeta`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EpisodeMeta {
    pub episode_id: String,
    pub task: String,
    pub instruction: String,
    pub operator: String,
    pub mode: String,
    pub robot: String,
    pub controller: Json,
    pub profile: String,
    pub control_hz: f64,
    pub start_time_unix: f64,
    pub end_time_unix: Option<f64>,
    pub outcome: Option<String>,
    pub num_ticks: u64,
    pub num_interventions: u64,
    pub host: String,
    pub git_commit: String,
    pub schema: String,
    pub notes: Json,
}

/// Metadata shared by every episode (Python `base_meta`).
#[derive(Clone, Debug, Default)]
pub struct BaseMeta {
    pub task: String,
    pub instruction: String,
    pub operator: String,
    pub robot: String,
    pub profile: String,
    /// `{name, kind, model_files, model_sha256}`
    pub controller: Json,
}

/// Recorder construction parameters.
#[derive(Clone, Debug)]
pub struct RecorderConfig {
    pub root: PathBuf,
    pub control_hz: f64,
    pub chunk_s: f64,
    pub base: BaseMeta,
    /// `preroll_s` (0): ticks of the last `preroll_s` seconds before an episode start are
    /// kept in a ring buffer and prepended to the episode (`meta.notes.preroll_ticks`)
    pub preroll_s: f64,
}

impl RecorderConfig {
    /// From the profile's `recording:` mapping (`root`, `chunk_s`, `task`, `instruction`,
    /// `operator`). `control_hz`, robot, profile and controller info come from the app.
    pub fn from_value(rec: &serde_yaml::Value, control_hz: f64) -> Self {
        let root = cfg_string(rec, "root", "~/holodeploy_data/episodes");
        Self {
            root: PathBuf::from(hd_core::config::expand_str(&root)),
            control_hz,
            chunk_s: cfg_f64(rec, "chunk_s", 10.0),
            preroll_s: cfg_f64(rec, "preroll_s", 0.0).max(0.0),
            base: BaseMeta {
                task: cfg_string(rec, "task", ""),
                instruction: cfg_string(rec, "instruction", ""),
                operator: cfg_string(rec, "operator", ""),
                ..Default::default()
            },
        }
    }

    /// Fill controller info (`meta.controller`).
    pub fn with_controller(mut self, info: &hd_core::ControllerInfo) -> Self {
        self.base.controller = serde_json::json!({
            "name": info.name,
            "kind": info.kind,
            "model_files": info.model_files,
            "model_sha256": info.model_sha256,
        });
        self
    }
}

// ------------------------------------------------------------------ tick flattening
fn insert_group(out: &mut FlatArrays, prefix: &str, d: FlatArrays) {
    for (k, v) in d {
        out.insert(format!("{prefix}/{k}"), v);
    }
}

fn telemetry_array(t: &Telemetry) -> NdArray {
    match t {
        Telemetry::F64(x) => NdArray::from_f64(&[], &[*x]),
        Telemetry::I64(x) => NdArray::from_i64(&[], &[*x]),
        Telemetry::Vec(v) => NdArray::vec_f32(v),
        Telemetry::Str(s) => NdArray::from_strings(&[], std::slice::from_ref(s)),
    }
}

/// Flatten one tick exactly like Python `ControlLoop._record` + `_flatten`.
pub fn tick_to_flat(t: &TickRecord) -> FlatArrays {
    let mut out = FlatArrays::new();
    out.insert("t_ns".into(), NdArray::from_i64(&[], &[t.t_ns]));
    out.insert("wall_ns".into(), NdArray::from_i64(&[], &[t.wall_ns]));
    out.insert("fsm".into(), NdArray::from_i8(&[], &[t.fsm]));
    insert_group(&mut out, "state", state_to_arrays(&t.state));
    insert_group(&mut out, "command", frame_to_arrays(&t.command, true));
    out.insert("arbiter/actor".into(), NdArray::from_i8(&[], &[t.actor]));
    out.insert(
        "arbiter/intervention".into(),
        NdArray::from_bool(&[], &[t.intervention]),
    );
    out.insert(
        "arbiter/blend_alpha".into(),
        NdArray::f32_from_f64(&[], &[t.blend_alpha]),
    );
    out.insert(
        "arbiter/policy_available".into(),
        NdArray::from_bool(&[], &[t.policy_available]),
    );
    let n = t.state.q.len();
    let zeros = JointCommand::zero_torque(n);
    let cmd = t.joint_cmd.as_ref().unwrap_or(&zeros);
    out.insert("joint_cmd/q".into(), NdArray::vec_f32(&cmd.q));
    out.insert("joint_cmd/kp".into(), NdArray::vec_f32(&cmd.kp));
    out.insert("joint_cmd/kd".into(), NdArray::vec_f32(&cmd.kd));
    out.insert(
        "joint_cmd/valid".into(),
        NdArray::from_bool(&[], &[t.joint_cmd.is_some()]),
    );
    out.insert(
        "joint_cmd/clamped".into(),
        NdArray::from_i16(&[], &[t.clamped_joints.min(i16::MAX as u32) as i16]),
    );
    if let Some(h) = &t.human {
        insert_group(&mut out, "human", frame_to_arrays(h, true));
    }
    if let Some(p) = &t.policy {
        insert_group(&mut out, "policy", frame_to_arrays(p, true));
    }
    for (k, v) in &t.controller {
        out.insert(format!("controller/{k}"), telemetry_array(v));
    }
    // locomotion command of `command` (what `Controller::step` got when `loco/sent`)
    let lo = t.command.locomotion;
    let l = lo.unwrap_or_default();
    out.insert(
        "loco/sent".into(),
        NdArray::from_bool(&[], &[t.controller_stepped]),
    );
    out.insert(
        "loco/valid".into(),
        NdArray::from_bool(&[], &[lo.is_some()]),
    );
    out.insert("loco/mode".into(), NdArray::from_i32(&[], &[l.mode]));
    out.insert("loco/movement".into(), NdArray::vec_f32(&l.movement));
    out.insert("loco/facing".into(), NdArray::vec_f32(&l.facing));
    out.insert("loco/speed".into(), NdArray::f32_from_f64(&[], &[l.speed]));
    out.insert(
        "loco/height".into(),
        NdArray::f32_from_f64(&[], &[l.height]),
    );
    if let Some(h) = &t.human_source {
        let index = h.index.min(i8::MAX as usize) as i8;
        out.insert("human_source/index".into(), NdArray::from_i8(&[], &[index]));
        out.insert(
            "human_source/active".into(),
            NdArray::from_bool(&[], &[h.active]),
        );
        out.insert(
            "human_source/engaged".into(),
            NdArray::from_bool(&[], &[h.engaged]),
        );
        for (k, v) in &h.telemetry {
            out.insert(format!("human_source/{k}"), telemetry_array(v));
        }
    }
    out
}

/// `meta.notes.legend`: names of the integer codes recorded per tick.
pub fn code_legend(_controller_kind: &str) -> Json {
    serde_json::json!({
        "fsm": {"0": "PASSIVE", "1": "DAMPING", "2": "STANDUP", "3": "HOLD", "4": "ACTIVE", "5": "ESTOP"},
        "arbiter/actor": {"0": "none", "1": "human", "2": "policy"},
    })
}

// ------------------------------------------------------------------ episode buffer
struct Episode {
    dir: PathBuf,
    meta: EpisodeMeta,
    chunk_ticks: usize,
    buf: BTreeMap<String, Vec<NdArray>>,
    buf_n: usize,
    chunk_i: usize,
    prev_intervention: bool,
}

impl Episode {
    fn add(&mut self, flat: FlatArrays) -> Option<FlatArrays> {
        let n = self.buf_n;
        for (k, v) in flat {
            let lst = self
                .buf
                .entry(k)
                .or_insert_with(|| vec![v.missing_like(); n]); // late key: backfill
            lst.push(v);
        }
        for lst in self.buf.values_mut() {
            if lst.len() < n + 1 {
                // key missing this tick
                let fill = lst.last().map(NdArray::missing_like);
                lst.extend(fill);
            }
        }
        self.buf_n += 1;
        self.meta.num_ticks += 1;
        (self.buf_n >= self.chunk_ticks)
            .then(|| self.take_chunk())
            .flatten()
    }

    fn take_chunk(&mut self) -> Option<FlatArrays> {
        if self.buf_n == 0 {
            return None;
        }
        let mut chunk = FlatArrays::new();
        for (k, lst) in std::mem::take(&mut self.buf) {
            let action = k
                .rsplit('/')
                .next()
                .is_some_and(|s| s.starts_with("action_"));
            if action
                && matches!(
                    k.rsplit('/').next(),
                    Some("action_payload" | "action_velocities" | "action_root")
                )
            {
                let lengths: Vec<i64> = lst.iter().map(|a| a.len() as i64).collect();
                chunk.insert(
                    format!("{k}_length"),
                    NdArray::from_i64(&[lst.len(), 1], &lengths),
                );
            }
            let flatten_action = action
                && matches!(
                    k.rsplit('/').next(),
                    Some(
                        "action_spec"
                            | "action_context"
                            | "action_payload"
                            | "action_velocities"
                            | "action_root"
                    )
                );
            let stacked = if flatten_action {
                Err(anyhow::anyhow!("flatten typed action"))
            } else {
                NdArray::stack(&lst)
            };
            let a = stacked.unwrap_or_else(|_| {
                let m = lst.iter().map(NdArray::len).max().unwrap_or(0);
                if action {
                    // Never coerce JSON bytes or exact integer timestamps through float.
                    let dtype = lst[0].dtype;
                    assert!(
                        lst.iter().all(|a| a.dtype == dtype),
                        "typed action dtype changed"
                    );
                    let stride = m * dtype.itemsize();
                    let mut pad = vec![0u8; lst.len() * stride];
                    for (i, a) in lst.iter().enumerate() {
                        pad[i * stride..i * stride + a.data.len()].copy_from_slice(&a.data);
                    }
                    NdArray::from_raw(dtype, vec![lst.len(), m], pad).expect("padded action array")
                } else {
                    let mut pad = vec![f32::NAN; lst.len() * m];
                    for (i, a) in lst.iter().enumerate() {
                        for (j, x) in a.to_f64_vec().into_iter().enumerate() {
                            pad[i * m + j] = x as f32;
                        }
                    }
                    NdArray::from_f32(&[lst.len(), m], &pad)
                }
            });
            chunk.insert(k, a);
        }
        self.buf_n = 0;
        Some(chunk)
    }
}

fn event_line(kind: &str, data: &[(String, Json)]) -> String {
    let mut s = format!(
        "{{\"t_unix\": {}, \"kind\": {}",
        Json::from(unix_s()),
        Json::from(kind)
    );
    for (k, v) in data {
        s.push_str(&format!(", {}: {}", Json::from(k.as_str()), v));
    }
    s.push_str("}\n");
    s
}

fn write_meta(dir: &Path, meta: &EpisodeMeta) -> Result<()> {
    let tmp = dir.join("meta.json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(meta)?)?;
    std::fs::rename(&tmp, dir.join("meta.json"))?;
    Ok(())
}

enum WriterMsg {
    Chunk {
        dir: PathBuf,
        index: usize,
        chunk: Option<FlatArrays>,
        final_meta: Option<EpisodeMeta>,
    },
    Meta {
        dir: PathBuf,
        meta: EpisodeMeta,
    },
    Event {
        dir: PathBuf,
        line: String,
    },
    Barrier(Sender<()>),
    Quit,
}

fn writer_loop(rx: crossbeam_channel::Receiver<WriterMsg>) {
    let mut events: BTreeMap<PathBuf, File> = BTreeMap::new();
    while let Ok(msg) = rx.recv() {
        if matches!(msg, WriterMsg::Quit) {
            return;
        }
        let r: Result<()> = (|| {
            match msg {
                WriterMsg::Quit => {}
                WriterMsg::Chunk {
                    dir,
                    index,
                    chunk,
                    final_meta,
                } => {
                    if let Some(c) = chunk {
                        write_npz(&dir.join(format!("ticks_{index:06}.npz")), &c)?;
                    }
                    if let Some(m) = final_meta {
                        write_meta(&dir, &m)?;
                        events.remove(&dir);
                    }
                }
                WriterMsg::Meta { dir, meta } => {
                    std::fs::create_dir_all(&dir)?;
                    write_meta(&dir, &meta)?
                }
                WriterMsg::Event { dir, line } => {
                    let f = match events.entry(dir.clone()) {
                        std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::btree_map::Entry::Vacant(e) => e.insert(
                            std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(dir.join("events.jsonl"))?,
                        ),
                    };
                    f.write_all(line.as_bytes())?;
                    f.flush()?;
                }
                WriterMsg::Barrier(tx) => {
                    let _ = tx.send(());
                }
            }
            Ok(())
        })();
        if let Err(e) = r {
            log::error!("[recorder] write failed: {e:#}");
        }
    }
}

fn git_commit() -> String {
    // Synced robots have no .git: ops/deploy.py exports the verified snapshot commit.
    if let Ok(r) = std::env::var("HD_GIT_REV") {
        return r;
    }
    std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(hd_core::config::repo_root())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// `holodeploy.episode/2` recorder; implements [`EpisodeSink`].
pub struct EpisodeRecorder {
    root: PathBuf,
    control_hz: f64,
    chunk_ticks: usize,
    base: BaseMeta,
    git: String,
    episode: Option<Episode>,
    last_finished: Option<EpisodeMeta>,
    tx: Sender<WriterMsg>,
    writer: Option<JoinHandle<()>>,
    preroll_ticks: usize,
    /// `(wall_ns, flattened tick)` of the last `preroll_ticks` ticks fed while idle
    preroll: std::collections::VecDeque<(i64, FlatArrays)>,
}

impl EpisodeRecorder {
    pub fn new(cfg: RecorderConfig) -> Result<Self> {
        std::fs::create_dir_all(&cfg.root)
            .with_context(|| format!("creating {}", cfg.root.display()))?;
        let (tx, rx) = unbounded();
        let writer = std::thread::Builder::new()
            .name("recorder".into())
            .spawn(move || writer_loop(rx))?;
        Ok(Self {
            chunk_ticks: ((cfg.chunk_s * cfg.control_hz) as usize).max(1),
            root: cfg.root,
            control_hz: cfg.control_hz,
            base: cfg.base,
            git: git_commit(),
            episode: None,
            last_finished: None,
            tx,
            writer: Some(writer),
            preroll_ticks: (cfg.preroll_s * cfg.control_hz).round() as usize,
            preroll: std::collections::VecDeque::new(),
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Meta of the running episode.
    pub fn current_meta(&self) -> Option<&EpisodeMeta> {
        self.episode.as_ref().map(|e| &e.meta)
    }

    pub fn last_finished(&self) -> Option<&EpisodeMeta> {
        self.last_finished.as_ref()
    }

    /// Log an event with JSON-valued payload.
    pub fn log_event_json(&mut self, kind: &str, data: &[(String, Json)]) {
        if let Some(ep) = &self.episode {
            let _ = self.tx.send(WriterMsg::Event {
                dir: ep.dir.clone(),
                line: event_line(kind, data),
            });
        }
    }

    /// Wait until everything queued so far has been written.
    pub fn flush(&self, timeout: Duration) -> bool {
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.tx.send(WriterMsg::Barrier(tx)).is_ok() && rx.recv_timeout(timeout).is_ok()
    }

    fn start_impl(&mut self, meta: EpisodeStart) -> Result<String> {
        if let Some(ep) = &self.episode {
            return Ok(ep.meta.episode_id.clone());
        }
        let now = unix_s();
        // pre-roll: only ticks of the last `preroll_s` (the loop may not have fed us)
        let oldest =
            unix_ns() - (self.preroll_ticks as f64 / self.control_hz * 1e9) as i64 - 50_000_000;
        self.preroll.retain(|(w, _)| *w >= oldest);
        let task_raw = meta
            .task
            .clone()
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| self.base.task.clone());
        let task = if task_raw.is_empty() {
            "episode".to_string()
        } else {
            task_raw.replace(' ', "_")
        };
        let eid = format!(
            "{}_{}_{:03}",
            local_strftime("%Y%m%d_%H%M%S", now),
            task,
            ((now * 1000.0) as i64) % 1000
        );
        let m = EpisodeMeta {
            episode_id: eid.clone(),
            task: meta.task.unwrap_or_else(|| self.base.task.clone()),
            instruction: meta
                .instruction
                .unwrap_or_else(|| self.base.instruction.clone()),
            operator: meta.operator.unwrap_or_else(|| self.base.operator.clone()),
            mode: if meta.mode.is_empty() {
                "teleop".into()
            } else {
                meta.mode
            },
            robot: self.base.robot.clone(),
            controller: if self.base.controller.is_null() {
                Json::Object(Default::default())
            } else {
                self.base.controller.clone()
            },
            profile: self.base.profile.clone(),
            control_hz: self.control_hz,
            start_time_unix: now,
            end_time_unix: None,
            outcome: None,
            num_ticks: 0,
            num_interventions: 0,
            host: hostname(),
            git_commit: self.git.clone(),
            schema: SCHEMA_VERSION.into(),
            notes: serde_json::json!({
                "sources": meta.sources,
                "auto_started": meta.auto,
                "preroll_ticks": self.preroll.len(),
                "legend": code_legend(self.base.controller["kind"].as_str().unwrap_or("")),
            }),
        };
        let dir = self.root.join(&eid);
        // directory + meta.json are created by the writer thread: no file IO on the
        // control thread (the id carries a millisecond suffix)
        let _ = self.tx.send(WriterMsg::Meta {
            dir: dir.clone(),
            meta: m.clone(),
        });
        self.episode = Some(Episode {
            dir,
            meta: m,
            chunk_ticks: self.chunk_ticks,
            buf: BTreeMap::new(),
            buf_n: 0,
            chunk_i: 0,
            prev_intervention: false,
        });
        self.log_event_json("episode_start", &[]);
        // pre-roll: ticks before the start (moved, already flattened)
        let mut ep = self.episode.take().expect("episode");
        while let Some((_, flat)) = self.preroll.pop_front() {
            if let Some(chunk) = ep.add(flat) {
                self.send_chunk(&mut ep, Some(chunk), None);
            }
        }
        self.episode = Some(ep);
        Ok(eid)
    }

    fn send_chunk(
        &self,
        ep: &mut Episode,
        chunk: Option<FlatArrays>,
        final_meta: Option<EpisodeMeta>,
    ) {
        let index = ep.chunk_i;
        if chunk.is_some() {
            ep.chunk_i += 1;
        }
        let _ = self.tx.send(WriterMsg::Chunk {
            dir: ep.dir.clone(),
            index,
            chunk,
            final_meta,
        });
    }
}

impl EpisodeSink for EpisodeRecorder {
    fn recording(&self) -> bool {
        self.episode.is_some()
    }

    fn wants_ticks(&self) -> bool {
        self.episode.is_some() || self.preroll_ticks > 0
    }

    fn start(&mut self, meta: EpisodeStart) -> Result<String> {
        self.start_impl(meta)
    }

    fn stop(&mut self, outcome: Option<&str>) -> Option<String> {
        let outcome_json = outcome.map(Json::from).unwrap_or(Json::Null);
        self.log_event_json("episode_stop", &[("outcome".into(), outcome_json)]);
        let mut ep = self.episode.take()?;
        ep.meta.end_time_unix = Some(unix_s());
        ep.meta.outcome = outcome.map(str::to_string);
        let chunk = ep.take_chunk();
        let meta = ep.meta.clone();
        self.send_chunk(&mut ep, chunk, Some(meta.clone()));
        let id = meta.episode_id.clone();
        self.last_finished = Some(meta);
        Some(id)
    }

    fn label_last(&mut self, outcome: &str) {
        let Some(meta) = self.last_finished.as_mut() else {
            return;
        };
        meta.outcome = Some(outcome.to_string());
        let _ = self.tx.send(WriterMsg::Meta {
            dir: self.root.join(&meta.episode_id),
            meta: meta.clone(),
        });
    }

    fn record(&mut self, tick: &TickRecord) {
        let Some(mut ep) = self.episode.take() else {
            if self.preroll_ticks > 0 {
                if self.preroll.len() >= self.preroll_ticks {
                    self.preroll.pop_front();
                }
                self.preroll.push_back((tick.wall_ns, tick_to_flat(tick)));
            }
            return;
        };
        let inter = tick.intervention;
        if inter && !ep.prev_intervention {
            ep.meta.num_interventions += 1;
            let line = event_line(
                "intervention_start",
                &[("tick".into(), Json::from(ep.meta.num_ticks))],
            );
            let _ = self.tx.send(WriterMsg::Event {
                dir: ep.dir.clone(),
                line,
            });
        } else if ep.prev_intervention && !inter {
            let line = event_line(
                "intervention_end",
                &[("tick".into(), Json::from(ep.meta.num_ticks))],
            );
            let _ = self.tx.send(WriterMsg::Event {
                dir: ep.dir.clone(),
                line,
            });
        }
        ep.prev_intervention = inter;
        if let Some(chunk) = ep.add(tick_to_flat(tick)) {
            self.send_chunk(&mut ep, Some(chunk), None);
        }
        self.episode = Some(ep);
    }

    fn log_event(&mut self, kind: &str, data: &BTreeMap<String, String>) {
        let d: Vec<(String, Json)> = data
            .iter()
            .map(|(k, v)| (k.clone(), Json::from(v.as_str())))
            .collect();
        self.log_event_json(kind, &d);
    }

    fn current_id(&self) -> Option<String> {
        self.episode.as_ref().map(|e| e.meta.episode_id.clone())
    }

    fn current_ticks(&self) -> u64 {
        self.episode.as_ref().map(|e| e.meta.num_ticks).unwrap_or(0)
    }

    fn last_finished_id(&self) -> Option<String> {
        self.last_finished.as_ref().map(|m| m.episode_id.clone())
    }

    fn close(&mut self) {
        if self.episode.is_some() {
            self.stop(None);
        }
        let _ = self.tx.send(WriterMsg::Quit);
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}

impl Drop for EpisodeRecorder {
    fn drop(&mut self) {
        self.close();
    }
}

/// Record one raw flat tick (tests / tools that don't go through `TickRecord`).
impl EpisodeRecorder {
    pub fn record_flat(&mut self, flat: FlatArrays) {
        let Some(mut ep) = self.episode.take() else {
            return;
        };
        let inter = flat
            .get("arbiter/intervention")
            .and_then(|a| a.first_bool())
            .unwrap_or(false);
        if inter && !ep.prev_intervention {
            ep.meta.num_interventions += 1;
        }
        ep.prev_intervention = inter;
        if let Some(chunk) = ep.add(flat) {
            self.send_chunk(&mut ep, Some(chunk), None);
        }
        self.episode = Some(ep);
    }
}

/// Current wall clock for `TickRecord::wall_ns`.
pub fn wall_ns() -> i64 {
    unix_ns()
}

/// Load meta + concatenated tick arrays of one episode directory (Python `load_episode`).
pub fn load_episode(dir: &Path) -> Result<(Json, FlatArrays)> {
    let meta: Json = serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json"))?)?;
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            n.starts_with("ticks_") && n.ends_with(".npz")
        })
        .collect();
    files.sort();
    let chunks: Vec<FlatArrays> = files.iter().map(|p| read_npz(p)).collect::<Result<_>>()?;
    let keys: std::collections::BTreeSet<&String> = chunks.iter().flat_map(|c| c.keys()).collect();
    let mut out = FlatArrays::new();
    for k in keys {
        let reference = chunks.iter().find_map(|c| c.get(k)).unwrap();
        let parts: Vec<NdArray> = chunks
            .iter()
            .map(|c| match c.get(k) {
                Some(a) => a.clone(),
                None => {
                    let n = c
                        .values()
                        .next()
                        .and_then(|a| a.shape.first().copied())
                        .unwrap_or(0);
                    let mut shape = vec![n];
                    shape.extend_from_slice(&reference.shape[1..]);
                    let proto = NdArray::from_raw(
                        reference.dtype,
                        shape.clone(),
                        vec![0; shape.iter().product::<usize>() * reference.dtype.itemsize()],
                    )
                    .unwrap();
                    proto.missing_like()
                }
            })
            .collect();
        if let Ok(a) = NdArray::concatenate(&parts) {
            out.insert(k.clone(), a);
        } else if k
            .rsplit('/')
            .next()
            .is_some_and(|s| s.starts_with("action_"))
        {
            let width = parts
                .iter()
                .map(|a| a.shape[1..].iter().product::<usize>())
                .max()
                .unwrap_or(0);
            let dtype = reference.dtype;
            let stride = width * dtype.itemsize();
            let count: usize = parts.iter().map(|a| a.shape[0]).sum();
            let mut bytes = vec![0u8; count * stride];
            let mut row = 0;
            for a in &parts {
                if a.dtype != dtype {
                    bail!("typed action dtype changes across chunks");
                }
                let old_stride = a.data.len() / a.shape[0].max(1);
                for i in 0..a.shape[0] {
                    bytes[row * stride..row * stride + old_stride]
                        .copy_from_slice(&a.data[i * old_stride..(i + 1) * old_stride]);
                    row += 1;
                }
            }
            out.insert(
                k.clone(),
                NdArray::from_raw(dtype, vec![count, width], bytes)?,
            );
        }
    }
    Ok((meta, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_and_late_keys() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = RecorderConfig {
            root: dir.path().into(),
            control_hz: 50.0,
            chunk_s: 0.1,
            base: BaseMeta::default(),
            preroll_s: 0.0,
        };
        let mut rec = EpisodeRecorder::new(cfg).unwrap();
        let eid = rec
            .start(EpisodeStart {
                task: Some("t".into()),
                ..Default::default()
            })
            .unwrap();
        for i in 0..12 {
            let mut f = FlatArrays::new();
            f.insert("a".into(), NdArray::from_f32(&[], &[i as f32]));
            f.insert(
                "arbiter/intervention".into(),
                NdArray::from_bool(&[], &[(4..8).contains(&i)]),
            );
            if i >= 7 {
                f.insert("late".into(), NdArray::from_f32(&[3], &[1.0; 3]));
            }
            rec.record_flat(f);
        }
        rec.stop(Some("success"));
        assert!(rec.flush(Duration::from_secs(5)));
        let (meta, d) = load_episode(&dir.path().join(&eid)).unwrap();
        assert_eq!(meta["num_ticks"], 12);
        assert_eq!(meta["num_interventions"], 1);
        assert_eq!(meta["schema"], SCHEMA_VERSION);
        assert_eq!(
            d["a"].to_f64_vec(),
            (0..12).map(|x| x as f64).collect::<Vec<_>>()
        );
        assert_eq!(d["late"].shape, vec![12, 3]);
        assert!(d["late"].get_f64(0).is_nan() && d["late"].get_f64(7 * 3) == 1.0);
        rec.close();
    }

    fn tick(i: i64, fsm: i8, wall_ns: i64) -> TickRecord {
        use hd_core::{CommandFrame, LocomotionCommand, RobotState, SourceTick};
        let command = CommandFrame {
            locomotion: Some(LocomotionCommand {
                mode: 2,
                movement: [0.0, 1.0, 0.0],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut telemetry = BTreeMap::new();
        telemetry.insert("stream_mode".to_string(), Telemetry::I64(5));
        TickRecord {
            t_ns: i,
            wall_ns,
            fsm,
            state: RobotState::at_pose(&[0.0; 29]),
            command,
            human: None,
            policy: None,
            actor: 1,
            intervention: false,
            blend_alpha: 1.0,
            policy_available: false,
            joint_cmd: None,
            clamped_joints: 0,
            controller: BTreeMap::new(),
            human_source: Some(SourceTick {
                index: 1,
                active: true,
                engaged: true,
                telemetry,
            }),
            controller_stepped: fsm == 4,
        }
    }

    #[test]
    fn preroll_and_diagnostic_keys() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = RecorderConfig {
            root: dir.path().into(),
            control_hz: 50.0,
            chunk_s: 10.0,
            base: BaseMeta {
                controller: serde_json::json!({"kind": "sonic"}),
                ..Default::default()
            },
            preroll_s: 0.2, // 10 ticks
        };
        let mut rec = EpisodeRecorder::new(cfg).unwrap();
        assert!(rec.wants_ticks() && !rec.recording());
        let now = unix_ns();
        rec.record(&tick(-1, 3, now - 10_000_000_000)); // too old: dropped at start
        for i in 0..30 {
            rec.record(&tick(i, 3, now));
        }
        let sources = vec!["remote".into(), "pico".into()];
        let meta = EpisodeStart {
            sources,
            auto: true,
            ..Default::default()
        };
        let eid = rec.start(meta).unwrap();
        for i in 30..35 {
            rec.record(&tick(i, 4, now));
        }
        rec.stop(None);
        assert!(rec.flush(Duration::from_secs(5)));
        let (meta, d) = load_episode(&dir.path().join(&eid)).unwrap();
        assert_eq!(meta["num_ticks"], 15);
        assert_eq!(meta["notes"]["preroll_ticks"], 10);
        assert_eq!(meta["notes"]["auto_started"], true);
        assert_eq!(
            meta["notes"]["sources"],
            serde_json::json!(["remote", "pico"])
        );
        assert_eq!(
            meta["notes"]["legend"]["human_source/stream_mode"]["5"],
            "PLANNER_VR_3PT"
        );
        assert_eq!(
            meta["notes"]["legend"]["controller/encoder_mode"]["1"],
            "teleop"
        );
        assert_eq!(
            d["t_ns"].to_f64_vec(),
            (20..35).map(|x| x as f64).collect::<Vec<_>>()
        );
        assert_eq!(d["fsm"].to_f64_vec()[9..11], [3.0, 4.0]);
        assert_eq!(d["loco/sent"].to_f64_vec()[9..11], [0.0, 1.0]);
        assert_eq!(d["loco/mode"].to_f64_vec(), vec![2.0; 15]);
        assert_eq!(d["loco/movement"].shape, vec![15, 3]);
        assert_eq!(d["loco/movement"].get_f64(1), 1.0);
        assert_eq!(d["human_source/stream_mode"].to_f64_vec(), vec![5.0; 15]);
        assert_eq!(d["human_source/index"].to_f64_vec(), vec![1.0; 15]);
        assert!(d["human_source/engaged"].first_bool().unwrap());
        rec.close();
    }
}

#[cfg(test)]
mod typed_recording_tests {
    use super::*;
    use crate::codec::arrays_to_frame_checked;
    use hd_core::{ActionEnvelope, ActionPayload, ActionSpec, Array2, CommandFrame, RobotSpec};
    #[test]
    fn mixed_typed_legacy_chunks_keep_spec_bytes_shapes_and_int64_time() {
        let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let dir = tempfile::tempdir().unwrap();
        let mut recorder = EpisodeRecorder::new(RecorderConfig {
            root: dir.path().into(),
            control_hz: 50.,
            chunk_s: 0.04,
            base: BaseMeta::default(),
            preroll_s: 0.,
        })
        .unwrap();
        let id = recorder.start(EpisodeStart::default()).unwrap();
        let mut expected = Vec::new();
        for i in 0..7 {
            let stamp = 9_007_199_254_740_993 + i * 20_000_000;
            let mut f = CommandFrame::default();
            if i != 0 && i != 1 && i != 4 {
                let (mut spec, payload) = if i % 2 == 1 {
                    let rows = if i == 3 { 13 } else { 2 };
                    let mut root = Array2::zeros(rows, 7);
                    for row in 0..rows {
                        root.row_mut(row)[3] = 1.;
                    }
                    (
                        ActionSpec::joint_reference(&robot, rows, 20_000_000),
                        ActionPayload::JointReference {
                            positions: Array2::new(
                                rows,
                                robot.num_joints(),
                                vec![0.5; rows * robot.num_joints()],
                            ),
                            velocities: None,
                            root: Some(root),
                        },
                    )
                } else {
                    (
                        ActionSpec::velocity(&robot, 20_000_000),
                        ActionPayload::Velocity([0.5, 0., 0.]),
                    )
                };
                if matches!(payload, ActionPayload::JointReference { .. }) {
                    spec.channels.push("root".into());
                }
                f.action = Some(ActionEnvelope {
                    spec,
                    stamp_ns: stamp,
                    valid_until_ns: stamp + 100_000_000,
                    payload,
                });
            }
            expected.push(f.action.clone());
            let mut flat = FlatArrays::new();
            insert_group(&mut flat, "command", frame_to_arrays(&f, true));
            recorder.record_flat(flat);
        }
        recorder.stop(None);
        assert!(recorder.flush(Duration::from_secs(5)));
        let (_, arrays) = load_episode(&dir.path().join(id)).unwrap();
        assert_eq!(arrays["command/action_spec"].dtype, crate::DType::U8);
        assert_eq!(arrays["command/action_stamp_ns"].dtype, crate::DType::I64);
        for (i, expected) in expected.iter().enumerate() {
            let row: FlatArrays = arrays
                .iter()
                .filter_map(|(k, a)| {
                    k.strip_prefix("command/")
                        .map(|k| (k.into(), a.index0(i).unwrap()))
                })
                .collect();
            let f = arrays_to_frame_checked(&row, "recording").unwrap();
            assert_eq!(&f.action, expected, "tick {i}");
        }
        recorder.close();
    }
}
