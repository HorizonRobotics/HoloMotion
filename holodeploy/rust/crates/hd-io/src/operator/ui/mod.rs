//! Robot-side Operator Blueprint UI (contracts/operator_blueprint.md, docs/teleop/operator_xr.md
//! "Headset UI"): controller status lamps, a status bar with the policy step rate and
//! the collection timer / episode, outcome and alert prompts, and the collection task
//! menu.
//!
//! Display plus collection *task metadata* only. The UI thread holds no runtime
//! handle and cannot post FSM / episode events: robot motion and recording stay on the
//! existing headset gestures, remote and guard. It runs off the control thread; the
//! control thread only writes [`ControlShared`] (atomics + a `try_lock`).
pub mod model;
pub mod blueprint;
pub mod collector;
pub mod shared;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod wire_tests;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{ensure, Result};
use operator_xr::{BlueprintEvent, XrSession};
use serde::Deserialize;
use serde_json::Value as Json;

use blueprint::{BlueprintSpec, BuiltBlueprint, TaskUi, ACTION_SELECT_TASK, ACTION_SELECT_TASK_ROW_PREFIX};
use collector::{CollectorApi, CollectorError, HttpCollector};
use model::*;
pub use shared::{fsm_code, ControlShared, ControlSnapshot, RateMeter};

pub const CONTRACT_VERSION: &str = "holodeploy.operator_blueprint/1";

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct BlueprintUiConfig {
    pub enabled: bool,
    /// auto (collector optional) | on (`make record`) | off (`make run`)
    pub collection: String,
    /// local holodeploy-collect HTTP API
    pub collect_url: String,
    /// periodic refresh of continuous values (timer, rate); discrete changes go at once
    pub publish_hz: f64,
    /// minimum gap between two state publications
    pub min_interval_s: f64,
    pub status_period_s: f64,
    pub tasks_period_s: f64,
    pub http_timeout_s: f64,
    /// a measured policy step rate below this (whole Hz) paints the status bar red
    pub rate_low_hz: f64,
    /// no control tick for this long = control mode / rate unknown
    pub stale_after_s: f64,
    pub notice_s: f64,
    pub alert_s: f64,
    /// declare the video_panel (its status bar carries mode | rate | collection)
    pub video_panel: bool,
    /// task menu: `select` (one menu_select row + dialog; menu_item rows if the
    /// linked SDK lacks menu_select) | `rows` (one menu_item row per task, for headset
    /// APKs older than menu_select)
    pub task_menu: String,
    /// `menu_item` rows (first N tasks)
    pub max_task_rows: usize,
}

impl Default for BlueprintUiConfig {
    fn default() -> Self {
        Self {
            enabled: true, collection: "auto".into(), collect_url: "http://127.0.0.1:18080".into(),
            publish_hz: 2.0, min_interval_s: 0.1, status_period_s: 1.0, tasks_period_s: 5.0,
            http_timeout_s: 0.5, rate_low_hz: 45.0, stale_after_s: 1.0, notice_s: 4.0, alert_s: 5.0,
            video_panel: true, task_menu: "select".into(), max_task_rows: 12,
        }
    }
}

impl BlueprintUiConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(CollectionMode::parse(&self.collection).is_some(), "operator blueprint.collection must be auto|on|off");
        for (name, v) in [("publish_hz", self.publish_hz), ("status_period_s", self.status_period_s),
                          ("tasks_period_s", self.tasks_period_s), ("http_timeout_s", self.http_timeout_s),
                          ("stale_after_s", self.stale_after_s), ("notice_s", self.notice_s), ("alert_s", self.alert_s)] {
            ensure!(v.is_finite() && v > 0.0, "operator blueprint.{name} must be > 0");
        }
        ensure!(self.publish_hz <= 10.0, "operator blueprint.publish_hz must be <= 10");
        ensure!(self.min_interval_s.is_finite() && self.min_interval_s >= 0.05, "operator blueprint.min_interval_s must be >= 0.05");
        ensure!(self.rate_low_hz.is_finite() && self.rate_low_hz >= 0.0, "operator blueprint.rate_low_hz must be >= 0");
        ensure!(self.http_timeout_s <= 2.0, "operator blueprint.http_timeout_s must be <= 2");
        ensure!(["select", "rows"].contains(&self.task_menu.as_str()), "operator blueprint.task_menu must be select|rows");
        ensure!(self.max_task_rows <= 64, "operator blueprint.max_task_rows must be <= 64");
        if self.mode() != CollectionMode::Off {
            HttpCollector::new(&self.collect_url, self.http_timeout_s).map_err(anyhow::Error::msg)?;
        }
        Ok(())
    }
    pub fn mode(&self) -> CollectionMode { CollectionMode::parse(&self.collection).unwrap_or_default() }
}

/// Where Blueprint definitions / state go and events come from (the SDK session;
/// a fake in tests).
pub trait BlueprintSink: Send + Sync {
    fn set_blueprint(&self, json: &str) -> Result<(), String>;
    fn update_values(&self, json: &str, timestamp_ns: u64) -> Result<(), String>;
    fn poll_event(&self, timeout: Duration) -> Result<Option<BlueprintEvent>, String>;
    fn clear(&self);
}

impl BlueprintSink for XrSession {
    fn set_blueprint(&self, json: &str) -> Result<(), String> { self.set_blueprint_json(json).map_err(|e| e.to_string()) }
    fn update_values(&self, json: &str, timestamp_ns: u64) -> Result<(), String> {
        self.update_blueprint_values_json(json, timestamp_ns).map(|_| ()).map_err(|e| e.to_string())
    }
    fn poll_event(&self, timeout: Duration) -> Result<Option<BlueprintEvent>, String> {
        self.poll_blueprint_event(Some(timeout)).map_err(|e| e.to_string())
    }
    fn clear(&self) { let _ = self.clear_blueprint(); }
}

/// Counters for tests / diagnostics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UiStats {
    pub blueprints: u64,
    pub blueprint_failures: u64,
    pub publishes: u64,
    pub publish_failures: u64,
    pub status_polls: u64,
    pub task_polls: u64,
    pub events: u64,
    pub events_ignored: u64,
    pub task_selects: u64,
    pub task_refusals: u64,
}

/// The UI state machine; [`step`](Self::step) is one loop iteration with explicit time.
pub struct UiController<S: BlueprintSink + ?Sized> {
    cfg: BlueprintUiConfig,
    mode: CollectionMode,
    holomotion: bool,
    sink: Arc<S>,
    collector: Option<Box<dyn CollectorApi>>,
    control: Arc<ControlShared>,
    revision_base: u64,
    built: Option<BuiltBlueprint>,
    built_tasks: Vec<TaskEntry>,
    next_blueprint: f64,
    collection: CollectionView,
    next_status: f64,
    tasks: Vec<TaskEntry>,
    next_tasks: f64,
    recording_id: String,
    recording_seen: f64,
    notice: String,
    notice_until: f64,
    alert_seq: u64,
    alert: String,
    alert_until: f64,
    last_values: Option<BTreeMap<String, Json>>,
    last_push: f64,
    force_push: bool,
    log_budget: u32,
    pub stats: UiStats,
}

impl<S: BlueprintSink + ?Sized> UiController<S> {
    pub fn new(cfg: BlueprintUiConfig, holomotion: bool, sink: Arc<S>, collector: Option<Box<dyn CollectorApi>>,
               control: Arc<ControlShared>, revision_base: u64) -> Self {
        let mode = cfg.mode();
        Self {
            cfg, mode, holomotion, sink, collector: if mode == CollectionMode::Off { None } else { collector }, control,
            revision_base: revision_base.max(1), built: None, built_tasks: vec![], next_blueprint: f64::NEG_INFINITY,
            collection: derive_collection(Err(&CollectorError::Unreachable(String::new())), CollectionMode::Off),
            next_status: f64::NEG_INFINITY, tasks: vec![], next_tasks: f64::NEG_INFINITY,
            recording_id: String::new(), recording_seen: 0.0, notice: String::new(), notice_until: 0.0,
            alert_seq: 0, alert: String::new(), alert_until: 0.0, last_values: None, last_push: f64::NEG_INFINITY,
            force_push: false, log_budget: 20, stats: UiStats::default(),
        }
        .with_initial_collection()
    }

    fn with_initial_collection(mut self) -> Self {
        if self.mode != CollectionMode::Off {
            self.collection = CollectionView { phase: Phase::Connecting, message: "Checking collector".into(), ..Default::default() };
        }
        self
    }

    pub fn collection(&self) -> &CollectionView { &self.collection }
    pub fn built(&self) -> Option<&BuiltBlueprint> { self.built.as_ref() }
    pub fn last_values(&self) -> Option<&BTreeMap<String, Json>> { self.last_values.as_ref() }

    fn log(&mut self, warn: bool, msg: &str) {
        if self.log_budget == 0 { return; }
        self.log_budget -= 1;
        if warn { log::warn!("[operator-ui] {msg}") } else { log::info!("[operator-ui] {msg}") }
    }

    fn set_notice(&mut self, text: String, now: f64) {
        self.notice = text;
        self.notice_until = now + self.cfg.notice_s;
        self.force_push = true;
    }

    /// One iteration: (re)publish the Blueprint, poll the collector when due, publish
    /// state when due, then wait up to `event_wait` for one headset event.
    pub fn step(&mut self, now: f64, now_unix_ns: i64, event_wait: Duration) {
        self.ensure_blueprint(now);
        if self.collector.is_some() && now >= self.next_status {
            self.refresh_status(now);
        }
        self.publish(now, now_unix_ns);
        if self.built.is_some() {
            match self.sink.poll_event(event_wait) {
                Ok(Some(event)) => {
                    self.handle_event(&event, now);
                    self.publish(now, now_unix_ns);
                }
                Ok(None) => {}
                Err(e) => {
                    self.log(true, &format!("Blueprint event poll failed: {e}"));
                    std::thread::sleep(event_wait);
                }
            }
        } else {
            std::thread::sleep(event_wait);
        }
    }

    fn ensure_blueprint(&mut self, now: f64) {
        let wanted_tasks: &[TaskEntry] = if self.mode == CollectionMode::Off { &[] } else { &self.tasks };
        let stale = self.built.is_none() || self.built_tasks != wanted_tasks;
        if !stale || now < self.next_blueprint { return; }
        let revision = self.revision_base + self.stats.blueprints;
        let tasks = wanted_tasks.to_vec();
        let spec = BlueprintSpec {
            revision, video_panel: self.cfg.video_panel, collection: self.mode != CollectionMode::Off,
            tasks: &tasks, max_task_rows: self.cfg.max_task_rows, extra: vec![],
            task_menu: if self.cfg.task_menu == "rows" { blueprint::TaskMenuKind::Rows } else { blueprint::TaskMenuKind::Select },
        };
        let built = blueprint::build(&spec).and_then(|b| self.sink.set_blueprint(&b.json).map(|_| b));
        match built {
            Ok(b) => {
                if !b.dropped.is_empty() {
                    self.log(false, &format!("this Operator SDK lacks {}; degraded (task menu: {:?})", b.dropped.join(", "), b.task_ui));
                }
                if let TaskUi::Rows(n) = b.task_ui {
                    if n < tasks.len() {
                        self.log(true, &format!("task menu shows the first {n} of {} tasks", tasks.len()));
                    }
                }
                self.stats.blueprints += 1;
                self.built = Some(b);
                self.built_tasks = tasks;
                // set_blueprint drops all state values: publish the full set now
                self.last_values = None;
                self.force_push = true;
            }
            Err(e) => {
                self.stats.blueprint_failures += 1;
                self.next_blueprint = now + 2.0;
                self.log(true, &format!("Blueprint not published: {e}"));
            }
        }
    }

    fn refresh_status(&mut self, now: f64) {
        let Some(c) = self.collector.as_mut() else { return };
        self.next_status = now + self.cfg.status_period_s;
        self.stats.status_polls += 1;
        let result = c.status();
        let view = derive_collection(result.as_ref(), self.mode);
        if (view.phase, &view.message) != (self.collection.phase, &self.collection.message) {
            log::info!("[operator-ui] collection {:?}: {}", view.phase, view.message);
        }
        let (was, is) = (self.collection.phase == Phase::Recording, view.phase == Phase::Recording);
        if was != is {
            self.control.post_notice(match view.phase {
                Phase::Recording => super::NOTICE_REC_STARTED,
                Phase::Idle | Phase::Awaiting => super::NOTICE_REC_STOPPED,
                _ => super::NOTICE_REC_LOST,
            });
        }
        if is {
            let id = view.current.as_ref().map(|e| e.id.clone()).unwrap_or_default();
            if id != self.recording_id || self.collection.phase != Phase::Recording {
                self.recording_id = id;
                self.recording_seen = now;
            }
        }
        // the catalog is only needed (and only changes the menu) between episodes
        let wants_tasks = matches!(view.phase, Phase::Idle | Phase::NotReady | Phase::Awaiting);
        self.collection = view;
        if wants_tasks && now >= self.next_tasks {
            self.refresh_tasks(now);
        }
    }

    fn refresh_tasks(&mut self, now: f64) {
        let Some(c) = self.collector.as_mut() else { return };
        self.next_tasks = now + self.cfg.tasks_period_s;
        self.stats.task_polls += 1;
        if let Ok(data) = c.tasks() {
            self.tasks = parse_tasks(&data);
        }
    }

    fn values(&mut self, now: f64, now_unix_ns: i64) -> BTreeMap<String, Json> {
        let snap = self.control.snapshot();
        let stale = snap.last_tick <= 0.0 || now - snap.last_tick > self.cfg.stale_after_s;
        if snap.alert_seq != self.alert_seq {
            self.alert_seq = snap.alert_seq;
            self.alert = snap.alert.clone();
            self.alert_until = now + self.cfg.alert_s;
        }
        let control = control_view(snap.fsm, self.holomotion, snap.has(shared::FLAG_VR), snap.has(shared::FLAG_FROZEN),
                                   snap.has(shared::FLAG_READY), stale);
        let rate = if stale { f64::NAN } else { snap.rate };
        let elapsed = recording_elapsed(self.collection.current.as_ref().and_then(|e| e.start_unix_ns), now_unix_ns,
                                        self.recording_seen, now);
        let rows = match self.built.as_ref().map(|b| &b.task_ui) { Some(TaskUi::Rows(n)) => *n, _ => 0 };
        let notice = if now < self.notice_until { self.notice.as_str() } else { "" };
        let alert = if now < self.alert_until { self.alert.as_str() } else { "" };
        render(&RenderInput {
            control, rate, rate_low_hz: self.cfg.rate_low_hz, collection: &self.collection, elapsed_s: elapsed,
            notice, alert, tasks: &self.built_tasks, task_rows: rows,
        })
    }

    /// Publish when a discrete value changed (at most every `min_interval_s`), or when
    /// anything changed and the periodic `publish_hz` refresh is due.
    fn publish(&mut self, now: f64, now_unix_ns: i64) {
        let Some(built) = self.built.as_ref() else { return };
        let bound = built.bound.clone();
        let mut values = self.values(now, now_unix_ns);
        values.retain(|k, _| bound.contains(k));
        let since = now - self.last_push;
        let due = match &self.last_values {
            None => true,
            Some(last) if *last == values => false,
            Some(last) => (self.force_push || discrete_changed(last, &values)) && since >= self.cfg.min_interval_s
                || since >= 1.0 / self.cfg.publish_hz,
        };
        if !due { return; }
        let payload = serde_json::to_string(&values).expect("state JSON");
        match self.sink.update_values(&payload, now_unix_ns.max(0) as u64) {
            Ok(()) => {
                self.stats.publishes += 1;
                self.last_values = Some(values);
                self.last_push = now;
                self.force_push = false;
            }
            Err(e) => {
                self.stats.publish_failures += 1;
                self.log(true, &format!("Blueprint state not published: {e}"));
                // the Blueprint may have been replaced underneath: rebuild it
                self.built = None;
                self.next_blueprint = now + 1.0;
            }
        }
    }

    /// Only the task menu emits events. Anything else is logged and ignored.
    pub fn handle_event(&mut self, event: &BlueprintEvent, now: f64) {
        self.stats.events += 1;
        let choice = if event.action == ACTION_SELECT_TASK {
            event.value.as_str().map(|s| TaskChoice::Name(s.to_string()))
        } else {
            event.action.strip_prefix(ACTION_SELECT_TASK_ROW_PREFIX).and_then(|i| i.parse().ok()).map(TaskChoice::Row)
        };
        let Some(choice) = choice.filter(|_| self.mode != CollectionMode::Off) else {
            self.stats.events_ignored += 1;
            self.log(true, &format!("ignoring Blueprint event {:?} on {:?}", event.action, event.component_id));
            return;
        };
        // decide on fresh collector truth, not a status up to status_period_s old
        self.refresh_status(now);
        let tasks = self.built_tasks.clone();
        match decide_task(self.collection.phase, &tasks, &self.collection.task_id, &choice) {
            TaskDecision::Unchanged => {}
            TaskDecision::Refuse(why) => {
                self.stats.task_refusals += 1;
                log::info!("[operator-ui] task change refused: {why}");
                self.set_notice(why, now);
            }
            TaskDecision::Select(id) => {
                let result = self.collector.as_mut().map(|c| c.select_task(&id));
                match result {
                    Some(Ok(_)) => {
                        self.stats.task_selects += 1;
                        log::info!("[operator-ui] task for the next episode: {id}");
                        let name = tasks.iter().find(|t| t.id == id).map_or(id.clone(), |t| t.name.clone());
                        self.set_notice(format!("Task: {name}"), now);
                    }
                    Some(Err(e)) => {
                        self.stats.task_refusals += 1;
                        let msg = match e { CollectorError::Http(_, m) => m, e => e.to_string() };
                        log::warn!("[operator-ui] task change refused by the collector: {msg}");
                        self.set_notice(format!("Task change refused: {msg}"), now);
                    }
                    None => {}
                }
                self.refresh_status(now);
            }
        }
    }

    /// Clear the Blueprint (shutdown).
    pub fn close(&mut self) {
        if self.built.take().is_some() { self.sink.clear(); }
    }
}

/// The UI thread of an `operator_xr` source.
pub struct UiThread {
    running: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl UiThread {
    pub fn spawn(name: &str, cfg: BlueprintUiConfig, holomotion: bool, session: Arc<XrSession>,
                 control: Arc<ControlShared>) -> Result<Self> {
        let collector: Option<Box<dyn CollectorApi>> = if cfg.mode() == CollectionMode::Off { None } else {
            Some(Box::new(HttpCollector::new(&cfg.collect_url, cfg.http_timeout_s).map_err(anyhow::Error::msg)?))
        };
        let running = Arc::new(AtomicBool::new(true));
        let flag = running.clone();
        let revision_base = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs()).unwrap_or(1);
        log::info!("[{name}] Operator Blueprint UI ({CONTRACT_VERSION}), collection {} {}", cfg.collection, cfg.collect_url);
        let handle = std::thread::Builder::new().name(format!("{name}-ui")).spawn(move || {
            let mut ui = UiController::new(cfg, holomotion, session, collector, control, revision_base);
            while flag.load(Ordering::Acquire) {
                let now = crate::util::monotonic_s();
                ui.step(now, unix_ns(), Duration::from_millis(100));
            }
            ui.close();
        })?;
        Ok(Self { running, handle: Some(handle) })
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::Release);
        if let Some(h) = self.handle.take() { let _ = h.join(); }
    }
}

impl Drop for UiThread {
    fn drop(&mut self) { self.stop(); }
}

fn unix_ns() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as i64).unwrap_or(0)
}
