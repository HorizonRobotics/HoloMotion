//! Native Operator XR 1.x command source. Only the public SDK is consumed.
//! Socket waits, SDK locks and diagnostics run off the control thread.
pub const CONTRACT_VERSION: &str = "holodeploy.operator_xr/7";
/// Contract of `mode: holomotion` (contracts/holomotion_vr.md).
pub const HOLO_CONTRACT_VERSION: &str = "holodeploy.holomotion_vr/6";
/// Notices on headset session edges (also `announce:` keys).
pub const NOTICE_CONNECTED: &str = "VR connected";
pub const NOTICE_DISCONNECTED: &str = "VR disconnected";
/// Notices on holodeploy-collect recording edges seen by the headset UI (also `announce:` keys).
pub const NOTICE_REC_STARTED: &str = "collection recording started";
pub const NOTICE_REC_STOPPED: &str = "collection recording stopped";
/// recording ended without a normal stop (collector error / unreachable)
pub const NOTICE_REC_LOST: &str = "collection recording lost";
pub mod holo;
pub mod ui;
mod controls;
pub mod teleop;
pub mod mapping;
mod state;
mod clock;

use std::collections::VecDeque;
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};
use std::thread::JoinHandle;
use std::time::Duration;
use anyhow::{ensure, Context, Result};
use hd_core::{CommandSource, RobotSpec, RobotState, SourceOutput, SourceRole};
use operator_xr::{BridgeConfig, FrameAgeToken, FrameSnapshot, InputEvent, SessionStats, XrSession};
use parking_lot::Mutex;
use serde::Deserialize;
use serde_yaml::Value;
use crate::holomotion_ref::{RefReceiver, RxStats, SocketMode};
use crate::util::monotonic_s;
use holo::HoloMotionLinkConfig;
use teleop::{LinkSnapshot, LinkStats, SkeletonLink, SkeletonPublisher, SkeletonStreamConfig};
use state::{OperatorState, OperatorTick};

#[derive(Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OperatorConfig {
    pub kind: String,
    pub role: String,
    pub session: BridgeConfig,
    pub coordinate_space: String,
    pub timeout_s: f64,
    pub mapper: Value,
    /// `sonic` (three-point / planner, default), `holomotion` (raw skeleton out,
    /// reference_qpos windows in; docs/teleop/holomotion_vr_teleop.md) or `buttons` (controller
    /// buttons only, no motion command and no activation gate; docs/teleop/holomotion_replay.md)
    pub mode: String,
    pub holomotion: HoloMotionLinkConfig,
    /// collection (common buttons) or legacy (SONIC ABXY/grip compatibility).
    pub controls: String,
    /// Raw skeleton/analogs for recording and grasp, independently of the policy.
    pub teleop_stream: Option<SkeletonStreamConfig>,
    /// Robot-side headset UI (contracts/operator_blueprint.md): display + task metadata.
    pub blueprint: ui::BlueprintUiConfig,
}
impl Default for OperatorConfig {
    fn default() -> Self {
        Self {
            kind: "operator_xr".into(), role: "human".into(),
            session: BridgeConfig {
                name: "holodeploy".into(), streams: vec!["head".into(), "controllers".into(), "body".into()],
                ..BridgeConfig::default()
            },
            coordinate_space: "godot_world".into(), timeout_s: 0.2,
            mapper: serde_yaml::from_str("{dt: 0.02, max_speed: 0.8, yaw_rate: 1.2, deadzone: 0.1}").unwrap(),
            mode: "sonic".into(), holomotion: HoloMotionLinkConfig::default(),
            controls: "collection".into(), teleop_stream: None, blueprint: ui::BlueprintUiConfig::default(),
        }
    }
}
impl OperatorConfig {
    pub fn from_value(cfg: &Value) -> Result<Self> {
        let mut value = cfg.clone();
        // The profile loader annotates every included YAML with this metadata.
        if let Some(map) = value.as_mapping_mut() { map.remove(Value::from("_source")); }
        let cfg: Self = serde_yaml::from_value(value).context("operator_xr config")?;
        ensure!(cfg.kind == "operator_xr" && cfg.role == "human", "operator_xr must be a human source");
        ensure!(cfg.timeout_s.is_finite() && cfg.timeout_s > 0.0, "invalid operator_xr timeout_s");
        ensure!(["sonic", "holomotion", "buttons"].contains(&cfg.mode.as_str()),
                "operator_xr mode must be sonic|holomotion|buttons");
        let spaces: &[&str] = if cfg.mode == "holomotion" { &holo::COORDINATE_SPACES } else { &["godot_world", "openxr_stage"] };
        ensure!(spaces.contains(&cfg.coordinate_space.as_str()), "unsupported coordinate_space");
        cfg.holomotion.validate()?;
        ensure!(["collection", "legacy"].contains(&cfg.controls.as_str()), "operator controls must be collection|legacy");
        if let Some(stream) = &cfg.teleop_stream {
            stream.validate()?;
            ensure!(cfg.mode != "holomotion" || stream.enabled, "HoloMotion requires the skeleton stream");
            ensure!(cfg.mode != "buttons" || !stream.enabled,
                    "operator_xr buttons mode has no skeleton stream");
        }
        if cfg.mode == "buttons" {
            // the left-click FSM and A / B gestures of `controls: collection`; tracking unused
            ensure!(cfg.controls == "collection", "operator_xr buttons mode requires controls: collection");
            ensure!(cfg.session.streams.iter().any(|s| s == "controllers"),
                    "operator_xr buttons mode requires the controllers stream");
        } else {
            ensure!(cfg.session.streams.iter().any(|s| s == "controllers")
                    && cfg.session.streams.iter().any(|s| s == "body"),
                    "SONIC operator_xr requires controllers and body streams");
        }
        cfg.session.validate()?;
        cfg.blueprint.validate()?;
        Ok(cfg)
    }
}

#[derive(Clone)]
pub(super) struct ReceivedInput {
    pub event: InputEvent,
    pub age_s: f64,
    pub sampled_at: f64,
}
impl ReceivedInput {
    fn age(&self, now: f64) -> f64 { self.age_s + now - self.sampled_at }
}

#[derive(Clone, Default)]
struct Ingress {
    snapshot: Option<FrameSnapshot>,
    stats: SessionStats,
    events: VecDeque<ReceivedInput>,
    age_s: f64,
    age_sampled_at: f64,
    lost: u64,
}

pub struct OperatorSource {
    name: String,
    state: OperatorState,
    session: Arc<XrSession>,
    ingress: Arc<Mutex<Ingress>>,
    cache: Ingress,
    running: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    clock: clock::ResumeClock,
    /// last reported headset session state (edge -> notice)
    vr_connected: bool,
    trace_xr: bool,
    // mode: holomotion
    zmq: Option<zmq::Context>,
    receiver: Option<RefReceiver>,
    ref_stats: Arc<RxStats>,
    link: Arc<LinkStats>,
    skeleton_endpoint: Option<String>,
    // Blueprint UI: written here on the control thread (atomics / try_lock only)
    ui_shared: Arc<ui::ControlShared>,
    ui_rate: ui::RateMeter,
    ui_thread: Option<ui::UiThread>,
}
impl OperatorSource {
    pub fn from_value(name: &str, cfg: &Value) -> Result<Self> {
        let cfg = OperatorConfig::from_value(cfg)?;
        let session = Arc::new(XrSession::new(cfg.session.clone())?);
        Ok(Self {
            name: name.into(), state: OperatorState::new(name, cfg)?, session,
            ingress: Arc::new(Mutex::new(Ingress::default())), cache: Ingress::default(),
            running: Arc::new(AtomicBool::new(false)), worker: None, clock: clock::ResumeClock::default(), vr_connected: false,
            trace_xr: std::env::var_os("HOLODEPLOY_XR_DIAGNOSTICS").is_some_and(|v| v == "1"),
            zmq: None, receiver: None, ref_stats: Arc::new(RxStats::default()), link: Arc::new(LinkStats::default()),
            skeleton_endpoint: None,
            ui_shared: Arc::new(ui::ControlShared::default()), ui_rate: ui::RateMeter::new(1.0), ui_thread: None,
        })
    }
    /// Control-state hand-off read by the Blueprint UI thread.
    pub fn ui_shared(&self) -> &Arc<ui::ControlShared> { &self.ui_shared }
    /// Control thread, once per tick after the source output is known. Lock-free.
    fn feed_ui(&mut self, out: &SourceOutput, now: f64) {
        use hd_core::Telemetry::I64;
        let fsm = self.state.fsm();
        let rate = self.ui_rate.tick(now, fsm == "ACTIVE" || fsm == "STAND");
        let status = out.info.get("input_status").map(String::as_str).unwrap_or("");
        let ready = if self.state.buttons() {
            status == state::BUTTONS_READY
        } else if self.holomotion() {
            status == "HoloMotion live" || status == "HoloMotion keep (ready)"
        } else {
            out.active || status.starts_with("Operator requires explicit calibration")
        };
        let flag = |on: bool, f: u8| if on { f } else { 0 };
        let flags = flag(out.telemetry.get("stream_mode") == Some(&I64(5)), ui::shared::FLAG_VR)
            | flag(ready, ui::shared::FLAG_READY)
            | flag(out.telemetry.get("frozen") == Some(&I64(1)), ui::shared::FLAG_FROZEN)
            | flag(self.cache.stats.connected, ui::shared::FLAG_CONNECTED);
        // KEEP is a teleop sub-state of the operator source (UI only)
        let keep = fsm == "ACTIVE" && out.telemetry.get("keep") == Some(&I64(1));
        self.ui_shared.publish_tick(ui::fsm_code(if keep { "KEEP" } else { fsm }), flags, rate, now);
        for n in &out.notices {
            if n.contains(" ignored") || n.contains("refused") { self.ui_shared.post_alert(n); }
        }
    }
    fn holomotion(&self) -> bool { self.state.cfg.mode == "holomotion" }
    /// Actual skeleton PUB endpoint after `start()` (resolves `tcp://host:*`).
    pub fn skeleton_endpoint(&self) -> Option<&str> { self.skeleton_endpoint.as_deref() }
    /// One shared skeleton PUB; only HoloMotion also starts a reference receiver.
    fn start_teleop(&mut self) -> Result<Option<SkeletonLink>> {
        let h = self.state.cfg.holomotion.clone();
        let stream = self.state.cfg.teleop_stream.clone().unwrap_or_else(|| SkeletonStreamConfig {
            enabled: self.holomotion(), endpoint: h.skeleton_endpoint.clone(),
            mode: h.skeleton_mode.clone(), topic: h.skeleton_topic.clone(), heartbeat_hz: h.heartbeat_hz,
        });
        if !stream.enabled { return Ok(None); }
        let ctx = self.zmq.get_or_insert_with(zmq::Context::new).clone();
        let socket = ctx.socket(zmq::PUB)?;
        socket.set_sndhwm(1)?;
        socket.set_conflate(true)?;
        socket.set_linger(0)?;
        SocketMode::parse(&stream.mode)?.apply(&socket, &stream.endpoint)
            .with_context(|| format!("source {}: teleop skeleton PUB", self.name))?;
        self.skeleton_endpoint = socket.get_last_endpoint().ok().and_then(|e| e.ok()).or(Some(stream.endpoint.clone()));
        if self.holomotion() {
            self.receiver = Some(RefReceiver::start(&self.name, &ctx, &h.reference_endpoint,
                SocketMode::parse(&h.reference_mode)?, &h.reference_topic, h.rcvhwm, self.ref_stats.clone())?);
        }
        log::info!("[{}] operator_xr {}: teleop PUB {:?} '{}'", self.name, self.state.cfg.mode,
            self.skeleton_endpoint, stream.topic);
        Ok(Some(SkeletonLink {
            publisher: SkeletonPublisher::new(&self.state.cfg.coordinate_space, self.state.cfg.timeout_s, stream.heartbeat_hz),
            socket, topic: stream.topic.into_bytes(),
        }))
    }
    fn shutdown(&mut self) {
        // the UI thread uses the session: stop it first (it clears its Blueprint)
        if let Some(mut ui) = self.ui_thread.take() { ui.stop(); }
        self.running.store(false, Ordering::Release);
        if let Some(worker) = self.worker.take() { let _ = worker.join(); }
        let _ = self.session.close();
        if let Some(mut r) = self.receiver.take() { r.stop(); }
        self.cache = Ingress::default();
        *self.ingress.lock() = Ingress::default();
        self.state.notify_fsm("PASSIVE");
    }
}
impl CommandSource for OperatorSource {
    fn name(&self) -> &str { &self.name }
    fn role(&self) -> SourceRole { SourceRole::Human }
    fn validate_robot(&self, robot: &RobotSpec) -> Result<()> { self.state.fk.validate_robot(robot) }
    fn activation_ready(&self) -> std::result::Result<(), String> { self.state.ready() }
    fn start(&mut self) -> Result<()> {
        if self.worker.is_some() { return Ok(()); }
        self.clock = clock::ResumeClock::default();
        self.clock.observe()?;
        let mut skeleton = match self.start_teleop() {
            Ok(link) => link,
            Err(error) => { self.shutdown(); return Err(error); }
        };
        let link_stats = self.link.clone();
        let worker_name = self.name.clone();
        self.session.start().context("starting Operator XR SDK")?;
        self.running.store(true, Ordering::Release);
        let session = self.session.clone();
        let shared = self.ingress.clone();
        let running = self.running.clone();
        let spawned = std::thread::Builder::new().name(format!("{}-xr", self.name)).spawn(move || {
            let mut cursor = 0;
            while running.load(Ordering::Acquire) {
                let result = (|| -> Result<Ingress> {
                    session.wait_snapshot(cursor, Some(Duration::from_millis(2)))?;
                    let mut events = VecDeque::new();
                    for _ in 0..256 {
                        let Some(event) = session.poll_input_event(Some(Duration::ZERO))? else { break };
                        events.push_back(event);
                    }
                    // Snapshot after event drain: its sequence covers these edges.
                    let snapshot = session.latest_snapshot()?;
                    // Keep SDK clock locks on the worker. Local elapsed time only
                    // advances an SDK-computed age; no private-origin anchoring.
                    let age_sampled_at = monotonic_s();
                    let age_s = snapshot.as_ref().map(|s| session.snapshot_age_ns(s))
                        .transpose()?.map(|v| v as f64 * 1e-9).unwrap_or(f64::INFINITY);
                    let mut received = VecDeque::new();
                    if let Some(s) = &snapshot {
                        for event in events {
                            if event.generation != s.generation || event.connection_generation != s.connection_generation
                                || event.receive_sequence > s.receive_sequence { continue; }
                            let sampled_at = monotonic_s();
                            // Trusted SDK event receipt, checked against this
                            // object's current snapshot domain by the public API.
                            let token = FrameAgeToken { time_domain_id: s.time_domain_id.clone(),
                                generation: event.generation, receive_sequence: event.receive_sequence,
                                received_timestamp_ns: event.received_timestamp_ns };
                            let age_s = session.frame_age_ns(&token)? as f64 * 1e-9;
                            received.push_back(ReceivedInput { event, age_s, sampled_at });
                        }
                    }
                    let stats = session.stats()?;
                    Ok(Ingress { snapshot, stats, events: received, age_s, age_sampled_at, lost: 0 })
                })();
                if let (Some(link), Ok(next)) = (skeleton.as_mut(), &result) {
                    // Publish from this worker only; never from the control thread.
                    link.step(next.snapshot.as_ref(), next.stats.running && next.stats.connected,
                              next.age_s, next.age_sampled_at, &link_stats);
                }
                let mut slot = shared.lock();
                match result {
                    Ok(next) => {
                        if let Some(snapshot) = &next.snapshot { cursor = snapshot.receive_sequence; }
                        slot.snapshot = next.snapshot; slot.stats = next.stats;
                        slot.age_s = next.age_s; slot.age_sampled_at = next.age_sampled_at;
                        for event in next.events {
                            if slot.events.len() >= 512 { slot.events.pop_front(); slot.lost += 1; }
                            slot.events.push_back(event);
                        }
                    }
                    Err(error) => {
                        log::error!("[{worker_name}] Operator XR worker stopped: {error:#}");
                        slot.stats.running = false; slot.stats.connected = false;
                        slot.stats.last_error = Some(error.to_string());
                        break;
                    }
                }
            }
        });
        match spawned {
            Ok(worker) => self.worker = Some(worker),
            Err(error) => { self.shutdown(); return Err(error.into()); },
        }
        let bp = self.state.cfg.blueprint.clone();
        if bp.enabled {
            // display only: a UI failure never stops the command source
            match ui::UiThread::spawn(&self.name, bp, self.holomotion(), self.session.clone(), self.ui_shared.clone()) {
                Ok(t) => self.ui_thread = Some(t),
                Err(error) => log::warn!("[{}] Operator Blueprint UI not started: {error:#}", self.name),
            }
        }
        Ok(())
    }
    fn stop(&mut self) { self.shutdown(); }
    fn notify_fsm(&mut self, mode: &str) { self.state.notify_fsm(mode); }
    fn notify_refused(&mut self, reason: &str) { self.ui_shared.post_alert(reason); }
    fn poll(&mut self, state: Option<&RobotState>, now_ns: i64) -> SourceOutput {
        // A busy ingress writer never stalls the real-time thread. Age checking
        // still invalidates the cached sample if the worker stops making progress.
        if let Some(mut shared) = self.ingress.try_lock() {
            self.cache.snapshot = shared.snapshot.clone();
            self.cache.stats.clone_from(&shared.stats);
            self.cache.age_s = shared.age_s;
            self.cache.age_sampled_at = shared.age_sampled_at;
            self.cache.lost = shared.lost;
            self.cache.events.extend(shared.events.drain(..));
        }
        let inputs: Vec<_> = self.cache.events.drain(..).collect();
        if let (Some(rx), Some(holo)) = (&self.receiver, self.state.holo.as_mut()) {
            let (l, r) = (&self.link, &self.ref_stats);
            let snap = LinkSnapshot {
                sent: l.sent.load(Ordering::Relaxed), heartbeats: l.heartbeats.load(Ordering::Relaxed),
                send_drops: l.send_drops.load(Ordering::Relaxed), ref_rx: r.rx.load(Ordering::Relaxed),
                ref_bad: r.bad.load(Ordering::Relaxed), ref_overflow: r.overflow.load(Ordering::Relaxed),
            };
            holo.feed(std::iter::from_fn(|| rx.try_recv()), snap);
        }
        let invalidation = self.clock.observe().err().map(|e| e.to_string());
        let now = monotonic_s();
        let mut out = self.state.poll(OperatorTick {
            snapshot: self.cache.snapshot.as_ref(), stats: &self.cache.stats, inputs: &inputs,
            age_s: self.cache.age_s + now - self.cache.age_sampled_at,
            ingress_loss: self.cache.lost, invalidation: invalidation.as_deref(),
            state, now_ns, now,
        });
        if self.trace_xr && out.notices.iter().any(|n| n.contains("Operator XR stream stale")) {
            if let Some(snapshot) = &self.cache.snapshot {
                let age_ms = (self.cache.age_s + now - self.cache.age_sampled_at) * 1000.;
                let handoff_ms = (now - self.cache.age_sampled_at) * 1000.;
                out.notices.push(format!(
                    "XR diagnostics frame_id={} sdk_seq={} control_age_ms={age_ms:.1} handoff_age_ms={handoff_ms:.1} ref_rx={} ref_bad={} ref_overflow={}",
                    snapshot.frame.frame_id, snapshot.receive_sequence,
                    self.ref_stats.rx.load(Ordering::Relaxed),
                    self.ref_stats.bad.load(Ordering::Relaxed),
                    self.ref_stats.overflow.load(Ordering::Relaxed),
                ));
            }
        }
        out.info.insert("teleop_contract_version".into(), teleop::CONTRACT_VERSION.into());
        let connected = self.cache.stats.running && self.cache.stats.connected;
        if connected != self.vr_connected {
            self.vr_connected = connected;
            out.notices.push(if connected { NOTICE_CONNECTED } else { NOTICE_DISCONNECTED }.into());
        }
        self.ui_shared.take_notices(&mut out.notices);
        self.feed_ui(&out, now);
        if !self.holomotion() {
            for (name, value) in [("skeleton_sent", self.link.sent.load(Ordering::Relaxed)),
                ("skeleton_heartbeats", self.link.heartbeats.load(Ordering::Relaxed)),
                ("skeleton_send_drops", self.link.send_drops.load(Ordering::Relaxed))] {
                out.telemetry.insert(name.into(), hd_core::Telemetry::I64(value as i64));
            }
        }
        out
    }
}
impl Drop for OperatorSource { fn drop(&mut self) { self.shutdown(); } }

#[cfg(test)]
mod tests;
#[cfg(test)]
mod loopback;
#[cfg(test)]
mod holo_tests;

#[cfg(test)]
mod collection_tests;
