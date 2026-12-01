//! The policy-side control loop: controller, command sources, DAgger arbitration
//! and recording (port of `runtime/loop.py`), talking to the safety guard through a
//! [`GuardPort`]. One tick = one controller step.
//!
//! The guard (hd-guard) owns the HAL, the robot FSM and the model-independent safety
//! checks, and computes every non-ACTIVE command itself. It is either
//! * embedded ([`ControlLoop::new`], simulation / lockstep / hd-py): the loop drives it
//!   synchronously, in exactly the tick order of the single-process loop, or
//! * the separate `holodeploy-guard` process ([`ControlLoop::with_port`] with
//!   `hd_guard::IpcGuard`, real robot): the guard is the clock; `read` blocks for its
//!   State, the reply carries events / readiness / fault / PD target.
//!
//! Tick order (identical to Python in embedded mode):
//! 1. read state (guard), poll sources, arbitrate;
//! 2. drain posted events (episode events are applied immediately with their
//!    payload), then handle source + posted events (FSM events go to the guard,
//!    `activate` together with `Controller::activation_ready`);
//! 3. guard checks: HAL latch, proprioception (fault -> ESTOP), FSM timers;
//! 4. ACTIVE: controller step -> guard (safety filter, HAL); HOLD: controller
//!    `prepare()`; the guard writes all other modes' commands;
//! 5. feedback to sources, policy observation, episode recording;
//! 6. lockstep: advance simulated time; process mode: send the reply.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use crossbeam_channel::Receiver;
use hd_core::config::{as_f64, ValueExt};
use hd_core::{
    events, ActionAdapter, Announcer, CommandFrame, CommandRouter, CommandSource, Controller, ControllerInfo,
    EpisodeSink, EpisodeStart, JointCommand, PolicyObservation, RobotInterface, RobotSpec,
    RobotState, SourceOutput, SourceRole, SourceTick, Telemetry, TickExport, TickExporter,
    TickRecord,
};
use serde_yaml::Value;

use hd_guard::proto::Hello;
use hd_guard::{EmbeddedGuard, GuardConfig, GuardCore, GuardPort};

use crate::arbiter::{CommandArbiter, Decision};
use crate::fsm::{Mode, RobotFsm, Transition};
use crate::handle::{LoopCommand, LoopHandle, Shared, StatusSnapshot};
use crate::rt::{self, monotonic_ns, LatencyHistogram, RtSetup};

/// `runtime:` section of a profile. Python keys + real-time extensions.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopConfig {
    /// `control_hz` (default: controller `control_hz`)
    pub control_hz: Option<f64>,
    /// `activate_max_error_rad` (0.5): max leg joint error vs default pose to activate
    pub activate_max_error_rad: f64,
    /// `record_outside_active` (true)
    pub record_outside_active: bool,
    /// `auto_record_on_activate` (false): start an episode on every HOLD -> ACTIVE
    /// (unless one is already recording). An auto-started episode stops when the robot
    /// leaves ACTIVE (also on `hold` -> STANDUP/HOLD: one episode per activation); manual
    /// episodes keep running through STANDUP/HOLD. Manual toggles work as before.
    pub auto_record_on_activate: bool,
    /// `episode_postroll_s` (0): keep recording this long after an episode would end
    /// because the robot left ACTIVE (e-stop, damping, hold), so the robot's response
    /// (sinking into the gantry, re-standing) is in the episode. 0 = stop at once.
    pub episode_postroll_s: f64,
    /// `verbose` (true)
    pub verbose: bool,
    /// `safety`: overrides of `robot.safety`
    pub safety: Option<Value>,
    /// `pace_lockstep` (false): pace lockstep HALs at wall-clock rate
    pub pace_lockstep: bool,
    /// `rt_priority` (0 = normal scheduling): SCHED_FIFO priority of the control thread
    pub rt_priority: i32,
    /// `cpu_affinity` ([]): CPUs to pin the control thread to (int or list)
    pub cpu_affinity: Vec<usize>,
    /// `spin_us` (80): busy-wait window before each deadline
    pub spin_us: f64,
    /// `wait_state_timeout_s` (5.0)
    pub wait_state_timeout_s: f64,
    /// `shutdown_damp_s` (0.5): damping time before closing a real transport
    pub shutdown_damp_s: f64,
    /// `activate_wait_s` (1.0): an `activate` the controller is not ready for yet
    /// (`Controller::activation_ready`, e.g. SONIC's background plan) is held this long
    /// and forwarded as soon as the controller is ready; then refused
    pub activate_wait_s: f64,
    pub hold_prepare_s: f64,
    /// the profile's `guard:` mapping for an embedded guard core (`hold_gains`,
    /// `gain_blend_s`, ...; None = defaults). Not part of `runtime:`.
    pub guard: Option<Value>,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            control_hz: None,
            activate_max_error_rad: 0.5,
            record_outside_active: true,
            auto_record_on_activate: false,
            episode_postroll_s: 0.0,
            verbose: true,
            safety: None,
            pace_lockstep: false,
            rt_priority: 0,
            cpu_affinity: vec![],
            spin_us: 80.0,
            wait_state_timeout_s: 5.0,
            shutdown_damp_s: 0.5,
            activate_wait_s: 1.0,
            hold_prepare_s: 0.0,
            guard: None,
        }
    }
}

impl LoopConfig {
    /// Parse the `runtime:` mapping (missing / null -> defaults).
    pub fn from_value(cfg: &Value) -> Self {
        let d = Self::default();
        let cpu_affinity = match cfg.at("cpu_affinity") {
            Some(Value::Sequence(s)) => s.iter().filter_map(as_f64).map(|c| c as usize).collect(),
            Some(v) => as_f64(v).map(|c| vec![c as usize]).unwrap_or_default(),
            None => vec![],
        };
        Self {
            control_hz: cfg.at("control_hz").and_then(as_f64),
            activate_max_error_rad: cfg.f64_or("activate_max_error_rad", d.activate_max_error_rad),
            record_outside_active: cfg.bool_or("record_outside_active", d.record_outside_active),
            auto_record_on_activate: cfg
                .bool_or("auto_record_on_activate", d.auto_record_on_activate),
            episode_postroll_s: cfg
                .f64_or("episode_postroll_s", d.episode_postroll_s)
                .max(0.0),
            verbose: cfg.bool_or("verbose", d.verbose),
            safety: cfg.at("safety").filter(|v| v.is_mapping()).cloned(),
            pace_lockstep: cfg.bool_or("pace_lockstep", d.pace_lockstep),
            rt_priority: cfg.i64_or("rt_priority", 0) as i32,
            cpu_affinity,
            spin_us: cfg.f64_or("spin_us", d.spin_us),
            wait_state_timeout_s: cfg.f64_or("wait_state_timeout_s", d.wait_state_timeout_s),
            shutdown_damp_s: cfg.f64_or("shutdown_damp_s", d.shutdown_damp_s),
            activate_wait_s: cfg.f64_or("activate_wait_s", d.activate_wait_s),
            hold_prepare_s: cfg
                .at("hold_prepare_s")
                .map(|value| as_f64(value).unwrap_or(f64::NAN))
                .unwrap_or(d.hold_prepare_s),
            guard: None,
        }
    }

    /// Settings of an embedded guard core.
    pub fn guard_config(&self) -> GuardConfig {
        let guard =
            GuardConfig::from_values(&Value::Null, self.guard.as_ref().unwrap_or(&Value::Null));
        GuardConfig {
            control_hz: self.control_hz,
            activate_max_error_rad: self.activate_max_error_rad,
            shutdown_damp_s: self.shutdown_damp_s,
            safety: self.safety.clone(),
            ..guard
        }
    }
}

/// Loop statistics (Python `LoopStats` + latency histograms).
#[derive(Clone, Debug, Default)]
pub struct LoopStats {
    pub ticks: u64,
    pub overruns: u64,
    pub max_step_ms: f64,
    /// EMA over ~500 ticks, like Python
    pub mean_step_ms: f64,
    pub last_fault: Option<String>,
    /// `"SRC -> DST (reason)"`
    pub transitions: Vec<String>,
    /// duration of `tick()`
    pub step_latency: LatencyHistogram,
    /// wake-up lateness vs. absolute deadline (realtime pacing only)
    pub wake_latency: LatencyHistogram,
}

/// The control loop. Owns the guard port, controller, sources, arbiter and recorder.
pub struct ControlLoop {
    robot: RobotSpec,
    port: Box<dyn GuardPort>,
    controller: Box<dyn Controller>,
    ctrl_info: ControllerInfo,
    stream_model_identity: String,
    sources: Vec<Box<dyn CommandSource>>,
    arbiter: CommandArbiter,
    sink: Option<Box<dyn EpisodeSink>>,
    cfg: LoopConfig,
    control_hz: f64,
    dt: f64,
    target_q: Vec<f64>,
    seen_port_fault: Option<String>,
    /// deadline (runtime s) of an `activate` waiting for `activation_ready`
    pending_activate: Option<f64>,
    pending_hold: Option<f64>,
    step_stats: crate::step_stats::StepStats,
    logger: hd_guard::evlog::AsyncLog,
    rx: Receiver<LoopCommand>,
    shared: Arc<Shared>,
    stats: LoopStats,
    last_decision: Option<Decision>,
    last_state: Option<RobotState>,
    last_cmd: Option<JointCommand>,
    t_sim_ns: i64,
    outs: Vec<SourceOutput>,
    rt_setup: RtSetup,
    link_error: Option<String>,
    started: bool,
    shut_down: bool,
    /// the running episode was started by `auto_record_on_activate`
    auto_episode: bool,
    /// ACTIVE on the controller's standing reference (`stand` sub-mode)
    stand: bool,
    /// a `stand` sent `activate` from HOLD: the next HOLD -> ACTIVE (the process guard
    /// reports it on a later tick) enters stand. Cleared by any other activate / transition.
    stand_pending: bool,
    /// pending end of the running episode (post-roll): (deadline s, outcome, reason)
    postroll_stop: Option<(f64, Option<&'static str>, String)>,
    source_names: Vec<String>,
    /// per-tick robot stream export (`robot_stream:`), see [`ControlLoop::set_exporter`]
    exporter: Option<Box<dyn TickExporter>>,
    /// episode events of the current tick for the robot stream (`episode_event` codes)
    stream_events: Vec<u8>,
    action_adapters: Vec<Box<dyn ActionAdapter>>,
    command_router: Option<Box<dyn CommandRouter>>,
    /// spoken mode / connection feedback, see [`ControlLoop::set_announcer`]
    announcer: Option<Box<dyn Announcer>>,
    /// `ready` announced (first tick with a robot state)
    announced_ready: bool,
}

fn payload_get<'a>(p: &'a BTreeMap<String, String>, k: &str) -> Option<&'a str> {
    p.get(k).map(String::as_str)
}

fn telemetry_json(t: &Telemetry) -> serde_json::Value {
    // NaN / inf -> null
    let num = |x: f64| {
        serde_json::Number::from_f64(x)
            .map(serde_json::Value::Number)
            .unwrap_or_default()
    };
    match t {
        Telemetry::F64(x) => num(*x),
        Telemetry::I64(x) => (*x).into(),
        Telemetry::Vec(v) => v.iter().map(|&x| num(x)).collect(),
        Telemetry::Str(x) => x.clone().into(),
    }
}

fn panic_msg(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".into())
}

impl ControlLoop {
    /// Single process: the guard core runs embedded around `hal`.
    /// `runtime` is the profile's `runtime:` mapping (Null for defaults).
    pub fn new(
        robot: RobotSpec,
        hal: Box<dyn RobotInterface>,
        controller: Box<dyn Controller>,
        sources: Vec<Box<dyn CommandSource>>,
        arbiter: CommandArbiter,
        sink: Option<Box<dyn EpisodeSink>>,
        runtime: &Value,
    ) -> Result<Self> {
        Self::with_config(
            robot,
            hal,
            controller,
            sources,
            arbiter,
            sink,
            LoopConfig::from_value(runtime),
        )
    }

    /// Single process with an explicit [`LoopConfig`] (embedded guard).
    pub fn with_config(
        robot: RobotSpec,
        hal: Box<dyn RobotInterface>,
        controller: Box<dyn Controller>,
        sources: Vec<Box<dyn CommandSource>>,
        arbiter: CommandArbiter,
        sink: Option<Box<dyn EpisodeSink>>,
        cfg: LoopConfig,
    ) -> Result<Self> {
        let info = controller.info();
        let target_q = if info.default_q.is_empty() {
            robot.stand_q.clone()
        } else {
            info.default_q.clone()
        };
        if target_q.len() != robot.num_joints() {
            bail!(
                "controller default_q has {} joints, robot {} has {}",
                target_q.len(),
                robot.name,
                robot.num_joints()
            );
        }
        let mut core = GuardCore::new(robot.clone(), hal, target_q, cfg.guard_config())?;
        core.set_verbose(false); // the loop logs transitions itself
        Self::with_port(
            robot,
            Box::new(EmbeddedGuard::new(core)),
            controller,
            sources,
            arbiter,
            sink,
            cfg,
        )
    }

    /// Loop over any guard port (process mode: `hd_guard::IpcGuard`).
    pub fn with_port(
        robot: RobotSpec,
        port: Box<dyn GuardPort>,
        controller: Box<dyn Controller>,
        sources: Vec<Box<dyn CommandSource>>,
        arbiter: CommandArbiter,
        sink: Option<Box<dyn EpisodeSink>>,
        cfg: LoopConfig,
    ) -> Result<Self> {
        let names: Vec<&str> = sources.iter().map(|s| s.name()).collect();
        if names
            != arbiter
                .source_names()
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        {
            bail!(
                "arbiter was built for sources {:?}, loop got {:?}",
                arbiter.source_names(),
                names
            );
        }
        let ctrl_info = controller.info();
        let stream_model_identity = if ctrl_info.model_sha256.is_empty() {
            String::new()
        } else {
            serde_json::to_string(&ctrl_info.model_sha256)?
        };
        let control_hz = cfg.control_hz.unwrap_or(ctrl_info.control_hz);
        if !(control_hz > 0.0 && control_hz.is_finite()) {
            bail!("control_hz must be > 0 (got {control_hz})");
        }
        if !(cfg.hold_prepare_s >= 0.0 && cfg.hold_prepare_s.is_finite()) {
            bail!("runtime.hold_prepare_s must be finite and >= 0");
        }
        let n = robot.num_joints();
        let target_q = if ctrl_info.default_q.is_empty() {
            robot.stand_q.clone()
        } else {
            ctrl_info.default_q.clone()
        };
        if target_q.len() != n {
            bail!(
                "controller default_q has {} joints, robot {} has {n}",
                target_q.len(),
                robot.name
            );
        }
        let step_stats = crate::step_stats::StepStats::new(
            &robot.joint_names,
            hd_guard::SafetyConfig::resolve(&robot.safety, cfg.safety.as_ref())
                .step_stats_threshold,
        );
        let (shared, rx) = Shared::new(sink.is_some());
        {
            let mut s = shared.status.lock();
            s.arbiter_mode = arbiter.mode.name().into();
            s.controller = ctrl_info.name.clone();
            s.timing.control_hz = control_hz;
            s.guard_mode = port.kind().to_string();
        }
        let outs = vec![SourceOutput::default(); sources.len()];
        let source_names = sources.iter().map(|s| s.name().to_string()).collect();
        Ok(Self {
            robot,
            port,
            controller,
            ctrl_info,
            stream_model_identity,
            sources,
            arbiter,
            sink,
            cfg,
            control_hz,
            dt: 1.0 / control_hz,
            target_q,
            seen_port_fault: None,
            pending_activate: None,
            pending_hold: None,
            step_stats,
            logger: hd_guard::evlog::AsyncLog::new("holodeploy", None, 1024),
            rx,
            shared,
            stats: LoopStats::default(),
            last_decision: None,
            last_state: None,
            last_cmd: None,
            t_sim_ns: 0,
            outs,
            rt_setup: RtSetup::default(),
            link_error: None,
            started: false,
            shut_down: false,
            auto_episode: false,
            stand: false,
            stand_pending: false,
            postroll_stop: None,
            source_names,
            exporter: None,
            stream_events: Vec::with_capacity(4),
            action_adapters: vec![],
            command_router: None,
            announcer: None,
            announced_ready: false,
        })
    }

    pub fn set_action_adapters(&mut self, adapters: Vec<Box<dyn ActionAdapter>>) {
        self.action_adapters = adapters;
    }
    pub fn set_command_router(&mut self, router: Box<dyn CommandRouter>) {
        self.command_router = Some(router);
    }
    fn adapt_action(&mut self, frame: &mut CommandFrame, now_ns: i64) -> Result<()> {
        let Some(mut action) = frame.action.clone() else {
            return Ok(());
        };
        action.validate(now_ns)?;
        if self.ctrl_info.capabilities.accepts(&action.spec).is_err() {
            let adapter = self
                .action_adapters
                .iter_mut()
                .find(|a| a.input_spec().accepts(&action.spec).is_ok())
                .ok_or_else(|| anyhow!("no registered ActionAdapter for {}", action.spec.schema))?;
            let input_deadline = action.valid_until_ns;
            action = adapter.adapt(&action, now_ns)?;
            if action.valid_until_ns > input_deadline {
                bail!("ActionAdapter extended source validity");
            }
            adapter.output_spec().accepts(&action.spec)?;
            action.validate(now_ns)?;
        }
        self.ctrl_info.capabilities.accepts(&action.spec)?;
        frame.stamp_ns = now_ns;
        action.apply_to_legacy(frame, now_ns)?;
        frame.action = Some(action);
        Ok(())
    }

    // ------------------------------------------------------------------ external API
    /// Thread-safe handle (event queue, status, stop).
    pub fn handle(&self) -> LoopHandle {
        LoopHandle {
            shared: self.shared.clone(),
        }
    }

    /// Queue an event (same path as [`LoopHandle`]).
    pub fn post_event(&self, name: &str, payload: BTreeMap<String, String>) {
        let _ = self.shared.tx.send(LoopCommand::Event {
            name: name.into(),
            payload,
        });
    }

    pub fn request_stop(&self) {
        self.shared.stop.store(true, Ordering::Release);
    }

    /// Python `status()`: snapshot built from the current loop state.
    pub fn status(&self) -> StatusSnapshot {
        let mut s = self.shared.status.lock().clone();
        self.fill_status(&mut s, true);
        s
    }

    pub fn status_json(&self) -> String {
        self.status().to_json().to_string()
    }

    /// Robot FSM (process mode: a mirror of the guard's FSM).
    pub fn fsm(&self) -> &RobotFsm {
        self.port.fsm()
    }
    pub fn mode(&self) -> Mode {
        self.port.mode()
    }
    /// The guard port (embedded core or IPC client).
    pub fn guard(&self) -> &dyn GuardPort {
        self.port.as_ref()
    }
    pub fn stats(&self) -> &LoopStats {
        &self.stats
    }
    /// Would-clip statistics of the controller's per-tick target steps.
    pub fn step_stats(&self) -> &crate::step_stats::StepStats {
        &self.step_stats
    }
    pub fn config(&self) -> &LoopConfig {
        &self.cfg
    }
    pub fn robot(&self) -> &RobotSpec {
        &self.robot
    }
    pub fn controller_info(&self) -> &ControllerInfo {
        &self.ctrl_info
    }
    pub fn arbiter(&self) -> &CommandArbiter {
        &self.arbiter
    }
    pub fn sink(&self) -> Option<&dyn EpisodeSink> {
        self.sink.as_deref()
    }
    pub fn last_decision(&self) -> Option<&Decision> {
        self.last_decision.as_ref()
    }
    pub fn last_state(&self) -> Option<&RobotState> {
        self.last_state.as_ref()
    }
    /// Last post-filter command written to the HAL (None when nothing was commanded).
    pub fn last_cmd(&self) -> Option<&JointCommand> {
        self.last_cmd.as_ref()
    }
    /// Target pose of STANDUP/HOLD (controller default, else robot stand pose).
    pub fn target_q(&self) -> &[f64] {
        &self.target_q
    }
    pub fn control_hz(&self) -> f64 {
        self.control_hz
    }
    pub fn dt(&self) -> f64 {
        self.dt
    }
    /// Result of the real-time thread setup (after `run`).
    pub fn rt_setup(&self) -> &RtSetup {
        &self.rt_setup
    }
    /// Export one sample per tick (`robot_stream:`; hd-io `ZmqRobotStream`). The
    /// exporter is called on the control thread and must never block.
    pub fn set_exporter(&mut self, exporter: Box<dyn TickExporter>) {
        self.exporter = Some(exporter);
    }

    /// Spoken feedback on FSM / stand-teleop changes, refusals and source notices
    /// (`announce:`; hd-hal-unitree `TtsAnnouncer`). Called on the control thread.
    pub fn set_announcer(&mut self, announcer: Box<dyn Announcer>) {
        self.announcer = Some(announcer);
    }

    fn announce(&mut self, key: &str) {
        if let Some(a) = self.announcer.as_mut() {
            a.announce(key);
        }
    }

    /// Pace lockstep HALs at wall-clock rate (Python `loop.pace_lockstep = True`).
    pub fn set_pace_lockstep(&mut self, on: bool) {
        self.cfg.pace_lockstep = on;
    }

    // ------------------------------------------------------------------ helpers
    /// Runtime clock: simulated time for lockstep HALs, else `CLOCK_MONOTONIC`.
    pub fn now_ns(&self) -> i64 {
        if self.port.lockstep() {
            self.t_sim_ns
        } else {
            monotonic_ns()
        }
    }

    /// Operator log line. Never writes from the control thread itself: the line is
    /// handed to a background thread (bounded queue; dropped + counted when full).
    fn log(&self, msg: &str) {
        if self.cfg.verbose {
            if log::log_enabled!(log::Level::Info) {
                // an installed logger decides where it goes (hd-py / tests)
                log::info!("{msg}");
            } else {
                self.logger.print(format!("[holodeploy] {msg}"));
            }
        } else {
            log::debug!("{msg}");
        }
    }

    /// A refused / cancelled FSM request: operator log line, and the sources' display
    /// hook (`CommandSource::notify_refused`, non-blocking by contract).
    fn refused(&mut self, why: &str) {
        self.log(why);
        self.announce("refused");
        for src in self.sources.iter_mut() {
            src.notify_refused(why);
        }
    }

    /// Log lines dropped because the logger queue was full.
    pub fn log_dropped(&self) -> u64 {
        self.logger.dropped()
    }

    fn sources_ready(&self) -> std::result::Result<(), String> {
        for src in &self.sources {
            catch_unwind(AssertUnwindSafe(|| src.activation_ready()))
                .unwrap_or_else(|p| {
                    Err(format!(
                        "activation gate panicked: {}",
                        panic_msg(p.as_ref())
                    ))
                })
                .map_err(|why| format!("{}: {why}", src.name()))?;
        }
        Ok(())
    }

    fn activation_ready(&mut self, s: &RobotState) -> std::result::Result<(), String> {
        self.sources_ready()?;
        let ctrl = &mut self.controller;
        catch_unwind(AssertUnwindSafe(|| ctrl.activation_ready(s))).unwrap_or_else(|p| {
            Err(format!(
                "activation_ready panicked: {}",
                panic_msg(p.as_ref())
            ))
        })
    }

    /// Apply the policy-side effects of every transition the guard reported.
    fn process_transitions(&mut self, st: Option<&RobotState>, now: f64) {
        loop {
            let trs = self.port.take_transitions();
            if trs.is_empty() {
                break;
            }
            for tr in trs {
                self.on_transition(tr, st, now);
            }
        }
        for r in self.port.take_refused() {
            self.refused(&r);
        }
        self.sync_fault();
    }

    /// Mirror a new guard fault into `stats.last_fault`.
    fn sync_fault(&mut self) {
        let f = self.port.last_fault();
        if f.is_some() && f != self.seen_port_fault {
            self.stats.last_fault.clone_from(&f);
        }
        self.seen_port_fault = f;
    }

    fn on_transition(&mut self, tr: Transition, st: Option<&RobotState>, now: f64) {
        let msg = tr.to_string();
        self.log(&msg);
        self.stats.transitions.push(msg);
        for src in self.sources.iter_mut() {
            src.notify_fsm(tr.dst.name());
        }
        if let Some(sink) = self.sink.as_mut() {
            let data = BTreeMap::from([
                ("src".to_string(), tr.src.name().to_string()),
                ("dst".to_string(), tr.dst.name().to_string()),
                ("reason".to_string(), tr.reason.clone()),
            ]);
            sink.log_event("fsm", &data);
            if tr.reason.contains("latch")
                || tr.reason.contains("hal:")
                || tr.reason.contains("policy lost")
            {
                let mut d = data.clone();
                d.insert("latch".into(), self.port.latch().unwrap_or_default());
                sink.log_event("guard_latch", &d);
            }
        }
        if tr.dst == Mode::Active {
            if let Some(st) = st {
                let res = catch_unwind(AssertUnwindSafe(|| self.controller.reset(st)))
                    .unwrap_or_else(|p| Err(anyhow!("panic: {}", panic_msg(p.as_ref()))));
                if let Err(e) = res {
                    // a failed reset is a safety fault (the guard goes to ESTOP)
                    let reason = format!("controller reset failed: {e}");
                    self.port.fault(now, &reason);
                    self.sync_fault();
                    self.stats.last_fault = Some(format!("controller: {e}"));
                    return;
                }
                self.arbiter.reset();
                self.step_stats.reset();
                for src in self.sources.iter_mut() {
                    src.request_reset();
                }
                // a post-roll still running belongs to the previous activation
                self.finish_postroll();
                if std::mem::take(&mut self.stand_pending) {
                    self.enter_stand(now, "STAND");
                } else if self.cfg.auto_record_on_activate
                    && self.sink.as_ref().is_some_and(|s| !s.recording())
                {
                    self.start_episode(&BTreeMap::new(), true);
                }
            }
        }
        if tr.dst != Mode::Active {
            self.stand = false;
            self.stand_pending = false;
            self.pending_hold = None;
        }
        if !self.stand {
            self.announce(tr.dst.name());
        }
        // leaving ACTIVE for DAMPING / PASSIVE / ESTOP ends any episode (Python parity);
        // auto-started episodes also end on ACTIVE -> STANDUP/HOLD (one per activation)
        let idle = matches!(tr.dst, Mode::Estop | Mode::Damping | Mode::Passive);
        if tr.src == Mode::Active && tr.dst != Mode::Active && (idle || self.auto_episode) {
            let outcome = if tr.dst == Mode::Estop {
                Some("failure")
            } else {
                None
            };
            let why = format!("{} -> {}", tr.src.name(), tr.dst.name());
            let recording = self.sink.as_ref().is_some_and(|s| s.recording());
            if recording && self.cfg.episode_postroll_s > 0.0 {
                self.log(&format!(
                    "episode post-roll {:.1} s ({why})",
                    self.cfg.episode_postroll_s
                ));
                self.postroll_stop = Some((now + self.cfg.episode_postroll_s, outcome, why));
            } else {
                self.stop_episode(outcome, &why);
            }
        }
    }

    /// ACTIVE teleop / fresh activation -> stand: the controller tracks its standing
    /// reference; sources see the virtual `STAND` mode (no freeze / hold supervision,
    /// the headset click means "teleop"). An auto-recorded episode ends here.
    fn enter_stand(&mut self, now: f64, announcement: &str) {
        self.controller.set_stand(true);
        self.stand = true;
        for src in self.sources.iter_mut() {
            src.notify_fsm("STAND");
        }
        self.log("stand: controller standing reference");
        self.announce(announcement);
        if self.auto_episode {
            self.postroll_stop = Some((now + self.cfg.episode_postroll_s, None, "ACTIVE -> STAND".into()));
        }
    }

    fn prepare_hold(&mut self, state: Option<&RobotState>, now: f64) -> bool {
        if self.cfg.hold_prepare_s <= 0.0 || self.port.mode() != Mode::Active {
            return false;
        }
        if self.pending_hold.is_some() {
            return true;
        }
        let ready = state.map_or_else(
            || Err("no robot state".to_string()),
            |state| {
                catch_unwind(AssertUnwindSafe(|| self.controller.stand_ready(state)))
                    .unwrap_or_else(|panic| Err(format!("stand_ready panicked: {}", panic_msg(panic.as_ref()))))
            },
        );
        if let Err(reason) = ready {
            self.log(&format!("HOLD preparation unavailable: {reason}; requesting guard HOLD"));
            return false;
        }
        if !self.stand {
            self.enter_stand(now, "HOLD_PREPARE");
        } else {
            self.announce("HOLD_PREPARE");
        }
        self.pending_hold = Some(now + self.cfg.hold_prepare_s);
        self.log(&format!(
            "preparing HOLD: controller STAND for {:.1} s, then guard HOLD; policy remains active during preparation",
            self.cfg.hold_prepare_s
        ));
        true
    }

    /// `stand` event: HOLD -> ACTIVE on the standing reference, or teleop -> stand.
    fn stand_event(&mut self, st: Option<&RobotState>, now: f64) {
        let ready = match st {
            Some(s) => catch_unwind(AssertUnwindSafe(|| self.controller.stand_ready(s)))
                .unwrap_or_else(|p| Err(format!("stand_ready panicked: {}", panic_msg(p.as_ref())))),
            None => Err("no robot state".into()),
        };
        match self.port.mode() {
            Mode::Active if self.stand => {}
            Mode::Active => match ready {
                Ok(()) => self.enter_stand(now, "STAND"),
                Err(why) => {
                    // e.g. a frozen-reference stand request: never stay frozen in ACTIVE
                    self.refused(&format!("stand refused: {why}; requesting hold"));
                    if let Some(why) = self.port.event(events::HOLD, now, Ok(())) {
                        self.refused(&why);
                    }
                    self.process_transitions(st, now);
                }
            },
            Mode::Hold => {
                // the guard's own activation gates (leg error, latch, ...) still apply;
                // source reference gates do not: the stand reference is the controller's
                self.pending_activate = None;
                self.stand_pending = ready.is_ok();
                if let Some(why) = self.port.event(events::ACTIVATE, now, ready) {
                    self.stand_pending = false;
                    self.refused(&format!("stand refused: {why}"));
                }
                self.process_transitions(st, now);
            }
            m => self.refused(&format!("stand refused in {}", m.name())),
        }
    }

    /// `activate` in stand: switch to the live reference after the normal source /
    /// controller activation gates (the FSM stays ACTIVE).
    fn leave_stand(&mut self, st: Option<&RobotState>) {
        let ready = match st {
            Some(s) => self.activation_ready(s),
            None => Err("no robot state".into()),
        };
        if let Err(why) = ready {
            self.refused(&format!("teleop refused: {why}"));
            return;
        }
        self.pending_hold = None;
        self.controller.set_stand(false);
        self.stand = false;
        for src in self.sources.iter_mut() {
            src.notify_fsm("ACTIVE");
        }
        self.log("stand -> teleop: live reference");
        self.announce("ACTIVE");
        self.finish_postroll();
        if self.cfg.auto_record_on_activate && self.sink.as_ref().is_some_and(|s| !s.recording()) {
            self.start_episode(&BTreeMap::new(), true);
        }
    }

    /// Stop the running episode (if any) now.
    fn stop_episode(&mut self, outcome: Option<&str>, why: &str) {
        self.postroll_stop = None;
        let Some(sink) = self.sink.as_mut() else {
            return;
        };
        if sink.recording() {
            let id = sink.stop(outcome);
            let manual = !std::mem::take(&mut self.auto_episode);
            let id = id.unwrap_or_else(|| "None".into());
            self.log(&format!("episode stopped ({why}): {id}"));
            if manual {
                self.announce("episode_stopped");
            }
        }
    }

    /// End a pending post-roll immediately (new activation, manual episode event).
    fn finish_postroll(&mut self) {
        if let Some((_, outcome, why)) = self.postroll_stop.take() {
            self.stop_episode(outcome, &why);
        }
    }

    /// End the post-roll once its deadline passed.
    fn check_postroll(&mut self, now: f64) {
        if self
            .postroll_stop
            .as_ref()
            .is_some_and(|(deadline, _, _)| now >= *deadline)
        {
            self.finish_postroll();
        }
    }

    fn start_episode(&mut self, payload: &BTreeMap<String, String>, auto: bool) {
        let selected_policy = self.controller.selected_policy().map(String::from);
        let meta = EpisodeStart {
            task: payload_get(payload, "task").map(String::from),
            instruction: payload_get(payload, "instruction").map(String::from),
            operator: payload_get(payload, "operator").map(String::from),
            mode: self.arbiter.mode.name().to_string(),
            sources: self.source_names.clone(),
            auto,
        };
        let Some(sink) = self.sink.as_mut() else {
            return;
        };
        match sink.start(meta) {
            Ok(id) => {
                if let Some(policy) = selected_policy {
                    sink.log_event("session_policy", &BTreeMap::from([("policy_id".into(), policy)]));
                }
                self.auto_episode = auto;
                let how = if auto { " (auto, on activate)" } else { "" };
                self.log(&format!("episode started{how}: {id}"));
                if !auto {
                    self.announce("episode_started");
                }
            }
            Err(e) => self.log(&format!("episode start failed: {e}")),
        }
    }

    fn episode_event(&mut self, ev: &str, payload: &BTreeMap<String, String>) {
        // manual episode control takes over from a pending post-roll
        self.finish_postroll();
        let Some(recording) = self.sink.as_ref().map(|s| s.recording()) else {
            return;
        };
        let ev = if ev == events::EPISODE_TOGGLE {
            if recording {
                events::EPISODE_STOP
            } else {
                events::EPISODE_START
            }
        } else {
            ev
        };
        if ev == events::EPISODE_START {
            if !recording {
                self.start_episode(payload, false);
            }
            return;
        }
        let outcome: Option<String> = match ev {
            events::EPISODE_SUCCESS => Some("success".into()),
            events::EPISODE_FAILURE => Some("failure".into()),
            events::EPISODE_DISCARD => Some("discarded".into()),
            events::EPISODE_STOP => payload_get(payload, "outcome").map(String::from),
            _ => return,
        };
        let sink = self.sink.as_mut().expect("sink");
        if recording {
            let id = sink.stop(outcome.as_deref());
            let manual = !std::mem::take(&mut self.auto_episode);
            self.log(&format!(
                "episode stopped: {} outcome={}",
                id.as_deref().unwrap_or("None"),
                outcome.as_deref().unwrap_or("None")
            ));
            if manual {
                self.announce("episode_stopped");
            }
        } else if let Some(o) = outcome {
            sink.label_last(&o);
            self.log(&format!("labelled last episode: {o}"));
        }
    }

    // ------------------------------------------------------------------ tick
    /// One control tick.
    pub fn tick(&mut self) {
        let tick_entered = monotonic_ns();
        let mut t_start = tick_entered;
        let st = match self.port.read() {
            Ok(s) => s,
            Err(e) => {
                // process mode: the guard is gone / silent. It damps on its own; we stop.
                self.log(&format!("guard link failed: {e:#}"));
                self.announce("guard_lost");
                self.stats.last_fault = Some(format!("guard link: {e:#}"));
                self.link_error = Some(format!("{e:#}"));
                self.shared.stop.store(true, Ordering::Release);
                return;
            }
        };
        let guard_paced = self.port.externally_paced();
        if guard_paced {
            t_start = monotonic_ns(); // do not count the wait for the guard's State
        }
        let now_ns = self.now_ns();
        let now = now_ns as f64 * 1e-9;
        // guard-initiated transitions reported with this State (process mode)
        self.process_transitions(st.as_ref(), now);
        self.check_postroll(now);
        if !self.announced_ready && st.is_some() {
            // guard connected and the robot state flowing: the robot takes a standup now
            self.announced_ready = true;
            self.announce("ready");
        }

        // 1. sources + arbitration
        for i in 0..self.sources.len() {
            let src = &mut self.sources[i];
            let r = catch_unwind(AssertUnwindSafe(|| src.poll(st.as_ref(), now_ns)));
            self.outs[i] = match r {
                Ok(o) => o,
                Err(p) => {
                    let msg = format!(
                        "source {} failed: {}",
                        self.sources[i].name(),
                        panic_msg(p.as_ref())
                    );
                    self.log(&msg);
                    SourceOutput::default()
                }
            };
        }
        self.log_source_notices();
        let mut decision = self.arbiter.decide(&self.outs, now_ns);
        if self.stand {
            // stand sub-mode: walk on any human source's sticks (priority order)
            decision.frame.velocity = self.arbiter.human_velocity(&self.outs);
        }
        let typed_composition = self.sources.iter().any(|s| s.action_spec().is_some());
        let selected_input = match decision.actor {
            crate::Actor::Human => decision.human.is_some(),
            crate::Actor::Policy => decision.policy.is_some(),
            crate::Actor::None => false,
        };
        // Legacy arbitration labels missing-human fallback as Human. Typed
        // compositions require a real producer before granting any actuator ownership.
        if typed_composition && !selected_input {
            decision.actor = crate::Actor::None;
            decision.intervention = false;
        }
        // An ownership transition may explicitly hand SONIC back to a legacy
        // human stream. Disappearance/idle is never a handback request.
        let was_external = self.last_decision.as_ref().is_some_and(|d| {
            d.frame
                .action
                .as_ref()
                .is_some_and(|a| a.spec.schema == hd_core::SONIC_LATENT_SCHEMA)
        });
        let live_owner_changed = self.last_decision.as_ref().is_some_and(|d| {
            decision.actor != crate::Actor::None
                && (d.actor != decision.actor || d.frame.source != decision.frame.source)
        });
        if was_external && live_owner_changed {
            decision.frame.events.release_external_action = true;
        }
        let lost_typed_owner = (typed_composition
            || self
                .last_decision
                .as_ref()
                .is_some_and(|d| d.frame.action.is_some()))
            && decision.actor == crate::Actor::None;
        let input_error = if lost_typed_owner {
            Some("typed action producer is unavailable".to_string())
        } else {
            self.adapt_action(&mut decision.frame, now_ns)
                .err()
                .map(|e| e.to_string())
        };
        if let Some(reason) = &input_error {
            self.pending_activate = None;
            if self.port.mode() == Mode::Active {
                self.port.fault(now, &format!("action contract: {reason}"));
                self.sync_fault();
                self.stats.last_fault = Some(format!("action contract: {reason}"));
                self.process_transitions(st.as_ref(), now);
            }
            self.refused(&format!("action refused: {reason}"));
        }
        if input_error.is_none() {
            // controllers whose activation depends on the command stream (HoloMotion)
            let ctrl = &mut self.controller;
            let frame = &decision.frame;
            if catch_unwind(AssertUnwindSafe(|| ctrl.observe_command(frame))).is_err() {
                self.log("controller observe_command() panicked (ignored)");
            }
        }
        let mut evs = std::mem::take(&mut decision.events);
        let n_source_events = evs.len();
        self.stream_events.clear();

        // 2. events
        while let Ok(cmd) = self.rx.try_recv() {
            match cmd {
                LoopCommand::Event { name, payload } => {
                    if events::EPISODE.contains(&name.as_str()) {
                        self.stream_events
                            .extend(hd_core::stream_export::episode_event::code(&name));
                        self.episode_event(&name, &payload);
                    } else {
                        evs.push(name);
                    }
                }
                LoopCommand::LabelLast(outcome) => {
                    if let Some(sink) = self.sink.as_mut() {
                        sink.label_last(&outcome);
                        self.log(&format!("labelled last episode: {outcome}"));
                    }
                }
            }
        }
        let selecting = evs.iter().any(|event| event.starts_with(events::POLICY_SELECT_PREFIX));
        let finishing = evs.iter().any(|event| event == events::SESSION_CLIP_FINISHED);
        if selecting || finishing { self.pending_activate = None; }
        // an earlier `activate` waiting for the controller (e.g. SONIC's background plan)
        if let Some(deadline) = self.pending_activate {
            if self.port.mode() != Mode::Hold
                || evs.iter().any(|e| events::FSM.contains(&e.as_str()))
            {
                self.pending_activate = None;
            } else if let Err(why) = self.sources_ready() {
                self.pending_activate = None;
                self.refused(&format!("activate cancelled: {why}"));
            } else if let Some(s) = &st {
                let ready = self.activation_ready(s);
                if ready.is_ok() || now >= deadline {
                    self.pending_activate = None;
                    if let Some(why) = self.port.event(events::ACTIVATE, now, ready) {
                        self.refused(&why);
                    }
                    self.process_transitions(st.as_ref(), now);
                }
            }
        }
        let protective = evs
            .iter()
            .any(|e| [events::DAMP, events::ESTOP, events::ZERO_TORQUE].contains(&e.as_str()));
        let stopping = protective || evs.iter().any(|event| event == events::HOLD);
        for ev in &evs {
            let ev = ev.as_str();
            if ev == events::ACTIVATE && (selecting || finishing) {
                self.refused("selection/clip completion and activation require separate ticks; center sticks, then press A again");
                continue;
            }
            if let Some(id) = ev.strip_prefix(events::POLICY_SELECT_PREFIX) {
                let source = self.sources.iter().position(|source| source.policy_ids().iter().any(|candidate| candidate == id));
                if stopping || input_error.is_some() || self.pending_hold.is_some()
                    || self.port.mode() != Mode::Active || !self.stand || source.is_none() {
                    self.refused("policy selection requires idle joystick mode and a known catalog entry");
                    continue;
                }
                let result = match st.as_ref() {
                    None => Err(anyhow::anyhow!("no robot state")),
                    Some(state) => match catch_unwind(AssertUnwindSafe(|| self.controller.select_policy(id, state))) {
                        Ok(result) => result,
                        Err(_) => {
                            self.port.fault(now, "controller selection panicked");
                            self.process_transitions(st.as_ref(), now);
                            continue;
                        }
                    },
                };
                match result {
                    Err(error) => self.refused(&format!("policy selection refused: {error}")),
                    Ok(()) => {
                        self.finish_postroll();
                        let selection = catch_unwind(AssertUnwindSafe(|| self.sources[source.unwrap()].select_policy(id)))
                            .unwrap_or_else(|_| Err(anyhow::anyhow!("source selection panicked")));
                        if let Err(error) = selection {
                            self.port.fault(now, &format!("session selection mismatch: {error}"));
                            self.process_transitions(st.as_ref(), now);
                        } else {
                            self.log(&format!("selected policy {id}; press A separately to activate"));
                        }
                    }
                }
                continue;
            }
            if ev == events::SESSION_CLIP_FINISHED {
                if !stopping && input_error.is_none() && self.controller.selected_policy().is_some()
                    && self.port.mode() == Mode::Active && !self.stand && self.pending_hold.is_none() {
                    self.stand_event(st.as_ref(), now);
                }
                continue;
            }
            if protective
                && ([events::ACTIVATE, events::STAND, events::STANDUP, events::HOLD].contains(&ev)
                    || events::COLLECT.contains(&ev))
            {
                self.log(&format!("{ev} ignored: protective event in the same tick"));
                continue;
            }
            if [events::STAND, events::DAMP, events::ESTOP, events::ZERO_TORQUE]
                .contains(&ev)
            {
                self.pending_hold = None;
            }
            if ev == events::HOLD && self.prepare_hold(st.as_ref(), now) {
                if let Some(sink) = self.sink.as_mut() {
                    sink.log_event("operator", &BTreeMap::from([("event".to_string(), ev.to_string())]));
                }
                continue;
            }
            let leaving_stand = ev == events::ACTIVATE && self.stand && self.port.mode() == Mode::Active;
            if ev == events::STAND || leaving_stand {
                if let Some(reason) = &input_error {
                    self.refused(&format!("{ev} refused: {reason}"));
                    continue;
                }
                if leaving_stand {
                    self.leave_stand(st.as_ref());
                } else {
                    self.stand_event(st.as_ref(), now);
                }
                continue;
            }
            if ev == events::ACTIVATE {
                self.stand_pending = false;
                if let Some(reason) = &input_error {
                    self.refused(&format!("activate refused: {reason}"));
                    continue;
                }
                if let Err(why) = self.sources_ready() {
                    self.pending_activate = None;
                    self.refused(&format!("activate refused: {why}"));
                    continue;
                }
            }
            if events::FSM.contains(&ev) {
                if ev == events::ESTOP {
                    self.stream_events
                        .extend(hd_core::stream_export::episode_event::code(ev));
                }
                let ready = match (
                    &st,
                    ev == events::ACTIVATE && self.port.mode() == Mode::Hold,
                ) {
                    (Some(s), true) => self.activation_ready(s),
                    _ => Ok(()),
                };
                if let (Err(why), true) = (&ready, self.cfg.activate_wait_s > 0.0) {
                    // hold the request; forwarded by the block above once ready
                    self.log(&format!(
                        "activate pending (up to {:.1} s): {why}",
                        self.cfg.activate_wait_s
                    ));
                    self.pending_activate = Some(now + self.cfg.activate_wait_s);
                } else if let Some(why) = self.port.event(ev, now, ready) {
                    self.refused(&why);
                }
                self.process_transitions(st.as_ref(), now);
            } else if events::EPISODE.contains(&ev) {
                self.stream_events
                    .extend(hd_core::stream_export::episode_event::code(ev));
                self.episode_event(ev, &BTreeMap::new());
            } else if events::COLLECT.contains(&ev) {
                // holodeploy-collect only (robot stream); our recorder keeps its episode
                self.stream_events
                    .extend(hd_core::stream_export::episode_event::code(ev));
            } else if ev == events::REINIT_HEADING {
                decision.frame.events.reinit_heading = true;
            }
            if ev != events::REINIT_HEADING {
                if let Some(sink) = self.sink.as_mut() {
                    sink.log_event(
                        "operator",
                        &BTreeMap::from([("event".to_string(), ev.to_string())]),
                    );
                }
            }
        }
        if let Some(deadline) = self.pending_hold {
            if self.port.mode() != Mode::Active || !self.stand {
                self.pending_hold = None;
            } else if now >= deadline {
                self.pending_hold = None;
                if let Some(reason) = self.port.event(events::HOLD, now, Ok(())) {
                    self.refused(&reason);
                }
                self.process_transitions(st.as_ref(), now);
            }
        }
        evs.truncate(n_source_events);
        decision.events = evs;
        if self.pending_hold.is_some() {
            decision.frame.velocity = Some([0.; 3]);
        }

        // 3. guard checks (HAL latch, proprioception, FSM timers)
        self.port.check(now_ns, now);
        self.process_transitions(st.as_ref(), now);

        // 4. command
        let controller_start = if guard_paced { monotonic_ns() } else { 0 };
        let mut policy_cmd = match (&st, self.port.mode()) {
            (Some(s), Mode::Active) => {
                let ctrl = &mut self.controller;
                let r = catch_unwind(AssertUnwindSafe(|| ctrl.step(s, &decision.frame)))
                    .unwrap_or_else(|p| Err(anyhow!("panic: {}", panic_msg(p.as_ref()))));
                match r {
                    Ok(c) => {
                        self.step_stats.observe(&c.q, &s.q);
                        Some(c)
                    }
                    Err(e) => {
                        self.log(&format!("controller step failed: {e:?}"));
                        self.port.fault(now, &format!("controller exception: {e}"));
                        self.sync_fault();
                        self.stats.last_fault = Some(format!("controller: {e}"));
                        self.process_transitions(st.as_ref(), now);
                        None
                    }
                }
            }
            (Some(s), Mode::Hold) => {
                // let the controller precompute activation work in the background
                // (non-blocking; a panic there must not take down the HOLD command)
                let ctrl = &mut self.controller;
                if catch_unwind(AssertUnwindSafe(|| ctrl.prepare(s))).is_err() {
                    self.log("controller prepare() panicked (ignored)");
                }
                None
            }
            _ => None,
        };
        // A slow model must not extend an action or hand target beyond its source deadline.
        let dispatch_ns = self.now_ns();
        let controller_end = if guard_paced { monotonic_ns() } else { 0 };
        if policy_cmd.is_some()
            && decision
                .frame
                .action
                .as_ref()
                .is_some_and(|a| a.validate(dispatch_ns).is_err())
        {
            let reason = "action expired during controller execution";
            self.port.fault(dispatch_ns as f64 * 1e-9, reason);
            self.stats.last_fault = Some(reason.into());
            self.sync_fault();
            self.process_transitions(st.as_ref(), dispatch_ns as f64 * 1e-9);
            policy_cmd = None;
        }
        let stepped = policy_cmd.is_some();
        let cmd = self
            .port
            .command(policy_cmd, dispatch_ns as f64 * 1e-9, dispatch_ns);
        let clamped = self.port.clamped_joints();
        self.process_transitions(st.as_ref(), now); // safety-filter faults
        if let Some(router) = self.command_router.as_mut() {
            let enabled = stepped
                && self.port.mode() == Mode::Active
                && cmd.is_some()
                && decision.actor != crate::Actor::None
                && input_error.is_none();
            if let Err(e) = router.route(&decision.frame, enabled, dispatch_ns) {
                let reason = format!("command routing: {e}");
                self.port.fault(now, &reason);
                self.sync_fault();
                self.stats.last_fault = Some(reason);
                self.process_transitions(st.as_ref(), now);
            }
        }

        // 5. feedback, observation, recording
        if !self.sources.is_empty() {
            let fb = if self.port.mode() == Mode::Active {
                self.controller.feedback()
            } else {
                match &st {
                    Some(s) => BTreeMap::from([("body_q_measured".to_string(), s.q.clone())]),
                    None => BTreeMap::new(),
                }
            };
            for src in self.sources.iter_mut() {
                src.publish_feedback(&fb);
            }
        }
        let active = self.port.mode() == Mode::Active;
        // controller telemetry (ACTIVE only), shared by the recorder and the exporter
        let wants_record = st.is_some()
            && self.sink.as_ref().is_some_and(|s| s.wants_ticks())
            && (self.cfg.record_outside_active || active);
        let ctl_tel = if active && (wants_record || (stepped && self.exporter.is_some())) {
            let mut t = self.controller.telemetry();
            self.step_stats.telemetry(&mut t);
            t
        } else {
            BTreeMap::new()
        };
        if let Some(s) = &st {
            self.policy_observe(s, &decision, now_ns);
        }
        self.export(st.as_ref(), cmd.as_ref(), stepped && active, now_ns);
        if let Some(s) = &st {
            self.record(
                s,
                &decision,
                cmd.as_ref(),
                clamped,
                stepped,
                ctl_tel,
                now_ns,
            );
        }

        // 6. lockstep advance / reply to the guard + stats
        if self.port.lockstep() {
            self.port.step(self.dt);
            self.t_sim_ns += (self.dt * 1e9).round() as i64;
        }
        let reply_start = if guard_paced { monotonic_ns() } else { 0 };
        if let Err(e) = self.port.end_tick() {
            self.log(&format!("guard link failed: {e:#}"));
            self.stats.last_fault = Some(format!("guard link: {e:#}"));
            self.link_error = Some(format!("{e:#}"));
            self.shared.stop.store(true, Ordering::Release);
        }
        if guard_paced {
            let reply_end = monotonic_ns();
            let period_ns = (self.dt * 1e9).round() as i64;
            let state_wait = t_start - tick_entered;
            let work = reply_end - t_start;
            // One regular State wait is expected. Report a missed tick or
            // a slow reply with enough detail to attribute the delay.
            if work >= period_ns || state_wait >= 2 * period_ns {
                self.log(&format!(
                    "slow guard tick: tick={} mode={:?} policy_command={} state_wait_us={} input_us={} controller_us={} before_reply_us={} reply_us={}",
                    self.stats.ticks + 1,
                    self.port.mode(),
                    stepped,
                    state_wait / 1000,
                    (controller_start - t_start) / 1000,
                    (controller_end - controller_start) / 1000,
                    (reply_start - controller_end) / 1000,
                    (reply_end - reply_start) / 1000,
                ));
            }
        }
        self.last_cmd = cmd;
        self.last_state = st;
        self.last_decision = Some(decision);
        let step_ns = monotonic_ns() - t_start;
        let ms = step_ns as f64 * 1e-6;
        let s = &mut self.stats;
        s.ticks += 1;
        s.max_step_ms = s.max_step_ms.max(ms);
        s.mean_step_ms += (ms - s.mean_step_ms) / (s.ticks.min(500) as f64);
        s.step_latency.record_ns(step_ns);
        self.publish_status(false);
    }

    /// Source console lines (`SourceOutput::notices`): log queue + `events.jsonl`.
    fn log_source_notices(&mut self) {
        for i in 0..self.outs.len() {
            if self.outs[i].notices.is_empty() {
                continue;
            }
            for msg in std::mem::take(&mut self.outs[i].notices) {
                let name = &self.source_names[i];
                self.log(&format!("{name}: {msg}"));
                if let Some(a) = self.announcer.as_mut() {
                    a.announce(&msg);
                }
                if let Some(sink) = self.sink.as_mut() {
                    let d = BTreeMap::from([
                        ("source".to_string(), name.clone()),
                        ("message".to_string(), msg),
                    ]);
                    sink.log_event("source", &d);
                }
            }
        }
    }

    fn policy_observe(&mut self, st: &RobotState, d: &Decision, now_ns: i64) {
        let mut pkt: Option<PolicyObservation> = None;
        for src in self
            .sources
            .iter_mut()
            .filter(|s| s.role() == SourceRole::Policy)
        {
            let p = pkt.get_or_insert_with(|| PolicyObservation {
                stamp_ns: now_ns,
                state: st.clone(),
                command: d.frame.clone(),
                actor: d.actor.name().to_string(),
                fsm: self.port.mode().name().to_string(),
            });
            src.observe(p);
        }
    }

    /// Hand this tick to the robot stream exporter (non-blocking).
    fn export(
        &mut self,
        st: Option<&RobotState>,
        cmd: Option<&JointCommand>,
        policy_action: bool,
        now_ns: i64,
    ) {
        let Some(ex) = self.exporter.as_mut() else {
            return;
        };
        let trace = self.controller.execution_trace();
        let export_wall_ns = rt::wall_ns();
        let export_runtime_ns = if self.port.lockstep() {
            now_ns
        } else {
            monotonic_ns()
        };
        let t = TickExport {
            tick: self.stats.ticks + 1,
            mono_ns: now_ns,
            t_ns: export_wall_ns,
            fsm: self.port.mode().code(),
            state: st,
            cmd,
            policy_action: policy_action && cmd.is_some(),
            // the reference this tick's action was computed from
            ref_qpos: if policy_action {
                self.controller.reference_qpos()
            } else {
                None
            },
            reference_identity: if policy_action {
                self.controller.reference_identity()
            } else {
                Default::default()
            },
            reference_stale: trace.reference_stale,
            stand_reference: self.stand && self.port.mode() == Mode::Active,
            motion_latent: if policy_action {
                trace.motion_latent
            } else {
                None
            },
            encoder_mode: if policy_action {
                trace.encoder_mode
            } else {
                None
            },
            token_generated_t_ns: if policy_action {
                trace.token_generated_t_ns
            } else {
                None
            },
            token_used_t_ns: if policy_action {
                trace.token_used_t_ns
            } else {
                None
            },
            clock_offset_ns: export_wall_ns - export_runtime_ns,
            state_timestamp_kind: self.port.feedback_origin() as u8 as i64,
            latched: self.port.latch().is_some(),
            controller: &self.ctrl_info.name,
            model_identity: &self.stream_model_identity,
            episode_events: &self.stream_events,
        };
        ex.export(&t);
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        st: &RobotState,
        d: &Decision,
        cmd: Option<&JointCommand>,
        clamped: u32,
        stepped: bool,
        controller: BTreeMap<String, Telemetry>,
        now_ns: i64,
    ) {
        let active = self.port.mode() == Mode::Active;
        let Some(sink) = self.sink.as_mut() else {
            return;
        };
        // `wants_ticks`: recording, or feeding the recorder's pre-roll buffer
        if !sink.wants_ticks() || (!self.cfg.record_outside_active && !active) {
            return;
        }
        let human_source = d
            .human_index
            .and_then(|i| self.outs.get(i).map(|o| (i, o)))
            .map(|(i, o)| SourceTick {
                index: i,
                active: o.active,
                engaged: o.engaged,
                telemetry: o.telemetry.clone(),
            });
        let tick = TickRecord {
            t_ns: now_ns,
            wall_ns: rt::wall_ns(),
            fsm: self.port.mode().code(),
            state: st.clone(),
            command: d.frame.clone(),
            human: d.human.clone(),
            policy: d.policy.clone(),
            actor: d.actor.code(),
            intervention: d.intervention,
            blend_alpha: d.blend_alpha,
            policy_available: d.policy_available,
            joint_cmd: cmd.cloned(),
            clamped_joints: clamped,
            controller,
            human_source,
            controller_stepped: stepped,
        };
        sink.record(&tick);
    }

    /// `full`: also the per-source diagnostics and controller telemetry (JSON building;
    /// ~1 Hz from the control thread, always for [`status`](Self::status)).
    fn fill_status(&self, s: &mut StatusSnapshot, full: bool) {
        let d = self.last_decision.as_ref();
        s.fsm = self.port.mode().name().into();
        s.stand = self.stand;
        s.guard_mode = self.port.kind().to_string();
        s.guard_latch = self.port.latch();
        s.actor = d.map(|d| d.actor.name()).unwrap_or("none").into();
        s.intervention = d.is_some_and(|d| d.intervention);
        s.policy_available = d.is_some_and(|d| d.policy_available);
        s.recording = self.sink.as_ref().is_some_and(|r| r.recording());
        s.episode = self.sink.as_ref().and_then(|r| r.current_id());
        s.episode_ticks = self.sink.as_ref().map(|r| r.current_ticks()).unwrap_or(0);
        s.last_episode = self.sink.as_ref().and_then(|r| r.last_finished_id());
        s.ticks = self.stats.ticks;
        s.overruns = self.stats.overruns;
        s.max_step_ms = self.stats.max_step_ms;
        s.last_fault.clone_from(&self.stats.last_fault);
        s.sources = d.map(|d| d.info.clone()).unwrap_or_default();
        s.timing.mean_step_ms = self.stats.mean_step_ms;
        if full {
            s.source_diag = self
                .source_names
                .iter()
                .zip(&self.outs)
                .filter(|(_, o)| !o.telemetry.is_empty() || !o.info.is_empty())
                .map(|(n, o)| {
                    let mut m = serde_json::Map::new();
                    m.insert("active".into(), o.active.into());
                    m.insert("engaged".into(), o.engaged.into());
                    for (k, v) in &o.telemetry {
                        m.insert(k.clone(), telemetry_json(v));
                    }
                    (n.clone(), serde_json::Value::Object(m))
                })
                .collect();
            s.human_source = d
                .and_then(|d| d.human_index)
                .map(|i| self.source_names[i].clone());
            s.controller_telemetry = if self.port.mode() == Mode::Active {
                self.controller
                    .telemetry()
                    .iter()
                    .filter(|(_, v)| !matches!(v, Telemetry::Vec(_)))
                    .map(|(k, v)| (k.clone(), telemetry_json(v)))
                    .collect()
            } else {
                BTreeMap::new()
            };
        }
    }

    /// Publish the status snapshot (never blocks the control thread: skipped if a
    /// reader holds the lock). `timing` also refreshes the latency summaries.
    fn publish_status(&self, timing: bool) {
        if let Some(mut s) = self.shared.status.try_lock() {
            self.fill_status(&mut s, timing);
            if timing {
                s.guard = self.port.stats();
                s.guard
                    .insert("policy_log_dropped".into(), self.logger.dropped() as f64);
                if let Some(ex) = &self.exporter {
                    s.robot_stream = ex.stats();
                }
                s.step_stats = self.step_stats.summary();
                s.timing.step = self.stats.step_latency.summary();
                s.timing.wake = self.stats.wake_latency.summary();
                s.timing.rt_priority = self.rt_setup.priority;
                s.timing.cpus.clone_from(&self.rt_setup.cpus);
                s.timing.rt_warnings.clone_from(&self.rt_setup.warnings);
            }
        }
    }

    fn set_running(&self, running: bool) {
        self.shared.status.lock().running = running;
    }

    // ------------------------------------------------------------------ run
    /// Block until the guard reports a state (lockstep HALs are stepped with dt = 0;
    /// process mode answers every State with an empty reply = heartbeat).
    pub fn wait_for_state(&mut self, timeout_s: f64) -> Result<RobotState> {
        let deadline = monotonic_ns() + (timeout_s * 1e9) as i64;
        while monotonic_ns() < deadline {
            let st = self.port.read()?;
            self.port.end_tick()?;
            if let Some(s) = st {
                return Ok(s);
            }
            if self.port.lockstep() {
                self.port.step(0.0);
            }
            if !self.port.externally_paced() {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        bail!("no robot state within {timeout_s}s")
    }

    /// The session hello sent to the guard.
    pub fn hello(&self) -> Hello {
        Hello {
            pid: std::process::id(),
            robot: self.robot.name.clone(),
            num_joints: self.robot.num_joints() as u16,
            controller: self.ctrl_info.name.clone(),
            control_hz: self.control_hz,
            default_q: self.target_q.clone(),
            kp: self.ctrl_info.kp.clone(),
            kd: self.ctrl_info.kd.clone(),
        }
    }

    /// Run on the calling thread until `duration_s` elapsed (lockstep: that many
    /// simulated seconds), a stop was requested, or an error occurred; then
    /// [`shutdown`](Self::shutdown). Real-time pacing uses absolute deadlines and
    /// applies `rt_priority` / `cpu_affinity` to the calling thread.
    pub fn run(&mut self, duration_s: Option<f64>) -> Result<()> {
        self.set_running(true);
        let r = self.run_inner(duration_s);
        if let Err(e) = &r {
            self.log(&format!("loop error: {e}"));
        }
        self.shutdown();
        self.set_running(false);
        r
    }

    /// Start sources and HAL and wait for the first state (idempotent). Called by
    /// [`run`](Self::run); call it directly before driving the loop with [`tick`](Self::tick).
    pub fn start(&mut self) -> Result<()> {
        if self.started {
            return Ok(());
        }
        if let Some(router) = self.command_router.as_mut() {
            router.start()?;
        }
        for s in self.sources.iter_mut() {
            s.start()?;
        }
        let hello = self.hello();
        self.port.start(&hello)?;
        self.started = true;
        self.wait_for_state(self.cfg.wait_state_timeout_s)?;
        Ok(())
    }

    fn run_inner(&mut self, duration_s: Option<f64>) -> Result<()> {
        self.start()?;
        let paced = self.port.externally_paced();
        let realtime = !paced && (!self.port.lockstep() || self.cfg.pace_lockstep);
        if realtime || paced {
            self.rt_setup = rt::setup_current_thread(self.cfg.rt_priority, &self.cfg.cpu_affinity);
            for w in self.rt_setup.warnings.clone() {
                self.log(&w);
            }
            if let Some(p) = self.rt_setup.priority {
                self.log(&format!("control thread SCHED_FIFO priority {p}"));
            }
        }
        let dt_ns = (self.dt * 1e9).round() as i64;
        let spin_ns = (self.cfg.spin_us * 1e3) as i64;
        let t_end = duration_s.map(|d| monotonic_ns() + (d * 1e9) as i64);
        let n_end = duration_s.map(|d| (d * self.control_hz).round() as u64);
        let publish_every = (self.control_hz.round() as u64).max(1);
        let mut next = monotonic_ns();
        while !self.shared.stop.load(Ordering::Acquire) {
            self.tick();
            if self.stats.ticks.is_multiple_of(publish_every) {
                self.publish_status(true);
            }
            if paced {
                // the guard's State stream is the clock
                if t_end.is_some_and(|t| monotonic_ns() >= t) {
                    break;
                }
                continue;
            }
            if !realtime {
                if n_end.is_some_and(|n| self.stats.ticks >= n) {
                    break;
                }
                continue;
            }
            next += dt_ns;
            let now = monotonic_ns();
            if next > now {
                rt::sleep_until_ns(next, spin_ns);
                self.stats.wake_latency.record_ns(monotonic_ns() - next);
            } else {
                self.stats.overruns += 1;
                if now - next > 5 * dt_ns {
                    next = now;
                }
            }
            if t_end.is_some_and(|t| monotonic_ns() >= t) {
                break;
            }
        }
        self.publish_status(true);
        match self.link_error.take() {
            Some(e) => bail!("guard link failed: {e}"),
            None => Ok(()),
        }
    }

    /// Leave the robot damped, close recorder, sources, controller and HAL.
    /// Idempotent.
    pub fn shutdown(&mut self) {
        if self.shut_down {
            return;
        }
        self.shut_down = true;
        // embedded: damping for shutdown_damp_s; process: Bye (the guard damps + latches)
        self.port.shutdown_damp();
        if let Some(router) = self.command_router.as_mut() {
            router.close();
        }
        if let Some(sink) = self.sink.as_mut() {
            sink.close();
        }
        for s in self.sources.iter_mut() {
            s.stop();
        }
        self.controller.close();
        self.port.close();
        if let Some(ex) = self.exporter.as_mut() {
            ex.close();
        }
        if let Some(a) = self.announcer.as_mut() {
            a.close();
        }
        if self.logger.dropped() > 0 {
            self.log(&format!(
                "log lines dropped (queue full): {}",
                self.logger.dropped()
            ));
        }
        self.logger.close(); // drain before the process exits
        self.publish_status(true);
    }

    /// Run on a dedicated thread (`hd-control`). The loop is returned by
    /// [`RunningLoop::join`] for inspection.
    pub fn spawn(mut self, duration_s: Option<f64>) -> Result<RunningLoop> {
        let handle = self.handle();
        // mark running before the thread starts so callers can poll `running()`
        self.set_running(true);
        let thread = std::thread::Builder::new()
            .name("hd-control".into())
            .spawn(move || {
                let r = self.run(duration_s);
                (self, r)
            })?;
        Ok(RunningLoop { handle, thread })
    }
}

/// A loop running on its own thread.
pub struct RunningLoop {
    pub handle: LoopHandle,
    thread: JoinHandle<(ControlLoop, Result<()>)>,
}

impl RunningLoop {
    pub fn handle(&self) -> LoopHandle {
        self.handle.clone()
    }

    pub fn is_finished(&self) -> bool {
        self.thread.is_finished()
    }

    /// Wait for the loop to end; returns it with the run result.
    pub fn join(self) -> Result<(ControlLoop, Result<()>)> {
        self.thread
            .join()
            .map_err(|p| anyhow!("control thread panicked: {}", panic_msg(p.as_ref())))
    }

    /// Request a stop and join.
    pub fn stop(self) -> Result<(ControlLoop, Result<()>)> {
        hd_core::RuntimeHandle::request_stop(&self.handle);
        self.join()
    }
}
