//! [`GuardServer`]: the `holodeploy-guard` process loop.
//!
//! Single thread (SCHED_FIFO when configured), paced by absolute deadlines at
//! `control_hz`. Between ticks it sleeps in `ppoll()` on the listening socket and the
//! policy session, so a policy command is filtered and handed to the HAL the moment
//! it arrives (no extra polling delay).
//!
//! Every tick:
//! 1. read the robot state;
//! 2. policy health: no session / heartbeat older than `heartbeat_timeout_s` while not
//!    PASSIVE, or (ACTIVE) no accepted command for `command_timeout_s` -> damp + latch;
//! 3. HAL latch (watchdog / remote e-stop), proprioception checks, FSM timers;
//! 4. non-ACTIVE modes: the guard computes and writes the command itself;
//! 5. send State to the policy.
//!
//! On a policy message: FSM events (activation gate in the guard: leg error +
//! policy readiness + no latch), policy faults (-> ESTOP), and -- only while ACTIVE,
//! for the current activation epoch and at most `max_command_lag` ticks old -- the
//! PD target, through the safety filter to the HAL.
//!
//! A lost session (EOF: exit, crash, `kill -9`) damps and latches immediately; a new
//! session starts wherever the guard is (ESTOP / PASSIVE) and must STANDUP and
//! ACTIVATE again.

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use hd_core::events;

use crate::core::{GuardConfig, GuardCore};
use crate::fsm::{Mode, Transition};
use crate::ipc::{is_closed, Conn};
use crate::proto::{Hello, Msg, StateMsg, Welcome, WireTransition};
use crate::rt::{self, monotonic_ns, LatencyHistogram, RtSetup};

/// Process-level settings (`guard:` section + CLI).
#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub socket: PathBuf,
    pub control_hz: f64,
    /// `guard.rt_priority` (0 = normal scheduling)
    pub rt_priority: i32,
    pub cpu_affinity: Vec<usize>,
    /// busy-wait window before each tick deadline (us)
    pub spin_us: f64,
    /// HAL is in shadow mode (reported to the policy)
    pub shadow: bool,
    /// JSON-lines event log (`guard.event_log`)
    pub event_log: Option<PathBuf>,
    /// print a one-line status every N seconds (0 = never)
    pub status_every_s: f64,
}

/// Counters of the guard process.
#[derive(Clone, Debug, Default)]
pub struct ServerStats {
    pub ticks: u64,
    pub overruns: u64,
    pub sessions: u64,
    pub sessions_refused: u64,
    pub commands_accepted: u64,
    /// commands for a stale State / other epoch / non-ACTIVE mode
    pub commands_rejected: u64,
    pub heartbeat_timeouts: u64,
    pub command_timeouts: u64,
    pub disconnects: u64,
    pub max_tick_us: f64,
    /// policy command send -> guard receive
    pub cmd_latency: LatencyHistogram,
    /// guard State send -> reply receive (includes the policy's compute time)
    pub rtt: LatencyHistogram,
    pub wake: LatencyHistogram,
    /// arrival times (CLOCK_MONOTONIC ns) of the last accepted commands, ring
    pub accept_times: Vec<i64>,
    pub accept_idx: usize,
}

/// Accepted-command ring size for the policy rate (2.5 s at 50 Hz).
const ACCEPT_RING: usize = 128;

impl ServerStats {
    fn note_accept(&mut self, now_ns: i64) {
        if self.accept_times.len() < ACCEPT_RING {
            self.accept_times.push(now_ns);
        } else {
            self.accept_times[self.accept_idx] = now_ns;
        }
        self.accept_idx = (self.accept_idx + 1) % ACCEPT_RING;
    }

    /// Commands accepted during the last second (= the policy's effective rate in Hz).
    pub fn policy_rate_hz(&self, now_ns: i64) -> f64 {
        self.accept_times.iter().filter(|&&t| now_ns - t <= 1_000_000_000).count() as f64
    }
}

struct Session {
    conn: Conn,
    id: u64,
    pid: i32,
    hello: Option<Hello>,
    opened_ns: i64,
    last_rx_ns: i64,
}

/// The guard process.
pub struct GuardServer {
    core: GuardCore,
    gcfg: GuardConfig,
    cfg: ServerConfig,
    listener: UnixListener,
    session: Option<Session>,
    next_id: u64,
    state_seq: u64,
    last_state_sent_ns: i64,
    last_active_cmd_ns: i64,
    seen_epoch: u64,
    pending_tr: Vec<WireTransition>,
    pending_refused: Vec<String>,
    stop: Arc<AtomicBool>,
    pub stats: ServerStats,
    rt_setup: RtSetup,
    /// events / status lines: the RT thread only enqueues (evlog)
    log: crate::evlog::AsyncLog,
}

/// Bind the guard socket. Refuses when another guard answers on it; removes a stale file.
pub fn bind_socket(path: &Path) -> Result<UnixListener> {
    if path.exists() {
        if std::os::unix::net::UnixStream::connect(path).is_ok() {
            bail!("another holodeploy-guard is already listening on {} -- only one guard may own the robot", path.display());
        }
        std::fs::remove_file(path).with_context(|| format!("removing stale socket {}", path.display()))?;
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    let l = UnixListener::bind(path).with_context(|| format!("binding guard socket {}", path.display()))?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).ok();
    l.set_nonblocking(true)?;
    Ok(l)
}

fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

impl GuardServer {
    pub fn new(core: GuardCore, gcfg: GuardConfig, cfg: ServerConfig) -> Result<Self> {
        let listener = bind_socket(&cfg.socket)?;
        let log = crate::evlog::AsyncLog::with_file("guard", cfg.event_log.as_ref(), 4096)
            .with_context(|| format!("opening guard event log {:?}", cfg.event_log))?;
        Ok(Self {
            core,
            gcfg,
            cfg,
            listener,
            session: None,
            next_id: 1,
            state_seq: 0,
            last_state_sent_ns: 0,
            last_active_cmd_ns: 0,
            seen_epoch: 0,
            pending_tr: vec![],
            pending_refused: vec![],
            stop: Arc::new(AtomicBool::new(false)),
            stats: ServerStats::default(),
            rt_setup: RtSetup::default(),
            log,
        })
    }

    /// Set to stop the loop (signal handler thread, tests).
    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }

    pub fn core(&self) -> &GuardCore {
        &self.core
    }

    pub fn socket_path(&self) -> &Path {
        &self.cfg.socket
    }

    pub fn rt_setup(&self) -> &RtSetup {
        &self.rt_setup
    }

    /// Event: printed and appended to the JSON-lines log by a background thread (the
    /// guard thread only formats and enqueues; a full queue drops and counts).
    fn event(&mut self, kind: &str, fields: &[(&str, String)]) {
        let msg = fields.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ");
        let mut line = format!("{{\"wall_ns\":{},\"t_ns\":{},\"kind\":{}", rt::wall_ns(), monotonic_ns(), json_str(kind));
        for (k, v) in fields {
            line.push_str(&format!(",{}:{}", json_str(k), json_str(v)));
        }
        line.push('}');
        self.log.event(format!("[guard] {kind}: {msg}"), line);
    }

    fn drain_transitions(&mut self) {
        for m in self.core.take_messages() {
            if m.contains("refused") && !self.pending_refused.contains(&m) {
                self.pending_refused.push(m.clone());
            }
            self.event("guard", &[("msg", m)]);
        }
        let trs: Vec<Transition> = self.core.take_transitions();
        for tr in trs {
            self.event(
                "transition",
                &[("src", tr.src.name().into()), ("dst", tr.dst.name().into()), ("reason", tr.reason.clone())],
            );
            self.pending_tr.push(WireTransition { src: tr.src.code(), dst: tr.dst.code(), reason: tr.reason });
        }
        if self.core.active_epoch() != self.seen_epoch {
            // new activation: the policy gets `command_timeout` from now for its first command
            self.seen_epoch = self.core.active_epoch();
            self.last_active_cmd_ns = monotonic_ns();
        }
    }

    /// A policy problem (lost, silent, command timeout): mode-dependent, see
    /// `GuardCore::policy_problem` (ACTIVE / DAMPING damp, STANDUP / HOLD keep standing).
    fn latch(&mut self, now: f64, reason: &str) {
        let first = self.core.latch().is_none();
        let mode = self.core.mode();
        self.core.policy_problem(now, reason);
        if first {
            let action = if matches!(mode, Mode::Standup | Mode::Hold) { "keep standing, activation blocked" } else { "damp" };
            self.event(
                "latch",
                &[("reason", reason.to_string()), ("mode", mode.name().into()), ("action", action.into())],
            );
        }
        // write the damping command right away instead of at the next tick
        if self.core.mode() != Mode::Active && self.core.state().is_some() {
            self.core.command(None, now, monotonic_ns());
        }
        self.drain_transitions();
    }

    // ------------------------------------------------------------------ sessions
    fn accept(&mut self) {
        loop {
            let stream = match self.listener.accept() {
                Ok((s, _)) => s,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return,
                Err(e) => {
                    log::warn!("accept: {e}");
                    return;
                }
            };
            let mut conn = match Conn::new(stream) {
                Ok(c) => c,
                Err(e) => {
                    log::warn!("new connection: {e:#}");
                    continue;
                }
            };
            let pid = conn.peer_pid().unwrap_or(-1);
            if let Some(s) = &self.session {
                self.stats.sessions_refused += 1;
                let reason = format!("another policy session is active (session {}, pid {})", s.id, s.pid);
                let _ = conn.send(&Msg::Welcome(Welcome {
                    accepted: false,
                    reason: reason.clone(),
                    session: 0,
                    guard_pid: std::process::id(),
                    control_hz: self.cfg.control_hz,
                    shadow: self.cfg.shadow,
                }));
                self.event("session_refused", &[("pid", pid.to_string()), ("reason", reason)]);
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            let now = monotonic_ns();
            self.session = Some(Session { conn, id, pid, hello: None, opened_ns: now, last_rx_ns: now });
        }
    }

    fn on_hello(&mut self, h: Hello) -> std::result::Result<(), String> {
        let robot = self.core.robot();
        if h.robot != robot.name {
            return Err(format!("policy robot '{}' != guard robot '{}'", h.robot, robot.name));
        }
        if h.num_joints as usize != robot.num_joints() {
            return Err(format!("policy has {} joints, robot {} has {}", h.num_joints, robot.name, robot.num_joints()));
        }
        if (h.control_hz - self.cfg.control_hz).abs() > 1e-6 {
            return Err(format!("policy control_hz {} != guard control_hz {}", h.control_hz, self.cfg.control_hz));
        }
        let gains = !h.kp.is_empty() || !h.kd.is_empty();
        if gains {
            self.core.check_controller_gains(&h.kp, &h.kd).map_err(|e| format!("{e:#}"))?;
        }
        match self.core.mode() {
            Mode::Passive | Mode::Damping | Mode::Estop => {
                if !h.default_q.is_empty() {
                    let dev = self.gcfg.max_default_q_dev_rad;
                    self.core.set_target_q(&h.default_q, dev).map_err(|e| format!("{e:#}"))?;
                }
                if gains {
                    self.core.set_controller_gains(&h.kp, &h.kd).map_err(|e| format!("{e:#}"))?;
                }
                Ok(())
            }
            Mode::Standup | Mode::Hold => {
                // the guard keeps standing: the new policy must use the same stand pose
                let d = h
                    .default_q
                    .iter()
                    .zip(self.core.target_q())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                if !h.default_q.is_empty() && (h.default_q.len() != self.core.target_q().len() || d > 1e-4) {
                    return Err(format!(
                        "guard is standing ({}) on a different default pose (max diff {d:.3} rad); damp first",
                        self.core.mode()
                    ));
                }
                // same pose: new gains (if different) are blended in over guard.gain_blend_s
                if gains {
                    self.core.set_controller_gains(&h.kp, &h.kd).map_err(|e| format!("{e:#}"))?;
                }
                Ok(())
            }
            Mode::Active => Err("guard is ACTIVE without a policy (should be impossible); damp first".into()),
        }
    }

    fn lose_session(&mut self, why: &str) {
        let Some(s) = self.session.take() else { return };
        if s.hello.is_none() {
            return; // never established
        }
        self.stats.disconnects += 1;
        let now = monotonic_ns() as f64 * 1e-9;
        self.event("session_lost", &[("session", s.id.to_string()), ("pid", s.pid.to_string()), ("why", why.into())]);
        self.latch(now, &format!("policy lost: {why}"));
    }

    fn handle_session_io(&mut self) {
        loop {
            let Some(s) = self.session.as_mut() else { return };
            let m = match s.conn.try_recv() {
                Ok(Some(m)) => m,
                Ok(None) => return,
                Err(e) => {
                    let why = if is_closed(&e) { "disconnected (exit / crash)".to_string() } else { format!("{e:#}") };
                    self.lose_session(&why);
                    return;
                }
            };
            let now_ns = monotonic_ns();
            s.last_rx_ns = now_ns;
            match m {
                Msg::Hello(h) if s.hello.is_none() => {
                    let (id, pid) = (s.id, s.pid);
                    let res = self.on_hello(h.clone());
                    let w = Welcome {
                        accepted: res.is_ok(),
                        reason: res.clone().err().unwrap_or_default(),
                        session: id,
                        guard_pid: std::process::id(),
                        control_hz: self.cfg.control_hz,
                        shadow: self.cfg.shadow,
                    };
                    let s = self.session.as_mut().expect("session");
                    let _ = s.conn.send(&Msg::Welcome(w));
                    match res {
                        Ok(()) => {
                            s.hello = Some(h.clone());
                            self.stats.sessions += 1;
                            self.event(
                                "session_open",
                                &[
                                    ("session", id.to_string()),
                                    ("pid", pid.to_string()),
                                    ("controller", h.controller.clone()),
                                    ("mode", self.core.mode().name().into()),
                                ],
                            );
                        }
                        Err(r) => {
                            let _ = s.conn.flush();
                            self.stats.sessions_refused += 1;
                            self.event("session_refused", &[("pid", pid.to_string()), ("reason", r)]);
                            self.session = None;
                            return;
                        }
                    }
                }
                Msg::Command(c) if s.hello.is_some() => self.on_command(*c, now_ns),
                Msg::Bye(r) => {
                    self.lose_session(&format!("policy exited ({r})"));
                    return;
                }
                other => {
                    let k = other.kind_name();
                    self.lose_session(&format!("protocol error: unexpected {k}"));
                    return;
                }
            }
        }
    }

    fn on_command(&mut self, c: crate::proto::CommandMsg, now_ns: i64) {
        let now = now_ns as f64 * 1e-9;
        self.stats.cmd_latency.record_ns(now_ns - c.stamp_ns);
        if c.state_seq == self.state_seq && self.last_state_sent_ns > 0 {
            self.stats.rtt.record_ns(now_ns - self.last_state_sent_ns);
        }
        if let Some(f) = &c.fault {
            self.core.fault(now, &format!("policy: {f}"));
            self.drain_transitions();
        }
        for ev in &c.events {
            let ready = if ev == events::ACTIVATE {
                c.activation_block.clone().map_or(Ok(()), Err)
            } else {
                Ok(())
            };
            if ev == events::STANDUP && !self.session.as_ref().is_some_and(|s| s.hello.is_some()) {
                continue;
            }
            let out = self.core.handle_event(ev, now, ready);
            if let Some(r) = out.refused {
                if !self.pending_refused.contains(&r) {
                    self.pending_refused.push(r);
                }
            }
            self.drain_transitions();
        }
        if let Some(cmd) = &c.command {
            let fresh = c.state_seq + self.gcfg.max_command_lag >= self.state_seq;
            if self.core.mode() == Mode::Active && c.active_epoch == self.core.active_epoch() && fresh && c.fault.is_none() {
                self.core.command(Some(cmd), now, now_ns);
                self.last_active_cmd_ns = now_ns;
                self.stats.commands_accepted += 1;
                self.stats.note_accept(now_ns);
                self.drain_transitions(); // filter faults
            } else {
                self.stats.commands_rejected += 1;
            }
        }
    }

    // ------------------------------------------------------------------ tick
    fn tick(&mut self, now_ns: i64) {
        let now = now_ns as f64 * 1e-9;
        self.core.read_state();
        let hb = (self.gcfg.heartbeat_timeout_s * 1e9) as i64;
        let healthy = self.session.as_ref().is_some_and(|s| s.hello.is_some() && now_ns - s.last_rx_ns <= hb);
        self.core.set_policy_healthy(healthy);
        let mode = self.core.mode();
        match &self.session {
            Some(s) if s.hello.is_some() => {
                let age = now_ns - s.last_rx_ns;
                if age > hb && mode != Mode::Passive && self.core.latch().is_none() {
                    self.stats.heartbeat_timeouts += 1;
                    self.latch(now, &format!("policy heartbeat timeout ({:.0} ms without a message)", age as f64 * 1e-6));
                }
            }
            Some(s) if now_ns - s.opened_ns > 2_000_000_000 => {
                self.event("session_refused", &[("pid", s.pid.to_string()), ("reason", "no hello within 2 s".into())]);
                self.session = None;
            }
            Some(_) => {}
            None => {}
        }
        if !self.session.as_ref().is_some_and(|s| s.hello.is_some())
            && !matches!(self.core.mode(), Mode::Passive | Mode::Estop)
            && self.core.latch().is_none()
        {
            self.latch(now, "no policy connected");
        }
        if self.core.mode() == Mode::Active {
            let timeout = (self.gcfg.command_timeout(self.cfg.control_hz) * 1e9) as i64;
            let age = now_ns - self.last_active_cmd_ns;
            if age > timeout {
                self.stats.command_timeouts += 1;
                self.latch(now, &format!("policy command timeout ({:.0} ms without a command while ACTIVE)", age as f64 * 1e-6));
            }
        }
        self.core.check(now_ns, now);
        self.drain_transitions();
        if self.core.mode() != Mode::Active {
            self.core.command(None, now, now_ns);
            self.drain_transitions();
        }
        self.send_state(now_ns);
    }

    fn stats_map(&self) -> BTreeMap<String, f64> {
        let mut m = self.core.hal().stats();
        m.insert("feedback_origin".into(), self.core.hal().feedback_origin() as u8 as f64);
        let s = &self.stats;
        m.insert("guard_ticks".into(), s.ticks as f64);
        m.insert("guard_overruns".into(), s.overruns as f64);
        m.insert("guard_max_tick_us".into(), s.max_tick_us);
        m.insert("guard_latches".into(), self.core.latch_count() as f64);
        let now_ns = monotonic_ns();
        m.insert("policy_rate_hz".into(), s.policy_rate_hz(now_ns));
        let (foreign, foreign_faults) = self.core.foreign_lowcmd();
        m.insert("foreign_lowcmd_seen".into(), foreign as f64);
        m.insert("foreign_lowcmd_faults".into(), foreign_faults as f64);
        if let Some(b) = self.core.battery(now_ns as f64 * 1e-9) {
            m.insert("battery_soc".into(), b.soc_pct);
            m.insert("battery_voltage".into(), b.voltage_v);
        }
        let h = self.core.motor_health();
        if h.reported {
            // joints whose motor the board reports disabled / in error right now
            m.insert("motors_disabled".into(), h.disabled.len() as f64);
            m.insert("motor_errors".into(), h.errors.len() as f64);
            m.insert("motor_voltage_min".into(), h.min_voltage);
        }
        m.insert("motor_faults".into(), self.core.motor_faults() as f64);
        if let Some((status, p)) = self.core.pico_estop_stats() {
            m.insert("pico_estop_ok".into(), (status == Some(crate::PicoStatus::Ok)) as u8 as f64);
            m.insert("pico_estop_presses".into(), p.presses as f64);
            m.insert("pico_estop_estops".into(), p.estops as f64);
            m.insert("pico_estop_ignored".into(), p.ignored as f64);
            m.insert("pico_estop_frames".into(), p.frames as f64);
            m.insert("pico_estop_torn_reads".into(), p.torn_reads as f64);
            m.insert("pico_estop_crc_errors".into(), p.crc_errors as f64);
            m.insert("pico_estop_invalid_reads".into(), p.invalid_reads as f64);
            m.insert("pico_estop_open_failures".into(), p.open_failures as f64);
        }
        m.insert("guard_sessions".into(), s.sessions as f64);
        m.insert("guard_commands_accepted".into(), s.commands_accepted as f64);
        m.insert("guard_commands_rejected".into(), s.commands_rejected as f64);
        m.insert("guard_heartbeat_timeouts".into(), s.heartbeat_timeouts as f64);
        m.insert("guard_command_timeouts".into(), s.command_timeouts as f64);
        m.insert("guard_events_dropped".into(), self.log.dropped() as f64);
        let l = s.cmd_latency.summary();
        m.insert("ipc_cmd_latency_p99_us".into(), l.p99_us);
        m.insert("ipc_cmd_latency_max_us".into(), l.max_us);
        let r = s.rtt.summary();
        m.insert("ipc_rtt_p99_us".into(), r.p99_us);
        m.insert("ipc_rtt_max_us".into(), r.max_us);
        m
    }

    fn send_state(&mut self, now_ns: i64) {
        let established = self.session.as_ref().is_some_and(|s| s.hello.is_some());
        if !established {
            self.pending_tr.clear();
            self.pending_refused.clear();
            return;
        }
        self.state_seq += 1;
        let msg = StateMsg {
            seq: self.state_seq,
            stamp_ns: monotonic_ns(),
            mode: self.core.mode().code(),
            t_enter: self.core.fsm().t_enter,
            active_epoch: self.core.active_epoch(),
            transitions: std::mem::take(&mut self.pending_tr),
            refused: std::mem::take(&mut self.pending_refused),
            latch: self.core.latch().map(String::from),
            last_fault: self.core.last_fault().map(String::from),
            state: self.core.state().cloned(),
            clamped_joints: self.core.clamped_joints(),
            stats: self.stats_map(),
        };
        self.last_state_sent_ns = now_ns;
        let s = self.session.as_mut().expect("session");
        if let Err(e) = s.conn.send(&Msg::State(Box::new(msg))) {
            let why = if is_closed(&e) { format!("{e}") } else { format!("send failed: {e:#}") };
            self.lose_session(&why);
        }
    }

    // ------------------------------------------------------------------ run
    /// Run until the stop flag is set (or `duration_s` elapsed), then damp
    /// (`shutdown_damp_s`) and close the HAL.
    pub fn run(&mut self, duration_s: Option<f64>) -> Result<()> {
        self.core.start()?;
        self.rt_setup = rt::setup_current_thread(self.cfg.rt_priority, &self.cfg.cpu_affinity);
        for w in &self.rt_setup.warnings {
            self.log.print(format!("[guard] {w}"));
        }
        if let Some(p) = self.rt_setup.priority {
            self.log.print(format!("[guard] SCHED_FIFO priority {p}"));
        }
        self.event(
            "start",
            &[
                ("socket", self.cfg.socket.display().to_string()),
                ("control_hz", self.cfg.control_hz.to_string()),
                ("shadow", self.cfg.shadow.to_string()),
                ("pid", std::process::id().to_string()),
            ],
        );
        let dt_ns = (1e9 / self.cfg.control_hz).round() as i64;
        let spin_ns = (self.cfg.spin_us * 1e3) as i64;
        let t_end = duration_s.map(|d| monotonic_ns() + (d * 1e9) as i64);
        let status_every = (self.cfg.status_every_s * self.cfg.control_hz).round() as u64;
        let mut next = monotonic_ns() + dt_ns;
        while !self.stop.load(Ordering::Acquire) {
            // wait for the deadline, handling IO as it arrives
            loop {
                let now = monotonic_ns();
                let left = next - now - spin_ns;
                if left <= 0 {
                    break;
                }
                let mut fds = vec![self.listener_fd()];
                if let Some(s) = &self.session {
                    fds.push(s.conn.fd());
                }
                let ready = crate::ipc::poll_readable(&fds, Duration::from_nanos(left as u64));
                if ready.first().copied().unwrap_or(false) {
                    self.accept();
                }
                if self.session.is_some() {
                    self.handle_session_io();
                }
                if let Some(s) = self.session.as_mut() {
                    if s.conn.pending() > 0 {
                        if let Err(e) = s.conn.flush() {
                            let why = format!("{e}");
                            self.lose_session(&why);
                        }
                    }
                }
                if self.stop.load(Ordering::Acquire) {
                    break;
                }
            }
            rt::sleep_until_ns(next, spin_ns);
            let t0 = monotonic_ns();
            self.stats.wake.record_ns(t0 - next);
            self.tick(t0);
            let us = (monotonic_ns() - t0) as f64 * 1e-3;
            self.stats.max_tick_us = self.stats.max_tick_us.max(us);
            self.stats.ticks += 1;
            if status_every > 0 && self.stats.ticks.is_multiple_of(status_every) {
                self.print_status();
            }
            next += dt_ns;
            let now = monotonic_ns();
            if now > next {
                self.stats.overruns += 1;
                if now - next > 5 * dt_ns {
                    next = now + dt_ns;
                }
            }
            if t_end.is_some_and(|t| now >= t) {
                break;
            }
        }
        self.shutdown();
        Ok(())
    }

    fn listener_fd(&self) -> i32 {
        use std::os::fd::AsRawFd;
        self.listener.as_raw_fd()
    }

    /// One-line status (stderr, via the background logger).
    pub fn print_status(&self) {
        let hal = self.core.hal().stats();
        let g = |k: &str| hal.get(k).copied().unwrap_or(0.0);
        let sess = match &self.session {
            Some(s) if s.hello.is_some() => format!("session {} pid {}", s.id, s.pid),
            _ => "no policy".into(),
        };
        let pico = match self.core.pico_estop_stats() {
            Some((st, p)) => format!(
                " pico={} pico_presses={} pico_estops={}",
                st.map(|s| s.name()).unwrap_or("-"),
                p.presses,
                p.estops
            ),
            None => String::new(),
        };
        self.log.print(format!(
            "[guard] {} | {} | latch={} | writes={} wd_trips={} estop_trips={}{pico} | cmds ok={} rej={} | rtt p99={:.0}us tick max={:.0}us overruns={} events_dropped={}",
            self.core.mode(),
            sess,
            self.core.latch().unwrap_or("none"),
            g("writes"),
            g("watchdog_trips"),
            g("estop_trips"),
            self.stats.commands_accepted,
            self.stats.commands_rejected,
            self.stats.rtt.summary().p99_us,
            self.stats.max_tick_us,
            self.stats.overruns,
            self.log.dropped(),
        ));
    }

    fn shutdown(&mut self) {
        self.event("stop", &[("mode", self.core.mode().name().into())]);
        if let Some(s) = self.session.as_mut() {
            let _ = s.conn.send(&Msg::Bye("guard stopping".into()));
            let _ = s.conn.flush();
        }
        self.core.shutdown_damp();
        self.core.close();
        self.session = None;
        let _ = std::fs::remove_file(&self.cfg.socket);
        self.print_status();
        // write every queued event before the process exits (holodeploy-guard uses _exit)
        self.log.close();
    }
}
