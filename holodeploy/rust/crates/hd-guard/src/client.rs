//! [`IpcGuard`]: the policy process's [`GuardPort`] onto a running `holodeploy-guard`.
//!
//! One control tick of the policy = one State from the guard: [`GuardPort::read`]
//! blocks until the next State arrives (the guard is the clock), the loop computes,
//! and [`GuardPort::end_tick`] sends exactly one Command reply (events, activation
//! readiness, policy fault, PD target). The reply doubles as the heartbeat.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use hd_core::{JointCommand, RobotState};

use crate::fsm::{Mode, RobotFsm, Transition};
use crate::ipc::Conn;
use crate::port::GuardPort;
use crate::proto::{CommandMsg, Hello, Msg, StateMsg, Welcome};
use crate::rt::{monotonic_ns, LatencyHistogram};

/// Client settings (`guard:` section).
#[derive(Clone, Debug)]
pub struct IpcGuardConfig {
    pub socket: PathBuf,
    /// wait this long for the guard socket to appear / accept (`guard.connect_timeout_s`, 10)
    pub connect_timeout: Duration,
    /// max wait for the next State once running (`guard.state_timeout_s`, 0.5)
    pub state_timeout: Duration,
}

/// Policy-side connection to the guard process.
pub struct IpcGuard {
    cfg: IpcGuardConfig,
    conn: Option<Conn>,
    welcome: Option<Welcome>,
    fsm: RobotFsm,
    last: Option<Box<StateMsg>>,
    transitions: Vec<Transition>,
    refused: Vec<String>,
    reply: CommandMsg,
    have_reply: bool,
    seq: u64,
    closed: bool,
    /// guard State send -> policy receive
    pub state_latency: LatencyHistogram,
    states_skipped: u64,
}

impl IpcGuard {
    pub fn new(cfg: IpcGuardConfig) -> Self {
        Self {
            cfg,
            conn: None,
            welcome: None,
            fsm: RobotFsm::new(0.0, 0.0),
            last: None,
            transitions: vec![],
            refused: vec![],
            reply: CommandMsg::default(),
            have_reply: false,
            seq: 0,
            closed: false,
            state_latency: LatencyHistogram::default(),
            states_skipped: 0,
        }
    }

    pub fn welcome(&self) -> Option<&Welcome> {
        self.welcome.as_ref()
    }

    fn absorb(&mut self, s: Box<StateMsg>) {
        for t in &s.transitions {
            let (Some(src), Some(dst)) = (Mode::from_code(t.src as i64), Mode::from_code(t.dst as i64)) else {
                continue;
            };
            let tr = Transition { src, dst, reason: t.reason.clone() };
            self.fsm.history.push(tr.clone());
            self.transitions.push(tr);
        }
        self.refused.extend(s.refused.iter().cloned());
        if let Some(m) = Mode::from_code(s.mode as i64) {
            self.fsm.mode = m;
        }
        self.fsm.t_enter = s.t_enter;
        self.last = Some(s);
    }
}

impl GuardPort for IpcGuard {
    fn feedback_origin(&self) -> hd_core::FeedbackOrigin {
        hd_core::FeedbackOrigin::from_stat(self.last.as_ref().and_then(|s| s.stats.get("feedback_origin")))
    }
    fn kind(&self) -> &'static str {
        "process"
    }

    fn start(&mut self, hello: &Hello) -> Result<()> {
        let t0 = Instant::now();
        let mut conn = loop {
            match Conn::connect(&self.cfg.socket) {
                Ok(c) => break c,
                Err(e) if t0.elapsed() < self.cfg.connect_timeout => {
                    log::debug!("guard not reachable yet: {e:#}");
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(e) => {
                    return Err(e).context("is `holodeploy-guard run <profile>` running? Start the guard first")
                }
            }
        };
        conn.send(&Msg::Hello(hello.clone()))?;
        let w = loop {
            match conn.recv_timeout(Duration::from_secs(3))? {
                Some(Msg::Welcome(w)) => break w,
                Some(Msg::State(_)) => continue,
                Some(m) => bail!("guard sent {} before welcome", m.kind_name()),
                None => bail!("guard did not answer the hello within 3 s"),
            }
        };
        if !w.accepted {
            bail!("guard refused the session: {}", w.reason);
        }
        eprintln!(
            "[holodeploy] connected to guard pid {} (session {}, {} Hz{})",
            w.guard_pid,
            w.session,
            w.control_hz,
            if w.shadow { ", SHADOW" } else { "" }
        );
        self.welcome = Some(w);
        self.conn = Some(conn);
        Ok(())
    }

    fn lockstep(&self) -> bool {
        false
    }

    fn externally_paced(&self) -> bool {
        true
    }

    fn read(&mut self) -> Result<Option<RobotState>> {
        let timeout = self.cfg.state_timeout;
        let conn = self.conn.as_mut().context("guard not connected")?;
        // block for the next State, then drain whatever else is queued (a slow policy
        // answers only the newest State; transitions of skipped ones are kept)
        let mut got: Vec<Box<StateMsg>> = vec![];
        let deadline = Instant::now() + timeout;
        while got.is_empty() {
            let left = deadline.saturating_duration_since(Instant::now());
            match conn.recv_timeout(left)? {
                Some(Msg::State(s)) => got.push(s),
                Some(Msg::Bye(r)) => bail!("guard closed the session: {r}"),
                Some(m) => log::warn!("unexpected {} from guard", m.kind_name()),
                None => bail!("no state from the guard for {:.0} ms", timeout.as_secs_f64() * 1e3),
            }
        }
        while let Some(m) = conn.try_recv()? {
            match m {
                Msg::State(s) => got.push(s),
                Msg::Bye(r) => bail!("guard closed the session: {r}"),
                m => log::warn!("unexpected {} from guard", m.kind_name()),
            }
        }
        self.states_skipped += got.len() as u64 - 1;
        let now = monotonic_ns();
        for s in got {
            self.state_latency.record_ns(now - s.stamp_ns);
            self.absorb(s);
        }
        let last = self.last.as_ref().expect("state");
        self.reply = CommandMsg { state_seq: last.seq, active_epoch: last.active_epoch, ..Default::default() };
        self.have_reply = true;
        Ok(last.state.clone())
    }

    fn mode(&self) -> Mode {
        self.fsm.mode
    }

    fn fsm(&self) -> &RobotFsm {
        &self.fsm
    }

    fn event(&mut self, ev: &str, _now: f64, policy_ready: std::result::Result<(), String>) -> Option<String> {
        if ev == hd_core::events::ACTIVATE {
            self.reply.activation_block = policy_ready.err();
        }
        self.reply.events.push(ev.to_string());
        None
    }

    fn check(&mut self, _now_ns: i64, _now: f64) {}

    fn fault(&mut self, _now: f64, reason: &str) {
        self.reply.fault = Some(reason.to_string());
    }

    fn command(&mut self, policy: Option<JointCommand>, _now: f64, _now_ns: i64) -> Option<JointCommand> {
        if self.fsm.mode != Mode::Active || self.reply.fault.is_some() {
            return None;
        }
        self.reply.command = policy.clone();
        policy
    }

    fn end_tick(&mut self) -> Result<()> {
        if !self.have_reply {
            return Ok(());
        }
        self.have_reply = false;
        self.seq += 1;
        let mut reply = std::mem::take(&mut self.reply);
        reply.seq = self.seq;
        reply.stamp_ns = monotonic_ns();
        let conn = self.conn.as_mut().context("guard not connected")?;
        conn.send(&Msg::Command(Box::new(reply)))
    }

    fn take_transitions(&mut self) -> Vec<Transition> {
        std::mem::take(&mut self.transitions)
    }

    fn take_refused(&mut self) -> Vec<String> {
        std::mem::take(&mut self.refused)
    }

    fn latch(&self) -> Option<String> {
        self.last.as_ref().and_then(|s| s.latch.clone())
    }

    fn last_fault(&self) -> Option<String> {
        self.last.as_ref().and_then(|s| s.last_fault.clone())
    }

    fn clamped_joints(&self) -> u32 {
        self.last.as_ref().map_or(0, |s| s.clamped_joints)
    }

    fn stats(&self) -> BTreeMap<String, f64> {
        let mut m = self.last.as_ref().map(|s| s.stats.clone()).unwrap_or_default();
        let l = self.state_latency.summary();
        m.insert("ipc_state_latency_p99_us".into(), l.p99_us);
        m.insert("ipc_state_latency_max_us".into(), l.max_us);
        m.insert("ipc_states_skipped".into(), self.states_skipped as f64);
        m
    }

    fn shutdown_damp(&mut self) {
        if self.closed {
            return;
        }
        if let Some(c) = self.conn.as_mut() {
            let _ = c.send(&Msg::Bye("policy shutting down".into()));
            let _ = c.flush();
        }
    }

    fn close(&mut self) {
        self.closed = true;
        self.conn = None;
    }
}
