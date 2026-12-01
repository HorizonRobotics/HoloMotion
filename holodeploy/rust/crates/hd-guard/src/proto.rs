//! Guard <-> policy wire protocol (version [`PROTOCOL_VERSION`]).
//!
//! Transport: one `SOCK_STREAM` unix-domain socket per policy session
//! (`guard.socket`, default `$XDG_RUNTIME_DIR/holodeploy-guard.sock`). Every message is
//! a frame `u32 length (LE) | payload`, payload = `b"HDG" | version u8 | kind u8 |
//! body`. All integers / floats little-endian, strings `u16 len | utf8`, float
//! vectors `u16 len | f64...`, options `u8 0/1 | value`.
//!
//! Session:
//! ```text
//! policy                                   guard
//!   Hello{pid, robot, joints, default_q, kp, kd} ->
//!                                       <- Welcome{accepted, reason, session, ...}
//!                                       <- State{seq=1, mode, epoch, robot state, ...}   every control tick
//!   Command{state_seq=1, epoch, events,  ->                                              exactly one reply per State
//!           fault, joint command?}                                                       (= policy heartbeat)
//!                                       <- State{seq=2, ...}
//!   ...
//!   Bye{reason}                          ->  (or EOF / kill -9: the kernel closes the socket)
//! ```
//! Both directions carry a sequence number and a `CLOCK_MONOTONIC` send stamp (same
//! clock in both processes on one host), so each side measures one-way latency.

use std::collections::BTreeMap;

use anyhow::{bail, ensure, Result};
use hd_core::{JointCommand, RemoteState, RobotState};

/// Bumped on every incompatible change of the message layout.
/// 2: Hello carries the controller PD gains (`kp`, `kd`).
pub const PROTOCOL_VERSION: u8 = 2;
const MAGIC: &[u8; 3] = b"HDG";
/// Upper bound for one frame (a State message is ~1.5 KB for 29 joints).
pub const MAX_FRAME: usize = 1 << 20;

const K_HELLO: u8 = 1;
const K_WELCOME: u8 = 2;
const K_STATE: u8 = 3;
const K_COMMAND: u8 = 4;
const K_BYE: u8 = 5;

/// First message of a session (policy -> guard).
#[derive(Clone, Debug, PartialEq)]
pub struct Hello {
    pub pid: u32,
    pub robot: String,
    pub num_joints: u16,
    pub controller: String,
    pub control_hz: f64,
    /// controller default pose (STANDUP / HOLD target), robot joint order
    pub default_q: Vec<f64>,
    /// controller PD gains as it commands them (incl. motor gain scales), robot joint
    /// order; the guard's HOLD gains (`guard.hold_gains`). Empty = unknown.
    pub kp: Vec<f64>,
    pub kd: Vec<f64>,
}

/// Guard's answer to [`Hello`].
#[derive(Clone, Debug, PartialEq)]
pub struct Welcome {
    pub accepted: bool,
    pub reason: String,
    pub session: u64,
    pub guard_pid: u32,
    pub control_hz: f64,
    /// guard HAL runs in shadow mode (never publishes lowcmd)
    pub shadow: bool,
}

/// FSM transition as reported by the guard.
#[derive(Clone, Debug, PartialEq)]
pub struct WireTransition {
    pub src: i8,
    pub dst: i8,
    pub reason: String,
}

/// Guard -> policy, once per control tick.
#[derive(Clone, Debug, PartialEq)]
pub struct StateMsg {
    pub seq: u64,
    pub stamp_ns: i64,
    /// FSM mode code (`Mode::code`)
    pub mode: i8,
    /// guard clock (s) when the current mode was entered
    pub t_enter: f64,
    /// incremented on every entry into ACTIVE; commands must echo it
    pub active_epoch: u64,
    /// transitions since the previous State (in order)
    pub transitions: Vec<WireTransition>,
    /// refused events since the previous State (e.g. "activate refused: ...")
    pub refused: Vec<String>,
    pub latch: Option<String>,
    pub last_fault: Option<String>,
    pub state: Option<RobotState>,
    /// joints clamped by the guard's safety filter in the last written command
    pub clamped_joints: u32,
    /// guard + HAL counters (writes, watchdog_trips, late_commands, ...)
    pub stats: BTreeMap<String, f64>,
}

/// Policy -> guard: the reply to one State (also the policy heartbeat).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct CommandMsg {
    pub seq: u64,
    pub stamp_ns: i64,
    /// `StateMsg::seq` this reply was computed from
    pub state_seq: u64,
    /// `StateMsg::active_epoch` the command belongs to
    pub active_epoch: u64,
    /// FSM events requested by operators / sources (standup, activate, hold, damp, estop, zero_torque)
    pub events: Vec<String>,
    /// `None` = the controller can be activated now; `Some(reason)` = not ready
    pub activation_block: Option<String>,
    /// policy-side fault (controller exception, reset failure) -> guard ESTOP
    pub fault: Option<String>,
    /// PD target (only meaningful while the guard is ACTIVE)
    pub command: Option<JointCommand>,
}

/// Any protocol message.
#[derive(Clone, Debug, PartialEq)]
pub enum Msg {
    Hello(Hello),
    Welcome(Welcome),
    State(Box<StateMsg>),
    Command(Box<CommandMsg>),
    Bye(String),
}

impl Msg {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Msg::Hello(_) => "hello",
            Msg::Welcome(_) => "welcome",
            Msg::State(_) => "state",
            Msg::Command(_) => "command",
            Msg::Bye(_) => "bye",
        }
    }
}

// ------------------------------------------------------------------ writer
/// Little-endian payload writer (reuses its buffer).
#[derive(Default)]
pub struct Writer {
    pub buf: Vec<u8>,
}

impl Writer {
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn bool(&mut self, v: bool) {
        self.u8(v as u8);
    }
    fn str(&mut self, s: &str) {
        let b = s.as_bytes();
        let n = b.len().min(u16::MAX as usize);
        self.u16(n as u16);
        self.buf.extend_from_slice(&b[..n]);
    }
    fn vec(&mut self, v: &[f64]) {
        let n = v.len().min(u16::MAX as usize);
        self.u16(n as u16);
        for x in &v[..n] {
            self.f64(*x);
        }
    }
    fn fixed(&mut self, v: &[f64]) {
        for x in v {
            self.f64(*x);
        }
    }
    fn opt_str(&mut self, s: &Option<String>) {
        match s {
            Some(s) => {
                self.u8(1);
                self.str(s);
            }
            None => self.u8(0),
        }
    }
    fn opt_vec(&mut self, v: Option<&[f64]>) {
        match v {
            Some(v) => {
                self.u8(1);
                self.vec(v);
            }
            None => self.u8(0),
        }
    }
    fn strs(&mut self, v: &[String]) {
        self.u16(v.len().min(u16::MAX as usize) as u16);
        for s in v.iter().take(u16::MAX as usize) {
            self.str(s);
        }
    }

    fn state(&mut self, s: &RobotState) {
        self.i64(s.stamp_ns);
        self.u64(s.tick);
        self.vec(&s.q);
        self.vec(&s.dq);
        self.vec(&s.tau);
        self.fixed(&s.base_quat);
        self.fixed(&s.base_gyro);
        self.fixed(&s.base_acc);
        self.strs(&s.remote.buttons);
        self.fixed(&[s.remote.lx, s.remote.ly, s.remote.rx, s.remote.ry]);
        self.opt_vec(s.base_pos.as_ref().map(|v| &v[..]));
        self.opt_vec(s.base_lin_vel.as_ref().map(|v| &v[..]));
        self.opt_vec(s.motor_temperature.as_deref());
    }

    fn command(&mut self, c: &JointCommand) {
        self.vec(&c.q);
        self.vec(&c.dq);
        self.vec(&c.kp);
        self.vec(&c.kd);
        self.vec(&c.tau_ff);
        self.i64(c.stamp_ns);
    }

    /// Encode one framed message (length prefix included) into `self.buf`.
    pub fn encode(&mut self, m: &Msg) -> &[u8] {
        self.buf.clear();
        self.u32(0); // length placeholder
        self.buf.extend_from_slice(MAGIC);
        self.u8(PROTOCOL_VERSION);
        match m {
            Msg::Hello(h) => {
                self.u8(K_HELLO);
                self.u32(h.pid);
                self.str(&h.robot);
                self.u16(h.num_joints);
                self.str(&h.controller);
                self.f64(h.control_hz);
                self.vec(&h.default_q);
                self.vec(&h.kp);
                self.vec(&h.kd);
            }
            Msg::Welcome(w) => {
                self.u8(K_WELCOME);
                self.bool(w.accepted);
                self.str(&w.reason);
                self.u64(w.session);
                self.u32(w.guard_pid);
                self.f64(w.control_hz);
                self.bool(w.shadow);
            }
            Msg::State(s) => {
                self.u8(K_STATE);
                self.u64(s.seq);
                self.i64(s.stamp_ns);
                self.u8(s.mode as u8);
                self.f64(s.t_enter);
                self.u64(s.active_epoch);
                self.u16(s.transitions.len() as u16);
                for t in &s.transitions {
                    self.u8(t.src as u8);
                    self.u8(t.dst as u8);
                    self.str(&t.reason);
                }
                self.strs(&s.refused);
                self.opt_str(&s.latch);
                self.opt_str(&s.last_fault);
                match &s.state {
                    Some(st) => {
                        self.u8(1);
                        self.state(st);
                    }
                    None => self.u8(0),
                }
                self.u32(s.clamped_joints);
                self.u16(s.stats.len() as u16);
                for (k, v) in &s.stats {
                    self.str(k);
                    self.f64(*v);
                }
            }
            Msg::Command(c) => {
                self.u8(K_COMMAND);
                self.u64(c.seq);
                self.i64(c.stamp_ns);
                self.u64(c.state_seq);
                self.u64(c.active_epoch);
                self.strs(&c.events);
                self.opt_str(&c.activation_block);
                self.opt_str(&c.fault);
                match &c.command {
                    Some(jc) => {
                        self.u8(1);
                        self.command(jc);
                    }
                    None => self.u8(0),
                }
            }
            Msg::Bye(r) => {
                self.u8(K_BYE);
                self.str(r);
            }
        }
        let n = (self.buf.len() - 4) as u32;
        self.buf[..4].copy_from_slice(&n.to_le_bytes());
        &self.buf
    }
}

// ------------------------------------------------------------------ reader
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.at + n <= self.b.len(), "truncated message ({} + {n} > {})", self.at, self.b.len());
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn bool(&mut self) -> Result<bool> {
        Ok(self.u8()? != 0)
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u16()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn vec(&mut self) -> Result<Vec<f64>> {
        let n = self.u16()? as usize;
        (0..n).map(|_| self.f64()).collect()
    }
    fn fixed<const N: usize>(&mut self) -> Result<[f64; N]> {
        let mut a = [0.0; N];
        for x in a.iter_mut() {
            *x = self.f64()?;
        }
        Ok(a)
    }
    fn opt_str(&mut self) -> Result<Option<String>> {
        Ok(if self.bool()? { Some(self.str()?) } else { None })
    }
    fn opt_vec(&mut self) -> Result<Option<Vec<f64>>> {
        Ok(if self.bool()? { Some(self.vec()?) } else { None })
    }
    fn strs(&mut self) -> Result<Vec<String>> {
        let n = self.u16()? as usize;
        (0..n).map(|_| self.str()).collect()
    }

    fn state(&mut self) -> Result<RobotState> {
        let stamp_ns = self.i64()?;
        let tick = self.u64()?;
        let q = self.vec()?;
        let dq = self.vec()?;
        let tau = self.vec()?;
        let base_quat = self.fixed::<4>()?;
        let base_gyro = self.fixed::<3>()?;
        let base_acc = self.fixed::<3>()?;
        let buttons = self.strs()?;
        let [lx, ly, rx, ry] = self.fixed::<4>()?;
        let v3 = |v: Option<Vec<f64>>| -> Result<Option<[f64; 3]>> {
            match v {
                None => Ok(None),
                Some(v) if v.len() == 3 => Ok(Some([v[0], v[1], v[2]])),
                Some(v) => bail!("expected 3 values, got {}", v.len()),
            }
        };
        let base_pos = v3(self.opt_vec()?)?;
        let base_lin_vel = v3(self.opt_vec()?)?;
        let motor_temperature = self.opt_vec()?;
        Ok(RobotState {
            stamp_ns,
            q,
            dq,
            tau,
            base_quat,
            base_gyro,
            base_acc,
            remote: RemoteState { buttons, lx, ly, rx, ry },
            tick,
            base_pos,
            base_lin_vel,
            motor_temperature,
            // motor health is checked by the guard itself and not sent to the policy
            motor_mode: None,
            motor_error: None,
            motor_voltage: None,
            battery: None,
        })
    }

    fn command(&mut self) -> Result<JointCommand> {
        let q = self.vec()?;
        let dq = self.vec()?;
        let kp = self.vec()?;
        let kd = self.vec()?;
        let tau_ff = self.vec()?;
        let stamp_ns = self.i64()?;
        let n = q.len();
        ensure!(
            [dq.len(), kp.len(), kd.len(), tau_ff.len()].iter().all(|&l| l == n),
            "joint command size mismatch"
        );
        Ok(JointCommand { q, dq, kp, kd, tau_ff, stamp_ns })
    }
}

/// Decode one payload (without the 4-byte length prefix).
pub fn decode(payload: &[u8]) -> Result<Msg> {
    let mut r = Reader { b: payload, at: 0 };
    ensure!(r.take(3)? == MAGIC, "bad magic (not a holodeploy-guard peer?)");
    let v = r.u8()?;
    ensure!(v == PROTOCOL_VERSION, "protocol version {v}, expected {PROTOCOL_VERSION}");
    let m = match r.u8()? {
        K_HELLO => Msg::Hello(Hello {
            pid: r.u32()?,
            robot: r.str()?,
            num_joints: r.u16()?,
            controller: r.str()?,
            control_hz: r.f64()?,
            default_q: r.vec()?,
            kp: r.vec()?,
            kd: r.vec()?,
        }),
        K_WELCOME => Msg::Welcome(Welcome {
            accepted: r.bool()?,
            reason: r.str()?,
            session: r.u64()?,
            guard_pid: r.u32()?,
            control_hz: r.f64()?,
            shadow: r.bool()?,
        }),
        K_STATE => {
            let seq = r.u64()?;
            let stamp_ns = r.i64()?;
            let mode = r.u8()? as i8;
            let t_enter = r.f64()?;
            let active_epoch = r.u64()?;
            let nt = r.u16()? as usize;
            let mut transitions = Vec::with_capacity(nt);
            for _ in 0..nt {
                transitions.push(WireTransition { src: r.u8()? as i8, dst: r.u8()? as i8, reason: r.str()? });
            }
            let refused = r.strs()?;
            let latch = r.opt_str()?;
            let last_fault = r.opt_str()?;
            let state = if r.bool()? { Some(r.state()?) } else { None };
            let clamped_joints = r.u32()?;
            let ns = r.u16()? as usize;
            let mut stats = BTreeMap::new();
            for _ in 0..ns {
                let k = r.str()?;
                stats.insert(k, r.f64()?);
            }
            Msg::State(Box::new(StateMsg {
                seq,
                stamp_ns,
                mode,
                t_enter,
                active_epoch,
                transitions,
                refused,
                latch,
                last_fault,
                state,
                clamped_joints,
                stats,
            }))
        }
        K_COMMAND => {
            let seq = r.u64()?;
            let stamp_ns = r.i64()?;
            let state_seq = r.u64()?;
            let active_epoch = r.u64()?;
            let events = r.strs()?;
            let activation_block = r.opt_str()?;
            let fault = r.opt_str()?;
            let command = if r.bool()? { Some(r.command()?) } else { None };
            Msg::Command(Box::new(CommandMsg {
                seq,
                stamp_ns,
                state_seq,
                active_epoch,
                events,
                activation_block,
                fault,
                command,
            }))
        }
        K_BYE => Msg::Bye(r.str()?),
        k => bail!("unknown message kind {k}"),
    };
    ensure!(r.at == payload.len(), "{} trailing bytes after {}", payload.len() - r.at, m.kind_name());
    Ok(m)
}

/// Incremental frame splitter for a byte stream.
#[derive(Default)]
pub struct FrameBuf {
    buf: Vec<u8>,
}

impl FrameBuf {
    pub fn extend(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
    }

    /// Next complete message, if any.
    pub fn next_msg(&mut self) -> Result<Option<Msg>> {
        if self.buf.len() < 4 {
            return Ok(None);
        }
        let n = u32::from_le_bytes(self.buf[..4].try_into()?) as usize;
        ensure!(n <= MAX_FRAME, "frame of {n} bytes exceeds the {MAX_FRAME} byte limit");
        if self.buf.len() < 4 + n {
            return Ok(None);
        }
        let m = decode(&self.buf[4..4 + n]);
        self.buf.drain(..4 + n);
        m.map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> RobotState {
        let mut s = RobotState::at_pose(&[0.1, -0.2, 0.3]);
        s.stamp_ns = 123;
        s.tick = 7;
        s.remote.buttons = vec!["select".into(), "A".into()];
        s.remote.ly = 0.5;
        s.motor_temperature = Some(vec![30.0, 31.0, 32.0]);
        s.base_pos = Some([1.0, 2.0, 3.0]);
        s
    }

    fn roundtrip(m: Msg) {
        let mut w = Writer::default();
        let bytes = w.encode(&m).to_vec();
        let mut fb = FrameBuf::default();
        // feed byte by byte: frames must reassemble across partial reads
        for (i, b) in bytes.iter().enumerate() {
            fb.extend(&[*b]);
            let got = fb.next_msg().unwrap();
            if i + 1 < bytes.len() {
                assert!(got.is_none());
            } else {
                assert_eq!(got.unwrap(), m);
            }
        }
    }

    #[test]
    fn all_messages_roundtrip() {
        roundtrip(Msg::Hello(Hello {
            pid: 42,
            robot: "unitree_g1".into(),
            num_joints: 3,
            controller: "sonic".into(),
            control_hz: 50.0,
            default_q: vec![0.1, 0.2, 0.3],
            kp: vec![99.1, 40.0, 14.25],
            kd: vec![6.3, 2.5, 0.9],
        }));
        roundtrip(Msg::Welcome(Welcome {
            accepted: false,
            reason: "busy".into(),
            session: 9,
            guard_pid: 1,
            control_hz: 50.0,
            shadow: true,
        }));
        roundtrip(Msg::State(Box::new(StateMsg {
            seq: 5,
            stamp_ns: -3,
            mode: 4,
            t_enter: 1.25,
            active_epoch: 2,
            transitions: vec![WireTransition { src: 3, dst: 4, reason: "activate".into() }],
            refused: vec!["activate refused: x".into()],
            latch: Some("watchdog".into()),
            last_fault: None,
            state: Some(state()),
            clamped_joints: 2,
            stats: BTreeMap::from([("writes".into(), 10.0)]),
        })));
        roundtrip(Msg::Command(Box::new(CommandMsg {
            seq: 1,
            stamp_ns: 2,
            state_seq: 5,
            active_epoch: 2,
            events: vec!["standup".into()],
            activation_block: Some("planner plan not ready".into()),
            fault: None,
            command: Some(JointCommand::new(vec![0.1; 3], vec![1.0; 3], vec![0.5; 3])),
        })));
        roundtrip(Msg::Bye("done".into()));
    }

    #[test]
    fn rejects_garbage() {
        assert!(decode(b"XYZ\x01\x01").is_err());
        assert!(decode(b"HDG\x09\x01").unwrap_err().to_string().contains("version"));
        let mut w = Writer::default();
        let mut b = w.encode(&Msg::Bye("x".into())).to_vec();
        b.push(0);
        assert!(decode(&b[4..]).unwrap_err().to_string().contains("trailing"));
        let mut fb = FrameBuf::default();
        fb.extend(&(u32::MAX).to_le_bytes());
        assert!(fb.next_msg().is_err());
    }
}
