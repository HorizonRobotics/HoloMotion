//! HoloMotion numpy-over-ZMQ wire format and the live `reference_qpos` stream logic,
//! shared by `kind: zmq_reference` (hd-app) and `operator_xr` `mode: holomotion`
//! (the XR source adapter).
//!
//! Wire-compatible with HoloMotion v1.4.1 `reference_transport.py`
//! (`pack_numpy_message`, `ZmqReferenceSubscriber` / `BestEffortReferencePublisher`).
//! One ZMQ message (single frame) is
//!
//! ```text
//! topic bytes (default "reference_qpos")
//! + 1280-byte JSON header, NUL padded: {"v":1,"endian":"le","count":1,
//!                                       "fields":[{"name":..,"dtype":..,"shape":[..]}, ..]}
//! + the raw little-endian arrays in field order (dtypes f32 f64 i32 i64 u8 bool)
//! ```
//!
//! [`pack_message`] writes the header byte-identically to Python's
//! `json.dumps(..., separators=(",", ":"))` with the HoloMotion key order.
//!
//! Reference fields used by [`decode`]: `reference_qpos` f32/f64[36] (required: root
//! position xyz m, root quaternion wxyz, 29 dof rad in robot order of the G1),
//! `frame_index` i64[1] (dedupe / gap detection), `timestamp_realtime` f64[1],
//! `timestamp_monotonic` f64[1], `retarget_ms` f32/f64[1] and `source_frame_seq`
//! i64[1] (optional, telemetry only). Other fields are skipped.
//!
//! # Stream semantics ([`RefStream`])
//!
//! * each **new** `frame_index` pushes one [`QposRing`] slot; the window's current
//!   frame is 11 slots behind the newest (HoloMotion `GpuReferenceQueue`);
//! * **duplicates** (same `frame_index`) are ignored (they do not refresh the age);
//! * **gaps** of up to `max_gap_fill` frames are filled by repeating the last pose;
//!   larger gaps, a `frame_index` that goes back (producer restart) or a packet arriving
//!   after the stream was stale **restart the ring** (13 new frames needed);
//! * **stale**: no new frame for `stale_after` -> the window is still written but
//!   flagged `extras["reference_stale"] = [1]` (the controller freezes);
//! * bad packets are counted and dropped by the receiver, never padded.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use crossbeam_channel::{Receiver, Sender, TrySendError};
use hd_adapters::holomotion::{window_of, QposRing, CURRENT_INDEX, ROOT_DIM};
use hd_core::math::{heading_quat, heading_quat_inv, quat_mul, quat_normalize, slerp};
use hd_core::{CommandFrame, RobotState};

pub use hd_protocol::holomotion_ref::*;

/// Decoded packets buffered between the receiver thread and poll.
const QUEUE_CAP: usize = 256;
/// Maximum message accepted by the receiver.
const MAX_MESSAGE: usize = 64 * 1024;

// ---------------------------------------------------------------- stream state
/// Stream parameters.
#[derive(Clone, Debug)]
pub struct StreamConfig {
    /// no new frame for longer than this -> stale (freeze)
    pub stale_after: Duration,
    /// lost frames filled by repeating the last pose (larger gaps restart the ring)
    pub max_gap_fill: u64,
    /// reference frame rate (window `reference_dt = 1 / fps`)
    pub fps: f64,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            stale_after: Duration::from_millis(600),
            max_gap_fill: 5,
            fps: 50.0,
        }
    }
}

/// Stream counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamCounters {
    /// new frames pushed (excluding gap fill)
    pub frames: u64,
    pub dup: u64,
    /// slots filled by repeating the last pose
    pub gap_frames: u64,
    /// ring restarts (big gap, index went back, resume after stale, explicit reset)
    pub resets: u64,
}

/// What [`RefStream::ingest`] did with a packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ingest {
    New,
    Duplicate,
    /// new frame after `n` repeated (filled) slots
    Filled(u64),
    /// ring restarted, then the frame pushed
    Reset(ResetReason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetReason {
    /// gap of `n` lost frames > `max_gap_fill`
    Gap(u64),
    IndexWentBack,
    AfterStale,
}

/// Dedupe / gap fill / stale logic on top of a [`QposRing`] (no I/O, explicit time).
#[derive(Clone, Debug)]
pub struct RefStream {
    cfg: StreamConfig,
    ring: QposRing,
    last_index: Option<i64>,
    last_qpos: [f64; QPOS_DIM],
    last_new: Option<Instant>,
    last_packet: Option<RefPacket>,
    counters: StreamCounters,
}

impl RefStream {
    pub fn new(cfg: StreamConfig) -> Self {
        Self {
            cfg,
            ring: QposRing::new(NUM_JOINTS),
            last_index: None,
            last_qpos: [0.0; QPOS_DIM],
            last_new: None,
            last_packet: None,
            counters: StreamCounters::default(),
        }
    }

    pub fn config(&self) -> &StreamConfig {
        &self.cfg
    }

    pub fn ring(&self) -> &QposRing {
        &self.ring
    }

    pub fn counters(&self) -> StreamCounters {
        self.counters
    }

    /// Newest frame index (None before the first indexed frame).
    pub fn last_index(&self) -> Option<i64> {
        self.last_index
    }

    pub fn last_sender_timestamp(&self) -> Option<f64> {
        self.last_packet.and_then(|p| p.timestamp_realtime)
    }

    /// Newest accepted (non-duplicate) packet since the last restart.
    pub fn last_packet(&self) -> Option<&RefPacket> {
        self.last_packet.as_ref()
    }

    fn push(&mut self, q: &[f64; QPOS_DIM], identity: hd_core::ReferenceIdentity) {
        self.ring
            .push_identified(
                [q[0], q[1], q[2]],
                [q[3], q[4], q[5], q[6]],
                &q[ROOT_DIM..],
                identity,
            )
            .expect("ring width == QPOS_DIM");
    }

    /// Forget the window, index and age: the next packet starts a new window (13
    /// frames needed). Counted as a reset when anything was dropped.
    pub fn reset(&mut self) {
        if self.ring.seen() > 0 || self.last_new.is_some() {
            self.counters.resets += 1;
        }
        self.ring.clear();
        self.last_index = None;
        self.last_new = None;
        self.last_packet = None;
    }

    /// Feed one packet received at `at`.
    pub fn ingest(&mut self, p: &RefPacket, at: Instant) -> Ingest {
        let after_stale = self
            .last_new
            .is_some_and(|t| at.saturating_duration_since(t) > self.cfg.stale_after);
        let mut result = Ingest::New;
        match (self.last_index, p.frame_index) {
            (Some(l), Some(i)) if i == l => {
                self.counters.dup += 1;
                return Ingest::Duplicate;
            }
            (Some(l), Some(i)) if i < l => result = Ingest::Reset(ResetReason::IndexWentBack),
            (Some(l), Some(i)) => {
                let lost = (i as i128 - l as i128 - 1) as u64;
                if lost > self.cfg.max_gap_fill {
                    result = Ingest::Reset(ResetReason::Gap(lost));
                } else if lost > 0 && !after_stale {
                    result = Ingest::Filled(lost);
                }
            }
            _ => {}
        }
        if after_stale && !matches!(result, Ingest::Reset(_)) {
            result = Ingest::Reset(ResetReason::AfterStale);
        }
        match result {
            Ingest::Reset(_) => {
                self.ring.clear();
                self.counters.resets += 1;
            }
            Ingest::Filled(n) => {
                let last = self.last_qpos;
                for _ in 0..n {
                    // Gap-fill repeats the last actual packet: never invent a sidecar ID.
                    let identity = self
                        .last_packet
                        .map(|p| hd_core::ReferenceIdentity {
                            gap_filled: true,
                            frame_index: p.frame_index,
                            source_frame_seq: p.source_frame_seq,
                        })
                        .unwrap_or_default();
                    self.push(&last, identity);
                }
                self.counters.gap_frames += n;
            }
            _ => {}
        }
        self.push(
            &p.qpos,
            hd_core::ReferenceIdentity {
                gap_filled: false,
                frame_index: p.frame_index,
                source_frame_seq: p.source_frame_seq,
            },
        );
        self.counters.frames += 1;
        self.last_index = p.frame_index;
        self.last_qpos = p.qpos;
        self.last_new = Some(at);
        self.last_packet = Some(*p);
        result
    }

    /// Time since the last new frame (None = never received).
    pub fn age(&self, now: Instant) -> Option<Duration> {
        self.last_new.map(|t| now.saturating_duration_since(t))
    }

    /// No new frame for longer than `stale_after` (or never).
    pub fn is_stale(&self, now: Instant) -> bool {
        self.age(now).is_none_or(|a| a > self.cfg.stale_after)
    }

    /// 13 frames since the last (re)start.
    pub fn ready(&self) -> bool {
        self.ring.ready()
    }

    /// Fill `frame` for time `now`: the window when ready, `reference_stale = [1]`
    /// when stale or not ready. Returns whether the frame carries fresh data.
    pub fn write_frame(&self, frame: &mut CommandFrame, now: Instant) -> bool {
        let stale = self.is_stale(now);
        if self.ready() {
            self.ring
                .write_frame(frame, 1.0 / self.cfg.fps)
                .expect("ready");
        } else {
            frame.joint_reference = None;
            frame.root_reference = None;
            frame.reference_identity = hd_core::ReferenceIdentity::default();
        }
        if stale || !self.ready() {
            frame.extras.insert(STALE_EXTRA.into(), vec![1.0]);
        } else {
            frame.extras.remove(STALE_EXTRA);
        }
        self.ready() && !stale
    }
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    #[test]
    fn current_identity_survives_wrap_gap_fill_and_reset() {
        let mut stream = RefStream::new(StreamConfig::default());
        let at = Instant::now();
        let mut q = [0.0; QPOS_DIM];
        q[3] = 1.0;
        let mut frame = CommandFrame::default();
        for i in 0..30 {
            q[0] = i as f64;
            let mut p = RefPacket::new(q, Some(i));
            p.source_frame_seq = Some(9007199254740993 + i);
            stream.ingest(&p, at);
        }
        assert!(stream.write_frame(&mut frame, at));
        // Newest=29, current=18; exact i64 IDs, not the newest packet.
        assert_eq!(frame.reference_identity.frame_index, Some(18));
        assert!(!frame.reference_identity.gap_filled);
        assert_eq!(
            frame.reference_identity.source_frame_seq,
            Some(9007199254741011)
        );
        let p = RefPacket::new(q, Some(32));
        assert_eq!(stream.ingest(&p, at), Ingest::Filled(2));
        for i in 33..42 {
            stream.ingest(&RefPacket::new(q, Some(i)), at);
        }
        stream.write_frame(&mut frame, at);
        // Current is a gap-filled slot: it repeats packet 29, never invents ID 30.
        assert_eq!(frame.reference_identity.frame_index, Some(29));
        assert!(frame.reference_identity.gap_filled);
        assert_eq!(frame.root_reference.as_ref().unwrap().row(1)[0], 29.0);
        assert!(!stream.write_frame(&mut frame, at + Duration::from_secs(1)));
        assert!(frame.reference_identity.gap_filled); // frozen keeps slot provenance
        stream.ingest(&RefPacket::new(q, Some(1)), at);
        assert!(!stream.write_frame(&mut frame, at));
        assert_eq!(
            frame.reference_identity,
            hd_core::ReferenceIdentity::default()
        );
        assert!(frame.joint_reference.is_none());
    }
}

// ---------------------------------------------------------------- blend-in
/// Pose a blend starts from: dof (robot order) and optionally the root height and the
/// root roll/pitch ("tilt", yaw removed). Missing parts are not blended.
#[derive(Clone, Debug, PartialEq)]
pub struct BlendAnchor {
    pub dof: Vec<f64>,
    pub height: Option<f64>,
    pub tilt: Option<[f64; 4]>,
}

fn tilt_of(q: [f64; 4]) -> [f64; 4] {
    quat_normalize(quat_mul(heading_quat_inv(q), q))
}

impl BlendAnchor {
    /// From a reference qpos row (root pos, root quat wxyz, dof).
    pub fn from_qpos(q: &[f64]) -> Self {
        Self {
            dof: q[ROOT_DIM..].to_vec(),
            height: Some(q[2]),
            tilt: Some(tilt_of([q[3], q[4], q[5], q[6]])),
        }
    }

    /// From the measured robot state (joints + IMU roll/pitch; base height unknown).
    pub fn from_robot(state: &RobotState) -> Self {
        Self {
            dof: state.q.clone(),
            height: None,
            tilt: Some(tilt_of(state.base_quat)),
        }
    }
}

/// `3x^2 - 2x^3` on [0, 1].
pub fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Smooth blend-in of reference windows from an anchor pose to the live stream.
///
/// Every window row `k` (time `now + (k - CURRENT_INDEX) * reference_dt`) is blended
/// with `alpha = smoothstep((t_k - start) / duration_s)`, so a given reference instant
/// gets the same alpha in every window that contains it and future rows lead the
/// current one. Dof and root height: linear; root orientation: the live yaw is kept
/// (HoloMotion aligns yaw itself) and roll/pitch are slerped from the anchor's; root
/// xy is never touched (the policy only observes its frame-to-frame velocity).
///
/// * [`pin`](Self::pin): output the anchor only (alpha 0), e.g. in HOLD before activation;
/// * [`begin`](Self::begin): start ramping from the pinned anchor (activation);
/// * [`start`](Self::start): start ramping from a new anchor (recovery after a freeze).
///
/// `duration_s = 0` disables everything (frames are left bit-identical).
#[derive(Clone, Debug)]
pub struct BlendIn {
    pub duration_s: f64,
    anchor: Option<BlendAnchor>,
    start: Option<f64>,
}

impl BlendIn {
    pub fn new(duration_s: f64) -> Self {
        Self {
            duration_s,
            anchor: None,
            start: None,
        }
    }

    pub fn enabled(&self) -> bool {
        self.duration_s > 0.0
    }

    pub fn pin(&mut self, anchor: BlendAnchor) {
        if self.enabled() {
            self.anchor = Some(anchor);
            self.start = None;
        }
    }

    /// Start the ramp from the pinned anchor (no-op without one).
    pub fn begin(&mut self, now: f64) {
        if self.anchor.is_some() {
            self.start = Some(now);
        }
    }

    pub fn start(&mut self, anchor: BlendAnchor, now: f64) {
        if self.enabled() {
            self.anchor = Some(anchor);
            self.start = Some(now);
        }
    }

    pub fn clear(&mut self) {
        self.anchor = None;
        self.start = None;
    }

    /// Blend active (pinned or ramping).
    pub fn active(&self) -> bool {
        self.anchor.is_some()
    }

    fn alpha_at(&self, now: f64, row: usize, dt: f64) -> f64 {
        match self.start {
            None => 0.0,
            Some(t0) => {
                smoothstep((now - t0 + (row as f64 - CURRENT_INDEX as f64) * dt) / self.duration_s)
            }
        }
    }

    /// Current-row alpha (None = no blend active).
    pub fn alpha(&self, now: f64, dt: f64) -> Option<f64> {
        self.active().then(|| self.alpha_at(now, CURRENT_INDEX, dt))
    }

    /// Blend the window of `frame` in place; returns the current-row alpha (None when
    /// inactive). The blend ends (and is cleared) once even the oldest row has alpha 1.
    pub fn apply(&mut self, frame: &mut CommandFrame, now: f64) -> Option<f64> {
        let anchor = self.anchor.as_ref()?;
        let dt = if frame.reference_dt > 0.0 {
            frame.reference_dt
        } else {
            0.02
        };
        if let (Some(j), Some(r)) = (
            frame.joint_reference.as_mut(),
            frame.root_reference.as_mut(),
        ) {
            for k in 0..j.rows.min(r.rows) {
                let a = self.alpha_at(now, k, dt);
                if anchor.dof.len() == j.cols {
                    for (v, a0) in j.row_mut(k).iter_mut().zip(&anchor.dof) {
                        *v = a0 + a * (*v - a0);
                    }
                }
                let row = r.row_mut(k);
                if let Some(h) = anchor.height {
                    row[2] = h + a * (row[2] - h);
                }
                if let Some(t) = anchor.tilt {
                    let live = [row[3], row[4], row[5], row[6]];
                    let q =
                        quat_normalize(quat_mul(heading_quat(live), slerp(t, tilt_of(live), a)));
                    row[3..7].copy_from_slice(&q);
                }
            }
        }
        let alpha = self.alpha_at(now, CURRENT_INDEX, dt);
        if self.alpha_at(now, 0, dt) >= 1.0 {
            self.clear();
        }
        Some(alpha)
    }
}

/// [`BlendIn`] policy shared by the HoloMotion reference sources (no-op with
/// `blend_in_s = 0`): outside ACTIVE the window is pinned to the measured robot pose;
/// the first ACTIVE tick ramps from it (activation); `resumed` (the stream became
/// fresh again after a freeze / stale period in ACTIVE) ramps from the frozen pose,
/// i.e. the current row of the last fresh output frame.
#[derive(Clone, Debug)]
pub struct RefBlend {
    pub blend: BlendIn,
    /// current-row alpha of the last frame (None = no blend)
    pub alpha: Option<f64>,
    /// blends started
    pub blends: u64,
    was_active: bool,
    last_current: Option<Vec<f64>>,
    /// configured `blend_in_s` (a KEEP exit ramp may use its own duration)
    default_s: f64,
}

impl RefBlend {
    pub fn new(blend_in_s: f64) -> Self {
        Self {
            blend: BlendIn::new(blend_in_s),
            alpha: None,
            blends: 0,
            was_active: false,
            last_current: None,
            default_s: blend_in_s,
        }
    }

    /// KEEP -> teleop: ramp from the held pose (current row of the last fresh output
    /// frame, i.e. what the controller holds) to the live window. The duration grows with
    /// the largest dof distance: `close_s` up to `close_rad`, else `err / rate_rad_s`
    /// clamped to [max(blend_in_s, close_s), max_s]. Returns (max dof error rad, duration s).
    /// Applies even with `blend_in_s = 0`.
    pub fn enter_from_held(&mut self, frame: &CommandFrame, now: f64, close_rad: f64, close_s: f64,
                           rate_rad_s: f64, max_s: f64) -> Option<(f64, f64)> {
        let held = self.last_current.as_ref()?;
        let (j, _) = window_of(frame, NUM_JOINTS).ok().flatten()?;
        let err = held[ROOT_DIM..].iter().zip(j.row(CURRENT_INDEX))
            .map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let dur = if err <= close_rad { close_s }
            else { (err / rate_rad_s).clamp(self.default_s.max(close_s), max_s.max(close_s)) };
        self.blend.duration_s = dur;
        self.blend.start(BlendAnchor::from_qpos(held), now);
        self.blends += 1;
        Some((err, dur))
    }

    pub fn apply(
        &mut self,
        frame: &mut CommandFrame,
        active: bool,
        resumed: bool,
        fresh: bool,
        state: Option<&RobotState>,
        now: f64,
    ) {
        if !self.blend.active() {
            self.blend.duration_s = self.default_s; // after a KEEP exit ramp
        }
        if !self.blend.enabled() {
            // frames stay bit-identical; still track the held pose for a KEEP exit
            self.was_active = active;
            self.track_current(frame, fresh);
            return;
        }
        if !active {
            if let Some(st) = state {
                self.blend.pin(BlendAnchor::from_robot(st));
            }
        } else if !self.was_active && self.blend.active() {
            self.blend.begin(now);
            self.blends += 1;
        }
        if active && resumed {
            if let Some(c) = &self.last_current {
                self.blend.start(BlendAnchor::from_qpos(c), now);
                self.blends += 1;
            }
        }
        self.was_active = active;
        self.alpha = self.blend.apply(frame, now);
        self.track_current(frame, fresh);
    }

    fn track_current(&mut self, frame: &CommandFrame, fresh: bool) {
        if fresh {
            if let Ok(Some((j, r))) = window_of(frame, NUM_JOINTS) {
                let mut row = r.row(CURRENT_INDEX).to_vec();
                row.extend_from_slice(j.row(CURRENT_INDEX));
                self.last_current = Some(row);
            }
        }
    }
}

// ---------------------------------------------------------------- sockets
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SocketMode {
    Connect,
    Bind,
}

impl SocketMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "connect" => Ok(Self::Connect),
            "bind" => Ok(Self::Bind),
            m => bail!("mode must be connect|bind, got {m}"),
        }
    }

    /// Connect or bind `sock` to `endpoint`.
    pub fn apply(self, sock: &zmq::Socket, endpoint: &str) -> Result<()> {
        match self {
            Self::Connect => sock.connect(endpoint),
            Self::Bind => sock.bind(endpoint),
        }
        .with_context(|| format!("{self:?} {endpoint}"))
    }
}

/// Receiver-thread counters.
#[derive(Debug, Default)]
pub struct RxStats {
    /// valid packets
    pub rx: AtomicU64,
    /// invalid packets (dropped)
    pub bad: AtomicU64,
    /// decoded packets dropped because `poll` did not drain the queue
    pub overflow: AtomicU64,
}

/// Decoded packet + receive time.
pub type RefItem = (RefPacket, Instant);

/// Background ZMQ SUB thread (no CONFLATE: every frame advances the window) that
/// decodes and validates reference packets into a bounded queue (newest kept). The
/// control thread only drains it ([`RefReceiver::try_recv`], never blocks).
pub struct RefReceiver {
    rx: Option<Receiver<RefItem>>,
    running: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    stats: Arc<RxStats>,
    last_error: Arc<Mutex<String>>,
}

impl RefReceiver {
    /// Subscribe to `topic` on `endpoint` and start the receiver thread.
    pub fn start(
        name: &str,
        ctx: &zmq::Context,
        endpoint: &str,
        mode: SocketMode,
        topic: &str,
        rcvhwm: i32,
        stats: Arc<RxStats>,
    ) -> Result<Self> {
        let sock = ctx.socket(zmq::SUB)?;
        sock.set_rcvhwm(rcvhwm)?;
        sock.set_linger(0)?;
        sock.set_subscribe(topic.as_bytes())?;
        mode.apply(&sock, endpoint)
            .with_context(|| format!("source {name}"))?;
        let (tx, rx) = crossbeam_channel::bounded(QUEUE_CAP);
        let running = Arc::new(AtomicBool::new(true));
        let last_error = Arc::new(Mutex::new(String::new()));
        let (r, s, e, t, n, drain) = (
            running.clone(),
            stats.clone(),
            last_error.clone(),
            topic.as_bytes().to_vec(),
            name.to_string(),
            rx.clone(),
        );
        let thread = std::thread::Builder::new()
            .name(format!("{name}-rx"))
            .spawn(move || {
                if let Err(err) = rx_loop(sock, t, r, tx, drain, s, e) {
                    log::error!("[{n}] reference receiver stopped: {err:#}");
                }
            })?;
        Ok(Self {
            rx: Some(rx),
            running,
            thread: Some(thread),
            stats,
            last_error,
        })
    }

    /// Next queued packet (never blocks).
    pub fn try_recv(&self) -> Option<RefItem> {
        self.rx.as_ref().and_then(|rx| rx.try_recv().ok())
    }

    pub fn stats(&self) -> &Arc<RxStats> {
        &self.stats
    }

    /// Last decode error (empty if none; never blocks).
    pub fn last_error(&self) -> String {
        self.last_error
            .try_lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        self.rx = None;
    }
}

impl Drop for RefReceiver {
    fn drop(&mut self) {
        self.stop();
    }
}

fn rx_loop(
    sock: zmq::Socket,
    topic: Vec<u8>,
    running: Arc<AtomicBool>,
    tx: Sender<RefItem>,
    drain: Receiver<RefItem>,
    stats: Arc<RxStats>,
    last_error: Arc<Mutex<String>>,
) -> Result<()> {
    let mut buf = vec![0u8; MAX_MESSAGE];
    let bad = |e: String| {
        stats.bad.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut s) = last_error.lock() {
            *s = e;
        }
    };
    while running.load(Ordering::Relaxed) {
        if sock.poll(zmq::POLLIN, 50)? == 0 {
            continue;
        }
        loop {
            let n = match sock.recv_into(&mut buf, zmq::DONTWAIT) {
                Ok(n) => n,
                Err(zmq::Error::EAGAIN) => break,
                Err(zmq::Error::EINTR) => continue,
                Err(e) => return Err(e.into()),
            };
            let at = Instant::now();
            if n > buf.len() {
                bad(format!("message of {n} bytes > {MAX_MESSAGE}"));
                continue;
            }
            match decode(&buf[..n], &topic) {
                Ok(p) => {
                    stats.rx.fetch_add(1, Ordering::Relaxed);
                    match tx.try_send((p, at)) {
                        Ok(()) => {}
                        Err(TrySendError::Full(item)) => {
                            // keep the newest: drop the oldest queued packet
                            let _ = drain.try_recv();
                            stats.overflow.fetch_add(1, Ordering::Relaxed);
                            let _ = tx.try_send(item);
                        }
                        Err(TrySendError::Disconnected(_)) => return Ok(()),
                    }
                }
                Err(e) => bad(format!("{e:#}")),
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(k: f64) -> [f64; QPOS_DIM] {
        let mut v = [0.0; QPOS_DIM];
        v[0] = k;
        v[3] = 1.0;
        v[7] = k;
        v
    }

    #[test]
    fn pack_message_matches_python_header_and_rejects_bad_sizes() {
        let m = pack_message(
            b"t",
            &[
                WireField::u8("a", &[2], [1, 2]),
                WireField::i64("b", &[1], [3]),
            ],
        )
        .unwrap();
        let hdr = br#"{"v":1,"endian":"le","count":1,"fields":[{"name":"a","dtype":"u8","shape":[2]},{"name":"b","dtype":"i64","shape":[1]}]}"#;
        assert_eq!(&m[1..1 + hdr.len()], hdr);
        assert!(m[1 + hdr.len()..1 + HEADER_SIZE].iter().all(|b| *b == 0));
        assert_eq!(&m[1 + HEADER_SIZE..], &[1, 2, 3, 0, 0, 0, 0, 0, 0, 0]);
        let f = unpack_message(&m, b"t").unwrap();
        assert_eq!(
            (
                f[0].name.as_str(),
                f[1].name.as_str(),
                f[1].scalar_i64().unwrap()
            ),
            ("a", "b", 3)
        );
        assert_eq!(f[0].to_i64(), vec![1, 2]);
        let mut bad = WireField::u8("a", &[3], [1, 2]);
        assert!(pack_message(b"t", std::slice::from_ref(&bad)).is_err());
        bad.shape = vec![2];
        bad.name = "x".repeat(HEADER_SIZE);
        assert!(pack_message(b"t", &[bad]).is_err());
    }

    #[test]
    fn optional_sidecar_fields_roundtrip() {
        let full = RefPacket {
            timestamp_realtime: Some(1.5e9),
            timestamp_monotonic: Some(12.5),
            retarget_ms: Some(3.25),
            source_frame_seq: Some(77),
            ..RefPacket::new(q(2.0), Some(9))
        };
        assert_eq!(
            decode(&encode_packet(b"reference_qpos", &full), b"reference_qpos").unwrap(),
            full
        );
    }

    #[test]
    fn explicit_reset_starts_a_fresh_window() {
        let t0 = Instant::now();
        let mut s = RefStream::new(StreamConfig::default());
        s.reset();
        assert_eq!(s.counters().resets, 0); // nothing to drop
        for i in 0..13 {
            s.ingest(&RefPacket::new(q(i as f64), Some(i)), t0);
        }
        assert!(s.ready() && s.last_packet().is_some());
        s.reset();
        assert!(!s.ready() && s.age(t0).is_none() && s.last_packet().is_none());
        assert_eq!(s.counters().resets, 1);
        // a lower index after reset is a fresh start, not "index went back"
        assert_eq!(s.ingest(&RefPacket::new(q(1.0), Some(1)), t0), Ingest::New);
    }

    fn window(dof0: impl Fn(usize) -> f64, quat: [f64; 4]) -> CommandFrame {
        let mut ring = QposRing::new(NUM_JOINTS);
        for k in 0..13 {
            let mut v = q(0.0);
            v[3..7].copy_from_slice(&quat);
            v[2] = 0.8;
            v[7] = dof0(k);
            ring.push([v[0], v[1], v[2]], [v[3], v[4], v[5], v[6]], &v[7..])
                .unwrap();
        }
        let mut f = CommandFrame::default();
        ring.write_frame(&mut f, 0.02).unwrap();
        f
    }

    #[test]
    fn blend_in_ramps_per_row_keeps_yaw_and_clears() {
        let yawed = hd_core::math::quat_from_yaw(1.0);
        let mut anchor = BlendAnchor::from_qpos(&q(0.0));
        anchor.height = Some(0.7);
        anchor.tilt = Some(hd_core::math::quat_normalize([1.0, 0.1, 0.0, 0.0]));
        let mut b = BlendIn::new(1.0);
        b.pin(anchor.clone());
        let mut f = window(|_| 1.0, yawed);
        assert_eq!(b.apply(&mut f, 0.0), Some(0.0));
        let (j, r) = hd_adapters::holomotion::window_of(&f, NUM_JOINTS)
            .unwrap()
            .unwrap();
        assert!((0..13).all(|k| j.row(k)[0] == 0.0 && r.row(k)[2] == 0.7));
        // live yaw kept, anchor tilt used, root xy untouched
        let rq = [r.row(1)[3], r.row(1)[4], r.row(1)[5], r.row(1)[6]];
        assert!((hd_core::math::yaw_from_quat(rq) - 1.0).abs() < 1e-9);
        assert!((r.row(1)[0] - 0.0).abs() < 1e-12);
        b.begin(10.0);
        let mut f = window(|_| 1.0, yawed);
        let a = b.apply(&mut f, 10.5).unwrap();
        assert!((a - 0.5).abs() < 1e-12);
        let (j, _) = hd_adapters::holomotion::window_of(&f, NUM_JOINTS)
            .unwrap()
            .unwrap();
        for k in 1..13 {
            assert!(j.row(k)[0] > j.row(k - 1)[0], "future rows lead");
        }
        // alpha 1 for the oldest row (t >= start + duration + dt) -> blend ends, frame untouched
        let mut f = window(|_| 1.0, yawed);
        let before = f.clone();
        assert_eq!(b.apply(&mut f, 11.03), Some(1.0));
        assert!(!b.active());
        assert_eq!(f.joint_reference, before.joint_reference);
        let mut f2 = window(|_| 1.0, yawed);
        assert_eq!(b.apply(&mut f2, 11.1), None);
        // disabled: nothing pins or changes
        let mut off = BlendIn::new(0.0);
        off.pin(anchor);
        assert!(!off.active());
        let mut g = window(|k| k as f64, yawed);
        let g0 = g.clone();
        assert_eq!(off.apply(&mut g, 0.0), None);
        assert_eq!(g.joint_reference, g0.joint_reference);
        assert_eq!(g.root_reference, g0.root_reference);
        assert_eq!(smoothstep(0.5), 0.5);
    }
}
