//! Live HoloMotion reference over ZMQ as a command source (`kind: zmq_reference`).
//!
//! Wire-compatible with HoloMotion v1.4.1 `reference_transport.py`
//! (`ZmqReferenceSubscriber` / `BestEffortReferencePublisher`, also used by
//! `v14_reference_bridge_node` on the Thor). One ZMQ message (single frame) is
//!
//! ```text
//! topic bytes (default "reference_qpos")
//! + 1280-byte JSON header, NUL padded: {"v":1,"endian":"le","count":1,
//!                                       "fields":[{"name":..,"dtype":..,"shape":[..]}, ..]}
//! + the raw little-endian arrays in field order (dtypes f32 f64 i32 i64 u8 bool)
//! ```
//!
//! Used fields: `reference_qpos` f32[36] (required: root position xyz m, root quaternion
//! wxyz, 29 dof rad in URDF order == robot order of the G1), `frame_index` i64[1]
//! (optional, dedupe / gap detection), `timestamp_realtime` f64[1] (optional, telemetry
//! only). Other fields (`timestamp_monotonic`, `pico_fps`, ...) are skipped.
//!
//! # Semantics
//!
//! The producer publishes one retargeted pose per 20 ms. A background thread (SUB,
//! no CONFLATE: every frame advances the window) decodes and validates every packet;
//! `poll` (control thread) only drains a bounded queue (`try_recv`, never blocks) and
//! feeds a [`RefStream`]:
//!
//! * each **new** `frame_index` pushes one [`QposRing`] slot; the window's current
//!   frame is 11 slots behind the newest (HoloMotion `GpuReferenceQueue`);
//! * **duplicates** (same `frame_index`) are ignored (they do not refresh the age);
//! * **gaps** (lost packets) of up to `max_gap_fill` frames are filled by repeating the
//!   last pose so the window stays on the 50 Hz time grid; larger gaps, a
//!   `frame_index` that goes back (producer restart) or a packet arriving after the
//!   stream was stale **restart the ring**: no window until 13 new frames arrived
//!   (the controller freezes meanwhile), so a window never spans an outage;
//! * **stale**: no new frame for `stale_after_s` (HoloMotion `max_data_age`, 0.6 s)
//!   -> the window is still sent but flagged `extras["reference_stale"] = [1]`, so the
//!   `holomotion_motion` controller freezes (repeats its last current pose);
//! * before the ring holds 13 frames no window is sent: activation is refused;
//! * bad packets (topic, header JSON, version, dtype / shape / length, non-finite,
//!   |quat norm - 1| > 0.05) are counted and dropped, never padded.
//!
//! Packets without `frame_index` are all treated as new frames.
//!
//! ```yaml
//! sources:
//!   ref:
//!     kind: zmq_reference
//!     role: human
//!     endpoint: tcp://127.0.0.1:6002   # HoloMotion's Orin publisher binds tcp://*:6002
//!     mode: connect                    # or bind
//!     topic: reference_qpos
//!     fps: 50
//!     stale_after_s: 0.6
//!     max_gap_fill: 5
//!     blend_in_s: 0          # > 0: smooth blend-in at activation / after stale (see BlendIn)
//! ```
//!
//! Telemetry (`human_source/<key>`): `rx` (valid packets), `bad`, `dup`, `frames`
//! (new frames), `gap_frames` (slots filled), `resets` (ring restarts), `overflow`
//! (queue overflow drops), `age_s` (since the last new frame, -1 = never), `ready`,
//! `stale`, `frame_index` (newest, -1 = none), `sender_age_s` (receive time minus
//! `timestamp_realtime`, needs synchronised clocks, -1 = none).

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use hd_core::config::{as_f64, ValueExt};
use hd_core::{CommandFrame, CommandSource, RobotState, SourceOutput, SourceRole, Telemetry};
use serde_yaml::Value;

// The codec / stream logic is shared with `operator_xr` `mode: holomotion`.
pub use hd_io::holomotion_ref::{
    decode, encode, encode_packet, Ingest, RefBlend, RefPacket, RefReceiver, RefStream, ResetReason, RxStats, SocketMode,
    StreamConfig, StreamCounters, DEFAULT_ENDPOINT, DEFAULT_TOPIC, HEADER_SIZE, NUM_JOINTS, QPOS_DIM, QPOS_FIELD,
    QUAT_NORM_TOL, STALE_EXTRA,
};
#[cfg(test)]
use hd_adapters::holomotion::QposRing;

// ---------------------------------------------------------------- source
/// `kind: zmq_reference` configuration.
#[derive(Clone, Debug)]
pub struct ZmqReferenceConfig {
    pub role: SourceRole,
    pub endpoint: String,
    pub mode: SocketMode,
    pub topic: String,
    pub stream: StreamConfig,
    pub rcvhwm: i32,
    /// smooth blend-in at activation / after a stale period (0 = off, the default)
    pub blend_in_s: f64,
}

impl ZmqReferenceConfig {
    pub fn from_value(name: &str, cfg: &Value) -> Result<Self> {
        let role = match cfg.str_or("role", "human") {
            "human" => SourceRole::Human,
            "policy" => SourceRole::Policy,
            r => bail!("source {name}: role must be human|policy, got {r}"),
        };
        let mode = SocketMode::parse(cfg.str_or("mode", "connect")).with_context(|| format!("source {name}"))?;
        let fps = cfg.at("fps").and_then(as_f64).unwrap_or(50.0);
        let stale = cfg.at("stale_after_s").and_then(as_f64).unwrap_or(0.6);
        if !(fps.is_finite() && fps > 0.0) {
            bail!("source {name}: fps must be > 0");
        }
        if !(stale.is_finite() && stale > 0.0) {
            bail!("source {name}: stale_after_s must be > 0");
        }
        let gap = cfg.i64_or("max_gap_fill", 5);
        if !(0..=50).contains(&gap) {
            bail!("source {name}: max_gap_fill must be in 0..=50, got {gap}");
        }
        let topic = cfg.str_or("topic", DEFAULT_TOPIC).to_string();
        if topic.is_empty() {
            bail!("source {name}: empty topic");
        }
        Ok(Self {
            role,
            endpoint: cfg.str_or("endpoint", DEFAULT_ENDPOINT).to_string(),
            mode,
            topic,
            stream: StreamConfig { stale_after: Duration::from_secs_f64(stale), max_gap_fill: gap as u64, fps },
            rcvhwm: cfg.i64_or("rcvhwm", 1000).clamp(1, 100_000) as i32,
            blend_in_s: {
                let b = cfg.at("blend_in_s").and_then(as_f64).unwrap_or(0.0);
                if !(b.is_finite() && b >= 0.0) {
                    bail!("source {name}: blend_in_s must be >= 0");
                }
                b
            },
        })
    }
}

/// `kind: zmq_reference` command source.
pub struct ZmqReferenceSource {
    name: String,
    cfg: ZmqReferenceConfig,
    stream: RefStream,
    ctx: zmq::Context,
    receiver: Option<RefReceiver>,
    stats: Arc<RxStats>,
    // notice edges
    bad_seen: u64,
    bad_notice_at: Option<Instant>,
    was_ready: bool,
    was_stale: bool,
    blend: RefBlend,
    fsm: String,
    stale_in_active: bool,
    origin: Instant,
}

impl ZmqReferenceSource {
    pub fn new(name: &str, cfg: ZmqReferenceConfig) -> Self {
        Self {
            name: name.into(),
            stream: RefStream::new(cfg.stream.clone()),
            blend: RefBlend::new(cfg.blend_in_s),
            cfg,
            ctx: zmq::Context::new(),
            receiver: None,
            stats: Arc::new(RxStats::default()),
            bad_seen: 0,
            bad_notice_at: None,
            was_ready: false,
            was_stale: true,
            fsm: "PASSIVE".into(),
            stale_in_active: false,
            origin: Instant::now(),
        }
    }

    pub fn from_value(name: &str, cfg: &Value) -> Result<Self> {
        Ok(Self::new(name, ZmqReferenceConfig::from_value(name, cfg)?))
    }

    pub fn config(&self) -> &ZmqReferenceConfig {
        &self.cfg
    }

    pub fn stream(&self) -> &RefStream {
        &self.stream
    }

    pub fn stats(&self) -> &RxStats {
        &self.stats
    }

    /// Drain the queue and build the output for time `now` (tests: explicit time).
    pub fn poll_at(&mut self, now_ns: i64, now: Instant) -> SourceOutput {
        self.poll_state_at(None, now_ns, now)
    }

    /// [`poll_at`](Self::poll_at) with the robot state (blend-in anchor).
    pub fn poll_state_at(&mut self, state: Option<&RobotState>, now_ns: i64, now: Instant) -> SourceOutput {
        let mut notices = Vec::new();
        if let Some(rx) = &self.receiver {
            while let Some((p, at)) = rx.try_recv() {
                if let Ingest::Reset(why) = self.stream.ingest(&p, at) {
                    if self.was_ready || !matches!(why, ResetReason::AfterStale) {
                        notices.push(format!("reference ring restarted ({why:?}), re-priming 13 frames"));
                    }
                }
            }
        }
        let mut f = CommandFrame { stamp_ns: now_ns, source: self.name.clone(), ..Default::default() };
        let fresh = self.stream.write_frame(&mut f, now);
        let active = self.fsm == "ACTIVE";
        let resumed = active && fresh && self.stale_in_active;
        self.stale_in_active = active && !fresh;
        let t = now.saturating_duration_since(self.origin).as_secs_f64();
        self.blend.apply(&mut f, active, resumed, fresh, state, t);
        let ready = self.stream.ready();
        let stale = self.stream.is_stale(now);
        let age = self.stream.age(now);
        if ready && !self.was_ready {
            notices.push("reference window ready".to_string());
        }
        if stale != self.was_stale && age.is_some() {
            notices.push(if stale {
                format!("reference stale (no new frame for {:.2} s) -> freeze", age.unwrap_or_default().as_secs_f64())
            } else {
                "reference stream live".to_string()
            });
        }
        self.was_ready = ready;
        self.was_stale = stale;
        let bad = self.stats.bad.load(Ordering::Relaxed);
        if bad != self.bad_seen && self.bad_notice_at.is_none_or(|t| now.saturating_duration_since(t) >= Duration::from_secs(1)) {
            let why = self.receiver.as_ref().map(RefReceiver::last_error).unwrap_or_default();
            notices.push(format!("dropped bad reference packet(s), total {bad}: {why}"));
            self.bad_seen = bad;
            self.bad_notice_at = Some(now);
        }
        let c = self.stream.counters();
        let i = |v: u64| Telemetry::I64(v as i64);
        let sender_age = match self.stream.last_sender_timestamp() {
            Some(ts) => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0) - ts,
            None => -1.0,
        };
        let mut telemetry = BTreeMap::from([
            ("rx".into(), i(self.stats.rx.load(Ordering::Relaxed))),
            ("bad".into(), i(bad)),
            ("overflow".into(), i(self.stats.overflow.load(Ordering::Relaxed))),
            ("frames".into(), i(c.frames)),
            ("dup".into(), i(c.dup)),
            ("gap_frames".into(), i(c.gap_frames)),
            ("resets".into(), i(c.resets)),
            ("age_s".into(), Telemetry::F64(age.map_or(-1.0, |a| a.as_secs_f64()))),
            ("ready".into(), Telemetry::I64(ready as i64)),
            ("stale".into(), Telemetry::I64(stale as i64)),
            ("frame_index".into(), Telemetry::I64(self.stream.last_index().unwrap_or(-1))),
            ("sender_age_s".into(), Telemetry::F64(sender_age)),
        ]);
        if self.blend.blend.enabled() {
            telemetry.insert("blend_active".into(), Telemetry::I64(self.blend.alpha.is_some() as i64));
            telemetry.insert("blend_alpha".into(), Telemetry::F64(self.blend.alpha.unwrap_or(-1.0)));
        }
        let info = if !ready {
            format!("priming {}/13", self.stream.ring().seen())
        } else if stale {
            format!("stale {:.2}s (frozen)", age.unwrap_or_default().as_secs_f64())
        } else {
            "live".to_string()
        };
        SourceOutput {
            frame: Some(f),
            active: fresh,
            info: BTreeMap::from([("zmq_reference".into(), info)]),
            telemetry,
            notices,
            ..Default::default()
        }
    }
}

impl CommandSource for ZmqReferenceSource {
    fn name(&self) -> &str {
        &self.name
    }

    fn role(&self) -> SourceRole {
        self.cfg.role
    }

    fn start(&mut self) -> Result<()> {
        if self.receiver.is_some() {
            return Ok(());
        }
        self.receiver = Some(RefReceiver::start(
            &self.name,
            &self.ctx,
            &self.cfg.endpoint,
            self.cfg.mode,
            &self.cfg.topic,
            self.cfg.rcvhwm,
            self.stats.clone(),
        )?);
        log::info!("[{}] zmq_reference: {:?} {} topic '{}'", self.name, self.cfg.mode, self.cfg.endpoint, self.cfg.topic);
        Ok(())
    }

    fn stop(&mut self) {
        if let Some(mut r) = self.receiver.take() {
            r.stop();
        }
    }

    fn notify_fsm(&mut self, mode: &str) {
        self.fsm = mode.into();
    }

    fn poll(&mut self, state: Option<&RobotState>, now_ns: i64) -> SourceOutput {
        self.poll_state_at(state, now_ns, Instant::now())
    }
}

impl Drop for ZmqReferenceSource {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hd_adapters::holomotion::{window_of, CURRENT_INDEX, WINDOW_FRAMES};

    const T: &[u8] = b"reference_qpos";

    /// qpos tagged with `k` in root x and dof 0.
    fn q(k: f64) -> [f64; QPOS_DIM] {
        let mut v = [0.0; QPOS_DIM];
        v[0] = k;
        v[2] = 0.75;
        v[3] = 1.0;
        v[7] = k;
        v
    }

    fn pkt(i: i64) -> RefPacket {
        RefPacket::new(q(i as f64), Some(i))
    }

    fn header(h: &str) -> Vec<u8> {
        let mut v = T.to_vec();
        v.extend_from_slice(h.as_bytes());
        v.resize(T.len() + HEADER_SIZE, 0);
        v
    }

    #[test]
    fn decode_roundtrip_and_extra_fields() {
        let mut qp = q(3.0);
        qp[10] = -0.25;
        let p = decode(&encode(T, &qp, Some(42), Some(1.5e9)), T).unwrap();
        assert_eq!(p.qpos, qp);
        assert_eq!(p.frame_index, Some(42));
        assert_eq!(p.timestamp_realtime, Some(1.5e9));
        // HoloMotion's publisher adds more fields (any order, shape [] scalars ok)
        let mut m = header(
            r#"{"v":1,"endian":"le","count":1,"fields":[{"name":"pico_fps","dtype":"f32","shape":[1]},{"name":"frame_index","dtype":"i32","shape":[]},{"name":"reference_qpos","dtype":"f64","shape":[36]},{"name":"flags","dtype":"bool","shape":[2]}]}"#,
        );
        m.extend_from_slice(&50f32.to_le_bytes());
        m.extend_from_slice(&7i32.to_le_bytes());
        for v in qp {
            m.extend_from_slice(&v.to_le_bytes());
        }
        m.extend_from_slice(&[1, 0]);
        let p = decode(&m, T).unwrap();
        assert_eq!((p.qpos, p.frame_index, p.timestamp_realtime), (qp, Some(7), None));
    }

    /// Packet made by HoloMotion v1.4.1 `reference_transport.pack_numpy_message` with the
    /// full `BestEffortReferencePublisher` field set (tests/fixtures, 1502 bytes).
    #[test]
    fn decode_holomotion_packet() {
        let pkt = include_bytes!("../tests/fixtures/holomotion_reference_qpos_packet.bin");
        let p = decode(pkt, T).unwrap();
        assert_eq!(p.frame_index, Some(123_456_789_012));
        assert_eq!(p.timestamp_realtime, Some(1_760_000_000.25));
        assert_eq!(&p.qpos[..7], &[0.0, 0.0, 0.75, 0.5, 0.5, 0.5, 0.5]);
        for k in 0..NUM_JOINTS {
            assert_eq!(p.qpos[7 + k], k as f64 * 0.125 - 1.0);
        }
        assert!(decode(pkt, b"reference_qpos_v2").is_err());
    }

    #[test]
    fn decode_rejects_bad_packets() {
        let good = encode(T, &q(1.0), Some(1), None);
        let err = |m: &[u8]| format!("{:#}", decode(m, T).unwrap_err());
        assert!(err(&good[..T.len() + 100]).contains("too short"));
        assert!(decode(&good, b"other").is_err());
        let mut long = good.clone();
        long.push(0);
        assert!(err(&long).contains("trailing"));
        assert!(err(&good[..good.len() - 1]).contains("exceeds"));
        assert!(err(&header("")).contains("empty"));
        assert!(err(&header("{nope")).contains("JSON"));
        let qbytes: Vec<u8> = q(1.0).iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
        let with = |h: &str, data: &[u8]| {
            let mut m = header(h);
            m.extend_from_slice(data);
            m
        };
        let f = r#"[{"name":"reference_qpos","dtype":"f32","shape":[36]}]"#;
        assert!(err(&with(&format!(r#"{{"v":2,"endian":"le","count":1,"fields":{f}}}"#), &qbytes)).contains("version"));
        assert!(err(&with(&format!(r#"{{"v":1,"endian":"be","count":1,"fields":{f}}}"#), &qbytes)).contains("endian"));
        assert!(err(&with(&format!(r#"{{"v":1,"endian":"le","count":2,"fields":{f}}}"#), &qbytes)).contains("count"));
        assert!(decode(&with(&format!(r#"{{"v":1,"endian":"le","fields":{f}}}"#), &qbytes), T).is_ok());
        let h = |fields: &str| format!(r#"{{"v":1,"endian":"le","count":1,"fields":{fields}}}"#);
        assert!(err(&with(&h(r#"[{"name":"reference_qpos","dtype":"f16","shape":[36]}]"#), &qbytes)).contains("dtype"));
        assert!(err(&with(&h(r#"[{"name":"reference_qpos","dtype":"f32","shape":[1,36]}]"#), &qbytes)).contains("shape"));
        let two: Vec<u8> = qbytes.iter().copied().chain([0u8; 16]).collect();
        let dup = r#"[{"name":"reference_qpos","dtype":"f32","shape":[36]},{"name":"frame_index","dtype":"i64","shape":[1]},{"name":"frame_index","dtype":"i64","shape":[1]}]"#;
        assert!(err(&with(&h(dup), &two)).contains("duplicate"));
        assert!(err(&with(&h(r#"[{"name":"x","dtype":"f32","shape":[36]}]"#), &qbytes)).contains("missing"));
        assert!(err(&with(&h(r#"[{"name":"reference_qpos","dtype":"i32","shape":[36]}]"#), &qbytes)).contains("expected f32"));
        assert!(err(&with(&h(r#"[{"name":"reference_qpos","dtype":"f32","shape":[-1]}]"#), &qbytes)).contains("shape"));
        assert!(err(&with(&h(r#"[{"name":"reference_qpos","dtype":"f32","shape":[4611686018427387904,4]}]"#), &qbytes)).contains("overflow"));
        let mut nan = q(1.0);
        nan[20] = f64::NAN;
        assert!(err(&encode(T, &nan, None, None)).contains("NaN"));
        let mut tilt = q(1.0);
        tilt[3] = 0.5;
        assert!(err(&encode(T, &tilt, None, None)).contains("norm"));
        tilt[3] = 0.0;
        tilt[4] = -1.04; // non-unit within tolerance, sign irrelevant
        assert!(decode(&encode(T, &tilt, None, None), T).is_ok());
    }

    fn rows(s: &RefStream) -> Vec<f64> {
        (0..WINDOW_FRAMES).map(|k| s.ring().row(k)[7]).collect()
    }

    #[test]
    fn stream_dedupe_gap_fill_and_resets() {
        let t0 = Instant::now();
        let dt = Duration::from_millis(20);
        let mut s = RefStream::new(StreamConfig::default());
        for i in 0..12 {
            assert_eq!(s.ingest(&pkt(i), t0 + dt * i as u32), Ingest::New);
            assert!(!s.ready());
        }
        assert_eq!(s.ingest(&pkt(11), t0), Ingest::Duplicate);
        assert!(!s.ready());
        assert_eq!(s.ingest(&pkt(12), t0 + dt * 12), Ingest::New);
        assert!(s.ready());
        // newest 12, current 1 (11 behind)
        assert_eq!(rows(&s), (0..13).map(|k| k as f64).collect::<Vec<_>>());
        assert_eq!(s.ring().current()[7], 1.0);
        // lose 13 and 14: filled with 12
        assert_eq!(s.ingest(&pkt(15), t0 + dt * 15), Ingest::Filled(2));
        assert_eq!(rows(&s)[9..], [12.0, 12.0, 12.0, 15.0]);
        assert_eq!(s.counters(), StreamCounters { frames: 14, dup: 1, gap_frames: 2, resets: 0 });
        // a gap of 6 > 5 restarts the ring
        assert_eq!(s.ingest(&pkt(22), t0 + dt * 22), Ingest::Reset(ResetReason::Gap(6)));
        assert!(!s.ready());
        assert_eq!(s.ring().seen(), 1);
        // index going back (producer restart)
        assert_eq!(s.ingest(&pkt(3), t0 + dt * 23), Ingest::Reset(ResetReason::IndexWentBack));
        // after a stale period (> 0.6 s): restart even if contiguous
        assert_eq!(s.ingest(&pkt(4), t0 + dt * 23 + Duration::from_millis(700)), Ingest::Reset(ResetReason::AfterStale));
        assert_eq!(s.counters().resets, 3);
        // packets without frame_index: all new
        let mut s = RefStream::new(StreamConfig { max_gap_fill: 0, ..Default::default() });
        let p = RefPacket::new(q(1.0), None);
        assert_eq!(s.ingest(&p, t0), Ingest::New);
        assert_eq!(s.ingest(&p, t0), Ingest::New);
        assert_eq!(s.counters().frames, 2);
        // max_gap_fill 0: any loss restarts
        s.ingest(&pkt(1), t0);
        assert_eq!(s.ingest(&pkt(3), t0), Ingest::Reset(ResetReason::Gap(1)));
    }

    #[test]
    fn stream_stale_flags_and_window() {
        let t0 = Instant::now();
        let dt = Duration::from_millis(20);
        let mut s = RefStream::new(StreamConfig::default());
        let mut f = CommandFrame::default();
        assert!(s.is_stale(t0));
        assert!(!s.write_frame(&mut f, t0));
        assert!(f.joint_reference.is_none() && f.extras[STALE_EXTRA] == vec![1.0]);
        let mut expect = QposRing::new(NUM_JOINTS);
        for i in 0..20 {
            s.ingest(&pkt(i), t0 + dt * i as u32);
            let v = q(i as f64);
            expect.push([v[0], v[1], v[2]], [v[3], v[4], v[5], v[6]], &v[7..]).unwrap();
        }
        let now = t0 + dt * 20;
        assert!(s.write_frame(&mut f, now));
        assert!(!f.extras.contains_key(STALE_EXTRA));
        let mut e = CommandFrame::default();
        expect.write_frame(&mut e, 0.02).unwrap();
        assert_eq!(f.joint_reference, e.joint_reference);
        assert_eq!(f.root_reference, e.root_reference);
        assert_eq!(f.reference_dt, 0.02);
        let (j, _) = window_of(&f, NUM_JOINTS).unwrap().unwrap();
        assert_eq!(j.row(CURRENT_INDEX)[0], 8.0);
        // 0.6 s without a new frame (duplicates do not count) -> stale, window kept
        s.ingest(&pkt(19), now + Duration::from_millis(500));
        let later = t0 + dt * 19 + Duration::from_millis(601);
        assert!(s.is_stale(later));
        assert!(!s.write_frame(&mut f, later));
        assert!(f.joint_reference.is_some());
        assert_eq!(f.extras[STALE_EXTRA], vec![1.0]);
        assert!(s.age(later).unwrap() > Duration::from_millis(600));
    }

    #[test]
    fn config_parsing() {
        let c: Value = serde_yaml::from_str("kind: zmq_reference\nendpoint: tcp://*:7000\nmode: bind\nstale_after_s: 0.3\nmax_gap_fill: 2").unwrap();
        let c = ZmqReferenceConfig::from_value("r", &c).unwrap();
        assert_eq!((c.mode, c.endpoint.as_str(), c.stream.max_gap_fill), (SocketMode::Bind, "tcp://*:7000", 2));
        assert_eq!(c.stream.stale_after, Duration::from_millis(300));
        let d = ZmqReferenceConfig::from_value("r", &Value::Null).unwrap();
        assert_eq!((d.endpoint.as_str(), d.topic.as_str(), d.mode), (DEFAULT_ENDPOINT, DEFAULT_TOPIC, SocketMode::Connect));
        assert_eq!(d.blend_in_s, 0.0);
        for bad in ["mode: pub", "stale_after_s: 0", "fps: -1", "max_gap_fill: 99", "role: robot", "topic: ''", "blend_in_s: -1"] {
            let v: Value = serde_yaml::from_str(bad).unwrap();
            assert!(ZmqReferenceConfig::from_value("r", &v).is_err(), "{bad}");
        }
    }

    #[test]
    fn poll_without_publisher_never_blocks() {
        // nothing listens on this endpoint: connect succeeds, poll returns immediately
        let cfg: Value = serde_yaml::from_str("endpoint: tcp://127.0.0.1:1").unwrap();
        let mut s = ZmqReferenceSource::from_value("r", &cfg).unwrap();
        s.start().unwrap();
        let mut worst = Duration::ZERO;
        for _ in 0..200 {
            let t = Instant::now();
            let o = s.poll(None, 0);
            worst = worst.max(t.elapsed());
            assert!(!o.active);
            assert!(o.frame.unwrap().joint_reference.is_none());
        }
        assert!(worst < Duration::from_millis(5), "{worst:?}");
        s.stop();
    }

    #[test]
    fn blend_in_pins_in_hold_and_ramps_after_activation() {
        let cfg: Value = serde_yaml::from_str("blend_in_s: 1.0").unwrap();
        let mut s = ZmqReferenceSource::from_value("r", &cfg).unwrap();
        let t0 = s.origin;
        let dt = Duration::from_millis(20);
        let robot = RobotState::at_pose(&[0.0; NUM_JOINTS]);
        s.notify_fsm("HOLD");
        for i in 0..13 {
            s.stream.ingest(&pkt(100 + i), t0 + dt * i as u32);
        }
        let now = t0 + dt * 13;
        let o = s.poll_state_at(Some(&robot), 0, now);
        let (j, _) = hd_adapters::holomotion::window_of(o.frame.as_ref().unwrap(), NUM_JOINTS).unwrap().unwrap();
        assert!((0..13).all(|k| j.row(k)[0] == 0.0), "pinned to the robot pose");
        assert_eq!(o.telemetry["blend_active"], Telemetry::I64(1));
        s.notify_fsm("ACTIVE");
        s.stream.ingest(&pkt(113), now + dt);
        let o = s.poll_state_at(Some(&robot), 0, now + dt);
        let (j, _) = hd_adapters::holomotion::window_of(o.frame.as_ref().unwrap(), NUM_JOINTS).unwrap().unwrap();
        assert!(j.row(1)[0].abs() < 1e-9 && j.row(12)[0] > 0.0 && j.row(12)[0] < 113.0);
    }
}
