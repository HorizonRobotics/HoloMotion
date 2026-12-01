//! Per-tick robot stream (`robot_stream:` in the profile, claw/architecture/collection_design.md §4):
//! holodeploy-rs publishes one [`RobotSample`] per control tick on a ZMQ PUB socket
//! (default `tcp://*:6012`); the data collector (`holodeploy-collect`) subscribes and
//! decodes it with [`decode`] (this module depends on hd-core only, not hd-runtime).
//!
//! The control thread fills a reusable sample, encodes it (~1 kB) and `try_send`s it
//! into a bounded queue; a background thread (`hd-robot-stream`) writes it to the
//! socket with `DONTWAIT`. A full queue or a full socket drops the message and counts
//! it -- the control thread never blocks. The consumer sees drops as `seq` gaps.
//!
//! Episode events (remote F1 / X / Y, posted `episode_*` events) set `episode_event`
//! with a new `event_seq`; the same (event, event_seq) is repeated in the next
//! [`EVENT_REPEATS`] samples so that one lost message does not lose the event. The
//! collector acts on a sample with `episode_event != 0` and `event_seq` greater than
//! the last one it handled.
//!
//! Wire format `holodeploy.robot_stream/9`: one ZMQ frame, little endian, all floats f32.
//! `n` = joints (29), `r` = reference qpos width (36), `c` = controller name bytes.
//!
//! | offset | type | field |
//! | --- | --- | --- |
//! | 0 | `[u8; 4]` | magic `HDRS` (also the ZMQ subscription prefix) |
//! | 4 | u16 | version (9; decoder also accepts 1 through 8) |
//! | 6 | u16 | `n` |
//! | 8 | u16 | `r` |
//! | 10 | i8 | `fsm` (0 PASSIVE, 1 DAMPING, 2 STANDUP, 3 HOLD, 4 ACTIVE, 5 ESTOP) |
//! | 11 | u8 | flags: 1 has_state, 2 has_cmd, 4 policy_action, 8 reference_stale, 16 has_ref, 32 latched, 64 motion_latent_valid, 128 stand_reference (v9, ACTIVE only) |
//! | 12 | u8 | `episode_event` (0 none, 1 toggle, 2 stop, 3 success, 4 failure, 5 discard, 6 legacy toggle_success, 7 headset_toggle, 8 headset_failure, 9 explicit ESTOP, 10 headset_cycle; receivers ignore unknown codes) |
//! | 13 | u8 | `c` |
//! | 14 | u16 | motion latent width l (0 or 64) |
//! | 16 | u64 | `seq` (1, 2, ... per tick, including dropped messages) |
//! | 24 | i64 | `t_ns` CLOCK_REALTIME |
//! | 32 | i64 | `mono_ns` runtime clock (= episode recorder `t_ns`; CLOCK_MONOTONIC on robots) |
//! | 40 | u64 | `tick` (control loop tick) |
//! | 48 | u64 | `event_seq` (0 when `episode_event` = 0) |
//! | 56 | u32 | `dropped` (messages dropped by the exporter so far, saturating) |
//! | 60 | i16 | encoder_mode (-2 external decoder input, -1 absent, 0 g1, 1 teleop, 2 smpl) |
//! | 62 | u16 | verified model identity JSON byte length (v4; 0 in older versions) |
//! | 64 | f32 × n | `q` (NaN without state) |
//! | 64+4n | f32 × n | `dq` |
//! | 64+8n | f32 × n | `tau` |
//! | 64+12n | f32 × 4 | `imu_quat_wxyz` |
//! | 80+12n | f32 × 3 | `imu_gyro` (rad/s, body) |
//! | 92+12n | f32 × 3 | `imu_acc` (m/s², body) |
//! | 104+12n | f32 × n | `cmd_q` (command sent to the guard; NaN without command) |
//! | 104+16n | f32 × n | `cmd_kp` |
//! | 104+20n | f32 × n | `cmd_kd` |
//! | 104+24n | f32 × r | `ref_qpos` (root pos 3, root quat wxyz 4, dof 29 robot order; NaN without reference) |
//! | 104+24n+4r | f32 × l | exact `motion_latent` for this tick |
//! | 104+24n+4r+4l | 48 bytes | state source time/tick, clock offset, token generation/use times, timestamp kind |
//! | 152+24n+4r+4l | 24 bytes | reference presence bits u64 + frame_index i64 + source_frame_seq i64 |
//! | 176+24n+4r+4l | identity bytes, then `c` bytes | pinned model JSON + `controller` (UTF-8) |
//!
//! Size for n = 29, r = 36: 1016 + 4*l + m + c bytes (l = 64 for a valid SONIC token).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::{Context, Result};
use crossbeam_channel::{bounded, Sender, TrySendError};
use hd_core::config::ValueExt;
use hd_core::{TickExport, TickExporter};
use serde_yaml::Value;

pub use hd_protocol::robot_stream::*;

/// `robot_stream:` section of a profile.
#[derive(Clone, Debug, PartialEq)]
pub struct RobotStreamConfig {
    /// `enabled` (false)
    pub enabled: bool,
    /// `endpoint` (`tcp://*:6012`)
    pub endpoint: String,
    /// `queue` (64): bounded queue between control thread and sender thread
    pub queue: usize,
    /// `sndhwm` (64): ZMQ send high-water mark per subscriber
    pub sndhwm: i32,
}

impl Default for RobotStreamConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            endpoint: DEFAULT_ENDPOINT.into(),
            queue: 64,
            sndhwm: 64,
        }
    }
}

impl RobotStreamConfig {
    pub fn from_value(v: &Value) -> Self {
        let d = Self::default();
        Self {
            enabled: v.bool_or("enabled", d.enabled),
            endpoint: v.str_or("endpoint", &d.endpoint).to_string(),
            queue: v.i64_or("queue", d.queue as i64).max(1) as usize,
            sndhwm: v.i64_or("sndhwm", d.sndhwm as i64).max(1) as i32,
        }
    }
}

#[derive(Debug, Default)]
struct Counters {
    /// handed to the socket
    sent: AtomicU64,
    /// queue full (sender thread behind)
    dropped_queue: AtomicU64,
    /// socket refused (`EAGAIN`: high-water mark reached) or send error
    dropped_send: AtomicU64,
}

/// Episode events waiting for / being repeated in the stream.
#[derive(Debug, Default)]
struct EventState {
    pending: VecDeque<u8>,
    last_seq: u64,
    /// (code, event_seq, samples left)
    current: Option<(u8, u64, u32)>,
}

impl EventState {
    const MAX_PENDING: usize = 16;

    /// Queue this tick's events and return the (event, event_seq) of this sample.
    /// Each event goes out in 1 + EVENT_REPEATS consecutive samples; an event that
    /// arrives meanwhile follows right after (≤ 6 ticks later).
    fn next(&mut self, new: &[u8]) -> (u8, u64) {
        for &e in new {
            if e != 0 && self.pending.len() < Self::MAX_PENDING {
                self.pending.push_back(e);
            }
        }
        if self.current.is_none() {
            if let Some(e) = self.pending.pop_front() {
                self.last_seq += 1;
                self.current = Some((e, self.last_seq, EVENT_REPEATS + 1));
            }
        }
        match self.current.as_mut() {
            Some((e, seq, left)) => {
                let out = (*e, *seq);
                *left -= 1;
                if *left == 0 {
                    self.current = None;
                }
                out
            }
            None => (0, 0),
        }
    }
}

/// ZMQ PUB robot stream exporter (see the module docs).
pub struct ZmqRobotStream {
    endpoint: String,
    n: usize,
    seq: u64,
    sample: RobotSample,
    events: EventState,
    tx: Option<Sender<Vec<u8>>>,
    counters: Arc<Counters>,
    thread: Option<JoinHandle<()>>,
}

impl ZmqRobotStream {
    /// Bind the PUB socket and start the sender thread. `n`: robot joint count.
    pub fn new(cfg: &RobotStreamConfig, n: usize) -> Result<Self> {
        let ctx = zmq::Context::new();
        let sock = ctx.socket(zmq::PUB)?;
        sock.set_sndhwm(cfg.sndhwm)?;
        sock.set_linger(200)?;
        sock.bind(&cfg.endpoint)
            .with_context(|| format!("robot_stream: bind {}", cfg.endpoint))?;
        let (tx, rx) = bounded::<Vec<u8>>(cfg.queue);
        let counters = Arc::new(Counters::default());
        let c = counters.clone();
        let thread = std::thread::Builder::new()
            .name("hd-robot-stream".into())
            .spawn(move || {
                let _ctx = ctx; // keep the context alive with the socket
                while let Ok(msg) = rx.recv() {
                    match sock.send(&msg, zmq::DONTWAIT) {
                        Ok(()) => c.sent.fetch_add(1, Ordering::Relaxed),
                        Err(_) => c.dropped_send.fetch_add(1, Ordering::Relaxed),
                    };
                }
            })?;
        Ok(Self::with_parts(
            cfg.endpoint.clone(),
            n,
            tx,
            counters,
            Some(thread),
        ))
    }

    fn with_parts(
        endpoint: String,
        n: usize,
        tx: Sender<Vec<u8>>,
        counters: Arc<Counters>,
        thread: Option<JoinHandle<()>>,
    ) -> Self {
        Self {
            endpoint,
            n,
            seq: 0,
            sample: RobotSample::new(n),
            events: EventState::default(),
            tx: Some(tx),
            counters,
            thread,
        }
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Messages dropped (queue full + socket full).
    pub fn dropped(&self) -> u64 {
        self.counters.dropped_queue.load(Ordering::Relaxed)
            + self.counters.dropped_send.load(Ordering::Relaxed)
    }

    pub fn sent(&self) -> u64 {
        self.counters.sent.load(Ordering::Relaxed)
    }
}

impl TickExporter for ZmqRobotStream {
    fn export(&mut self, t: &TickExport<'_>) {
        let Some(tx) = &self.tx else { return };
        self.seq += 1;
        let dropped = self.dropped().min(u32::MAX as u64) as u32;
        let s = &mut self.sample;
        s.fill(self.n, t);
        s.seq = self.seq;
        s.dropped = dropped;
        (s.episode_event, s.event_seq) = self.events.next(t.episode_events);
        let mut buf = Vec::new();
        encode(s, &mut buf);
        if let Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) = tx.try_send(buf) {
            self.counters.dropped_queue.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn stats(&self) -> BTreeMap<String, f64> {
        let c = &self.counters;
        BTreeMap::from([
            ("seq".to_string(), self.seq as f64),
            ("sent".to_string(), c.sent.load(Ordering::Relaxed) as f64),
            ("dropped".to_string(), self.dropped() as f64),
            (
                "dropped_queue".to_string(),
                c.dropped_queue.load(Ordering::Relaxed) as f64,
            ),
            (
                "dropped_send".to_string(),
                c.dropped_send.load(Ordering::Relaxed) as f64,
            ),
            ("events".to_string(), self.events.last_seq as f64),
        ])
    }

    fn close(&mut self) {
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for ZmqRobotStream {
    fn drop(&mut self) {
        self.close();
    }
}

/// Build the exporter of a profile's `robot_stream:` section (None when disabled).
pub fn create_exporter(section: &Value, n: usize) -> Result<Option<ZmqRobotStream>> {
    let cfg = RobotStreamConfig::from_value(section);
    if !cfg.enabled {
        return Ok(None);
    }
    Ok(Some(ZmqRobotStream::new(&cfg, n)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hd_core::{JointCommand, RobotState};
    use std::time::{Duration, Instant};

    fn state29() -> RobotState {
        RobotState {
            q: (0..29).map(|i| i as f64 * 0.1).collect(),
            dq: (0..29).map(|i| -(i as f64) * 0.01).collect(),
            tau: (0..29).map(|i| i as f64 * 0.5).collect(),
            base_quat: [0.9, 0.1, 0.2, 0.3],
            base_gyro: [0.4, 0.5, 0.6],
            base_acc: [0.0, 0.1, 9.8],
            ..Default::default()
        }
    }

    fn cmd29() -> JointCommand {
        let q: Vec<f64> = (0..29).map(|i| i as f64 * 0.01 - 0.1).collect();
        JointCommand::new(q, vec![40.0; 29], vec![1.5; 29])
    }

    fn tick<'a>(
        state: Option<&'a RobotState>,
        cmd: Option<&'a JointCommand>,
        r: Option<&'a [f32]>,
        ev: &'a [u8],
        i: u64,
    ) -> TickExport<'a> {
        TickExport {
            tick: i,
            mono_ns: 20_000_000 * i as i64,
            t_ns: 1_700_000_000_000_000_000 + i as i64,
            fsm: 4,
            state,
            cmd,
            policy_action: true,
            ref_qpos: r,
            reference_identity: Default::default(),
            reference_stale: false,
            stand_reference: false,
            motion_latent: None,
            encoder_mode: None,
            token_generated_t_ns: None,
            token_used_t_ns: None,
            clock_offset_ns: 0,
            state_timestamp_kind: 0,
            latched: false,
            controller: "holomotion_v141",
            model_identity: "",
            episode_events: ev,
        }
    }

    #[test]
    fn external_decoder_input_survives_fill_and_v8_without_claiming_an_encoder_mode() {
        let state = state29();
        let cmd = cmd29();
        let token: Vec<f64> = (0..64).map(|i| i as f64 / 64.0).collect();
        let mut tick = tick(Some(&state), Some(&cmd), None, &[], 3);
        tick.motion_latent = Some(&token);
        tick.encoder_mode = Some(i64::from(EXTERNAL_LATENT_MODE));
        tick.token_generated_t_ns = Some(tick.t_ns - 10);
        tick.token_used_t_ns = Some(tick.t_ns - 1);
        let mut sample = RobotSample::new(29);
        sample.fill(29, &tick);
        assert!(sample.motion_latent_valid);
        assert_eq!(sample.motion_latent_origin(), 2);
        let mut packet = Vec::new();
        encode(&sample, &mut packet);
        assert_eq!(&packet[4..6], &VERSION.to_le_bytes());
        let decoded = decode(&packet).unwrap();
        assert_eq!(decoded.encoder_mode, -2);
        assert_eq!(
            decoded.motion_latent,
            token.iter().map(|v| *v as f32).collect::<Vec<_>>()
        );
        assert_eq!(
            decoded.token_generated_t_ns,
            tick.token_generated_t_ns.unwrap()
        );
        packet[4..6].copy_from_slice(&7u16.to_le_bytes());
        assert!(
            decode(&packet).is_err(),
            "v7 must never reinterpret an external token as encoder output"
        );
        sample.encoder_mode = 1;
        encode(&sample, &mut packet);
        packet[4..6].copy_from_slice(&7u16.to_le_bytes());
        assert_eq!(decode(&packet).unwrap().motion_latent_origin(), 1);
        tick.policy_action = false;
        sample.fill(29, &tick);
        assert!(!sample.motion_latent_valid && sample.motion_latent.is_empty());
        assert_eq!(sample.motion_latent_origin(), 0);
    }

    #[test]
    fn v2_headset_codes_roundtrip_and_v1_does_not_reinterpret_them() {
        let mut s = RobotSample::new(29);
        s.event_seq = 42;
        for code in [
            episode_event::HEADSET_TOGGLE,
            episode_event::HEADSET_FAILURE,
            episode_event::ESTOP_REQUEST,
        ] {
            s.episode_event = code;
            let mut packet = Vec::new();
            encode(&s, &mut packet);
            assert_eq!(&packet[4..6], &VERSION.to_le_bytes());
            packet.drain(
                packet.len() - TRACE_LEN - REFERENCE_ID_LEN - s.controller.len()
                    ..packet.len() - s.controller.len(),
            );
            packet[4..6].copy_from_slice(&2u16.to_le_bytes());
            assert_eq!(decode(&packet).unwrap().episode_event, code);
            let got = decode(&packet).unwrap();
            assert_eq!((got.episode_event, got.event_seq), (code, 42));
            packet[4..6].copy_from_slice(&1u16.to_le_bytes());
            assert_eq!(decode(&packet).unwrap().episode_event, episode_event::NONE);
        }
        s.episode_event = episode_event::TOGGLE_SUCCESS;
        let mut packet = Vec::new();
        encode(&s, &mut packet);
        packet.drain(
            packet.len() - TRACE_LEN - REFERENCE_ID_LEN - s.controller.len()
                ..packet.len() - s.controller.len(),
        );
        packet[4..6].copy_from_slice(&1u16.to_le_bytes());
        assert_eq!(
            decode(&packet).unwrap().episode_event,
            episode_event::TOGGLE_SUCCESS
        );
        assert_eq!(
            episode_event::code(hd_core::events::COLLECT_TOGGLE),
            Some(7)
        );
        assert_eq!(
            episode_event::code(hd_core::events::COLLECT_FAILURE),
            Some(8)
        );
        assert_eq!(
            episode_event::code(hd_core::events::HEADSET_CYCLE),
            Some(10)
        );
    }

    #[test]
    fn reference_ids_exact_roundtrip_legacy_and_corruption() {
        let mut s = RobotSample::new(29);
        s.has_ref = true;
        s.frame_index = Some(9_007_199_254_740_993);
        s.source_frame_seq = Some(-7);
        s.model_identity = r#"{"policy":"sha256"}"#.into();
        s.controller = "holomotion".into();
        let mut wire = Vec::new();
        encode(&s, &mut wire);
        let got = decode(&wire).unwrap();
        assert_eq!(
            (got.frame_index, got.source_frame_seq),
            (s.frame_index, s.source_frame_seq)
        );
        assert_eq!(got.model_identity, s.model_identity);
        let start = wire.len() - s.controller.len() - s.model_identity.len() - REFERENCE_ID_LEN;
        let mut old = wire.clone();
        old.drain(start..start + REFERENCE_ID_LEN);
        old[4..6].copy_from_slice(&4u16.to_le_bytes());
        let got = decode(&old).unwrap();
        assert_eq!((got.frame_index, got.source_frame_seq), (None, None));
        assert_eq!(got.model_identity, s.model_identity);
        let mut bad = wire.clone();
        bad[start] = 16;
        assert!(decode(&bad).is_err());
        let mut bad = wire.clone();
        bad[start] = 0;
        assert!(decode(&bad).is_err());
        let mut bad = wire.clone();
        bad[11] &= !FLAG_HAS_REF;
        assert!(decode(&bad).is_err());
        let r = [0.0; REF_DIM];
        let mut sample = RobotSample::new(29);
        let mut tick = tick(None, None, Some(&r), &[], 1);
        tick.reference_identity.frame_index = Some(0);
        sample.fill(29, &tick);
        assert_eq!(sample.frame_index, Some(0));
        tick.ref_qpos = None;
        sample.fill(29, &tick);
        assert_eq!((sample.frame_index, sample.source_frame_seq), (None, None));
        assert_eq!(sample.reference_gap_filled, None);
    }

    #[test]
    fn gap_provenance_and_v5_v6_v7_are_unambiguous() {
        let mut sample = RobotSample::new(29);
        sample.has_ref = true;
        sample.frame_index = Some(42);
        sample.source_frame_seq = Some(9007199254740993);
        sample.reference_gap_filled = Some(true);
        let mut packet = Vec::new();
        encode(&sample, &mut packet);
        assert_eq!(decode(&packet).unwrap().reference_gap_filled, Some(true));
        let start = packet.len() - REFERENCE_ID_LEN;
        packet[4..6].copy_from_slice(&6u16.to_le_bytes());
        assert!(
            decode(&packet).is_err(),
            "v6 cannot interpret v7 presence bits"
        );
        packet[start] &= 3;
        let v6 = decode(&packet).unwrap();
        assert_eq!(v6.frame_index, Some(42));
        assert_eq!(v6.reference_gap_filled, None);
        let mut reencoded = Vec::new();
        encode(&v6, &mut reencoded);
        assert_eq!(decode(&reencoded).unwrap().reference_gap_filled, None);
        packet.drain(start..start + REFERENCE_ID_LEN);
        packet[4..6].copy_from_slice(&5u16.to_le_bytes());
        assert_eq!(decode(&packet).unwrap().frame_index, None);
        packet[4..6].copy_from_slice(&6u16.to_le_bytes());
        assert!(
            decode(&packet).is_err(),
            "v5 length is not a v6 identity block"
        );
        sample.reference_gap_filled = Some(false);
        encode(&sample, &mut packet);
        assert_eq!(decode(&packet).unwrap().reference_gap_filled, Some(false));
    }

    #[test]
    fn layout_and_roundtrip() {
        let (st, c) = (state29(), cmd29());
        let r: Vec<f32> = (0..36).map(|i| i as f32 * 0.25).collect();
        let mut s = RobotSample::new(29);
        let mut t = tick(Some(&st), Some(&c), Some(&r), &[], 7);
        t.reference_stale = true;
        s.fill(29, &t);
        (s.seq, s.dropped, s.episode_event, s.event_seq) = (3, 2, episode_event::SUCCESS, 9);
        let mut buf = Vec::new();
        encode(&s, &mut buf);
        assert_eq!(
            buf.len(),
            944 + TRACE_LEN + REFERENCE_ID_LEN + "holomotion_v141".len()
        );
        assert_eq!(buf.len(), message_len(29, 36, 15));
        assert_eq!(&buf[0..4], b"HDRS");
        assert_eq!(u16::from_le_bytes([buf[4], buf[5]]), VERSION);
        assert_eq!(u16::from_le_bytes([buf[6], buf[7]]), 29);
        assert_eq!(u16::from_le_bytes([buf[8], buf[9]]), 36);
        assert_eq!(buf[10], 4);
        assert_eq!(
            buf[11],
            FLAG_HAS_STATE
                | FLAG_HAS_CMD
                | FLAG_POLICY_ACTION
                | FLAG_REFERENCE_STALE
                | FLAG_HAS_REF
        );
        assert_eq!((buf[12], buf[13]), (3, 15));
        assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), 3);
        assert_eq!(u64::from_le_bytes(buf[48..56].try_into().unwrap()), 9);
        let f32_at = |o: usize| f32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        let n = 29;
        assert_eq!(f32_at(64 + 4), 0.1); // q[1]
        assert_eq!(f32_at(64 + 12 * n), 0.9); // quat w
        assert_eq!(f32_at(92 + 12 * n + 8), 9.8); // acc z
        assert_eq!(f32_at(104 + 12 * n), -0.1); // cmd_q[0]
        assert_eq!(f32_at(104 + 16 * n), 40.0); // kp[0]
        assert_eq!(f32_at(104 + 24 * n + 4), 0.25); // ref_qpos[1]
        assert_eq!(
            &buf[104 + 24 * n + 4 * 36 + TRACE_LEN + REFERENCE_ID_LEN..],
            b"holomotion_v141"
        );
        let d = decode(&buf).unwrap();
        assert_eq!(d, s);
        assert_eq!(
            (d.seq, d.tick, d.mono_ns, d.fsm, d.dropped),
            (3, 7, 140_000_000, 4, 2)
        );
        assert_eq!(d.t_ns, t.t_ns);
        assert_eq!(d.cmd_q, c.q.iter().map(|&x| x as f32).collect::<Vec<_>>());
        assert_eq!(d.ref_qpos, r);
        assert_eq!(d.imu_gyro, [0.4, 0.5, 0.6]);

        // nothing available: NaN everywhere, flags off (policy_action needs a command)
        s.fill(29, &tick(None, None, None, &[], 1));
        encode(&s, &mut buf);
        assert_eq!(buf.len(), message_len(29, 36, 15));
        let d = decode(&buf).unwrap();
        assert!(!d.has_state && !d.has_cmd && !d.policy_action && !d.has_ref);
        assert!(d
            .q
            .iter()
            .chain(&d.cmd_kd)
            .chain(&d.ref_qpos)
            .all(|x| x.is_nan()));
        assert!(d.imu_quat_wxyz.iter().all(|x| x.is_nan()));
        // wrong-length command is treated as missing
        let bad = JointCommand::new(vec![0.0; 3], vec![0.0; 3], vec![0.0; 3]);
        s.fill(29, &tick(Some(&st), Some(&bad), None, &[], 1));
        encode(&s, &mut buf);
        let d = decode(&buf).unwrap();
        assert!(d.has_state && !d.has_cmd);
        // long strings are truncated on a char boundary
        s.controller = "ü".repeat(200);
        encode(&s, &mut buf);
        assert_eq!(decode(&buf).unwrap().controller.len(), 254);
    }

    #[test]
    fn motion_latent_is_exact_and_never_reuses_an_inactive_token() {
        let (st, cmd) = (state29(), cmd29());
        let token: Vec<f64> = (0..64).map(|i| i as f64 * 0.03125 - 1.0).collect();
        let mut t = tick(Some(&st), Some(&cmd), None, &[], 42);
        t.motion_latent = Some(&token);
        t.encoder_mode = Some(1);
        t.controller = "sonic";
        let mut s = RobotSample::new(29);
        s.fill(29, &t);
        let mut bytes = Vec::new();
        encode(&s, &mut bytes);
        assert_eq!(bytes.len(), message_len(29, 36, 5) + 4 * 64);
        assert_eq!(u16::from_le_bytes(bytes[14..16].try_into().unwrap()), 64);
        let d = decode(&bytes).unwrap();
        assert!(d.motion_latent_valid && d.policy_action);
        assert_eq!((d.tick, d.encoder_mode, d.mono_ns), (42, 1, t.mono_ns));
        assert_eq!(
            d.motion_latent,
            token.iter().map(|x| *x as f32).collect::<Vec<_>>()
        );
        assert_eq!(d.cmd_q, s.cmd_q);
        for mode in [0, 1, 2] {
            t.encoder_mode = Some(mode);
            s.fill(29, &t);
            assert!(s.motion_latent_valid);
        }
        t.encoder_mode = Some(3);
        s.fill(29, &t);
        assert!(!s.motion_latent_valid && s.motion_latent.is_empty());
        t.encoder_mode = Some(1);
        t.policy_action = false;
        s.fill(29, &t);
        assert!(!s.motion_latent_valid && s.motion_latent.is_empty() && s.encoder_mode == -1);
        t.policy_action = true;
        t.fsm = 3;
        s.fill(29, &t);
        assert!(!s.motion_latent_valid);
        t.fsm = 4;
        t.motion_latent = Some(&token[..63]);
        s.fill(29, &t);
        assert!(!s.motion_latent_valid);
        let mut nan = token.clone();
        nan[3] = f64::NAN;
        t.motion_latent = Some(&nan);
        s.fill(29, &t);
        assert!(!s.motion_latent_valid);
        let mut overflow = token.clone();
        overflow[3] = f64::MAX; // finite f64 overflows f32
        t.motion_latent = Some(&overflow);
        s.fill(29, &t);
        assert!(!s.motion_latent_valid);
    }

    #[test]
    fn latent_codec_rejects_corruption_and_reads_legacy_without_latent() {
        let mut s = RobotSample::new(29);
        let mut bytes = Vec::new();
        encode(&s, &mut bytes);
        for version in [1u16, 2, 3] {
            let mut old = bytes.clone();
            old.drain(
                old.len() - TRACE_LEN - REFERENCE_ID_LEN - s.controller.len()
                    ..old.len() - s.controller.len(),
            );
            old[4..6].copy_from_slice(&version.to_le_bytes());
            let d = decode(&old).unwrap();
            assert!(d.motion_latent.is_empty() && !d.motion_latent_valid && d.encoder_mode == -1);
        }
        s.fsm = 4;
        s.has_cmd = true;
        s.policy_action = true;
        s.motion_latent = vec![0.25; 64];
        s.motion_latent_valid = true;
        s.encoder_mode = 1;
        encode(&s, &mut bytes);
        let mut bad = bytes.clone();
        bad[14..16].copy_from_slice(&63u16.to_le_bytes());
        assert!(decode(&bad).is_err());
        let mut bad = bytes.clone();
        bad[60..62].copy_from_slice(&(-1i16).to_le_bytes());
        assert!(decode(&bad).is_err());
        let mut bad = bytes.clone();
        bad[10] = 3; // inactive latent cannot be labelled valid
        assert!(decode(&bad).is_err());
        let mut bad = bytes.clone();
        bad[11] &= !FLAG_POLICY_ACTION;
        assert!(decode(&bad).is_err());
        let start = message_len(29, 36, 0) - TRACE_LEN - REFERENCE_ID_LEN;
        let mut bad = bytes.clone();
        bad[start..start + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(decode(&bad).is_err());
        assert!(decode(&bytes[..bytes.len() - 4]).is_err());
    }

    #[test]
    fn trace_preserves_original_state_and_token_times_and_rejects_unknown_clock() {
        let mut state = state29();
        state.stamp_ns = 123_456_789;
        state.tick = 555;
        let command = cmd29();
        let token = [0.25; 64];
        let mut t = tick(Some(&state), Some(&command), None, &[], 7);
        t.clock_offset_ns = 1_700_000_000_000_000_011;
        t.state_timestamp_kind = 1;
        t.model_identity = r#"{"encoder":"abc","decoder":"def"}"#;
        t.motion_latent = Some(&token);
        t.encoder_mode = Some(1);
        t.token_generated_t_ns = Some(t.t_ns - 2_000_000);
        t.token_used_t_ns = Some(t.t_ns - 1_000_000);
        let mut sample = RobotSample::new(29);
        sample.fill(29, &t);
        let mut wire = Vec::new();
        encode(&sample, &mut wire);
        let d = decode(&wire).unwrap();
        assert_eq!(
            (d.state_source_mono_ns, d.state_source_tick),
            (123_456_789, 555)
        );
        assert_eq!(d.clock_offset_ns, t.clock_offset_ns);
        assert_eq!(d.token_generated_t_ns, t.token_generated_t_ns.unwrap());
        assert_eq!(d.token_used_t_ns, t.token_used_t_ns.unwrap());
        assert_eq!(d.state_timestamp_kind, 1);
        assert_eq!(d.model_identity, t.model_identity);
        let kind = wire.len() - d.controller.len() - d.model_identity.len() - REFERENCE_ID_LEN - 8;
        wire[kind..kind + 8].copy_from_slice(&4i64.to_le_bytes());
        assert!(decode(&wire).is_err());
        t.policy_action = false;
        sample.fill(29, &t);
        assert_eq!(
            (sample.token_generated_t_ns, sample.token_used_t_ns),
            (0, 0)
        );
    }

    #[test]
    fn legacy_source_identity_is_not_promoted_and_shadow_is_explicit() {
        let mut sample = RobotSample::new(29);
        sample.model_identity = r#"{"decoder":"pinned"}"#.into();
        sample.state_timestamp_kind = 1;
        let mut packet = Vec::new();
        encode(&sample, &mut packet);
        assert!(decode(&packet).unwrap().source_origin_verified);
        let id_start =
            packet.len() - sample.controller.len() - sample.model_identity.len() - REFERENCE_ID_LEN;
        packet.drain(id_start..id_start + REFERENCE_ID_LEN);
        packet[4..6].copy_from_slice(&5u16.to_le_bytes());
        let v5 = decode(&packet).unwrap();
        assert!(v5.source_origin_verified);
        assert_eq!(v5.model_identity, sample.model_identity);
        assert_eq!((v5.frame_index, v5.source_frame_seq), (None, None));
        packet[4..6].copy_from_slice(&4u16.to_le_bytes());
        let legacy = decode(&packet).unwrap();
        assert_eq!(legacy.state_timestamp_kind, 1);
        assert!(!legacy.source_origin_verified);
        sample.state_timestamp_kind = 3;
        encode(&sample, &mut packet);
        let shadow = decode(&packet).unwrap();
        assert_eq!(shadow.state_timestamp_kind, 3);
        assert!(shadow.source_origin_verified);
        packet.drain(id_start..id_start + REFERENCE_ID_LEN);
        packet[4..6].copy_from_slice(&5u16.to_le_bytes());
        assert!(decode(&packet).unwrap().source_origin_verified);
        packet[4..6].copy_from_slice(&4u16.to_le_bytes());
        assert!(
            decode(&packet).is_err(),
            "v4 cannot assert physical-shadow origin"
        );
        sample.state_timestamp_kind = 0;
        encode(&sample, &mut packet);
        assert!(!decode(&packet).unwrap().source_origin_verified);
    }

    #[test]
    fn stand_reference_flag_is_v9_and_active_only() {
        let (st, c, r) = (state29(), cmd29(), [0.0f32; 36]);
        let mut s = RobotSample::new(29);
        let mut t = tick(Some(&st), Some(&c), Some(&r), &[], 7);
        t.stand_reference = true;
        s.fill(29, &t);
        let mut buf = Vec::new();
        encode(&s, &mut buf);
        assert_eq!(buf[11] & FLAG_STAND_REFERENCE, FLAG_STAND_REFERENCE);
        assert!(decode(&buf).unwrap().stand_reference);
        let mut v8 = buf.clone(); // bit 128 had no meaning before v9
        v8[4..6].copy_from_slice(&8u16.to_le_bytes());
        assert!(!decode(&v8).unwrap().stand_reference);
        let mut hold = buf.clone();
        hold[10] = 3;
        assert!(decode(&hold).unwrap_err().to_string().contains("outside ACTIVE"));
        t.fsm = 3; // never exported outside ACTIVE
        s.fill(29, &t);
        assert!(!s.stand_reference);
    }

    #[test]
    fn rejects_bad_messages_and_versions() {
        let mut s = RobotSample::new(29);
        s.controller = "hold".into();
        let mut buf = Vec::new();
        encode(&s, &mut buf);
        assert!(decode(&buf).is_ok());
        let mut unsupported = buf.clone();
        unsupported[4..6].copy_from_slice(&(VERSION + 1).to_le_bytes());
        let e = decode(&unsupported).unwrap_err().to_string();
        assert!(e.contains(&format!("version {}", VERSION + 1)), "{e}");
        let mut x = buf.clone();
        x[0] = b'X';
        assert!(decode(&x).is_err());
        assert!(decode(&buf[..buf.len() - 1]).is_err());
        assert!(decode(&buf[..10]).is_err());
        let mut longer = buf.clone();
        longer.push(0);
        assert!(decode(&longer).is_err());
    }

    #[test]
    fn publisher_restart_accepts_equal_small_event_ids_but_not_old_packets() {
        let sample = |seq, tick, time, event_seq| RobotSample {
            seq,
            tick,
            t_ns: time,
            mono_ns: time,
            episode_event: episode_event::HEADSET_TOGGLE,
            event_seq,
            ..Default::default()
        };
        let mut dedup = EventDedup::default();
        assert_eq!(dedup.accept(&sample(100, 100, 100, 1)), Some((7, 1)));
        assert_eq!(dedup.accept(&sample(101, 101, 101, 1)), None);
        assert!(!dedup.observe_session(&sample(99, 99, 99, 1)));
        assert_eq!(dedup.accept(&sample(99, 99, 99, 1)), None);
        // First message of a replacement publisher may contain no button event.
        let mut neutral = sample(1, 1, 102, 0);
        neutral.episode_event = 0;
        assert!(dedup.observe_session(&neutral));
        assert_eq!(dedup.accept(&sample(2, 2, 103, 1)), Some((7, 1)));
        assert_eq!(dedup.accept(&sample(3, 3, 104, 1)), None);
        assert_eq!(dedup.accept(&sample(4, 4, 105, 2)), Some((7, 2)));
        assert_eq!(dedup.accept(&sample(3, 3, 104, 1)), None);
    }

    #[test]
    fn events_repeat_and_dedupe() {
        let mut e = EventState::default();
        let mut out = vec![];
        let inputs: Vec<Vec<u8>> = (0..30)
            .map(|i| match i {
                2 => vec![episode_event::TOGGLE],
                4 => vec![episode_event::SUCCESS, episode_event::FAILURE], // queued
                25 => vec![episode_event::STOP],
                _ => vec![],
            })
            .collect();
        for evs in &inputs {
            out.push(e.next(evs));
        }
        assert_eq!(out[..2], [(0, 0), (0, 0)]);
        assert_eq!(out[2..8], [(1, 1); 6]);
        assert_eq!(out[8..14], [(3, 2); 6]);
        assert_eq!(out[14..20], [(4, 3); 6]);
        assert_eq!(out[20..25], [(0, 0); 5]);
        assert_eq!(out[25], (2, 4));
        // receiver: each event once, also when the first copy is lost
        let mut d = EventDedup::default();
        let mut got = vec![];
        for (i, &(ev, seq)) in out.iter().enumerate() {
            if i == 2 || i == 8 {
                continue; // lost messages
            }
            let s = RobotSample {
                episode_event: ev,
                event_seq: seq,
                ..Default::default()
            };
            got.extend(d.accept(&s));
        }
        assert_eq!(got, vec![(1, 1), (3, 2), (4, 3), (2, 4)]);
    }

    #[test]
    fn never_blocks_and_counts_drops() {
        // queue of 4 and no sender thread draining it: a stalled consumer
        let (tx, _rx) = bounded::<Vec<u8>>(4);
        let mut ex =
            ZmqRobotStream::with_parts("test".into(), 29, tx, Arc::new(Counters::default()), None);
        let (st, c) = (state29(), cmd29());
        let r = [0f32; 36];
        let t0 = Instant::now();
        for i in 0..10_000 {
            ex.export(&tick(Some(&st), Some(&c), Some(&r), &[], i));
        }
        let el = t0.elapsed();
        assert!(el < Duration::from_millis(500), "{el:?}");
        eprintln!(
            "10000 exports (queue full): {:.2} us each",
            el.as_secs_f64() * 1e2
        );
        let s = ex.stats();
        assert_eq!(s["seq"], 10_000.0);
        assert_eq!(s["dropped_queue"], 9_996.0);
        assert_eq!(s["dropped"], 9_996.0);
        assert_eq!(s["sent"], 0.0);
        ex.close();
        ex.export(&tick(None, None, None, &[], 0)); // after close: ignored, no panic
    }

    #[test]
    fn stalled_subscriber_never_blocks() {
        // a real PUB socket with a connected subscriber that never reads
        let ep = format!("ipc:///tmp/hd_robot_stream_stall_{}", std::process::id());
        let cfg = RobotStreamConfig {
            enabled: true,
            endpoint: ep.clone(),
            queue: 8,
            sndhwm: 4,
        };
        let mut ex = ZmqRobotStream::new(&cfg, 29).unwrap();
        let ctx = zmq::Context::new();
        let sub = ctx.socket(zmq::SUB).unwrap();
        sub.set_rcvhwm(4).unwrap();
        sub.set_subscribe(MAGIC).unwrap();
        sub.connect(&ep).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        let (st, c) = (state29(), cmd29());
        let mut worst = Duration::ZERO;
        for i in 0..20_000 {
            let t0 = Instant::now();
            ex.export(&tick(Some(&st), Some(&c), None, &[], i));
            worst = worst.max(t0.elapsed());
        }
        ex.close();
        let s = ex.stats();
        eprintln!("stalled subscriber: worst export {worst:?}, stats {s:?}");
        assert!(worst < Duration::from_millis(5), "{worst:?}");
        assert_eq!(s["sent"] + s["dropped"], 20_000.0);
        // the stalled subscriber only holds what fits its queues: libzmq PUB drops
        // silently at the high-water mark (counted as `sent`), so drops show as seq gaps
        let mut received = 0;
        while sub.recv_bytes(zmq::DONTWAIT).is_ok() {
            received += 1;
        }
        eprintln!("stalled subscriber received {received} of 20000");
        assert!(received < 10_000, "{received}");
        let _ = std::fs::remove_file(ep.trim_start_matches("ipc://"));
    }

    #[test]
    fn zmq_pub_sub_roundtrip() {
        let ep = format!("ipc:///tmp/hd_robot_stream_test_{}", std::process::id());
        let cfg = RobotStreamConfig {
            enabled: true,
            endpoint: ep.clone(),
            ..Default::default()
        };
        let mut ex = ZmqRobotStream::new(&cfg, 29).unwrap();
        let ctx = zmq::Context::new();
        let sub = ctx.socket(zmq::SUB).unwrap();
        sub.set_subscribe(MAGIC).unwrap();
        sub.connect(&ep).unwrap();
        let (st, c) = (state29(), cmd29());
        let mut got = vec![];
        let t0 = Instant::now();
        let mut i = 0;
        // PUB/SUB slow joiner: keep publishing until messages arrive
        while got.len() < 20 && t0.elapsed() < Duration::from_secs(5) {
            i += 1;
            ex.export(&tick(Some(&st), Some(&c), None, &[], i));
            if sub.poll(zmq::POLLIN, 5).unwrap() > 0 {
                while let Ok(m) = sub.recv_bytes(zmq::DONTWAIT) {
                    got.push(decode(&m).unwrap());
                }
            }
        }
        assert!(got.len() >= 20, "received {}", got.len());
        for w in got.windows(2) {
            assert_eq!(w[1].seq, w[0].seq + 1, "seq gap without drops");
        }
        ex.close();
        assert_eq!(ex.dropped(), 0);
        assert_eq!(ex.sent(), i);
        // disabled section -> no exporter; defaults
        assert!(create_exporter(&Value::Null, 29).unwrap().is_none());
        assert_eq!(
            RobotStreamConfig::from_value(&Value::Null).endpoint,
            "tcp://*:6012"
        );
        let v: Value = serde_yaml::from_str("{enabled: true, endpoint: 'bogus://x'}").unwrap();
        assert!(create_exporter(&v, 29).is_err());
        let _ = std::fs::remove_file(ep.trim_start_matches("ipc://"));
    }
}
