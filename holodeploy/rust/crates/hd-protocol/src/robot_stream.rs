//! Robot telemetry sample and wire codec, independent of the publisher.
use anyhow::{bail, Context, Result};
use hd_core::TickExport;
use std::collections::BTreeMap;

pub use hd_core::stream_export::episode_event;

pub const MAGIC: &[u8; 4] = b"HDRS";
pub const VERSION: u16 = 9;
/// Direct input from an external brain, without an encoder invocation.
pub const EXTERNAL_LATENT_MODE: i16 = -2;
/// Presence bits u64, frame_index i64, source_frame_seq i64 (after the v4 trace).
pub const REFERENCE_ID_LEN: usize = 24;
pub const TRACE_LEN: usize = 48;
pub const MOTION_LATENT_DIM: usize = 64;
pub const HEADER_LEN: usize = 64;
/// Reference qpos width (HoloMotion: root pos 3 + root quat 4 + 29 dof).
pub const REF_DIM: usize = 36;
pub const FLAG_HAS_STATE: u8 = 1;
pub const FLAG_HAS_CMD: u8 = 2;
pub const FLAG_POLICY_ACTION: u8 = 4;
pub const FLAG_REFERENCE_STALE: u8 = 8;
pub const FLAG_HAS_REF: u8 = 16;
pub const FLAG_LATCHED: u8 = 32;
pub const FLAG_MOTION_LATENT_VALID: u8 = 64;
/// v9: ACTIVE step on the controller's built-in standing reference (`stand` sub-mode)
pub const FLAG_STAND_REFERENCE: u8 = 128;
/// An episode event is carried by its own sample and repeated in this many following ones.
pub const EVENT_REPEATS: u32 = 5;
/// Default endpoint (all interfaces: the collector runs on the Thor).
pub const DEFAULT_ENDPOINT: &str = "tcp://*:6012";

/// Base message size for `n` joints, `r` reference values and a `c`-byte name.
/// v3 adds 4 * motion_latent.len() bytes; v4 adds TRACE_LEN; v6 adds REFERENCE_ID_LEN.
pub const fn message_len(n: usize, r: usize, c: usize) -> usize {
    HEADER_LEN + 4 * (6 * n + 10 + r) + c + TRACE_LEN + REFERENCE_ID_LEN
}

/// One decoded (or to-be-encoded) robot stream message. Absent data is NaN, see the
/// `has_*` flags.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct RobotSample {
    pub seq: u64,
    /// CLOCK_REALTIME [ns]
    pub t_ns: i64,
    /// runtime clock [ns] (= episode recorder `t_ns`)
    pub mono_ns: i64,
    pub tick: u64,
    /// FSM mode code (0 PASSIVE, 1 DAMPING, 2 STANDUP, 3 HOLD, 4 ACTIVE, 5 ESTOP)
    pub fsm: i8,
    pub has_state: bool,
    pub has_cmd: bool,
    /// `cmd_*` is a controller action (ACTIVE step), not a guard-computed command
    pub policy_action: bool,
    pub reference_stale: bool,
    pub has_ref: bool,
    /// guard safety latch set
    pub latched: bool,
    /// v9: ACTIVE on the controller's standing reference, not on the teleop stream
    pub stand_reference: bool,
    /// [`episode_event`] code (0 none)
    pub episode_event: u8,
    /// id of `episode_event` (repeated in the following samples; 0 = no event)
    pub event_seq: u64,
    /// messages dropped by the exporter before this one
    pub dropped: u32,
    pub q: Vec<f32>,
    pub dq: Vec<f32>,
    pub tau: Vec<f32>,
    pub imu_quat_wxyz: [f32; 4],
    pub imu_gyro: [f32; 3],
    pub imu_acc: [f32; 3],
    pub cmd_q: Vec<f32>,
    pub cmd_kp: Vec<f32>,
    pub cmd_kd: Vec<f32>,
    pub ref_qpos: Vec<f32>,
    /// None for wire <=6 or an unavailable reference.
    pub reference_gap_filled: Option<bool>,
    pub frame_index: Option<i64>,
    pub source_frame_seq: Option<i64>,
    pub controller: String,
    /// Exact decoder input for cmd_q at this tick; empty when absent.
    /// encoder_mode distinguishes local encoder output from an external brain token.
    pub motion_latent: Vec<f32>,
    pub motion_latent_valid: bool,
    pub encoder_mode: i16,
    pub state_source_mono_ns: i64,
    pub state_source_tick: u64,
    pub clock_offset_ns: i64,
    pub token_generated_t_ns: i64,
    pub token_used_t_ns: i64,
    pub state_timestamp_kind: i64,
    pub source_origin_verified: bool,
    pub model_identity: String,
}

impl RobotSample {
    /// An empty sample for `n` joints: all arrays NaN, no flags.
    pub fn new(n: usize) -> Self {
        let nan = |k: usize| vec![f32::NAN; k];
        Self {
            q: nan(n),
            dq: nan(n),
            tau: nan(n),
            imu_quat_wxyz: [f32::NAN; 4],
            imu_gyro: [f32::NAN; 3],
            imu_acc: [f32::NAN; 3],
            cmd_q: nan(n),
            cmd_kp: nan(n),
            cmd_kd: nan(n),
            ref_qpos: nan(REF_DIM),
            encoder_mode: -1,
            ..Default::default()
        }
    }

    /// 0 absent, 1 local encoder output, 2 external decoder input.
    pub fn motion_latent_origin(&self) -> u8 {
        if !self.motion_latent_valid {
            0
        } else if self.encoder_mode == EXTERNAL_LATENT_MODE {
            2
        } else {
            1
        }
    }

    pub fn flags(&self) -> u8 {
        let mut f = 0;
        for (on, bit) in [
            (self.has_state, FLAG_HAS_STATE),
            (self.has_cmd, FLAG_HAS_CMD),
            (self.policy_action, FLAG_POLICY_ACTION),
            (self.reference_stale, FLAG_REFERENCE_STALE),
            (self.has_ref, FLAG_HAS_REF),
            (self.latched, FLAG_LATCHED),
            (self.motion_latent_valid, FLAG_MOTION_LATENT_VALID),
            (self.stand_reference, FLAG_STAND_REFERENCE),
        ] {
            if on {
                f |= bit;
            }
        }
        f
    }

    /// Fill from one control tick (no allocation once the vectors have their size).
    /// Wrong-length inputs are treated as missing.
    pub fn fill(&mut self, n: usize, t: &TickExport<'_>) {
        fn put(dst: &mut Vec<f32>, n: usize, src: Option<&[f64]>) -> bool {
            dst.resize(n, f32::NAN);
            match src.filter(|s| s.len() == n) {
                Some(s) => {
                    dst.iter_mut().zip(s).for_each(|(d, &x)| *d = x as f32);
                    true
                }
                None => {
                    dst.fill(f32::NAN);
                    false
                }
            }
        }
        self.tick = t.tick;
        self.t_ns = t.t_ns;
        self.mono_ns = t.mono_ns;
        self.fsm = t.fsm;
        let st = t.state.filter(|s| s.q.len() == n && s.dq.len() == n);
        self.has_state = st.is_some();
        self.state_source_mono_ns = st.map_or(0, |s| s.stamp_ns);
        self.state_source_tick = st.map_or(0, |s| s.tick);
        self.clock_offset_ns = t.clock_offset_ns;
        self.state_timestamp_kind = if st.is_some() {
            t.state_timestamp_kind
        } else {
            0
        };
        self.source_origin_verified = st.is_some() && (1..=3).contains(&self.state_timestamp_kind);
        put(&mut self.q, n, st.map(|s| s.q.as_slice()));
        put(&mut self.dq, n, st.map(|s| s.dq.as_slice()));
        put(&mut self.tau, n, st.map(|s| s.tau.as_slice()));
        let f = |x: f64| x as f32;
        match st {
            Some(s) => {
                self.imu_quat_wxyz = s.base_quat.map(f);
                self.imu_gyro = s.base_gyro.map(f);
                self.imu_acc = s.base_acc.map(f);
            }
            None => {
                self.imu_quat_wxyz = [f32::NAN; 4];
                self.imu_gyro = [f32::NAN; 3];
                self.imu_acc = [f32::NAN; 3];
            }
        }
        let cmd = t
            .cmd
            .filter(|c| c.q.len() == n && c.kp.len() == n && c.kd.len() == n);
        self.has_cmd = cmd.is_some();
        self.policy_action = cmd.is_some() && t.policy_action;
        put(&mut self.cmd_q, n, cmd.map(|c| c.q.as_slice()));
        put(&mut self.cmd_kp, n, cmd.map(|c| c.kp.as_slice()));
        put(&mut self.cmd_kd, n, cmd.map(|c| c.kd.as_slice()));
        let r = t
            .ref_qpos
            .filter(|r| !r.is_empty() && r.len() <= u16::MAX as usize);
        self.has_ref = r.is_some();
        self.reference_gap_filled = r.map(|_| t.reference_identity.gap_filled);
        self.frame_index = r.and(t.reference_identity.frame_index);
        self.source_frame_seq = r.and(t.reference_identity.source_frame_seq);
        match r {
            Some(r) => {
                self.ref_qpos.clear();
                self.ref_qpos.extend_from_slice(r);
            }
            None => {
                self.ref_qpos.resize(REF_DIM, f32::NAN);
                self.ref_qpos.fill(f32::NAN);
            }
        }
        self.motion_latent.clear();
        self.encoder_mode = -1;
        self.motion_latent_valid = false;
        if self.policy_action && t.fsm == 4 {
            if let (Some(token), Some(mode)) = (t.motion_latent, t.encoder_mode) {
                if token.len() == MOTION_LATENT_DIM
                    && (mode == i64::from(EXTERNAL_LATENT_MODE) || (0..=2).contains(&mode))
                    && token.iter().all(|v| (*v as f32).is_finite())
                {
                    self.motion_latent.extend(token.iter().map(|v| *v as f32));
                    self.encoder_mode = mode as i16;
                    self.motion_latent_valid = true;
                }
            }
        }
        self.token_generated_t_ns = if self.motion_latent_valid {
            t.token_generated_t_ns.unwrap_or(0)
        } else {
            0
        };
        self.token_used_t_ns = if self.motion_latent_valid {
            t.token_used_t_ns.unwrap_or(0)
        } else {
            0
        };
        if self.model_identity != t.model_identity {
            self.model_identity.clear();
            self.model_identity.push_str(t.model_identity);
        }
        self.reference_stale = t.reference_stale;
        self.latched = t.latched;
        self.stand_reference = t.stand_reference && t.fsm == 4;
        if self.controller != t.controller {
            self.controller.clear();
            self.controller.push_str(t.controller);
        }
    }
}

fn str_prefix(s: &str) -> &str {
    // truncate to 255 bytes on a char boundary
    let mut end = s.len().min(255);
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Encode one message (see the module docs) into `buf` (cleared first).
/// Panics if the `n`-sized arrays differ in length.
pub fn encode(s: &RobotSample, buf: &mut Vec<u8>) {
    let n = s.q.len();
    for v in [&s.dq, &s.tau, &s.cmd_q, &s.cmd_kp, &s.cmd_kd] {
        assert_eq!(v.len(), n, "robot_stream: array lengths differ");
    }
    let r = s.ref_qpos.len();
    let l = s.motion_latent.len();
    assert!(
        l == 0 || l == MOTION_LATENT_DIM,
        "robot_stream: motion latent must have 64 elements"
    );
    assert!(
        !s.motion_latent_valid
            || (l == MOTION_LATENT_DIM
                && s.policy_action
                && s.has_cmd
                && s.fsm == 4
                && (s.encoder_mode == EXTERNAL_LATENT_MODE || (0..=2).contains(&s.encoder_mode))
                && s.motion_latent.iter().all(|x| x.is_finite())),
        "robot_stream: invalid motion latent flag"
    );
    let identity = s.model_identity.as_bytes();
    assert!(
        identity.len() <= 4096,
        "robot stream: model identity too long"
    );
    let name = str_prefix(&s.controller);
    buf.clear();
    buf.reserve(message_len(n, r, name.len()) + 4 * l + identity.len());
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&VERSION.to_le_bytes());
    buf.extend_from_slice(&(n as u16).to_le_bytes());
    buf.extend_from_slice(&(r as u16).to_le_bytes());
    buf.push(s.fsm as u8);
    buf.push(s.flags());
    buf.push(s.episode_event);
    buf.push(name.len() as u8);
    buf.extend_from_slice(&(l as u16).to_le_bytes());
    buf.extend_from_slice(&s.seq.to_le_bytes());
    buf.extend_from_slice(&s.t_ns.to_le_bytes());
    buf.extend_from_slice(&s.mono_ns.to_le_bytes());
    buf.extend_from_slice(&s.tick.to_le_bytes());
    buf.extend_from_slice(&s.event_seq.to_le_bytes());
    buf.extend_from_slice(&s.dropped.to_le_bytes());
    buf.extend_from_slice(&s.encoder_mode.to_le_bytes());
    buf.extend_from_slice(&(identity.len() as u16).to_le_bytes());
    debug_assert_eq!(buf.len(), HEADER_LEN);
    let parts: [&[f32]; 11] = [
        &s.q,
        &s.dq,
        &s.tau,
        &s.imu_quat_wxyz,
        &s.imu_gyro,
        &s.imu_acc,
        &s.cmd_q,
        &s.cmd_kp,
        &s.cmd_kd,
        &s.ref_qpos,
        &s.motion_latent,
    ];
    for p in parts {
        for &x in p {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    buf.extend_from_slice(&s.state_source_mono_ns.to_le_bytes());
    buf.extend_from_slice(&s.state_source_tick.to_le_bytes());
    for v in [
        s.clock_offset_ns,
        s.token_generated_t_ns,
        s.token_used_t_ns,
        s.state_timestamp_kind,
    ] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    assert!(
        s.has_ref || (s.frame_index.is_none() && s.source_frame_seq.is_none()),
        "reference IDs without reference"
    );
    assert!(
        s.has_ref || s.reference_gap_filled.is_none(),
        "gap provenance without reference"
    );
    let present = u64::from(s.frame_index.is_some())
        | (u64::from(s.source_frame_seq.is_some()) << 1)
        | (u64::from(s.reference_gap_filled == Some(true)) << 2)
        | (u64::from(s.reference_gap_filled.is_some()) << 3);
    buf.extend_from_slice(&present.to_le_bytes());
    buf.extend_from_slice(&s.frame_index.unwrap_or(0).to_le_bytes());
    buf.extend_from_slice(&s.source_frame_seq.unwrap_or(0).to_le_bytes());
    buf.extend_from_slice(identity);
    buf.extend_from_slice(name.as_bytes());
    debug_assert_eq!(
        buf.len(),
        message_len(n, r, name.len()) + 4 * l + identity.len()
    );
}

/// Decode one message. Errors on a wrong magic, an unknown version or a size mismatch.
pub fn decode(b: &[u8]) -> Result<RobotSample> {
    if b.len() < HEADER_LEN || &b[0..4] != MAGIC {
        bail!("not an holodeploy robot stream message ({} bytes)", b.len());
    }
    let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as usize;
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let version = u16_at(4) as u16;
    if !(1..=VERSION).contains(&version) {
        bail!("robot stream version {version} (this decoder reads version {VERSION})");
    }
    let (n, r, c) = (u16_at(6), u16_at(8), b[13] as usize);
    let l = if version >= 3 { u16_at(14) } else { 0 };
    let identity_len = if version >= 4 { u16_at(62) } else { 0 };
    if identity_len > 4096 {
        bail!("robot stream: model identity too long");
    }
    if l != 0 && l != MOTION_LATENT_DIM {
        bail!("robot stream: invalid motion latent width {l}");
    }
    let need = message_len(n, r, c) + 4 * l + identity_len
        - if version < 4 { TRACE_LEN } else { 0 }
        - if version < 6 { REFERENCE_ID_LEN } else { 0 };
    if b.len() != need {
        bail!(
            "robot stream message has {} bytes, expected {need} (n={n}, r={r})",
            b.len()
        );
    }
    let mut o = HEADER_LEN;
    let mut f32s = |k: usize| -> Vec<f32> {
        let v = (0..k)
            .map(|i| f32::from_le_bytes(b[o + 4 * i..o + 4 * i + 4].try_into().unwrap()))
            .collect();
        o += 4 * k;
        v
    };
    let (q, dq, tau) = (f32s(n), f32s(n), f32s(n));
    let quat = f32s(4);
    let gyro = f32s(3);
    let acc = f32s(3);
    let (cmd_q, cmd_kp, cmd_kd) = (f32s(n), f32s(n), f32s(n));
    let ref_qpos = f32s(r);
    let motion_latent = f32s(l);
    let encoder_mode = if version >= 3 {
        i16::from_le_bytes(b[60..62].try_into().unwrap())
    } else {
        -1
    };
    let motion_latent_valid = version >= 3 && b[11] & FLAG_MOTION_LATENT_VALID != 0;
    if motion_latent_valid
        && (l != MOTION_LATENT_DIM
            || !((0..=2).contains(&encoder_mode)
                || (version >= 8 && encoder_mode == EXTERNAL_LATENT_MODE))
            || b[10] != 4
            || b[11] & (FLAG_HAS_CMD | FLAG_POLICY_ACTION) != (FLAG_HAS_CMD | FLAG_POLICY_ACTION)
            || !motion_latent.iter().all(|x| x.is_finite()))
    {
        bail!("robot stream: invalid motion latent sample");
    }
    let s0 = need - c;
    let model_identity = if identity_len != 0 {
        let data = &b[s0 - identity_len..s0];
        let _: BTreeMap<String, String> =
            serde_json::from_slice(data).context("invalid model identity")?;
        std::str::from_utf8(data)?.to_string()
    } else {
        String::new()
    };
    let flags = b[11];
    let stand_reference = version >= 9 && flags & FLAG_STAND_REFERENCE != 0;
    if stand_reference && b[10] != 4 {
        bail!("robot stream: stand reference outside ACTIVE");
    }
    let id_len = if version >= 6 { REFERENCE_ID_LEN } else { 0 };
    let id_start = s0 - identity_len - id_len;
    let present = if version >= 6 { u64_at(id_start) } else { 0 };
    if present & !(if version >= 7 { 15 } else { 3 }) != 0
        || (present & 4 != 0 && present & 8 == 0)
        || (present != 0 && flags & FLAG_HAS_REF == 0)
    {
        bail!("robot stream: invalid reference identity presence bits");
    }
    if version >= 6
        && ((present & 1 == 0 && u64_at(id_start + 8) != 0)
            || (present & 2 == 0 && u64_at(id_start + 16) != 0))
    {
        bail!("robot stream: reference identity value without presence bit");
    }
    let frame_index = (present & 1 != 0).then(|| u64_at(id_start + 8) as i64);
    let source_frame_seq = (present & 2 != 0).then(|| u64_at(id_start + 16) as i64);
    let trace = |i| {
        if version >= 4 {
            u64_at(id_start - TRACE_LEN + i) as i64
        } else {
            0
        }
    };
    if version >= 4 && !(0..=if version >= 5 { 3 } else { 2 }).contains(&trace(40)) {
        bail!("robot stream: unknown state timestamp kind");
    }
    Ok(RobotSample {
        seq: u64_at(16),
        t_ns: u64_at(24) as i64,
        mono_ns: u64_at(32) as i64,
        tick: u64_at(40),
        fsm: b[10] as i8,
        has_state: flags & FLAG_HAS_STATE != 0,
        has_cmd: flags & FLAG_HAS_CMD != 0,
        policy_action: flags & FLAG_POLICY_ACTION != 0,
        reference_stale: flags & FLAG_REFERENCE_STALE != 0,
        has_ref: flags & FLAG_HAS_REF != 0,
        latched: flags & FLAG_LATCHED != 0,
        stand_reference,
        episode_event: if version == 1 && b[12] > 6 {
            episode_event::NONE
        } else {
            b[12]
        },
        event_seq: u64_at(48),
        dropped: u32::from_le_bytes(b[56..60].try_into().unwrap()),
        q,
        dq,
        tau,
        imu_quat_wxyz: quat.try_into().unwrap(),
        imu_gyro: gyro.try_into().unwrap(),
        imu_acc: acc.try_into().unwrap(),
        cmd_q,
        cmd_kp,
        cmd_kd,
        ref_qpos,
        reference_gap_filled: (version >= 7 && present & 8 != 0).then_some(present & 4 != 0),
        frame_index,
        source_frame_seq,
        motion_latent,
        motion_latent_valid,
        encoder_mode,
        state_source_mono_ns: trace(0),
        state_source_tick: trace(8) as u64,
        clock_offset_ns: trace(16),
        token_generated_t_ns: trace(24),
        token_used_t_ns: trace(32),
        state_timestamp_kind: trace(40),
        source_origin_verified: version >= 5 && (1..=3).contains(&trace(40)),
        model_identity,
        controller: String::from_utf8_lossy(&b[s0..]).into_owned(),
    })
}

/// Receiver-side helper: yields each episode event once (dedupes the repeats by
/// `event_seq`). Also usable to detect `seq` gaps.
#[derive(Clone, Debug, Default)]
pub struct EventDedup {
    last_event_seq: u64,
    last_stream: Option<(u64, u64, i64, i64)>,
}

impl EventDedup {
    /// Observe every sample, including those without events. Newer sample clocks
    /// with restarted stream/tick counters identify a new runtime publisher.
    /// An old/reordered sample cannot reset the event baseline.
    pub fn observe_session(&mut self, s: &RobotSample) -> bool {
        if s.seq == 0 || s.tick == 0 {
            return false;
        }
        let restarted = self.last_stream.is_some_and(|(seq, tick, mono, wall)| {
            s.seq < seq && s.tick < tick && (s.mono_ns > mono || s.t_ns > wall)
        });
        if restarted {
            self.last_event_seq = 0;
        }
        if restarted || self.last_stream.map_or(true, |(seq, _, _, _)| s.seq >= seq) {
            self.last_stream = Some((s.seq, s.tick, s.mono_ns, s.t_ns));
        }
        restarted
    }

    /// First copy of an event, also after a policy/runtime restart. The old
    /// event-only heuristic remains for callers without stream/tick metadata.
    pub fn accept(&mut self, s: &RobotSample) -> Option<(u8, u64)> {
        self.observe_session(s);
        if s.episode_event == 0 || s.event_seq == 0 || s.event_seq == self.last_event_seq {
            return None;
        }
        if s.event_seq < self.last_event_seq
            && (self.last_stream.is_some()
                || self.last_event_seq - s.event_seq <= EVENT_REPEATS as u64 + 1)
        {
            return None;
        }
        self.last_event_seq = s.event_seq;
        Some((s.episode_event, s.event_seq))
    }
}
