//! Policy-independent Operator skeleton and controller-analog stream.
//! HoloMotion retargeting, SONIC recording and the hand service use the same wire packet.
use super::mapping::checked_pose;
use crate::holomotion_ref::SocketMode;
use anyhow::{ensure, Result};
pub use hd_protocol::teleop::{
    BODY_JOINTS, CONTRACT_VERSION, COORDINATE_SPACES, SKELETON_ENDPOINT, SKELETON_TOPIC,
};
use operator_xr::{xr_state::ControllerPair, FrameSnapshot, XrStateFrame};
use serde::Deserialize;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
// PICO joint flag bits (as robot-locomanip `operator_holomotion.frame_payload`)
const POSITION_BITS: u64 = 0xA;
const ROTATION_BITS: u64 = 0x5;

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SkeletonStreamConfig {
    pub enabled: bool,
    pub endpoint: String,
    pub mode: String,
    pub topic: String,
    pub heartbeat_hz: f64,
}
impl Default for SkeletonStreamConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            endpoint: SKELETON_ENDPOINT.into(),
            mode: "bind".into(),
            topic: SKELETON_TOPIC.into(),
            heartbeat_hz: 10.0,
        }
    }
}
impl SkeletonStreamConfig {
    pub fn validate(&self) -> Result<()> {
        SocketMode::parse(&self.mode)?;
        ensure!(
            !self.endpoint.is_empty() && !self.topic.is_empty(),
            "empty teleop stream endpoint/topic"
        );
        ensure!(
            self.heartbeat_hz.is_finite() && self.heartbeat_hz > 0.0,
            "teleop heartbeat_hz must be >0"
        );
        Ok(())
    }
}
pub fn coordinate_space_code(space: &str) -> Option<u8> {
    COORDINATE_SPACES
        .iter()
        .position(|s| *s == space)
        .map(|i| i as u8)
}

/// Validated raw skeleton: active `pico_bd_24`, 24 unique tracked joints with 6DoF
/// flags, valid finite poses and unit quaternions, exact coordinate space. Rows are
/// pos xyz + quat xyzw exactly as received.
pub fn raw_skeleton(
    frame: &XrStateFrame,
    coordinate_space: &str,
) -> Result<[[f32; 7]; BODY_JOINTS]> {
    ensure!(frame.schema_version == 1, "unsupported XR schema");
    ensure!(
        frame.coordinate_space == coordinate_space,
        "unexpected coordinate_space {}",
        frame.coordinate_space
    );
    let body = frame
        .body
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("body tracking missing"))?;
    ensure!(
        body.active && body.joint_set == "pico_bd_24" && body.joints.len() == BODY_JOINTS,
        "expected active pico_bd_24 body tracking"
    );
    ensure!(body.sample_timestamp_ns > 0, "body sample has no timestamp");
    let mut out = [[0.0f32; 7]; BODY_JOINTS];
    let mut seen = [false; BODY_JOINTS];
    for joint in &body.joints {
        let i = joint.joint as usize;
        ensure!(
            i < BODY_JOINTS
                && !seen[i]
                && joint.tracked
                && joint.flags & POSITION_BITS != 0
                && joint.flags & ROTATION_BITS != 0,
            "body joint {i} lacks tracked 6DoF"
        );
        seen[i] = true;
        checked_pose(&joint.pose)?;
        let (p, r) = (joint.pose.position, joint.pose.rotation);
        out[i] = [p[0], p[1], p[2], r[0], r[1], r[2], r[3]].map(|v| v as f32);
    }
    Ok(out)
}

fn analog(pair: &ControllerPair) -> [[f32; 4]; 2] {
    let row = |c: &Option<operator_xr::xr_state::ControllerState>| {
        let v = |k: &str| {
            c.as_ref()
                .and_then(|c| c.input.values.get(k))
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or(0.0) as f32
        };
        [v("trigger"), v("grip"), v("primary_x"), v("primary_y")]
    };
    [row(&pair.left), row(&pair.right)]
}

pub use hd_protocol::teleop::SkeletonMsg;

/// Worker-thread counters, read by the control thread for telemetry.
#[derive(Debug, Default)]
pub struct LinkStats {
    pub sent: AtomicU64,
    pub heartbeats: AtomicU64,
    pub send_drops: AtomicU64,
    pub tracking_valid: AtomicBool,
    pub frame_seq: AtomicI64,
}

/// Host clocks used for the skeleton timestamps (ns).
#[derive(Clone, Copy, Debug)]
pub struct HostClock {
    pub now_s: f64,
    pub realtime_ns: i64,
    pub monotonic_ns: i64,
}

impl HostClock {
    pub fn read(now_s: f64) -> Self {
        Self {
            now_s,
            realtime_ns: crate::util::unix_ns(),
            monotonic_ns: clock_ns(libc::CLOCK_MONOTONIC),
        }
    }
}

#[allow(clippy::unnecessary_cast)] // time_t / c_long are not i64 on every target
fn clock_ns(clock: libc::clockid_t) -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid clock id, writable timespec.
    unsafe { libc::clock_gettime(clock, &mut ts) };
    ts.tv_sec as i64 * 1_000_000_000 + ts.tv_nsec as i64
}

/// Worker-side publishing decision (socket-free, explicit time).
pub struct SkeletonPublisher {
    coordinate_space: String,
    code: u8,
    timeout_s: f64,
    heartbeat_s: f64,
    epoch: Option<(u64, u64)>,
    last_body_ts: u64,
    last_seq: i64,
    last_valid_at: f64,
    last_pub_at: f64,
}

impl SkeletonPublisher {
    pub fn new(coordinate_space: &str, timeout_s: f64, heartbeat_hz: f64) -> Self {
        Self {
            coordinate_space: coordinate_space.into(),
            code: coordinate_space_code(coordinate_space).unwrap_or(u8::MAX),
            timeout_s,
            heartbeat_s: 1.0 / heartbeat_hz,
            epoch: None,
            last_body_ts: 0,
            last_seq: 0,
            last_valid_at: f64::NEG_INFINITY,
            last_pub_at: f64::NEG_INFINITY,
        }
    }

    /// Message to publish now, if any: every new valid body sample, else a
    /// `tracking_valid = 0` heartbeat each `1 / heartbeat_hz` while the session is
    /// disconnected / invalid / stale or the body sample stopped advancing for
    /// `timeout_s`. `age_s` is the SDK host receive age of `snapshot`.
    pub fn decide(
        &mut self,
        snapshot: Option<&FrameSnapshot>,
        connected: bool,
        age_s: f64,
        clock: HostClock,
    ) -> Option<SkeletonMsg> {
        let now = clock.now_s;
        let epoch = snapshot.map(|s| (s.generation, s.connection_generation));
        if epoch != self.epoch {
            self.epoch = epoch;
            self.last_body_ts = 0;
        }
        let fresh = snapshot.filter(|s| {
            connected && s.connected && age_s.is_finite() && (0.0..self.timeout_s).contains(&age_s)
        });
        // controller analogs only from a fresh, connected frame with that controller's input
        // present; otherwise 0 (heartbeats of a lost session must not repeat an old grip:
        // holodeploy-hand drives the hands from these values)
        let pair = fresh
            .map(|s| {
                let mut a = analog(&s.frame.controllers);
                for (row, present) in a.iter_mut().zip(s.input_present.unwrap_or([true, true])) {
                    if !present {
                        *row = [0.0; 4];
                    }
                }
                a
            })
            .unwrap_or_default();
        if let Some(s) = fresh {
            if let Ok(poses) = raw_skeleton(&s.frame, &self.coordinate_space) {
                let body_ts = s.frame.body.as_ref().map_or(0, |b| b.sample_timestamp_ns);
                if body_ts > self.last_body_ts {
                    self.last_body_ts = body_ts;
                    self.last_valid_at = now;
                    self.last_pub_at = now;
                    self.last_seq = s.receive_sequence as i64;
                    let age_ns = (age_s * 1e9) as i64;
                    let lag_ns = s
                        .frame
                        .timestamp_ns
                        .saturating_sub(body_ts)
                        .min(1_000_000_000) as i64;
                    return Some(SkeletonMsg {
                        body_poses: poses,
                        frame_seq: self.last_seq,
                        sample_t_ns: clock.realtime_ns - age_ns - lag_ns,
                        mono_ns: clock.monotonic_ns - age_ns,
                        coordinate_space: self.code,
                        tracking_valid: true,
                        analog: pair,
                    });
                }
                if now - self.last_valid_at < self.timeout_s {
                    return None; // same body sample, still fresh
                }
            }
        }
        if now - self.last_pub_at < self.heartbeat_s {
            return None;
        }
        self.last_pub_at = now;
        self.last_valid_at = f64::NEG_INFINITY;
        Some(SkeletonMsg {
            body_poses: [[0.0; 7]; BODY_JOINTS],
            frame_seq: self.last_seq,
            sample_t_ns: 0,
            mono_ns: clock.monotonic_ns,
            coordinate_space: self.code,
            tracking_valid: false,
            analog: pair,
        })
    }
}

/// Publisher + socket (owned by the worker thread; never touched by the control thread).
pub struct SkeletonLink {
    pub publisher: SkeletonPublisher,
    pub socket: zmq::Socket,
    pub topic: Vec<u8>,
}

impl SkeletonLink {
    pub fn step(
        &mut self,
        snapshot: Option<&FrameSnapshot>,
        connected: bool,
        age_s: f64,
        now_s: f64,
        stats: &LinkStats,
    ) {
        let Some(msg) = self
            .publisher
            .decide(snapshot, connected, age_s, HostClock::read(now_s))
        else {
            return;
        };
        stats
            .tracking_valid
            .store(msg.tracking_valid, Ordering::Relaxed);
        stats.frame_seq.store(msg.frame_seq, Ordering::Relaxed);
        match self.socket.send(msg.encode(&self.topic), zmq::DONTWAIT) {
            Ok(()) => {
                let counter = if msg.tracking_valid {
                    &stats.sent
                } else {
                    &stats.heartbeats
                };
                counter.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                stats.send_drops.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Counters copied from the worker / receiver threads each tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct LinkSnapshot {
    pub sent: u64,
    pub heartbeats: u64,
    pub send_drops: u64,
    pub ref_rx: u64,
    pub ref_bad: u64,
    pub ref_overflow: u64,
}
