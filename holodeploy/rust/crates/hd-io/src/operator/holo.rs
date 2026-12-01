//! `mode: holomotion`: raw Operator skeleton out (ZMQ PUB, HoloMotion wire format),
//! retargeted `reference_qpos` back in (shared [`crate::holomotion_ref`] stream logic),
//! freeze / hold supervision. See docs/teleop/holomotion_vr_teleop.md.
//!
//! Skeleton message (topic `body_poses`, one per new valid body sample, plus
//! `tracking_valid = 0` heartbeats at `heartbeat_hz` while tracking is invalid):
//!
//! | field | dtype | shape | meaning |
//! | --- | --- | --- | --- |
//! | `body_poses` | f32 | [24, 7] | raw pico_bd_24 pose per joint: pos xyz, quat xyzw (SDK frame, no basis change; zeros in heartbeats) |
//! | `frame_seq` | i64 | [1] | Operator SDK `receive_sequence` (restarts with an SDK session) |
//! | `sample_t_ns` | i64 | [1] | body sample time, CLOCK_REALTIME estimate (0 in heartbeats) |
//! | `mono_ns` | i64 | [1] | host CLOCK_MONOTONIC receive time of the frame (publish time in heartbeats) |
//! | `coordinate_space` | u8 | [1] | 0 godot_world, 1 openxr_stage, 2 xr_origin |
//! | `tracking_valid` | u8 | [1] | 1 = valid body sample, 0 = heartbeat (reset) |
//! | `grip_left` / `grip_right` | f32 | [1] | controller grip analog (0 if unknown) |
//! | `trigger_left` / `trigger_right` | f32 | [1] | controller trigger analog (0 if unknown) |
//! | `controller_analog` | f32 | [2, 4] | rows left/right: trigger, grip, primary_x, primary_y |
use std::time::{Duration, Instant};

use anyhow::{ensure, Result};
use serde::Deserialize;

use crate::holomotion_ref::{
    Ingest, RefBlend, RefItem, RefStream, SocketMode, StreamConfig,
    DEFAULT_ENDPOINT, DEFAULT_TOPIC,
};
use hd_core::{CommandFrame, RobotState};

/// `holomotion:` section of an `operator_xr` source with `mode: holomotion`.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HoloMotionLinkConfig {
    pub skeleton_endpoint: String,
    pub skeleton_mode: String,
    pub skeleton_topic: String,
    pub heartbeat_hz: f64,
    pub reference_endpoint: String,
    pub reference_mode: String,
    pub reference_topic: String,
    pub fps: f64,
    pub stale_after_s: f64,
    pub max_gap_fill: u64,
    pub rcvhwm: i32,
    pub freeze_timeout_s: f64,
    /// smooth blend-in at activation / after a freeze (0 = off)
    pub blend_in_s: f64,
    /// frozen >= freeze_timeout_s in teleop: `keep` (hold the last pose under the policy
    /// until a left-click resumes teleop) or `stand` (request the stand sub-mode)
    pub on_freeze_timeout: String,
    /// KEEP -> teleop ramp: `entry_close_s` when the operator is within `entry_close_rad`
    /// (largest dof distance), else distance / `entry_rate_rad_s`, at most `entry_max_s`
    pub entry_close_rad: f64,
    pub entry_close_s: f64,
    pub entry_rate_rad_s: f64,
    pub entry_max_s: f64,
}

impl Default for HoloMotionLinkConfig {
    fn default() -> Self {
        Self {
            skeleton_endpoint: SKELETON_ENDPOINT.into(),
            skeleton_mode: "bind".into(),
            skeleton_topic: SKELETON_TOPIC.into(),
            heartbeat_hz: 10.0,
            reference_endpoint: DEFAULT_ENDPOINT.into(),
            reference_mode: "connect".into(),
            reference_topic: DEFAULT_TOPIC.into(),
            fps: 50.0,
            stale_after_s: 0.6,
            max_gap_fill: 5,
            rcvhwm: 1000,
            freeze_timeout_s: 2.0,
            blend_in_s: 1.0,
            on_freeze_timeout: "keep".into(),
            entry_close_rad: 0.2,
            entry_close_s: 0.3,
            entry_rate_rad_s: 1.0,
            entry_max_s: 3.0,
        }
    }
}

impl HoloMotionLinkConfig {
    pub fn validate(&self) -> Result<()> {
        SocketMode::parse(&self.skeleton_mode)?;
        SocketMode::parse(&self.reference_mode)?;
        ensure!(!self.skeleton_topic.is_empty() && !self.reference_topic.is_empty(), "empty holomotion topic");
        ensure!(!self.skeleton_endpoint.is_empty() && !self.reference_endpoint.is_empty(), "empty holomotion endpoint");
        for (k, v) in [("heartbeat_hz", self.heartbeat_hz), ("fps", self.fps), ("stale_after_s", self.stale_after_s),
                       ("freeze_timeout_s", self.freeze_timeout_s)] {
            ensure!(v.is_finite() && v > 0.0, "holomotion.{k} must be > 0");
        }
        ensure!(self.blend_in_s.is_finite() && self.blend_in_s >= 0.0, "holomotion.blend_in_s must be >= 0");
        ensure!(["keep", "stand"].contains(&self.on_freeze_timeout.as_str()), "holomotion.on_freeze_timeout must be keep|stand");
        for (k, v) in [("entry_close_rad", self.entry_close_rad), ("entry_close_s", self.entry_close_s),
                       ("entry_rate_rad_s", self.entry_rate_rad_s), ("entry_max_s", self.entry_max_s)] {
            ensure!(v.is_finite() && v > 0.0, "holomotion.{k} must be > 0");
        }
        ensure!(self.max_gap_fill <= 50, "holomotion.max_gap_fill must be in 0..=50");
        ensure!(self.rcvhwm >= 1, "holomotion.rcvhwm must be >= 1");
        Ok(())
    }

    pub fn stream(&self) -> StreamConfig {
        StreamConfig { stale_after: Duration::from_secs_f64(self.stale_after_s), max_gap_fill: self.max_gap_fill, fps: self.fps }
    }
}

#[derive(Default)]
struct Rate { at: f64, count: u64, fps: f64, init: bool }
impl Rate {
    fn update(&mut self, now: f64, count: u64) -> f64 {
        if !self.init { (self.at, self.count, self.init) = (now, count, true); }
        if now - self.at >= 1.0 {
            self.fps = count.saturating_sub(self.count) as f64 / (now - self.at);
            (self.at, self.count) = (now, count);
        }
        self.fps
    }
}

/// Control-thread state of `mode: holomotion`.
pub struct HoloState {
    pub cfg: HoloMotionLinkConfig,
    pub stream: RefStream,
    origin: (f64, Instant),
    pending: Vec<RefItem>,
    pub link: LinkSnapshot,
    pub tracking_ok: bool,
    pub freeze_since: Option<f64>,
    hold_sent_at: Option<f64>,
    /// KEEP: teleop interrupted >= freeze_timeout_s; the policy holds the last pose and
    /// only an explicit left-click (with fresh tracking) resumes teleop
    pub keep: bool,
    /// a KEEP left-click waiting for this tick's window
    pub keep_exit: bool,
    pub keeps: u64,
    pub freezes: u64,
    pub holds: u64,
    pub recoveries: u64,
    pub discarded: u64,
    skeleton_rate: Rate,
    ref_rate: Rate,
    pub blend: RefBlend,
}

impl HoloState {
    pub fn new(cfg: HoloMotionLinkConfig) -> Self {
        Self {
            stream: RefStream::new(cfg.stream()),
            origin: (crate::util::monotonic_s(), Instant::now()),
            pending: Vec::new(),
            link: LinkSnapshot::default(),
            tracking_ok: false,
            freeze_since: None,
            hold_sent_at: None,
            keep: false,
            keep_exit: false,
            keeps: 0,
            freezes: 0,
            holds: 0,
            recoveries: 0,
            discarded: 0,
            skeleton_rate: Rate::default(),
            ref_rate: Rate::default(),
            blend: RefBlend::new(cfg.blend_in_s),
            cfg,
        }
    }

    /// `now` (monotonic_s domain) as an Instant for the reference stream.
    pub fn instant(&self, now: f64) -> Instant {
        let d = now - self.origin.0;
        if d >= 0.0 { self.origin.1 + Duration::from_secs_f64(d) } else { self.origin.1 }
    }

    /// Queue received reference packets for the next poll.
    pub fn feed(&mut self, items: impl IntoIterator<Item = RefItem>, link: LinkSnapshot) {
        self.pending.extend(items);
        if self.pending.len() > 1024 {
            let n = self.pending.len() - 1024;
            self.pending.drain(..n);
            self.discarded += n as u64;
        }
        self.link = link;
    }

    /// Apply queued packets. While tracking is invalid they are discarded and the
    /// window is restarted once, so recovery always starts from a fresh window built
    /// only from post-recovery references.
    pub fn ingest(&mut self, tracking_ok: bool, notices: &mut Vec<String>) {
        if !tracking_ok {
            if self.tracking_ok {
                self.stream.reset();
            }
            self.discarded += self.pending.len() as u64;
            self.pending.clear();
        } else {
            let was_ready = self.stream.ready();
            for (p, at) in std::mem::take(&mut self.pending) {
                if let Ingest::Reset(why) = self.stream.ingest(&p, at) {
                    if was_ready {
                        notices.push(format!("HoloMotion reference ring restarted ({why:?})"));
                    }
                }
            }
        }
        self.tracking_ok = tracking_ok;
    }

    /// Freeze supervision in ACTIVE. Returns (`stand` must be requested now, the
    /// stream resumed after a freeze in this tick).
    pub fn supervise(&mut self, active: bool, fresh: bool, now: f64, reason: &str, notices: &mut Vec<String>) -> (bool, bool) {
        if !active {
            self.freeze_since = None;
            self.hold_sent_at = None;
            self.keep = false;
            self.keep_exit = false;
            return (false, false);
        }
        if self.keep {
            return (false, false); // no automatic resume, no further requests
        }
        if fresh {
            let resumed = self.freeze_since.take().map(|since| {
                self.recoveries += 1;
                notices.push(format!("HoloMotion tracking resumed after {:.2} s freeze (fresh window, blend-in {:.2} s)",
                    now - since, self.cfg.blend_in_s));
            });
            self.hold_sent_at = None;
            return (false, resumed.is_some());
        }
        let since = *self.freeze_since.get_or_insert_with(|| {
            self.freezes += 1;
            notices.push(format!("HoloMotion freeze: {reason}"));
            now
        });
        if now - since >= self.cfg.freeze_timeout_s && self.cfg.on_freeze_timeout == "keep" {
            self.keep = true;
            self.keeps += 1;
            notices.push(format!("HoloMotion frozen {:.2} s >= {:.2} s: KEEP (holding the last pose; left-click for teleop)",
                now - since, self.cfg.freeze_timeout_s));
            return (false, false);
        }
        if now - since >= self.cfg.freeze_timeout_s && self.hold_sent_at.is_none_or(|t| now - t >= 1.0) {
            self.hold_sent_at = Some(now);
            self.holds += 1;
            notices.push(format!("HoloMotion frozen {:.2} s >= {:.2} s: requesting stand", now - since, self.cfg.freeze_timeout_s));
            return (true, false);
        }
        (false, false)
    }

    /// Blend-in (see [`RefBlend`]).
    pub fn blend_frame(&mut self, frame: &mut CommandFrame, active: bool, resumed: bool, fresh: bool,
                       state: Option<&RobotState>, now: f64) {
        self.blend.apply(frame, active, resumed, fresh, state, now);
    }

    pub fn telemetry(&mut self, now: f64) -> Vec<(&'static str, hd_core::Telemetry)> {
        use hd_core::Telemetry::{F64, I64};
        let at = self.instant(now);
        let c = self.stream.counters();
        let last = self.stream.last_packet().copied();
        let i = |v: u64| I64(v as i64);
        vec![
            ("tracking_valid", I64(self.tracking_ok as i64)),
            ("skeleton_fps", F64(self.skeleton_rate.update(now, self.link.sent))),
            ("skeleton_sent", i(self.link.sent)),
            ("skeleton_heartbeats", i(self.link.heartbeats)),
            ("skeleton_send_drops", i(self.link.send_drops)),
            ("ref_fps", F64(self.ref_rate.update(now, c.frames))),
            ("ref_age_s", F64(self.stream.age(at).map_or(-1.0, |a| a.as_secs_f64()))),
            ("ref_ready", I64(self.stream.ready() as i64)),
            ("ref_stale", I64(self.stream.is_stale(at) as i64)),
            ("ref_frames", i(c.frames)),
            ("ref_dup", i(c.dup)),
            ("ref_gap_frames", i(c.gap_frames)),
            ("ref_resets", i(c.resets)),
            ("ref_rx", i(self.link.ref_rx)),
            ("ref_bad", i(self.link.ref_bad)),
            ("ref_overflow", i(self.link.ref_overflow)),
            ("ref_discarded", i(self.discarded)),
            ("ref_frame_index", I64(self.stream.last_index().unwrap_or(-1))),
            ("ref_source_frame_seq", I64(last.and_then(|p| p.source_frame_seq).unwrap_or(-1))),
            ("retarget_ms", F64(last.and_then(|p| p.retarget_ms).unwrap_or(-1.0))),
            ("frozen", I64(self.freeze_since.is_some() as i64)),
            ("keep", I64(self.keep as i64)),
            ("keeps", i(self.keeps)),
            ("freeze_s", F64(self.freeze_since.map_or(0.0, |t| now - t))),
            ("freezes", i(self.freezes)),
            ("hold_requests", i(self.holds)),
            ("recoveries", i(self.recoveries)),
            ("blend_active", I64(self.blend.alpha.is_some() as i64)),
            ("blend_alpha", F64(self.blend.alpha.unwrap_or(-1.0))),
            ("blends", i(self.blend.blends)),
        ]
    }
}

// Backward-compatible Rust import paths; new consumers use operator::teleop.
pub use super::teleop::{coordinate_space_code, raw_skeleton, HostClock, LinkSnapshot, LinkStats, SkeletonLink, SkeletonMsg, SkeletonPublisher, BODY_JOINTS, COORDINATE_SPACES, SKELETON_ENDPOINT, SKELETON_TOPIC};
