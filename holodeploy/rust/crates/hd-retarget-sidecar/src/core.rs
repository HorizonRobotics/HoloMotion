//! Clock-free sidecar logic, a port of `python/holodeploy/retarget/sidecar.py`
//! `RetargetCore` (unit-testable with a fake retargeter):
//!
//! * each tick retargets the NEWEST valid skeleton; with no new skeleton since the last
//!   tick the IK is re-run on the same pose (`rerun_on_repeat`) or the last qpos repeated;
//! * `interp_delay_ms > 0`: instead, the skeleton interpolated at `now - interp_delay_ms`
//!   ([`FrameClock`]), so the 50 Hz output samples the 72 Hz body stream at uniform times;
//!   newest-wins until the clock is fitted or when the bracketing frame has not arrived;
//! * the skeleton is stale when its age (`now - mono_ns` if the sender stamps the same
//!   CLOCK_MONOTONIC and 0 <= age <= 60 s, else the receive time of the newest
//!   `frame_seq`) exceeds `stale_timeout_s`; stale, `tracking_valid = 0` or an
//!   unaccepted coordinate space -> no output (the consumer freezes); the next usable
//!   skeleton resets the retargeter before the first solve; a coordinate space change
//!   resets it too (`reset_on_coordinate_space_change`);
//! * a NaN/Inf or malformed qpos is never returned (counted, sequence reset); a root
//!   quaternion off unit norm by > 0.05 is dropped, otherwise renormalised; root height
//!   and joint limits are only counted.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use anyhow::Result;
use hd_retarget::{BodyPoses, Retargeter, BODY_JOINTS, QPOS_DIM};
use serde::Serialize;

use crate::config::SidecarConfig;
use crate::util::Log;
use crate::wire::{decode_skeleton, SkeletonFrame};

pub const QUAT_NORM_TOL: f64 = 0.05;
/// Latency samples kept for the exit summary.
const LATENCY_KEEP: usize = 200_000;

/// Arrivals used to fit the frame clock (2 s at 72 Hz) / needed before it is used.
const CLOCK_WINDOW: usize = 144;
const CLOCK_MIN: usize = 16;
/// Skeleton frames kept for interpolation.
const FRAME_KEEP: usize = 16;

/// `frame_seq` is a uniform sample index of the body stream, while receive times carry the
/// transport jitter (11-17 ms spacing at 72 Hz). The line `t = b + T * seq` (least-squares
/// period `T` over the last [`CLOCK_WINDOW`] arrivals, `b` lowered to the earliest arrival)
/// maps a render time to a fractional `frame_seq`; [`FrameClock::sample`] interpolates the
/// two bracketing frames (positions linear, quaternions nlerp).
#[derive(Default)]
pub struct FrameClock {
    arrivals: VecDeque<(i64, i64)>,
    frames: VecDeque<SkeletonFrame>,
    last_sample_seq: Option<f64>,
}

impl FrameClock {
    pub fn clear(&mut self) {
        self.arrivals.clear();
        self.frames.clear();
        self.last_sample_seq = None;
    }

    /// A valid frame with a new `frame_seq`, received at `now_ns` (CLOCK_MONOTONIC).
    pub fn push(&mut self, f: &SkeletonFrame, now_ns: i64) {
        if !f.tracking_valid {
            self.clear();
            return;
        }
        if let Some(last) = self.frames.back() {
            if f.frame_seq < last.frame_seq || f.coordinate_space != last.coordinate_space {
                self.clear();
            } else if f.frame_seq == last.frame_seq {
                return;
            }
        }
        self.arrivals.push_back((f.frame_seq, now_ns));
        self.frames.push_back(f.clone());
        if self.arrivals.len() > CLOCK_WINDOW {
            self.arrivals.pop_front();
        }
        if self.frames.len() > FRAME_KEEP {
            self.frames.pop_front();
        }
    }

    /// Fractional `frame_seq` at `t_ns`; `None` until enough arrivals.
    pub fn seq_at(&self, t_ns: i64) -> Option<f64> {
        if self.arrivals.len() < CLOCK_MIN {
            return None;
        }
        let (s0, t0) = self.arrivals[0];
        let pts = || self.arrivals.iter().map(|&(s, t)| ((s - s0) as f64, (t - t0) as f64));
        let n = self.arrivals.len() as f64;
        let (ms, mt) = pts().fold((0.0, 0.0), |(a, b), (s, t)| (a + s / n, b + t / n));
        let (cov, var) = pts().fold((0.0, 0.0), |(c, v), (s, t)| (c + (s - ms) * (t - mt), v + (s - ms) * (s - ms)));
        let period = cov / var;
        if !(period.is_finite() && period > 0.0) {
            return None;
        }
        let b = pts().map(|(s, t)| t - period * s).fold(f64::INFINITY, f64::min);
        Some(s0 as f64 + ((t_ns - t0) as f64 - b) / period)
    }

    pub fn sample_at(&mut self, time_ns: i64) -> Option<(BodyPoses, i64)> {
        let newest_sequence = self.frames.back()?.frame_seq as f64;
        if let Some(sequence) = self.seq_at(time_ns) {
            let sequence = sequence.max(self.last_sample_seq.unwrap_or(sequence));
            if let Some(sample) = self.sample(sequence) {
                self.last_sample_seq = Some(sequence);
                return Some(sample);
            }
        }
        self.last_sample_seq = Some(newest_sequence);
        None
    }

    /// Body poses at fractional `seq`: `None` past the newest frame (not received yet).
    pub fn sample(&self, seq: f64) -> Option<(BodyPoses, i64)> {
        let first = self.frames.front()?;
        if seq <= first.frame_seq as f64 {
            return Some((first.body_poses, first.frame_seq));
        }
        let (a, b) = self.frames.iter().zip(self.frames.iter().skip(1)).find(|(a, b)| {
            (a.frame_seq as f64) <= seq && seq < b.frame_seq as f64
        })?;
        let w = ((seq - a.frame_seq as f64) / (b.frame_seq - a.frame_seq) as f64) as f32;
        let mut out = a.body_poses;
        for j in 0..BODY_JOINTS {
            let (pa, pb) = (&a.body_poses[j], &b.body_poses[j]);
            for k in 0..3 {
                out[j][k] = pa[k] + w * (pb[k] - pa[k]);
            }
            let dot: f32 = (3..7).map(|k| pa[k] * pb[k]).sum();
            let sgn = if dot < 0.0 { -1.0 } else { 1.0 };
            let q: Vec<f32> = (3..7).map(|k| pa[k] + w * (sgn * pb[k] - pa[k])).collect();
            let norm = q.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 1e-6 {
                for k in 0..4 {
                    out[j][3 + k] = q[k] / norm;
                }
            }
        }
        Some((out, a.frame_seq))
    }
}

/// The IK behind the sidecar.
pub trait Ik {
    fn retarget(&mut self, body: &BodyPoses) -> Result<Vec<f64>>;
    fn reset(&mut self) -> Result<()>;
}

impl Ik for Retargeter {
    fn retarget(&mut self, body: &BodyPoses) -> Result<Vec<f64>> {
        Ok(Retargeter::retarget(self, body)
            .iter()
            .map(|v| *v as f64)
            .collect())
    }
    fn reset(&mut self) -> Result<()> {
        Retargeter::reset(self);
        Ok(())
    }
}

/// GPU-free stand-in (tests, `--fake-backend`): qpos from the pelvis pose, a smooth
/// function of the input; `nan_on` call numbers (1-based) return NaN.
#[derive(Default)]
pub struct FakeRetargeter {
    pub calls: u64,
    pub resets: u64,
    pub nan_on: Vec<u64>,
    pub fail: bool,
}

impl Ik for FakeRetargeter {
    fn retarget(&mut self, b: &BodyPoses) -> Result<Vec<f64>> {
        if self.fail {
            anyhow::bail!("cuda went away");
        }
        self.calls += 1;
        let mut q = vec![0.0; QPOS_DIM];
        q[0] = b[0][0] as f64;
        q[1] = -(b[0][2] as f64);
        q[2] = b[0][1] as f64 * 0.85;
        q[3] = 1.0;
        let flat: Vec<f64> = b[1..]
            .iter()
            .flat_map(|r| r[3..6].iter().map(|v| (*v as f64).tanh()))
            .collect();
        q[7..].copy_from_slice(&flat[..29]);
        if self.nan_on.contains(&self.calls) {
            q[10] = f64::NAN;
        }
        Ok(q)
    }
    fn reset(&mut self) -> Result<()> {
        self.resets += 1;
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Counters {
    pub ticks: u64,
    pub published: u64,
    /// valid skeleton packets
    pub rx: u64,
    /// packets with a new frame_seq
    pub new_frames: u64,
    /// undecodable / invalid packets
    pub bad: u64,
    pub retarget_calls: u64,
    /// ticks without a new skeleton (re-run or repeat)
    pub repeats: u64,
    pub retarget_errors: u64,
    /// NaN/Inf qpos (dropped)
    pub nonfinite: u64,
    pub quat_bad: u64,
    /// ticks that retargeted an interpolated skeleton (`interp_delay_ms`)
    pub interpolated: u64,
    pub stale_ticks: u64,
    /// tracking_valid = 0 / coordinate space not accepted
    pub invalid_ticks: u64,
    /// no skeleton yet
    pub idle_ticks: u64,
    /// retargeter resets
    pub resets: u64,
    pub activations: u64,
    pub skipped_slots: u64,
    pub root_z_out: u64,
    pub limit_out: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TickResult {
    pub qpos: [f64; QPOS_DIM],
    pub retarget_ms: f64,
    pub source_frame_seq: i64,
    pub source_age_ms: f64,
    pub rerun: bool,
}

/// Log the first 3 occurrences of a kind, then every 100th.
#[derive(Default)]
struct RateLog(HashMap<&'static str, u64>);

impl RateLog {
    fn log(&mut self, log: &Log, key: &'static str, msg: &str) {
        let c = self.0.entry(key).or_insert(0);
        *c += 1;
        if *c <= 3 || *c % 100 == 0 {
            log(&format!("[retarget] {msg} (x{c})"));
        }
    }
}

pub struct RetargetCore<R: Ik> {
    pub cfg: SidecarConfig,
    pub retargeter: R,
    /// MJCF joint limits for the `limit_out` counter.
    pub limits: Option<(Vec<f64>, Vec<f64>)>,
    pub c: Counters,
    pub latency_ms: VecDeque<f64>,
    pub latest: Option<SkeletonFrame>,
    latest_recv_ns: i64,
    clock: FrameClock,
    used_seq: Option<i64>,
    pub active: bool,
    /// idle | active | stale | tracking_invalid | coordinate_space
    pub state: &'static str,
    last_qpos: Option<[f64; QPOS_DIM]>,
    space: Option<u8>,
    log: Log,
    rl: RateLog,
}

impl<R: Ik> RetargetCore<R> {
    pub fn new(
        cfg: SidecarConfig,
        retargeter: R,
        limits: Option<(Vec<f64>, Vec<f64>)>,
        log: Log,
    ) -> Self {
        RetargetCore {
            cfg,
            retargeter,
            limits,
            c: Counters::default(),
            latency_ms: VecDeque::new(),
            latest: None,
            latest_recv_ns: 0,
            clock: FrameClock::default(),
            used_seq: None,
            active: false,
            state: "idle",
            last_qpos: None,
            space: None,
            log,
            rl: RateLog::default(),
        }
    }

    // ---- input
    pub fn on_packet(&mut self, packet: &[u8], now_ns: i64) {
        match decode_skeleton(
            packet,
            self.cfg.skeleton.topic.as_bytes(),
            self.cfg.max_abs_position_m,
        ) {
            Ok(f) => self.on_frame(f, now_ns),
            Err(e) => {
                self.c.bad += 1;
                self.rl
                    .log(&self.log, "bad", &format!("bad skeleton packet: {e:#}"));
            }
        }
    }

    pub fn on_frame(&mut self, frame: SkeletonFrame, now_ns: i64) {
        self.c.rx += 1;
        if self
            .latest
            .as_ref()
            .map_or(true, |l| l.frame_seq != frame.frame_seq)
        {
            self.c.new_frames += 1;
            self.latest_recv_ns = now_ns;
        }
        self.clock.push(&frame, now_ns);
        self.latest = Some(frame);
    }

    // ---- state
    pub fn source_age_ns(&self, now_ns: i64) -> i64 {
        if let Some(f) = &self.latest {
            if f.mono_ns > 0 {
                let age = now_ns - f.mono_ns;
                if (0..=60_000_000_000).contains(&age) {
                    return age;
                }
            }
        }
        now_ns - self.latest_recv_ns
    }

    fn deactivate(&mut self, state: &'static str) {
        if self.active {
            (self.log)(&format!("[retarget] output stopped: {state}"));
        }
        self.active = false;
        self.state = state;
        self.last_qpos = None;
        self.clock.clear();
    }

    fn reset(&mut self) {
        if let Err(e) = self.retargeter.reset() {
            self.c.retarget_errors += 1;
            self.rl
                .log(&self.log, "reset", &format!("reset_sequence failed: {e:#}"));
        }
        self.c.resets += 1;
        self.used_seq = None;
        self.last_qpos = None;
    }

    /// One tick at `now_ns` (CLOCK_MONOTONIC): `Some` = publish.
    pub fn tick(&mut self, now_ns: i64) -> Option<TickResult> {
        self.c.ticks += 1;
        let Some(f) = self.latest.clone() else {
            self.c.idle_ticks += 1;
            return None;
        };
        if !f.tracking_valid
            || !self
                .cfg
                .accept_coordinate_spaces
                .contains(&f.coordinate_space)
        {
            self.c.invalid_ticks += 1;
            self.deactivate(if f.tracking_valid {
                "coordinate_space"
            } else {
                "tracking_invalid"
            });
            return None;
        }
        let age_ns = self.source_age_ns(now_ns);
        if age_ns as f64 > self.cfg.stale_timeout_s * 1e9 {
            self.c.stale_ticks += 1;
            self.deactivate("stale");
            return None;
        }
        if !self.active {
            self.reset();
            self.active = true;
            self.state = "active";
            self.space = Some(f.coordinate_space);
            self.c.activations += 1;
            (self.log)(&format!(
                "[retarget] output active (frame_seq {}, coordinate_space {}, age {:.1} ms)",
                f.frame_seq,
                f.coordinate_space,
                age_ns as f64 / 1e6
            ));
        } else if Some(f.coordinate_space) != self.space {
            (self.log)(&format!(
                "[retarget] coordinate space {:?} -> {}",
                self.space, f.coordinate_space
            ));
            self.space = Some(f.coordinate_space);
            if self.cfg.reset_on_coordinate_space_change {
                self.reset();
            }
        }
        let interp = if self.cfg.interp_delay_ms > 0.0 {
            let t = now_ns - (self.cfg.interp_delay_ms * 1e6) as i64;
            self.clock.sample_at(t)
        } else {
            None
        };
        if interp.is_some() {
            self.c.interpolated += 1;
        }
        let (body, src_seq) = interp.unwrap_or((f.body_poses, f.frame_seq));
        let new = interp.is_some() || Some(f.frame_seq) != self.used_seq;
        if !new {
            self.c.repeats += 1;
        }
        let rerun = new || self.cfg.rerun_on_repeat || self.last_qpos.is_none();
        let t0 = Instant::now();
        let q: Vec<f64> = if rerun {
            match self.retargeter.retarget(&body) {
                Ok(q) => {
                    self.c.retarget_calls += 1;
                    q
                }
                Err(e) => {
                    self.c.retarget_errors += 1;
                    self.rl
                        .log(&self.log, "ik", &format!("retarget failed: {e:#}"));
                    return None;
                }
            }
        } else {
            self.last_qpos.expect("checked").to_vec()
        };
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if rerun {
            if self.latency_ms.len() == LATENCY_KEEP {
                self.latency_ms.pop_front();
            }
            self.latency_ms.push_back(ms);
        }
        if q.len() != QPOS_DIM || q.iter().any(|v| !v.is_finite()) {
            self.c.nonfinite += 1;
            self.rl.log(
                &self.log,
                "nan",
                &format!(
                    "non-finite / malformed qpos [{}]: dropped, sequence reset",
                    q.len()
                ),
            );
            self.reset();
            return None;
        }
        let mut qpos = [0.0; QPOS_DIM];
        qpos.copy_from_slice(&q);
        let norm = qpos[3..7].iter().map(|v| v * v).sum::<f64>().sqrt();
        if (norm - 1.0).abs() > QUAT_NORM_TOL {
            self.c.quat_bad += 1;
            self.rl.log(
                &self.log,
                "quat",
                &format!("root quaternion norm {norm:.3}: dropped"),
            );
            return None;
        }
        qpos[3..7].iter_mut().for_each(|v| *v /= norm);
        let s = &self.cfg.sanity;
        if !(s.root_z_min..=s.root_z_max).contains(&qpos[2]) {
            self.c.root_z_out += 1;
            let msg = format!(
                "root height {:.3} m outside [{}, {}]",
                qpos[2], s.root_z_min, s.root_z_max
            );
            self.rl.log(&self.log, "rootz", &msg);
        }
        if let Some((lo, hi)) = &self.limits {
            let tol = s.joint_limit_tol;
            if qpos[7..]
                .iter()
                .zip(lo.iter().zip(hi))
                .any(|(q, (l, h))| *q < l - tol || *q > h + tol)
            {
                self.c.limit_out += 1;
            }
        }
        self.used_seq = Some(f.frame_seq);
        self.last_qpos = Some(qpos);
        Some(TickResult {
            qpos,
            retarget_ms: ms,
            source_frame_seq: src_seq,
            source_age_ms: age_ns as f64 / 1e6,
            rerun,
        })
    }

    /// `{n, mean, p50, p99, max}` of the IK latency (ms); empty when no call yet.
    pub fn latency_stats(&self) -> serde_json::Value {
        let v: Vec<f64> = self.latency_ms.iter().copied().collect();
        if v.is_empty() {
            return serde_json::json!({});
        }
        serde_json::json!({
            "n": v.len(),
            "mean": v.iter().sum::<f64>() / v.len() as f64,
            "p50": crate::util::percentile(&v, 50.0),
            "p99": crate::util::percentile(&v, 99.0),
            "max": v.iter().copied().fold(f64::MIN, f64::max),
        })
    }
}
