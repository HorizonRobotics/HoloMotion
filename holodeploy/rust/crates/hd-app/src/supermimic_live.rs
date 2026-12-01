//! Live SuperMimic canonical references, optionally supervised by Operator XR.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use hd_core::config::ValueExt;
use hd_core::math::{
    gravity_in_body, heading_quat, quat_conj, quat_mul, quat_normalize, quat_rotate_inverse,
    quat_to_tan_norm, slerp, yaw_from_quat,
};
use hd_core::{
    events, Array2, CommandFrame, CommandSource, RobotSpec, RobotState, SourceOutput, SourceRole,
    Telemetry,
};
use hd_io::holomotion_ref::{
    RefReceiver, RxStats, SocketMode, StreamConfig, DEFAULT_ENDPOINT, DEFAULT_TOPIC, NUM_JOINTS,
    QPOS_DIM, QUAT_NORM_TOL, STALE_EXTRA,
};
use serde_yaml::Value;

pub const REFERENCE_KEY: &str = "supermimic_reference_v1";
pub const REFERENCE_DIM: usize = 1334;
pub const GOAL_DIM: usize = 730;
pub const TEMPLATE_DIM: usize = 604;
pub const GOAL_FRAME_DIM: usize = 73;
pub const GOAL_FRAMES: usize = 10;
pub const GOAL_STRIDE: usize = 2;
pub const MAX_FUTURE_OFFSET: usize = 19;
pub const CURRENT_INDEX: usize = 1;
pub const RING_FRAMES: usize = MAX_FUTURE_OFFSET + 3;
const DT: f64 = 0.02;
const ROOT_DIM: usize = 7;
type Pose = [f64; QPOS_DIM];
const XR_RECOVERY_WINDOW: Duration = Duration::from_secs(1);
const XR_RESUME_BLEND: Duration = Duration::from_millis(300);

struct XrReferenceHold {
    pose: Pose,
    started: Instant,
    resume_started: Option<Instant>,
}

fn blend_pose(from: &Pose, target: &Pose, weight: f64) -> Pose {
    let mut pose = std::array::from_fn(|i| from[i] + (target[i] - from[i]) * weight);
    pose[3..7].copy_from_slice(&slerp(orientation(from), orientation(target), weight));
    pose
}

fn orientation(pose: &Pose) -> [f64; 4] {
    pose[3..7].try_into().unwrap()
}

fn angular_velocity(first: [f64; 4], last: [f64; 4]) -> [f64; 3] {
    let mut delta = quat_normalize(quat_mul(last, quat_conj(first)));
    if delta[0] < 0.0 {
        delta = delta.map(|value| -value);
    }
    let magnitude = delta[1..]
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let scale = if magnitude > 1e-9 {
        2.0 * magnitude.atan2(delta[0]) / magnitude
    } else {
        2.0
    } / (2.0 * DT);
    [delta[1] * scale, delta[2] * scale, delta[3] * scale]
}

#[derive(Clone, Debug)]
struct SuperMimicRing {
    slots: [Pose; RING_FRAMES],
    write: usize,
    seen: usize,
}

impl SuperMimicRing {
    fn new() -> Self {
        Self {
            slots: [[0.0; QPOS_DIM]; RING_FRAMES],
            write: 0,
            seen: 0,
        }
    }
    fn ready(&self) -> bool {
        self.seen == RING_FRAMES
    }
    fn clear(&mut self) {
        self.write = 0;
        self.seen = 0;
    }
    fn push(&mut self, values: &[f64]) -> Result<()> {
        ensure!(
            values.len() == QPOS_DIM && values.iter().all(|value| value.is_finite()),
            "invalid SuperMimic qpos"
        );
        let mut pose: Pose = values.try_into().unwrap();
        let quaternion = orientation(&pose);
        let norm = quaternion
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        ensure!(
            (norm - 1.0).abs() <= QUAT_NORM_TOL,
            "invalid SuperMimic quaternion"
        );
        pose[3..7].copy_from_slice(&quat_normalize(quaternion));
        self.slots[self.write] = pose;
        self.write = (self.write + 1) % RING_FRAMES;
        self.seen = (self.seen + 1).min(RING_FRAMES);
        Ok(())
    }
    fn row(&self, index: usize) -> &Pose {
        &self.slots[(self.write + index) % RING_FRAMES]
    }
    fn local_velocity(&self, index: usize) -> ([f64; 3], [f64; 3]) {
        let previous = self.row(index - 1);
        let next = self.row(index + 1);
        let rotation = orientation(self.row(index));
        let linear = std::array::from_fn(|axis| (next[axis] - previous[axis]) / (2.0 * DT));
        let angular = angular_velocity(orientation(previous), orientation(next));
        (
            quat_rotate_inverse(rotation, linear),
            quat_rotate_inverse(rotation, angular),
        )
    }
    fn features(&self) -> Vec<f64> {
        assert!(self.ready());
        let mut features = vec![0.0; REFERENCE_DIM];
        let (goal, template) = features.split_at_mut(GOAL_DIM);
        let current = self.row(CURRENT_INDEX);
        let current_rotation = orientation(current);
        let heading = heading_quat(current_rotation);
        let current_yaw = yaw_from_quat(current_rotation);
        let (linear, angular) = self.local_velocity(CURRENT_INDEX);
        template[..3].copy_from_slice(&gravity_in_body(current_rotation));
        template[3..6].copy_from_slice(&linear);
        template[6..9].copy_from_slice(&angular);
        template[9..38].copy_from_slice(&current[ROOT_DIM..]);
        template[38] = current[2];
        template[39] = current_yaw.sin();
        template[40] = current_yaw.cos();
        template[43] = -1.0;
        for future in 0..GOAL_FRAMES {
            let index = CURRENT_INDEX + 1 + future * GOAL_STRIDE;
            let pose = self.row(index);
            let rotation = orientation(pose);
            let (linear, angular) = self.local_velocity(index);
            let displacement = std::array::from_fn(|axis| pose[axis] - current[axis]);
            let goal_frame = &mut goal[future * GOAL_FRAME_DIM..(future + 1) * GOAL_FRAME_DIM];
            goal_frame[..3].copy_from_slice(&quat_rotate_inverse(heading, displacement));
            goal_frame[3..9]
                .copy_from_slice(&quat_to_tan_norm(quat_mul(quat_conj(heading), rotation)));
            goal_frame[9..12].copy_from_slice(&linear);
            goal_frame[12..15].copy_from_slice(&angular);
            goal_frame[15..44].copy_from_slice(&pose[ROOT_DIM..]);
            for joint in 0..NUM_JOINTS {
                goal_frame[44 + joint] = (self.row(index + 1)[ROOT_DIM + joint]
                    - self.row(index - 1)[ROOT_DIM + joint])
                    / (2.0 * DT)
                    * 0.1;
            }
            template[134 + future * NUM_JOINTS..134 + (future + 1) * NUM_JOINTS]
                .copy_from_slice(&pose[ROOT_DIM..]);
            template[424 + future] = pose[2];
            template[434 + future * 3..437 + future * 3]
                .copy_from_slice(&gravity_in_body(rotation));
            template[464 + future * 3..467 + future * 3].copy_from_slice(&linear);
            template[494 + future * 3..497 + future * 3].copy_from_slice(&angular);
            let yaw_delta = yaw_from_quat(rotation) - current_yaw;
            template[524 + future * 2] = yaw_delta.sin();
            template[525 + future * 2] = yaw_delta.cos();
            template[544 + future * 6..550 + future * 6]
                .copy_from_slice(&quat_to_tan_norm(rotation));
        }
        features
    }
}

pub struct SuperMimicLiveConfig {
    pub endpoint: String,
    pub mode: SocketMode,
    pub topic: String,
    pub stream: StreamConfig,
    pub rcvhwm: i32,
    release_reference_only: bool,
}

impl SuperMimicLiveConfig {
    pub fn from_value(name: &str, cfg: &Value) -> Result<Self> {
        ensure!(
            cfg.str_or("role", "human") == "human",
            "source {name}: requires role=human"
        );
        ensure!(
            cfg.f64_or("fps", 50.0) == 50.0,
            "source {name}: SuperMimic requires 50 Hz"
        );
        ensure!(
            cfg.f64_or("blend_in_s", 0.0) == 0.0,
            "source {name}: window-only blending is not supported for SuperMimic features"
        );
        let stale = cfg.f64_or("stale_after_s", 0.6);
        ensure!(
            stale.is_finite() && stale > 0.0 && stale <= 0.6,
            "source {name}: stale_after_s must be in (0, 0.6]"
        );
        let gap = cfg.i64_or("max_gap_fill", 5);
        ensure!(
            (0..=50).contains(&gap),
            "source {name}: max_gap_fill must be in 0..=50"
        );
        let topic = cfg.str_or("topic", DEFAULT_TOPIC).to_string();
        ensure!(!topic.is_empty(), "source {name}: empty topic");
        let endpoint = cfg.str_or("endpoint", DEFAULT_ENDPOINT).to_string();
        let mode = SocketMode::parse(cfg.str_or("mode", "connect"))?;
        let release_reference_only = match cfg.str_or("reference_layout", "all") {
            "all" => false,
            "holomotion_1_5" => true,
            layout => anyhow::bail!("source {name}: unknown reference layout {layout}"),
        };
        if let Some(operator) = cfg.at("operator").filter(|value| !value.is_null()) {
            ensure!(
                operator.str_or("kind", "") == "operator_xr"
                    && operator.str_or("mode", "") == "holomotion"
                    && !operator.bool_or("events_only", false),
                "source {name}: operator must be an unwrapped operator_xr in holomotion mode"
            );
            ensure!(cfg.str_or("mode", "connect") == "connect"
                && operator.str_or("holomotion.reference_mode", "connect") == "connect"
                && operator.str_or("holomotion.reference_endpoint", DEFAULT_ENDPOINT) == endpoint
                && operator.str_or("holomotion.reference_topic", DEFAULT_TOPIC) == topic
                && operator.f64_or("holomotion.fps", 50.0) == 50.0,
                "source {name}: XR supervisor and SuperMimic must subscribe to the same 50 Hz stream");
            ensure!(operator.bool_or("teleop_stream.enabled", true)
                && operator.f64_or("holomotion.blend_in_s", 1.0) == 0.0,
                "source {name}: XR requires the skeleton stream and no independent reference blending");
        }
        Ok(Self {
            endpoint,
            mode,
            topic,
            stream: StreamConfig {
                stale_after: Duration::from_secs_f64(stale),
                max_gap_fill: gap as u64,
                fps: 50.0,
            },
            rcvhwm: cfg.i64_or("rcvhwm", 1000).clamp(1, 100_000) as i32,
            release_reference_only,
        })
    }
}

pub struct SuperMimicLiveSource {
    name: String,
    cfg: SuperMimicLiveConfig,
    ring: SuperMimicRing,
    last_index: Option<i64>,
    last_qpos: Vec<f64>,
    last_new: Option<Instant>,
    ctx: zmq::Context,
    receiver: Option<RefReceiver>,
    stats: Arc<RxStats>,
    fsm: String,
    operator: Option<Box<dyn CommandSource>>,
    operator_ready: bool,
    fault_latched: bool,
    interrupted: bool,
    last_stamp: i64,
    last_sent_pose: Option<Pose>,
    xr_hold: Option<XrReferenceHold>,
}

impl SuperMimicLiveSource {
    pub fn new(name: &str, cfg: SuperMimicLiveConfig) -> Self {
        Self {
            name: name.into(),
            cfg,
            ring: SuperMimicRing::new(),
            last_index: None,
            last_qpos: Vec::new(),
            last_new: None,
            ctx: zmq::Context::new(),
            receiver: None,
            stats: Arc::new(RxStats::default()),
            fsm: "PASSIVE".into(),
            operator: None,
            operator_ready: true,
            fault_latched: false,
            interrupted: false,
            last_stamp: 0,
            last_sent_pose: None,
            xr_hold: None,
        }
    }
    pub fn from_value(name: &str, cfg: &Value) -> Result<Self> {
        let mut source = Self::new(name, SuperMimicLiveConfig::from_value(name, cfg)?);
        if let Some(operator) = cfg.at("operator").filter(|value| !value.is_null()) {
            source.operator =
                Some(hd_io::create_source(name, operator).context("SuperMimic XR supervisor")?);
            source.operator_ready = false;
        }
        Ok(source)
    }
    fn clear(&mut self) {
        self.ring.clear();
        self.last_index = None;
        self.last_qpos.clear();
        self.last_new = None;
    }
    fn ingest(&mut self, qpos: &[f64], index: Option<i64>, at: Instant) -> Result<()> {
        let after_stale = self
            .last_new
            .is_some_and(|last| at.saturating_duration_since(last) > self.cfg.stream.stale_after);
        let mut reset = after_stale;
        let mut fill = 0;
        match (self.last_index, index) {
            (Some(last), Some(next)) if last == next => return Ok(()),
            (Some(last), Some(next)) if next < last => reset = true,
            (Some(last), Some(next)) => {
                let lost = (next as i128 - last as i128 - 1) as u64;
                if lost > self.cfg.stream.max_gap_fill {
                    reset = true;
                } else if !after_stale {
                    fill = lost;
                }
            }
            _ => {}
        }
        if reset {
            self.clear();
            if self.fsm == "ACTIVE" {
                self.interrupted = true;
            }
        }
        for _ in 0..fill {
            self.ring.push(&self.last_qpos)?;
        }
        self.ring.push(qpos)?;
        self.last_qpos = qpos.to_vec();
        self.last_index = index;
        self.last_new = Some(at);
        Ok(())
    }
    fn is_stale(&self, now: Instant) -> bool {
        self.last_new
            .is_none_or(|last| now.saturating_duration_since(last) > self.cfg.stream.stale_after)
    }
    fn xr_reference_hold(
        &mut self,
        now: Instant,
        fresh: bool,
        output: &mut SourceOutput,
    ) -> Option<(Pose, f64)> {
        let protective_event = output.events.iter().any(|event| {
            matches!(event.as_str(), events::STAND | events::HOLD | events::DAMP | events::ESTOP | events::ZERO_TORQUE)
        });
        if !self.cfg.release_reference_only || self.fsm != "ACTIVE" || self.fault_latched
            || self.interrupted || protective_event
        {
            self.xr_hold = None;
            return None;
        }

        let frame_timeout = matches!(output.telemetry.get("xr_frame_timeout"), Some(Telemetry::I64(1)));
        let tracking_valid = matches!(output.telemetry.get("xr_tracking_valid"), Some(Telemetry::I64(1)));
        if !fresh && frame_timeout && self.xr_hold.is_none() {
            self.xr_hold = self.last_sent_pose.map(|pose| XrReferenceHold {
                pose,
                started: now,
                resume_started: None,
            });
            if self.xr_hold.is_some() {
                output.notices.push("HoloMotion-1.5: holding the last reference after an XR frame timeout".into());
            }
        }

        let hold = self.xr_hold.as_mut()?;
        if !tracking_valid && !frame_timeout {
            self.xr_hold = None;
            return None;
        }
        if (!fresh || hold.resume_started.is_none())
            && now.saturating_duration_since(hold.started) >= XR_RECOVERY_WINDOW
        {
            self.xr_hold = None;
            self.interrupted = true;
            return None;
        }
        if !fresh {
            if hold.resume_started.take().is_some() {
                if let Some(pose) = self.last_sent_pose {
                    hold.pose = pose;
                }
            }
            return Some((hold.pose, 0.0));
        }
        let resume_started = *hold.resume_started.get_or_insert_with(|| {
            output.notices.push("HoloMotion-1.5: blending from the held reference back to live tracking".into());
            now
        });
        let progress = now.saturating_duration_since(resume_started).as_secs_f64()
            / XR_RESUME_BLEND.as_secs_f64();
        if progress >= 1.0 {
            self.xr_hold = None;
            return None;
        }
        let smooth = progress * progress * (3.0 - 2.0 * progress);
        Some((hold.pose, smooth))
    }

    fn output(&mut self, now: Instant, now_ns: i64, mut output: SourceOutput) -> SourceOutput {
        let ready = self.ring.ready();
        let stale = self.is_stale(now) || !self.operator_ready || self.interrupted;
        let was_recovering = self.xr_hold.as_ref().is_some_and(|hold| hold.resume_started.is_some());
        let hold = self.xr_reference_hold(now, ready && !stale && !self.fault_latched, &mut output);
        let fresh = ready && !stale && !self.interrupted && !self.fault_latched;
        if self.fsm == "ACTIVE" && !fresh && hold.is_none() && !self.fault_latched {
            self.fault_latched = true;
            output.events.push(events::HOLD.into());
            output.notices.push("SuperMimic reference/tracking lost: requesting HOLD; explicit reactivation required".into());
            if std::env::var_os("HOLODEPLOY_XR_DIAGNOSTICS").is_some_and(|v| v == "1") {
                let xr_timeout = matches!(output.telemetry.get("xr_frame_timeout"), Some(Telemetry::I64(1)));
                let xr_valid = matches!(output.telemetry.get("xr_tracking_valid"), Some(Telemetry::I64(1)));
                output.notices.push(format!(
                    "XR HOLD diagnostics ref_index={:?} ring_ready={ready} operator_ready={} xr_timeout={xr_timeout} tracking_valid={xr_valid} interrupted={} was_recovering={was_recovering}",
                    self.last_index, self.operator_ready, self.interrupted,
                ));
            }
        }
        let mut frame = CommandFrame {
            stamp_ns: self.last_stamp,
            source: self.name.clone(),
            ..Default::default()
        };
        if fresh || hold.is_some() {
            let protective = output.events.iter().any(|event| matches!(event.as_str(),
                events::HOLD | events::DAMP | events::ESTOP | events::ZERO_TORQUE));
            frame.velocity = output.frame.as_ref().and_then(|operator| operator.velocity)
                .filter(|velocity| hold.is_none() && !protective && velocity.iter().all(|value| value.is_finite()));
            self.last_stamp = now_ns;
            frame.stamp_ns = now_ns;
            let pose_at = |offset| match (hold, fresh) {
                (Some((from, weight)), true) => blend_pose(&from, self.ring.row(CURRENT_INDEX + offset), weight),
                (Some((from, _)), false) => from,
                (None, _) => *self.ring.row(CURRENT_INDEX + offset),
            };
            let current = pose_at(0);
            self.last_sent_pose = Some(current);
            frame.joint_reference = Some(Array2::new(1, NUM_JOINTS, current[ROOT_DIM..].to_vec()));
            frame.root_reference = Some(Array2::new(1, ROOT_DIM, current[..ROOT_DIM].to_vec()));
            frame.reference_dt = DT;
            if !self.cfg.release_reference_only {
                frame.extras.insert(REFERENCE_KEY.into(), self.ring.features());
            }
            for (stride, key) in hd_core::heft_reference::LAYOUTS {
                if self.cfg.release_reference_only && key != hd_core::heft_reference::RELEASE_KEY {
                    continue;
                }
                let future = std::array::from_fn(|i| pose_at(hd_core::heft_reference::frame_offset(i, stride)));
                frame.extras.insert(
                    key.into(),
                    hd_core::heft_reference::pack(&current, &future),
                );
            }
        } else {
            frame.extras.insert(STALE_EXTRA.into(), vec![1.0]);
            self.last_sent_pose = None;
        }
        if !fresh || hold.is_some() {
            output
                .events
                .retain(|event| event != events::ACTIVATE && event != events::EPISODE_START);
        }
        output.frame = Some(frame);
        output.active = fresh || hold.is_some();
        output.engaged = false;
        let age = self.last_new.map_or(-1.0, |last| {
            now.saturating_duration_since(last).as_secs_f64()
        });
        output.telemetry.extend(BTreeMap::from([
            ("ready".into(), Telemetry::I64(ready as i64)),
            ("xr_reference_held".into(), Telemetry::I64((hold.is_some() && !fresh) as i64)),
            ("xr_reference_blending".into(), Telemetry::I64((hold.is_some() && fresh) as i64)),
            ("stale".into(), Telemetry::I64(stale as i64)),
            (
                "fault_latched".into(),
                Telemetry::I64(self.fault_latched as i64),
            ),
            (
                "frame_index".into(),
                Telemetry::I64(self.last_index.unwrap_or(-1)),
            ),
            ("age_s".into(), Telemetry::F64(age)),
            (
                "reference_delay_s".into(),
                Telemetry::F64((RING_FRAMES - 1 - CURRENT_INDEX) as f64 * DT),
            ),
            (
                "rx".into(),
                Telemetry::I64(self.stats.rx.load(Ordering::Relaxed) as i64),
            ),
            (
                "bad".into(),
                Telemetry::I64(self.stats.bad.load(Ordering::Relaxed) as i64),
            ),
            (
                "overflow".into(),
                Telemetry::I64(self.stats.overflow.load(Ordering::Relaxed) as i64),
            ),
        ]));
        output.info.insert(
            "supermimic_live".into(),
            if hold.is_some() {
                if fresh { "resuming from held XR reference".into() }
                else { "holding last XR reference".into() }
            } else if fresh {
                "live".into()
            } else if self.fault_latched {
                "lost reference: waiting for HOLD and explicit reactivation".into()
            } else {
                format!(
                    "not ready: window {}/{RING_FRAMES}, stale={stale}",
                    self.ring.seen
                )
            },
        );
        output
    }
}

impl CommandSource for SuperMimicLiveSource {
    fn name(&self) -> &str {
        &self.name
    }
    fn role(&self) -> SourceRole {
        SourceRole::Human
    }
    fn validate_robot(&self, robot: &RobotSpec) -> Result<()> {
        ensure!(
            robot.num_joints() == NUM_JOINTS,
            "SuperMimic requires 29 joints"
        );
        if let Some(operator) = &self.operator {
            operator.validate_robot(robot)?;
        }
        Ok(())
    }
    fn activation_ready(&self) -> std::result::Result<(), String> {
        if self.fault_latched
            || self.xr_hold.is_some()
            || self.interrupted
            || !self.ring.ready()
            || self.is_stale(Instant::now())
            || !self.operator_ready
        {
            return Err("SuperMimic requires a fresh 22-frame reference and explicit recovery after a fault".into());
        }
        if let Some(operator) = &self.operator {
            operator.activation_ready()?;
        }
        Ok(())
    }
    fn start(&mut self) -> Result<()> {
        if self.receiver.is_some() {
            return Ok(());
        }
        self.clear();
        self.fault_latched = false;
        self.interrupted = false;
        self.operator_ready = self.operator.is_none();
        self.receiver = Some(RefReceiver::start(
            &self.name,
            &self.ctx,
            &self.cfg.endpoint,
            self.cfg.mode,
            &self.cfg.topic,
            self.cfg.rcvhwm,
            self.stats.clone(),
        )?);
        if let Some(operator) = &mut self.operator {
            if let Err(error) = operator.start() {
                self.stop();
                return Err(error);
            }
        }
        Ok(())
    }
    fn stop(&mut self) {
        if let Some(operator) = &mut self.operator {
            operator.stop();
        }
        if let Some(mut receiver) = self.receiver.take() {
            receiver.stop();
        }
        self.clear();
        self.operator_ready = self.operator.is_none();
    }
    fn notify_fsm(&mut self, mode: &str) {
        self.fsm = mode.into();
        if mode != "ACTIVE" {
            self.fault_latched = false;
            self.interrupted = false;
            self.last_sent_pose = None;
            self.xr_hold = None;
        }
        if let Some(operator) = &mut self.operator {
            operator.notify_fsm(mode);
        }
    }
    fn notify_refused(&mut self, reason: &str) {
        if let Some(operator) = &mut self.operator {
            operator.notify_refused(reason);
        }
    }
    fn publish_feedback(&mut self, feedback: &BTreeMap<String, Vec<f64>>) {
        if let Some(operator) = &mut self.operator {
            operator.publish_feedback(feedback);
        }
    }
    fn poll(&mut self, state: Option<&RobotState>, now_ns: i64) -> SourceOutput {
        let mut output = SourceOutput::default();
        if let Some(operator) = &mut self.operator {
            output = operator.poll(state, now_ns);
            self.operator_ready = operator.activation_ready().is_ok()
                && output.frame.as_ref().is_some_and(|frame| {
                    !frame
                        .extras
                        .get(STALE_EXTRA)
                        .is_some_and(|values| values.first().is_some_and(|value| *value != 0.0))
                });
        }
        if !self.operator_ready {
            self.clear();
        }
        let mut incoming = Vec::new();
        if let Some(receiver) = &self.receiver {
            while let Some(packet) = receiver.try_recv() {
                incoming.push(packet);
            }
        }
        if self.operator_ready {
            for (packet, received) in incoming {
                if let Err(error) = self.ingest(&packet.qpos, packet.frame_index, received) {
                    self.clear();
                    output
                        .notices
                        .push(format!("SuperMimic rejected reference: {error}"));
                    break;
                }
            }
        }
        self.output(Instant::now(), now_ns, output)
    }
}

impl Drop for SuperMimicLiveSource {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
#[path = "supermimic_live_tests.rs"]
mod tests;
