//! Transport-free Operator state machine: tests drive snapshots and clocks directly.
use std::collections::{BTreeMap, BTreeSet};
use anyhow::{ensure, Result};
use hd_core::{events, CommandFrame, FrameMode, HandCommand, Pose, RobotState, SourceOutput, Telemetry};
use operator_xr::{FrameSnapshot, SessionStats, XrStateFrame};
use super::holo::{raw_skeleton, HoloState};
use super::controls::{Buttons, Gesture, OperatorControls};
use super::mapping::{body_targets, checked_pose, Calibration, G1Kinematics};
use super::{OperatorConfig, ReceivedInput};
use operator_xr::xr_state::ControllerPair;
use crate::joystick::LocomotionMapper;

/// `mode: buttons` input_status while the controller inputs are valid.
pub(super) const BUTTONS_READY: &str = "Operator buttons ready";

#[derive(Clone, Copy)]
pub(super) struct OperatorTick<'a> {
    pub snapshot: Option<&'a FrameSnapshot>,
    pub stats: &'a SessionStats,
    pub inputs: &'a [ReceivedInput],
    pub age_s: f64,
    pub invalidation: Option<&'a str>,
    pub ingress_loss: u64,
    pub state: Option<&'a RobotState>,
    pub now_ns: i64,
    pub now: f64,
}

#[derive(Default)]
struct SampleClock { stamp: u64, advanced_at: f64 }
impl SampleClock {
    fn check(&mut self, stamp: u64, now: f64, timeout: f64) -> Result<()> {
        ensure!(stamp > 0, "missing sub-sample timestamp");
        ensure!(self.stamp == 0 || stamp >= self.stamp, "sub-sample clock went backwards");
        if stamp != self.stamp { self.stamp = stamp; self.advanced_at = now; }
        ensure!(now - self.advanced_at < timeout, "sub-sample tracking frozen");
        Ok(())
    }
}

pub(super) struct OperatorState {
    pub cfg: OperatorConfig,
    pub fk: G1Kinematics,
    name: String,
    fsm: String,
    epoch: Option<(u64, u64)>,
    clocks: Vec<SampleClock>,
    calibration: Option<Calibration>,
    vr: bool,
    buttons: BTreeSet<String>,
    abxy: bool,
    controls_armed: bool,
    headset_controls: OperatorControls,
    input_clocks: [SampleClock; 2],
    blocked: String,
    mapper: LocomotionMapper,
    last_loss: u64,
    last_baseline_overflows: u64,
    pending_inputs: Vec<ReceivedInput>,
    pub sequence: u64,
    last_reason: String,
    /// `mode: holomotion` state (None = SONIC mode)
    pub holo: Option<HoloState>,
}

impl OperatorState {
    pub fn new(name: &str, cfg: OperatorConfig) -> Result<Self> {
        let mapper = LocomotionMapper::from_value(Some(&cfg.mapper), LocomotionMapper::default());
        ensure!([mapper.dt, mapper.max_speed, mapper.max_lateral_speed, mapper.yaw_rate, mapper.deadzone].iter().all(|v| v.is_finite())
                && mapper.dt > 0.0 && mapper.max_speed >= 0.0 && mapper.max_lateral_speed >= 0.0 && mapper.yaw_rate >= 0.0
                && (0.0..1.0).contains(&mapper.deadzone), "invalid locomotion mapper");
        let cfg_mode_holo = cfg.mode == "holomotion";
        let holo_cfg = cfg.holomotion.clone();
        Ok(Self {
            cfg, fk: G1Kinematics::load()?, name: name.into(), fsm: "PASSIVE".into(),
            epoch: None, clocks: (0..7).map(|_| SampleClock::default()).collect(),
            calibration: None, vr: false, buttons: BTreeSet::new(), abxy: false, controls_armed: false,
            headset_controls: OperatorControls::default(),
            input_clocks: std::array::from_fn(|_| SampleClock::default()),
            blocked: "Operator is not calibrated".into(), mapper, last_loss: 0,
            last_baseline_overflows: 0, pending_inputs: Vec::new(),
            sequence: 0, last_reason: String::new(),
            holo: (cfg_mode_holo).then(|| HoloState::new(holo_cfg)),
        })
    }

    pub fn notify_fsm(&mut self, mode: &str) {
        self.fsm = mode.into();
        if ["DAMPING", "ESTOP", "PASSIVE"].contains(&mode) { self.disarm(); }
        if mode == "ACTIVE" { self.mapper.reset(); }
        if let Some(h) = self.holo.as_mut() { let _ = h.supervise(false, true, 0.0, "", &mut Vec::new()); }
    }
    /// Robot FSM mode last notified.
    pub fn fsm(&self) -> &str { &self.fsm }
    pub fn ready(&self) -> std::result::Result<(), String> {
        // buttons: no motion command, so no activation gate -- a lost headset never blocks the
        // remote's activation (the headset's own STANDUP / ACTIVATE still need valid inputs)
        if self.buttons() || self.blocked.is_empty() { Ok(()) } else { Err(self.blocked.clone()) }
    }
    /// `mode: buttons`: controller buttons only (no frame).
    pub fn buttons(&self) -> bool { self.cfg.mode == "buttons" }
    fn disarm(&mut self) {
        self.calibration = None; self.vr = false; self.mapper.reset();
        self.pending_inputs.clear();
        // Protective transitions also invalidate held controls. Re-arm only
        // after a known neutral sample, then require a new HOLD calibration.
        self.buttons.clear(); self.abxy = false; self.controls_armed = false;
        self.headset_controls.reset();
        self.blocked = "Operator requires explicit calibration".into();
    }
    fn invalidate(&mut self, reason: String, events: &mut Vec<String>) {
        if self.fsm == "ACTIVE" && self.calibration.is_some() { events.push(events::DAMP.into()); }
        self.disarm();
        self.blocked = reason;
    }

    fn tracking(&mut self, frame: &XrStateFrame, now: f64) -> Result<[Pose; 3]> {
        let raw = body_targets(frame, &self.cfg.coordinate_space)?;
        let body = frame.body.as_ref().unwrap();
        let mut stamps = vec![body.sample_timestamp_ns];
        for i in [0, 22, 23, 12] {
            stamps.push(body.joints.iter().find(|j| j.joint == i).unwrap().pose.sample_timestamp_ns);
        }
        for c in [&frame.controllers.left, &frame.controllers.right] {
            let c = c.as_ref().ok_or_else(|| anyhow::anyhow!("controller missing"))?;
            checked_pose(&c.pose)?;
            ensure!(c.input.values.values().all(|v| v.is_finite()), "invalid controller input");
            stamps.push(c.input.sample_timestamp_ns);
        }
        for (clock, stamp) in self.clocks.iter_mut().zip(stamps) {
            clock.check(stamp, now, self.cfg.timeout_s)?;
        }
        Ok(raw)
    }

    fn controls(&mut self, tick: &OperatorTick<'_>, raw: Option<[Pose; 3]>,
                events: &mut Vec<String>, notices: &mut Vec<String>) -> Result<()> {
        let snapshot = tick.snapshot.unwrap();
        let levels = input_levels(&snapshot.frame.controllers, snapshot.input_present)?;
        if !self.controls_armed {
            // Missing/empty objects or keys are unknown, never a neutral sample.
            if levels.is_empty() { self.controls_armed = true; self.headset_controls.reset(); }
            self.pending_inputs.clear();
            return Ok(());
        }
        let mut queued = std::mem::take(&mut self.pending_inputs);
        ensure!(queued.len() + tick.inputs.len() <= 768, "Operator input assembly overflow");
        queued.extend_from_slice(tick.inputs);
        let mut index = 0;
        while index < queued.len() {
            let first = &queued[index].event;
            ensure!((first.generation, first.connection_generation) == self.epoch.unwrap()
                && first.receive_sequence <= snapshot.receive_sequence, "old Operator input session");
            let count = first.event_count;
            ensure!((1..=256).contains(&count) && first.context.is_some(), "legacy/incomplete Operator input metadata");
            let start = index;
            while index < queued.len() && queued[index].event.receive_sequence == first.receive_sequence {
                let q = &queued[index];
                let e = &q.event;
                let age = q.age(tick.now);
                ensure!(age.is_finite() && age >= 0.0 && age < self.cfg.timeout_s, "Operator input events stale");
                ensure!(e.generation == first.generation && e.connection_generation == first.connection_generation
                    && e.event_count == count && e.event_index < count && e.frame_id == first.frame_id
                    && e.received_timestamp_ns == first.received_timestamp_ns
                    && e.context_input_present == first.context_input_present
                    && same_context(e.context.as_ref(), first.context.as_ref()),
                    "inconsistent Operator input group");
                ensure!(e.dropped_before <= tick.stats.input_events_dropped, "Operator input loss not yet observed");
                index += 1;
            }
            let group = &queued[start..index];
            let mut seen = [false; 256];
            for q in group {
                ensure!(!seen[q.event.event_index], "duplicate Operator input index");
                seen[q.event.event_index] = true;
            }
            if group.len() < count {
                ensure!(index == queued.len(), "incomplete Operator input group followed by another frame");
                self.pending_inputs.extend_from_slice(group);
                break; // bounded partial group; no business effect until complete
            }
            ensure!(group.len() == count && seen[..count].iter().all(|v| *v), "incomplete Operator input group");
            let context = first.context.as_ref().unwrap();
            self.buttons = input_levels(context, Some(first.context_input_present))?;
            for q in group {
                let e = &q.event;
                let c = match e.hand.as_str() {
                    "left" => context.left.as_ref(), "right" => context.right.as_ref(), _ => None,
                }.ok_or_else(|| anyhow::anyhow!("invalid Operator input hand"))?;
                ensure!(c.input.sample_timestamp_ns == e.timestamp_ns
                    && c.input.values.get(&e.action).is_some_and(|v| (*v >= 0.5) == e.pressed),
                    "Operator input edge/context mismatch");
            }
            if self.holo.is_some() || self.cfg.controls == "collection" {
                let at = tick.now - group[0].age(tick.now);
                let gestures = self.headset_controls.observe(buttons_of(&self.buttons), at);
                if self.control_gestures(gestures, tick, raw, events, notices) { return Ok(()); }
                continue;
            }
            let combo = ["left:ax_button", "left:by_button", "right:ax_button", "right:by_button"]
                .iter().all(|k| self.buttons.contains(*k));
            if combo && !self.abxy {
                if self.fsm == "ACTIVE" {
                    events.push(events::DAMP.into()); self.disarm();
                    return Ok(());
                } else if self.fsm == "HOLD" {
                    if let Some(raw) = raw {
                        let fk = self.fk.poses(&[0.0; 29])?;
                        self.calibration = Some(Calibration::capture(raw, fk, None));
                        self.vr = false; self.mapper.reset();
                    }
                    // holomotion: no zero-pose calibration; the runtime checks the
                    // source gates (ready()) and HoloMotion aligns yaw at activation.
                    events.push(events::ACTIVATE.into());
                }
            }
            self.abxy = combo;
            if combo { continue; }
            let smpl = self.buttons.contains("left:ax_button") && self.buttons.contains("right:ax_button")
                && !self.buttons.contains("left:by_button") && !self.buttons.contains("right:by_button");
            if smpl {
                if self.holo.is_none() { notices.push("SMPL mode is not supported by operator_xr".into()); }
                continue;
            }
            let grip = context.left.as_ref().unwrap().input.values.get("grip").copied().unwrap_or(0.0);
            for q in group {
                let e = &q.event;
                if !e.pressed { continue; }
                if e.hand == "left" && e.action == "primary_click" && self.calibration.is_some() && self.holo.is_none() {
                    if self.vr {
                        self.vr = false;
                    } else if let (Some(st), Some(raw)) = (tick.state, raw) {
                        let fk = self.fk.poses(&st.q)?;
                        self.calibration = Some(Calibration::capture(raw, fk, self.calibration.as_ref()));
                        self.vr = true;
                    }
                    events.push(events::REINIT_HEADING.into());
                }
                if e.hand == "right" && grip >= 0.5 {
                    match e.action.as_str() {
                        // holomotion: holodeploy-collect episode gestures (one gesture = one
                        // decision: start / stop + success, stop + discarded)
                        "ax_button" if self.holo.is_some() => events.push(events::COLLECT_TOGGLE_SUCCESS.into()),
                        "by_button" if self.holo.is_some() => events.push(events::COLLECT_DISCARD.into()),
                        "ax_button" => events.push(events::EPISODE_TOGGLE.into()),
                        "by_button" => events.push(events::EPISODE_DISCARD.into()),
                        _ => (),
                    }
                }
            }
        }
        if self.holo.is_some() || self.cfg.controls == "collection" {
            if self.pending_inputs.is_empty() {
                let gesture = self.headset_controls.advance(buttons_of(&levels), tick.now);
                self.control_gestures(gesture, tick, raw, events, notices);
            } else {
                self.headset_controls.pause();
            }
        }
        Ok(())
    }

    /// Shared button gestures, adapted to each policy's supported motion modes.
    /// Preparation and activation always use the existing guard/source gates.
    fn control_gestures(&mut self, gestures: impl IntoIterator<Item = Gesture>,
                     tick: &OperatorTick<'_>, raw: Option<[Pose; 3]>, events: &mut Vec<String>, notices: &mut Vec<String>) -> bool {
        for gesture in gestures {
            match gesture {
                Gesture::Estop => {
                    events.clear();
                    events.push(events::ESTOP.into());
                    notices.push("Operator dual-stick hold > 0.3 s: ESTOP".into());
                    self.disarm();
                    return true;
                }
                Gesture::CycleMode if self.buttons() => {
                    // buttons (replay, docs/teleop/holomotion_replay.md): stand up -> play, then in
                    // ACTIVE rewind -> play -> ... without leaving ACTIVE: `hold` would go through
                    // STANDUP (a position ramp without the policy's balance). The guard / controller
                    // gates of standup / activate still apply.
                    let event = match self.fsm.as_str() {
                        "PASSIVE" | "DAMPING" | "ESTOP" => Some(events::STANDUP),
                        "HOLD" => Some(events::ACTIVATE),
                        "ACTIVE" | "STAND" => Some(events::HEADSET_CYCLE),
                        _ => None,
                    };
                    if let Some(event) = event {
                        events.push(event.into());
                        notices.push(format!("Operator left-click release in {}: {event}", self.fsm));
                    }
                }
                Gesture::CycleMode => {
                    // KEEP: the click asks for teleop; checked against this tick's window
                    if self.fsm == "ACTIVE" {
                        if let Some(h) = self.holo.as_mut().filter(|h| h.keep) {
                            h.keep_exit = true;
                            notices.push("Operator left-click release in KEEP: teleop".into());
                            continue;
                        }
                    }
                    if self.holo.is_none() && ["HOLD", "ACTIVE"].contains(&self.fsm.as_str()) {
                        let Some(raw) = raw else { notices.push("mode ignored: body tracking not ready".into()); continue };
                        if self.fsm == "HOLD" {
                            let Ok(fk) = self.fk.poses(&[0.0; 29]) else { notices.push("mode ignored: invalid G1 FK".into()); continue };
                            self.calibration = Some(Calibration::capture(raw, fk, None));
                            self.vr = false;
                            self.mapper.reset();
                        } else if self.calibration.is_some() {
                            if self.vr { self.vr = false; }
                            else if let Some(state) = tick.state {
                                let Ok(fk) = self.fk.poses(&state.q) else { notices.push("mode ignored: invalid robot state".into()); continue };
                                self.calibration = Some(Calibration::capture(raw, fk, self.calibration.as_ref()));
                                self.vr = true;
                            } else { notices.push("mode ignored: robot state missing".into()); continue }
                            events.push(events::REINIT_HEADING.into());
                            notices.push(format!("Operator mode: {}", if self.vr { "VR 3-point" } else { "planner" }));
                            continue;
                        } else { notices.push("mode ignored: HOLD calibration required".into()); continue }
                    }
                    // Headset-only operation (user decision 2026-10-15): the left click also
                    // prepares the robot. STANDUP from PASSIVE/DAMPING/ESTOP re-arms the HAL and
                    // clears the guard latch exactly like the remote start; the guard's own
                    // standup gates (motor faults, lowstate, foreign lowcmd) still apply.
                    let event = match self.fsm.as_str() {
                        "PASSIVE" | "DAMPING" | "ESTOP" => Some(events::STANDUP),
                        // HoloMotion: HOLD -> stand on the controller's default pose (no tracking needed)
                        "HOLD" if self.holo.is_some() => Some(events::STAND),
                        "HOLD" => Some(events::ACTIVATE),
                        // runtime stand sub-mode (policy on its standing reference): -> teleop
                        "STAND" => Some(events::ACTIVATE),
                        // HoloMotion: once in teleop the headset only toggles teleop <-> stand
                        // (remote B / L1 / e-stops still leave ACTIVE)
                        "ACTIVE" if self.holo.is_some() => Some(events::STAND),
                        "ACTIVE" => Some(events::HOLD),
                        _ => None,
                    };
                    if let Some(event) = event {
                        events.push(event.into());
                        notices.push(format!("Operator left-click release in {}: {event}", self.fsm));
                    }
                }
                Gesture::Record => events.push(events::COLLECT_TOGGLE.into()),
                Gesture::Failure => events.push(events::COLLECT_FAILURE.into()),
                Gesture::Debounced => notices.push("headset A/B ignored: wait 1 s between collection buttons".into()),
            }
        }
        false
    }

    fn valid_inputs(&mut self, snapshot: &FrameSnapshot, now: f64) -> Result<()> {
        input_levels(&snapshot.frame.controllers, snapshot.input_present)?;
        for (clock, controller) in self.input_clocks.iter_mut().zip([
            &snapshot.frame.controllers.left, &snapshot.frame.controllers.right,
        ]) {
            clock.check(controller.as_ref().unwrap().input.sample_timestamp_ns, now, self.cfg.timeout_s)?;
        }
        Ok(())
    }

    /// Session-level faults shared by both modes (epoch change, input loss, baseline
    /// exhaustion, disconnect, no / old / stale frame). Returns (fault, losses).
    fn session_fault(&mut self, tick: &OperatorTick<'_>) -> (Option<String>, u64) {
        let OperatorTick { snapshot, stats, age_s: age, invalidation, ingress_loss, .. } = *tick;
        let losses = stats.input_events_dropped.saturating_add(ingress_loss);
        let epoch = (stats.generation, stats.connection_generation);
        let mut fault = invalidation.map(String::from);
        if self.epoch != Some(epoch) {
            if self.epoch.is_some() {
                fault = Some("Operator session changed; re-calibrate".to_string());
            }
            self.disarm();
            self.clocks = (0..7).map(|_| SampleClock::default()).collect();
            self.input_clocks = std::array::from_fn(|_| SampleClock::default());
            self.epoch = Some(epoch);
        }
        if losses != self.last_loss { fault = Some("Operator input queue overflow".into()); }
        self.last_loss = losses;
        if stats.input_baseline_exhausted || stats.input_baseline_overflows != self.last_baseline_overflows {
            fault = Some("Operator input comparison baseline exhausted".into());
        }
        self.last_baseline_overflows = stats.input_baseline_overflows;
        if fault.is_none() {
            fault = match snapshot {
                _ if !stats.running || !stats.connected => Some("Operator disconnected".into()),
                None => Some("Operator has no XR frame".into()),
                Some(s) if !s.connected || (s.generation, s.connection_generation) != epoch =>
                    Some("Operator frame belongs to an old session".into()),
                _ if !age.is_finite() || age < 0.0 || age >= self.cfg.timeout_s =>
                    Some("Operator XR stream stale".into()),
                Some(_) => None,
            };
        }
        (fault, losses)
    }

    pub fn poll(&mut self, tick: OperatorTick<'_>) -> SourceOutput {
        if self.holo.is_some() { return self.poll_holomotion(tick); }
        if self.buttons() { return self.poll_buttons(tick); }
        let OperatorTick { snapshot, stats, inputs: _, age_s: age, invalidation: _, ingress_loss: _, state: _, now_ns, now } = tick;
        let mut events = Vec::new();
        let mut notices = Vec::new();
        let was_calibrated = self.calibration.is_some();
        let mut raw = None;
        let (mut fault, losses) = self.session_fault(&tick);
        if self.cfg.controls == "collection" {
            if fault.is_none() {
                fault = snapshot.and_then(|s| self.valid_inputs(s, now).err().map(|e| e.to_string()));
            }
            if let Some(reason) = fault {
                self.invalidate(reason, &mut events);
            } else if let Some(snapshot) = snapshot {
                let tracking = self.tracking(&snapshot.frame, now);
                raw = tracking.as_ref().ok().copied();
                self.sequence = snapshot.receive_sequence;
                if let Err(error) = self.controls(&tick, raw, &mut events, &mut notices) {
                    events.clear(); self.invalidate(error.to_string(), &mut events);
                } else if let Err(error) = tracking {
                    // Valid controller inputs keep the stop detector live; tracking loss
                    // still invalidates calibration and immediately requests damping.
                    self.calibration = None; self.vr = false; self.mapper.reset();
                    self.headset_controls.cancel_mode();
                    self.blocked = error.to_string();
                    if self.fsm == "ACTIVE" && !events.iter().any(|e| e == events::ESTOP) {
                        events.push(events::DAMP.into());
                    }
                } else {
                    self.blocked = if self.calibration.is_some() { String::new() }
                        else { "Operator requires explicit calibration in HOLD (left click)".into() };
                }
            }
        } else {
        if fault.is_none() {
            if let Some(s) = snapshot {
                match input_levels(&s.frame.controllers, s.input_present).and_then(|_| self.tracking(&s.frame, now)) {
                    Ok(p) => raw = Some(p),
                    Err(e) => fault = Some(e.to_string()),
                }
            }
        }
        if let Some(reason) = fault {
            self.invalidate(reason, &mut events);
            if self.fsm == "ACTIVE" && was_calibrated && !events.iter().any(|e| e == events::DAMP || e == events::ESTOP) {
                events.push(events::DAMP.into());
            }
        } else if let (Some(snapshot), Some(raw)) = (snapshot, raw) {
            self.sequence = snapshot.receive_sequence;
            match self.controls(&tick, Some(raw), &mut events, &mut notices) {
                Ok(()) => self.blocked = if self.calibration.is_some() { String::new() }
                    else { "Operator requires explicit calibration in HOLD (ABXY)".into() },
                Err(e) => { events.clear(); self.invalidate(e.to_string(), &mut events); }
            }
        }
        }
        if self.fsm == "ACTIVE" && was_calibrated && !self.blocked.is_empty()
            && !events.iter().any(|e| e == events::DAMP || e == events::ESTOP) {
            events.push(events::DAMP.into());
        }
        let active = self.blocked.is_empty();
        let mut frame = CommandFrame::idle(&self.name);
        frame.stamp_ns = now_ns;
        if active {
            if let Some(snapshot) = snapshot {
                let input = |side: &str, action: &str| {
                    let c = if side == "left" { &snapshot.frame.controllers.left } else { &snapshot.frame.controllers.right };
                    c.as_ref().and_then(|c| c.input.values.get(action)).copied().unwrap_or(0.0).clamp(-1.0, 1.0)
                };
                // Both stick clicks down = an ESTOP hold may be in progress: never walk during
                // the 0.3 s confirmation (clicking a stick can also deflect it).
                let stopping = input("left", "primary_click") >= 0.5 && input("right", "primary_click") >= 0.5;
                frame.locomotion = Some(if stopping { self.mapper.update(0.0, 0.0, 0.0) } else {
                    self.mapper.update(input("left", "primary_y"), input("left", "primary_x"), input("right", "primary_x"))
                });
                frame.left_hand = Some(HandCommand { closure: Some(input("left", "trigger").max(0.0)), joints: None });
                frame.right_hand = Some(HandCommand { closure: Some(input("right", "trigger").max(0.0)), joints: None });
            }
            if self.vr {
                if let (Some(cal), Some(raw)) = (&self.calibration, raw) {
                    frame.mode = FrameMode::Teleop;
                    frame.vr_3point = Some(cal.apply(raw));
                }
            }
        }
        let reason = if active { if self.vr { "VR 3-point" } else { "planner" } }
                     else { &self.blocked };
        if reason != self.last_reason {
            notices.push(reason.to_string()); self.last_reason = reason.into();
        }
        let telemetry = BTreeMap::from([
            ("connected".into(), Telemetry::I64(stats.connected as i64)),
            ("calibrated".into(), Telemetry::I64(self.calibration.is_some() as i64)),
            ("stream_mode".into(), Telemetry::I64(if self.vr { 5 } else if active { 2 } else { 0 })),
            ("frame_age_s".into(), Telemetry::F64(if snapshot.is_some() { age } else { -1.0 })),
            ("generation".into(), Telemetry::I64(stats.generation as i64)),
            ("connection_generation".into(), Telemetry::I64(stats.connection_generation as i64)),
            ("receive_sequence".into(), Telemetry::I64(self.sequence as i64)),
            ("rx_frames".into(), Telemetry::I64(stats.frames_received as i64)),
            ("bad_frames".into(), Telemetry::I64(stats.parse_errors as i64)),
            ("input_events_dropped".into(), Telemetry::I64(losses as i64)),
            ("input_baseline_exhausted".into(), Telemetry::I64(stats.input_baseline_exhausted as i64)),
            ("input_baseline_overflows".into(), Telemetry::I64(stats.input_baseline_overflows as i64)),
            ("left_input_present".into(), Telemetry::I64(snapshot.and_then(|s| s.input_present).map(|p| p[0] as i64).unwrap_or(-1))),
            ("right_input_present".into(), Telemetry::I64(snapshot.and_then(|s| s.input_present).map(|p| p[1] as i64).unwrap_or(-1))),
        ]);
        SourceOutput { frame: Some(frame), events, active, engaged: active && self.vr,
            info: BTreeMap::from([("input_status".into(), reason.into()),
                ("contract_version".into(), super::CONTRACT_VERSION.into())]), telemetry, notices }
    }

    /// `mode: buttons`: the controller gestures only (left click: STANDUP / ACTIVATE / HOLD, A / B:
    /// the headset toggle / failure events, dual-stick hold: ESTOP), no command frame. An input or
    /// session fault disarms the gestures (a neutral sample re-arms them) but never damps: the
    /// headset does not drive the motion, and the remote keeps working.
    fn poll_buttons(&mut self, tick: OperatorTick<'_>) -> SourceOutput {
        let OperatorTick { snapshot, stats, age_s: age, now, .. } = tick;
        let mut events = Vec::new();
        let mut notices = Vec::new();
        let (session_fault, losses) = self.session_fault(&tick);
        let mut fault = session_fault.or_else(|| snapshot.and_then(|s|
            self.valid_inputs(s, now).err().map(|e| e.to_string())));
        if let (None, Some(s)) = (&fault, snapshot) {
            self.sequence = s.receive_sequence;
            if let Err(e) = self.controls(&tick, None, &mut events, &mut notices) {
                events.clear();
                fault = Some(e.to_string());
            }
        }
        if fault.is_some() { self.disarm(); }
        let reason = fault.unwrap_or_else(|| BUTTONS_READY.to_string());
        if reason != self.last_reason {
            notices.push(reason.clone()); self.last_reason = reason.clone();
        }
        let present = |i: usize| snapshot.and_then(|s| s.input_present).map(|p| p[i] as i64).unwrap_or(-1);
        let telemetry = BTreeMap::from([
            ("connected".into(), Telemetry::I64(stats.connected as i64)),
            ("frame_age_s".into(), Telemetry::F64(if snapshot.is_some() { age } else { -1.0 })),
            ("generation".into(), Telemetry::I64(stats.generation as i64)),
            ("connection_generation".into(), Telemetry::I64(stats.connection_generation as i64)),
            ("receive_sequence".into(), Telemetry::I64(self.sequence as i64)),
            ("rx_frames".into(), Telemetry::I64(stats.frames_received as i64)),
            ("bad_frames".into(), Telemetry::I64(stats.parse_errors as i64)),
            ("input_events_dropped".into(), Telemetry::I64(losses as i64)),
            ("left_input_present".into(), Telemetry::I64(present(0))),
            ("right_input_present".into(), Telemetry::I64(present(1))),
        ]);
        SourceOutput { frame: None, events, active: false, engaged: false,
            info: BTreeMap::from([("input_status".into(), reason),
                ("contract_version".into(), super::CONTRACT_VERSION.into())]), telemetry, notices }
    }

    /// `mode: holomotion` body / controller sample validation: raw skeleton plus
    /// advancing body, root-joint and controller-input sample clocks.
    fn holo_tracking(&mut self, frame: &XrStateFrame, now: f64) -> Result<()> {
        raw_skeleton(frame, &self.cfg.coordinate_space)?;
        let body = frame.body.as_ref().unwrap();
        let mut stamps = vec![body.sample_timestamp_ns,
            body.joints.iter().find(|j| j.joint == 0).unwrap().pose.sample_timestamp_ns];
        for c in [&frame.controllers.left, &frame.controllers.right] {
            let c = c.as_ref().ok_or_else(|| anyhow::anyhow!("controller missing"))?;
            ensure!(c.input.values.values().all(|v| v.is_finite()), "invalid controller input");
            stamps.push(c.input.sample_timestamp_ns);
        }
        for (clock, stamp) in self.clocks.iter_mut().zip(stamps) {
            clock.check(stamp, now, self.cfg.timeout_s)?;
        }
        Ok(())
    }

    /// `mode: holomotion`: controls stay live whenever controller input is valid (the
    /// dual-stick stop works during body-tracking loss); tracking or reference faults
    /// never damp -- they freeze the controller and request `stand` (the runtime falls
    /// back to `hold` without a stand reference) after `freeze_timeout_s`.
    fn poll_holomotion(&mut self, tick: OperatorTick<'_>) -> SourceOutput {
        let OperatorTick { snapshot, stats, age_s: age, now_ns, now, state, .. } = tick;
        let mut events = Vec::new();
        let mut notices = Vec::new();
        let (session_fault, losses) = self.session_fault(&tick);
        let xr_frame_timeout = session_fault.as_deref() == Some("Operator XR stream stale");
        let mut input_fault = session_fault.or_else(|| snapshot.and_then(|s|
            self.valid_inputs(s, now).err().map(|e| e.to_string())));
        if let (None, Some(s)) = (&input_fault, snapshot) {
            self.sequence = s.receive_sequence;
            if let Err(e) = self.controls(&tick, None, &mut events, &mut notices) {
                events.clear();
                input_fault = Some(e.to_string());
            }
        }
        if input_fault.is_some() { self.disarm(); }
        let inputs_ok = input_fault.is_none();
        let track_fault = input_fault.or_else(|| snapshot.and_then(|s|
            self.holo_tracking(&s.frame, now).err().map(|e| e.to_string())));
        let estop = events.iter().any(|e| e == events::DAMP || e == events::ESTOP);
        let active_mode = self.fsm == "ACTIVE";
        let holo = self.holo.as_mut().expect("holomotion mode");
        holo.ingest(track_fault.is_none(), &mut notices);
        let at = holo.instant(now);
        let mut frame = CommandFrame { stamp_ns: now_ns, source: self.name.clone(), ..Default::default() };
        if let (true, Some(s)) = (inputs_ok, snapshot) {
            // stand sub-mode walking (controller `stand_walk`): left stick move, right stick turn
            let c = &s.frame.controllers;
            frame.velocity = Some(if stick(c, "left", "primary_click") >= 0.5 && stick(c, "right", "primary_click") >= 0.5 {
                [0.0; 3] // dual-stick stop in progress: never walk
            } else {
                self.mapper.velocity(stick(c, "left", "primary_y"), stick(c, "left", "primary_x"), stick(c, "right", "primary_x"))
            });
        }
        let fresh_ref = holo.stream.write_frame(&mut frame, at);
        let fresh = fresh_ref && track_fault.is_none();
        if !fresh {
            frame.extras.insert(crate::holomotion_ref::STALE_EXTRA.into(), vec![1.0]);
        }
        let blocked = if let Some(f) = &track_fault {
            f.clone()
        } else if !holo.stream.ready() {
            format!("HoloMotion reference priming {}/13", holo.stream.ring().seen())
        } else if !fresh_ref {
            let age = holo.stream.age(at).map_or(-1.0, |a| a.as_secs_f64());
            format!("HoloMotion reference stale ({age:.2} s)")
        } else {
            String::new()
        };
        let (hold, resumed) = holo.supervise(active_mode && !estop, fresh, now, &blocked, &mut notices);
        if hold {
            // on_freeze_timeout: stand -> the standing reference (the runtime falls back to hold)
            events.push(events::STAND.into());
        }
        if std::mem::take(&mut holo.keep_exit) && holo.keep {
            if !fresh || !blocked.is_empty() {
                let why = if blocked.is_empty() { "HoloMotion reference not fresh" } else { blocked.as_str() };
                notices.push(format!("teleop refused in KEEP: {why}"));
            } else {
                // ramp from the held pose; longer the further the operator is from it
                let c = &holo.cfg;
                let (close_rad, close_s, rate, max_s) = (c.entry_close_rad, c.entry_close_s, c.entry_rate_rad_s, c.entry_max_s);
                let ramp = holo.blend.enter_from_held(&frame, now, close_rad, close_s, rate, max_s);
                holo.keep = false;
                holo.freeze_since = None;
                holo.recoveries += 1;
                notices.push(match ramp {
                    Some((err, dur)) => format!("KEEP -> teleop: operator {err:.2} rad from the held pose, ramp {dur:.2} s"),
                    None => "KEEP -> teleop (no held pose to ramp from)".into(),
                });
            }
        }
        let keep = holo.keep;
        if keep {
            // hold the last pose: the controller freezes on a stale window
            frame.extras.insert(crate::holomotion_ref::STALE_EXTRA.into(), vec![1.0]);
        }
        holo.blend_frame(&mut frame, active_mode, resumed, fresh && !keep, state, now);
        let frozen = holo.freeze_since.is_some();
        self.blocked = blocked;
        if events.iter().any(|e| e == events::ACTIVATE) && !self.blocked.is_empty() {
            notices.push(format!("activation refused: {}", self.blocked));
        }
        // notices use a coarse reason (no counters / ages) so they only fire on changes
        let coarse = |b: &str| if b.starts_with("HoloMotion reference priming") { "HoloMotion reference priming".to_string() }
            else if b.starts_with("HoloMotion reference stale") { "HoloMotion reference stale".to_string() }
            else { b.to_string() };
        let reason = if keep && fresh && self.blocked.is_empty() { "HoloMotion keep (ready)".to_string() }
            else if keep { format!("HoloMotion keep: {}", coarse(&self.blocked)) }
            else if fresh { "HoloMotion live".to_string() }
            else if frozen { format!("HoloMotion frozen: {}", coarse(&self.blocked)) }
            else { coarse(&self.blocked) };
        if reason != self.last_reason {
            notices.push(reason.clone()); self.last_reason = reason.clone();
        }
        let holo = self.holo.as_mut().expect("holomotion mode");
        let mut telemetry = BTreeMap::from([
            ("connected".into(), Telemetry::I64(stats.connected as i64)),
            ("frame_age_s".into(), Telemetry::F64(if snapshot.is_some() { age } else { -1.0 })),
            ("generation".into(), Telemetry::I64(stats.generation as i64)),
            ("connection_generation".into(), Telemetry::I64(stats.connection_generation as i64)),
            ("receive_sequence".into(), Telemetry::I64(self.sequence as i64)),
            ("rx_frames".into(), Telemetry::I64(stats.frames_received as i64)),
            ("bad_frames".into(), Telemetry::I64(stats.parse_errors as i64)),
            ("input_events_dropped".into(), Telemetry::I64(losses as i64)),
            ("input_baseline_exhausted".into(), Telemetry::I64(stats.input_baseline_exhausted as i64)),
            ("input_baseline_overflows".into(), Telemetry::I64(stats.input_baseline_overflows as i64)),
            ("left_input_present".into(), Telemetry::I64(snapshot.and_then(|s| s.input_present).map(|p| p[0] as i64).unwrap_or(-1))),
            ("right_input_present".into(), Telemetry::I64(snapshot.and_then(|s| s.input_present).map(|p| p[1] as i64).unwrap_or(-1))),
        ]);
        telemetry.insert("xr_frame_timeout".into(), Telemetry::I64(xr_frame_timeout as i64));
        telemetry.insert("xr_tracking_valid".into(), Telemetry::I64(track_fault.is_none() as i64));
        telemetry.extend(holo.telemetry(now).into_iter().map(|(k, v)| (k.to_string(), v)));
        SourceOutput { frame: Some(frame), events, active: fresh || active_mode, engaged: false,
            info: BTreeMap::from([("input_status".into(), reason),
                ("contract_version".into(), super::HOLO_CONTRACT_VERSION.into())]), telemetry, notices }
    }
}

/// Controller axis / button value clamped to [-1, 1] (0 when absent).
fn stick(pair: &ControllerPair, side: &str, action: &str) -> f64 {
    let c = if side == "left" { &pair.left } else { &pair.right };
    c.as_ref().and_then(|c| c.input.values.get(action)).copied().unwrap_or(0.0).clamp(-1.0, 1.0)
}

fn buttons_of(levels: &BTreeSet<String>) -> Buttons {
    Buttons {
        left: levels.contains("left:primary_click"),
        right: levels.contains("right:primary_click"),
        a: levels.contains("right:ax_button"),
        b: levels.contains("right:by_button"),
    }
}

/// Required control keys must be explicitly observed; SDK defaults are unknown.
fn input_levels(pair: &ControllerPair, present: Option<[bool; 2]>) -> Result<BTreeSet<String>> {
    ensure!(present == Some([true, true]), "Operator controller input missing/unknown");
    let mut levels = BTreeSet::new();
    for (hand, c) in [("left", &pair.left), ("right", &pair.right)] {
        let c = c.as_ref().ok_or_else(|| anyhow::anyhow!("Operator controller missing"))?;
        ensure!(c.input.sample_timestamp_ns > 0 && c.input.values.values().all(|v| v.is_finite()), "invalid Operator input sample");
        for action in ["ax_button", "by_button", "primary_click"] {
            // diagnostic: which keys this controller actually reported (sorted names only)
            ensure!(c.input.values.contains_key(action), "Operator control key missing: {hand}:{action} (reported {hand} keys: {:?})",
                c.input.values.keys().collect::<std::collections::BTreeSet<_>>());
        }
        for (action, value) in &c.input.values {
            if (action.ends_with("_button") || action.ends_with("_click")) && *value >= 0.5 {
                levels.insert(format!("{hand}:{action}"));
            }
        }
    }
    Ok(levels)
}

fn same_context(a: Option<&std::sync::Arc<ControllerPair>>, b: Option<&std::sync::Arc<ControllerPair>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b) || a == b,
        _ => false,
    }
}
