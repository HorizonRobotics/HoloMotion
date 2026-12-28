//! `mode: holomotion`: skeleton wire format, publisher cadence, activation gates,
//! freeze -> hold supervision, recovery and e-stop precedence (transport-free).
use super::holo::*;
use super::tests::snapshot;
use super::*;
use crate::holomotion_ref::{pack_message, unpack_message, RefPacket, WireField, QPOS_DIM, STALE_EXTRA};
use hd_core::{events, Telemetry};
use operator_xr::InputEvent;
use state::{OperatorState, OperatorTick};

fn golden_msg() -> SkeletonMsg {
    let mut body_poses = [[0.0f32; 7]; BODY_JOINTS];
    for (i, p) in body_poses.iter_mut().enumerate() {
        let q = if i % 2 == 0 { [0.0, 0.0, 0.0, 1.0] } else { [0.5; 4] };
        *p = [i as f32 * 0.25, 1.0, -0.5, q[0], q[1], q[2], q[3]];
    }
    SkeletonMsg {
        body_poses, frame_seq: 123_456_789_012, sample_t_ns: 1_760_000_000_123_456_789, mono_ns: 987_654_321,
        coordinate_space: 1, tracking_valid: true, analog: [[0.25, 0.75, -0.5, 0.125], [1.0, 0.0, 0.5, -1.0]],
    }
}

/// Golden packet written by the reference implementation of `holomotion_wire.pack_numpy_message` (and
/// identical to scripts/holomotion_zmq_publish.py `pack_numpy_message`) for the same
/// payload (field order as in the table of `holo.rs`).
#[test]
fn skeleton_packet_is_byte_identical_to_the_python_packer() {
    let golden = include_bytes!("../../tests/data/holomotion_skeleton_packet.bin");
    let ours = golden_msg().encode(SKELETON_TOPIC.as_bytes());
    assert_eq!(ours.len(), golden.len());
    assert!(ours == golden, "skeleton packet differs from the Python packer");
    let f = unpack_message(&ours, b"body_poses").unwrap();
    let names: Vec<_> = f.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["body_poses", "frame_seq", "sample_t_ns", "mono_ns", "coordinate_space", "tracking_valid",
        "grip_left", "grip_right", "trigger_left", "trigger_right", "controller_analog"]);
    assert_eq!(f[0].shape, vec![24, 7]);
    assert_eq!(f[0].to_f64().unwrap()[7..14], [0.25, 1.0, -0.5, 0.5, 0.5, 0.5, 0.5]);
    assert_eq!(f[1].scalar_i64().unwrap(), 123_456_789_012);
}

fn clock(now_s: f64) -> HostClock {
    HostClock { now_s, realtime_ns: 1_000_000_000_000, monotonic_ns: 5_000_000_000 }
}

#[test]
fn publisher_sends_new_samples_and_rate_limited_heartbeats() {
    let mut p = SkeletonPublisher::new("godot_world", 0.2, 10.0);
    let snap = snapshot(7, 7_000_000);
    let m = p.decide(Some(&snap), true, 0.01, clock(1.0)).unwrap();
    assert!(m.tracking_valid && m.frame_seq == 7 && m.coordinate_space == 0);
    assert_eq!(m.mono_ns, 5_000_000_000 - 10_000_000);
    assert_eq!(m.sample_t_ns, 1_000_000_000_000 - 10_000_000);
    assert_eq!(m.body_poses[3][..3], [0.03, 1.0, 0.0]);
    assert_eq!(m.body_poses[3][3..], [0.0, 0.0, 0.0, 1.0]); // raw xyzw, no basis change
    // same body sample: nothing until the timeout, then heartbeats at 10 Hz
    assert!(p.decide(Some(&snap), true, 0.01, clock(1.1)).is_none());
    let hb = p.decide(Some(&snap), true, 0.01, clock(1.21)).unwrap();
    assert!(!hb.tracking_valid && hb.frame_seq == 7 && hb.body_poses == [[0.0; 7]; 24]);
    assert!(p.decide(Some(&snap), true, 0.01, clock(1.25)).is_none());
    assert!(p.decide(None, false, f64::INFINITY, clock(1.32)).is_some_and(|m| !m.tracking_valid));
    // a new sample publishes immediately
    let next = snapshot(8, 8_000_000);
    assert!(p.decide(Some(&next), true, 0.0, clock(1.33)).unwrap().tracking_valid);
    // invalid skeleton / stale receive / disconnected -> heartbeat
    let mut bad = snapshot(9, 9_000_000);
    Arc::make_mut(&mut bad.frame).body.as_mut().unwrap().joints[5].tracked = false;
    assert!(!p.decide(Some(&bad), true, 0.0, clock(1.5)).unwrap().tracking_valid);
    assert!(!p.decide(Some(&snapshot(10, 10_000_000)), true, 0.3, clock(1.7)).unwrap().tracking_valid);
    // reconnect with a restarted headset clock: lower sample stamps are new again
    let mut again = snapshot(1, 1_000);
    again.connection_generation = 2;
    assert!(p.decide(Some(&again), true, 0.0, clock(1.8)).unwrap().tracking_valid);
    // grips / triggers are exported
    let mut grip = snapshot(2, 2_000);
    grip.connection_generation = 2;
    let f = Arc::make_mut(&mut grip.frame);
    f.controllers.left.as_mut().unwrap().input.values.insert("grip".into(), 0.75);
    f.controllers.right.as_mut().unwrap().input.values.insert("trigger".into(), 0.5);
    let m = p.decide(Some(&grip), true, 0.0, clock(1.81)).unwrap();
    assert_eq!(m.analog, [[0.0, 0.75, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0]]);
}

#[test]
fn skeleton_validation_and_coordinate_spaces() {
    let snap = snapshot(1, 1);
    assert!(raw_skeleton(&snap.frame, "godot_world").is_ok());
    assert!(raw_skeleton(&snap.frame, "openxr_stage").is_err());
    for case in 0..4 {
        let mut s = snapshot(1, 1);
        let body = Arc::make_mut(&mut s.frame).body.as_mut().unwrap();
        match case {
            0 => body.joints[3].joint = 4,
            1 => body.joints[3].flags = 0,
            2 => body.joints[3].pose.rotation = [0.0, 0.0, 0.0, 2.0],
            _ => body.active = false,
        }
        assert!(raw_skeleton(&s.frame, "godot_world").is_err(), "case {case}");
    }
    assert_eq!(coordinate_space_code("xr_origin"), Some(2));
}

#[test]
fn config_mode_and_section_validation() {
    let ok = |t: &str| OperatorConfig::from_value(&serde_yaml::from_str(t).unwrap());
    assert!(ok("{kind: operator_xr, mode: holomotion, coordinate_space: xr_origin}").is_ok());
    assert!(ok("{kind: operator_xr, coordinate_space: xr_origin}").is_err()); // sonic mode
    for bad in ["{kind: operator_xr, mode: smpl}", "{kind: operator_xr, mode: holomotion, holomotion: {nope: 1}}",
                "{kind: operator_xr, mode: holomotion, holomotion: {freeze_timeout_s: 0}}",
                "{kind: operator_xr, mode: holomotion, holomotion: {reference_mode: pub}}"] {
        assert!(ok(bad).is_err(), "{bad}");
    }
    let c = ok("{kind: operator_xr, mode: holomotion}").unwrap();
    assert_eq!((c.holomotion.skeleton_endpoint.as_str(), c.holomotion.reference_endpoint.as_str()),
               ("tcp://127.0.0.1:6003", "tcp://127.0.0.1:6002"));
    assert_eq!(c.holomotion.freeze_timeout_s, 2.0);
}

// ---------------------------------------------------------------- state machine
struct Rig { s: OperatorState, t0: f64, seq: u64, ref_index: i64, robot_q: Option<Vec<f64>>, dof0: fn(i64) -> f64, pad: Option<operator_xr::xr_state::ControllerPair> }

fn stats() -> SessionStats {
    SessionStats { running: true, connected: true, generation: 1, connection_generation: 1, ..SessionStats::default() }
}

fn qpos(k: i64, dof0: f64) -> [f64; QPOS_DIM] {
    let mut v = [0.0; QPOS_DIM];
    v[0] = k as f64 * 0.01;
    v[2] = 0.75;
    v[3] = 1.0;
    v[7] = dof0;
    v
}

impl Rig {
    /// Blend-in off: the pre-blend behaviour (window = raw stream).
    fn new() -> Self {
        Self::with_blend(0.0)
    }
    fn with_blend(blend_in_s: f64) -> Self {
        let mut cfg = OperatorConfig { mode: "holomotion".into(), ..OperatorConfig::default() };
        cfg.holomotion.blend_in_s = blend_in_s;
        let mut s = OperatorState::new("operator", cfg).unwrap();
        s.notify_fsm("HOLD");
        Self { s, t0: crate::util::monotonic_s() + 10.0, seq: 0, ref_index: 0, robot_q: None, dof0: |i| i as f64, pad: None }
    }
    /// One control tick at `t` (s after t0): `refs` new reference frames arrived,
    /// body tracking valid or lost, optional input edges (built for the next seq).
    fn tick(&mut self, t: f64, tracking: bool, refs: usize, edges: impl Fn(u64) -> Vec<InputEvent>) -> SourceOutput {
        self.seq += 1;
        let now = self.t0 + t;
        let holo = self.s.holo.as_mut().unwrap();
        let at = holo.instant(now);
        let items: Vec<_> = (0..refs).map(|_| {
            self.ref_index += 1;
            (RefPacket::new(qpos(self.ref_index, (self.dof0)(self.ref_index)), Some(self.ref_index)), at)
        }).collect();
        holo.feed(items, LinkSnapshot::default());
        let mut snap = snapshot(self.seq, self.seq * 1_000_000);
        if !tracking {
            Arc::make_mut(&mut snap.frame).body.as_mut().unwrap().active = false;
        }
        let inputs: Vec<_> = edges(self.seq).into_iter().map(|event| ReceivedInput { event, age_s: 0.0, sampled_at: now }).collect();
        if let Some(context) = inputs.last().and_then(|q| q.event.context.as_ref()) { self.pad = Some((**context).clone()); }
        if let Some(pad) = &self.pad {
            let f = Arc::make_mut(&mut snap.frame);
            for (current, previous) in [(&mut f.controllers.left, &pad.left), (&mut f.controllers.right, &pad.right)] {
                current.as_mut().unwrap().input.values = previous.as_ref().unwrap().input.values.clone();
            }
        }
        let robot = self.robot_q.as_ref().map(|q| RobotState::at_pose(q));
        self.s.poll(OperatorTick { snapshot: Some(&snap), stats: &stats(), inputs: &inputs, age_s: 0.0,
            invalidation: None, ingress_loss: 0, state: robot.as_ref(), now_ns: 0, now })
    }
    fn plain(&mut self, t: f64, tracking: bool, refs: usize) -> SourceOutput {
        self.tick(t, tracking, refs, |_| Vec::new())
    }
    fn click(&mut self, t: f64, tracking: bool, refs: usize) -> SourceOutput {
        assert!(self.tick(t - 0.005, tracking, 0, chord(true)).events.is_empty());
        self.tick(t, tracking, refs, chord(false))
    }
    fn stop_chord(&mut self, t: f64, tracking: bool, refs: usize) -> SourceOutput {
        assert!(self.tick(t, tracking, refs, |seq| super::tests::batch(seq,
            &[("left", "primary_click", true), ("right", "primary_click", true)], 0.0)).events.is_empty());
        for k in 1..15 { assert!(self.plain(t + k as f64 * 0.02, tracking, refs).events.is_empty()); }
        self.plain(t + 0.32, tracking, refs)
    }
    /// Prime: neutral sample + 13 reference frames at 50 Hz.
    fn primed() -> Self {
        Self::primed_with(Self::new())
    }
    fn primed_with(mut r: Self) -> Self {
        for k in 0..13 {
            r.plain(k as f64 * 0.02, true, 1);
        }
        r
    }
}

fn chord(pressed: bool) -> impl Fn(u64) -> Vec<InputEvent> {
    move |seq| super::tests::batch(seq, &[("left", "primary_click", pressed)], 0.0)
}

fn stale(o: &SourceOutput) -> bool {
    o.frame.as_ref().unwrap().extras.get(STALE_EXTRA).is_some_and(|v| v[0] != 0.0)
}

/// Teleop activation: from STAND (HOLD clicks stand first, see the cycle test).
fn activate(r: &mut Rig, t: f64) {
    r.s.notify_fsm("STAND");
    let out = r.click(t, true, 1);
    assert_eq!(out.events, vec![events::ACTIVATE], "{:?}", out.notices);
    r.s.notify_fsm("ACTIVE");
    assert!(r.tick(t + 0.02, true, 1, chord(false)).events.is_empty());
}

#[test]
fn activation_gates_without_zero_pose_calibration() {
    let mut r = Rig::new();
    let out = r.plain(0.0, true, 0);
    assert!(!out.active && stale(&out) && out.frame.as_ref().unwrap().joint_reference.is_none());
    assert!(r.s.ready().unwrap_err().contains("priming 0/13"));
    for k in 1..13 {
        r.plain(k as f64 * 0.02, true, 1);
    }
    assert!(r.s.ready().unwrap_err().contains("priming 12/13"));
    let out = r.plain(0.26, true, 1);
    assert!(out.active && !stale(&out) && out.frame.as_ref().unwrap().joint_reference.is_some());
    assert!(r.s.ready().is_ok());
    assert_eq!(out.info["contract_version"], HOLO_CONTRACT_VERSION);
    // tracking lost in HOLD: not ready, window flagged stale
    let out = r.plain(0.28, false, 1);
    assert!(!out.active && stale(&out) && r.s.ready().is_err());
    // recovered tracking needs a fresh 13-frame window
    let out = r.plain(0.30, true, 1);
    assert!(r.s.ready().unwrap_err().contains("priming 1/13") && !out.active);
    for k in 0..12 {
        r.plain(0.32 + k as f64 * 0.02, true, 1);
    }
    assert!(r.s.ready().is_ok());
    // reference stale (sidecar silent > 0.6 s) blocks activation
    r.plain(1.2, true, 0);
    assert!(r.s.ready().unwrap_err().contains("stale"));
    // Left-click release in STAND requests ACTIVATE; the runtime refuses when not ready
    r.s.notify_fsm("STAND");
    let out = r.click(1.22, true, 0);
    assert_eq!(out.events, vec![events::ACTIVATE]);
    assert!(out.notices.iter().any(|n| n.contains("activation refused")));
    // HoloMotion does not emit SONIC locomotion / hand commands / three-point targets
    let out = r.plain(1.24, true, 1);
    let f = out.frame.unwrap();
    assert!(f.vr_3point.is_none() && f.locomotion.is_none() && f.left_hand.is_none());
    assert!(!out.engaged);
}

#[test]
fn freeze_then_stand_after_timeout_never_damps() {
    let mut r = Rig::primed();
    r.s.holo.as_mut().unwrap().cfg.on_freeze_timeout = "stand".into();
    activate(&mut r, 0.3);
    let out = r.plain(0.36, true, 1);
    assert!(out.active && !stale(&out));
    // tracking lost: freeze (stale flag, keep inferring), no damp
    let out = r.plain(0.38, false, 1);
    assert!(out.events.is_empty() && stale(&out) && out.active);
    assert_eq!(out.telemetry["frozen"], Telemetry::I64(1));
    assert!(out.notices.iter().any(|n| n.contains("freeze")));
    let out = r.plain(2.37, false, 0);
    assert!(out.events.is_empty());
    let out = r.plain(2.39, false, 0);
    assert_eq!(out.events, vec![events::STAND]);
    assert!(r.plain(2.41, false, 0).events.is_empty()); // not repeated within 1 s
    assert_eq!(r.plain(3.40, false, 0).events, vec![events::STAND]); // still ACTIVE: re-sent
    r.s.notify_fsm("STANDUP");
    r.s.notify_fsm("HOLD");
    let out = r.plain(3.5, false, 0);
    assert!(out.events.is_empty() && !out.active);
    assert_eq!(out.telemetry["frozen"], Telemetry::I64(0));
    assert_eq!(out.telemetry["hold_requests"], Telemetry::I64(2));
}

#[test]
fn reference_stale_while_active_freezes_then_stands() {
    let mut r = Rig::primed();
    r.s.holo.as_mut().unwrap().cfg.on_freeze_timeout = "stand".into();
    activate(&mut r, 0.3);
    let out = r.plain(0.5, true, 0);
    assert!(!stale(&out));
    let out = r.plain(1.0, true, 0); // > 0.6 s since the last reference frame
    assert!(stale(&out) && out.events.is_empty());
    assert_eq!(r.plain(2.98, true, 0).events, Vec::<String>::new());
    assert_eq!(r.plain(3.01, true, 0).events, vec![events::STAND]);
}

#[test]
fn recovery_within_the_freeze_window_resumes_with_a_fresh_window() {
    let mut r = Rig::primed();
    r.s.holo.as_mut().unwrap().cfg.on_freeze_timeout = "stand".into();
    activate(&mut r, 0.3);
    r.plain(0.4, false, 1);
    // references received during the fault are discarded
    let out = r.plain(0.5, false, 3);
    assert_eq!(out.telemetry["ref_discarded"], Telemetry::I64(4));
    let mut t = 0.6;
    for k in 0..12 {
        let out = r.plain(t, true, 1);
        assert!(stale(&out) && out.events.is_empty(), "frame {k}");
        t += 0.02;
    }
    let out = r.plain(t, true, 1);
    assert!(!stale(&out) && out.events.is_empty());
    assert!(out.notices.iter().any(|n| n.contains("resumed")));
    assert_eq!(out.telemetry["recoveries"], Telemetry::I64(1));
    assert_eq!(out.telemetry["frozen"], Telemetry::I64(0));
    // the window only contains post-recovery frames (blend-in off in this rig)
    let (j, _) = hd_adapters::holomotion::window_of(out.frame.as_ref().unwrap(), 29).unwrap().unwrap();
    assert!(j.row(0)[0] > 17.0);
    // a later freeze starts a new timer
    r.plain(t + 0.02, false, 0);
    assert!(r.plain(t + 2.0, false, 0).events.is_empty());
    assert_eq!(r.plain(t + 2.03, false, 0).events, vec![events::STAND]);
}

fn keep_of(o: &SourceOutput) -> i64 {
    match o.telemetry["keep"] { Telemetry::I64(v) => v, ref t => panic!("{t:?}") }
}

/// Teleop interrupted >= freeze_timeout_s: KEEP holds the last pose (stale window) until the
/// tracking is back AND the operator clicks; then it ramps from the held pose.
fn into_keep(r: &mut Rig) -> (f64, f64) {
    activate(r, 0.3);
    let held = current_dof0(&r.plain(0.36, true, 1));
    r.plain(0.38, false, 0);
    let out = r.plain(2.39, false, 0);
    assert!(out.events.is_empty(), "KEEP requests nothing: {:?}", out.events);
    assert_eq!(keep_of(&out), 1);
    assert!(out.notices.iter().any(|n| n.contains("KEEP")));
    // tracking back: no automatic resume, the window stays stale (controller holds)
    let mut t = 2.5;
    let mut out = r.plain(t, true, 1);
    for _ in 0..14 {
        t += 0.02;
        out = r.plain(t, true, 1);
        assert!(stale(&out) && out.events.is_empty() && keep_of(&out) == 1);
    }
    assert_eq!(out.info["input_status"], "HoloMotion keep (ready)");
    (held, t)
}

#[test]
fn keep_after_timeout_holds_until_click_then_ramps_from_the_held_pose() {
    let mut r = Rig::new();
    r.dof0 = |i| if i >= 20 { 2.0 } else { 0.0 }; // the operator moved while disconnected
    let mut r = Rig::primed_with(r);
    let (held, t) = into_keep(&mut r);
    assert_eq!(held, 0.0);
    let out = r.click(t + 0.1, true, 1);
    assert!(out.events.is_empty(), "teleop resume is source-local: {:?}", out.events);
    assert_eq!(keep_of(&out), 0);
    assert!(!stale(&out));
    assert!((current_dof0(&out) - held).abs() < 1e-9, "starts at the held pose");
    // 2 rad away at 1 rad/s: 2 s ramp
    assert!(out.notices.iter().any(|n| n.contains("KEEP -> teleop") && n.contains("2.00 rad") && n.contains("ramp 2.00 s")), "{:?}", out.notices);
    let mut prev = held;
    for k in 1..=120 {
        let now = current_dof0(&r.plain(t + 0.1 + 0.02 * k as f64, true, 1));
        assert!(now >= prev - 1e-9 && now - prev < 0.05, "smooth, monotonic: {prev} -> {now}");
        prev = now;
    }
    assert!((prev - 2.0).abs() < 1e-9, "reaches the operator after the ramp: {prev}");
}

#[test]
fn keep_exit_is_short_when_the_operator_is_close_and_refused_without_tracking() {
    let mut r = Rig::new();
    r.dof0 = |_| 0.5; // the operator holds the same pose
    let mut r = Rig::primed_with(r);
    let (_, t) = into_keep(&mut r);
    // tracking lost again: the click is refused, KEEP stays
    r.plain(t + 0.05, false, 0);
    let out = r.click(t + 0.2, false, 0);
    assert!(out.notices.iter().any(|n| n.contains("teleop refused in KEEP")), "{:?}", out.notices);
    assert_eq!(keep_of(&out), 1);
    let mut t = t + 0.3;
    for _ in 0..14 { r.plain(t, true, 1); t += 0.02; }
    let out = r.click(t + 0.1, true, 1);
    assert!(out.notices.iter().any(|n| n.contains("ramp 0.30 s")), "{:?}", out.notices);
    // leaving ACTIVE (or entering stand) clears KEEP
    let (_, t2) = { r.plain(t + 0.2, false, 0); (0.0, t + 2.5) };
    assert_eq!(keep_of(&r.plain(t2, false, 0)), 1);
    r.s.notify_fsm("STAND");
    assert_eq!(keep_of(&r.plain(t2 + 0.02, false, 0)), 0);
}

#[test]
fn dual_stick_estop_during_tracking_loss_preempts_hold() {
    let mut r = Rig::primed();
    activate(&mut r, 0.3);
    r.plain(0.4, false, 0);
    // The stop threshold is crossed on the same tick as the freeze timeout.
    assert!(r.tick(2.1, false, 0, |seq| super::tests::batch(seq,
        &[("left", "primary_click", true), ("right", "primary_click", true)], 0.0)).events.is_empty());
    for k in 1..15 { assert!(r.plain(2.1 + k as f64 * 0.02, false, 0).events.is_empty()); }
    assert!(r.plain(2.399, false, 0).events.is_empty());
    let out = r.plain(2.42, false, 0);
    assert_eq!(out.events, vec![events::ESTOP]);
    r.s.notify_fsm("ESTOP");
    assert!(r.s.ready().is_err());
    // controller input loss is a fault: freeze, never damp
    let mut r = Rig::primed();
    activate(&mut r, 0.3);
    r.seq += 1;
    let mut snap = snapshot(r.seq, r.seq * 1_000_000);
    snap.input_present = None;
    let out = r.s.poll(OperatorTick { snapshot: Some(&snap), stats: &stats(), inputs: &[], age_s: 0.0,
        invalidation: None, ingress_loss: 0, state: None, now_ns: 0, now: r.t0 + 0.5 });
    assert!(out.events.is_empty() && stale(&out));
    // disconnect while ACTIVE: freeze too
    let mut off = stats();
    off.connected = false;
    let out = r.s.poll(OperatorTick { snapshot: Some(&snap), stats: &off, inputs: &[], age_s: 0.0,
        invalidation: None, ingress_loss: 0, state: None, now_ns: 0, now: r.t0 + 0.6 });
    assert!(out.events.is_empty() && stale(&out));
}

// ---------------------------------------------------------------- blend-in
fn current_dof0(o: &SourceOutput) -> f64 {
    let (j, _) = hd_adapters::holomotion::window_of(o.frame.as_ref().unwrap(), 29).unwrap().unwrap();
    j.row(hd_adapters::holomotion::CURRENT_INDEX)[0]
}

/// Mid-motion stream (dof0 = 1.0 + 0.3 sin(2 pi t)), robot standing at q = 0: the
/// commanded current frame starts at the robot pose and never steps more than 0.1 rad
/// per tick; without blend the first ACTIVE frame jumps by ~1 rad.
fn activation_series(blend_in_s: f64) -> (Vec<f64>, SourceOutput) {
    let mut r = Rig::with_blend(blend_in_s);
    r.robot_q = Some(vec![0.0; 29]);
    r.dof0 = |i| 1.0 + 0.3 * (i as f64 * 0.02 * std::f64::consts::TAU).sin();
    let mut r = Rig::primed_with(r);
    r.s.notify_fsm("STAND");
    let out = r.click(0.3, true, 1);
    assert_eq!(out.events, vec![events::ACTIVATE]);
    let mut series = vec![0.0]; // measured robot pose when ACTIVE starts
    if blend_in_s > 0.0 {
        assert_eq!(current_dof0(&out), 0.0, "pinned to the robot pose in HOLD");
    }
    r.s.notify_fsm("ACTIVE");
    let mut last = r.tick(0.32, true, 1, chord(false));
    series.push(current_dof0(&last));
    for k in 2..80 {
        last = r.plain(0.3 + k as f64 * 0.02, true, 1);
        series.push(current_dof0(&last));
    }
    (series, last)
}

#[test]
fn activation_blend_bounds_the_step_on_a_mid_motion_stream() {
    let max_step = |s: &[f64]| s.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f64::max);
    let (blended, last) = activation_series(1.0);
    assert!(max_step(&blended) < 0.1, "max step {:.3}", max_step(&blended));
    // alpha reached 1 after blend_in_s: the window is the raw stream again
    assert_eq!(last.telemetry["blend_active"], Telemetry::I64(0));
    assert_eq!(last.telemetry["blends"], Telemetry::I64(1));
    let (raw, _) = activation_series(0.0);
    assert!(max_step(&raw) > 0.5, "raw jump {:.3}", max_step(&raw));
    assert_eq!(blended[60..], raw[60..]);
}

#[test]
fn blend_alpha_ramps_to_one_and_dual_stick_estop_preempts_the_blend() {
    let mut r = Rig::with_blend(1.0);
    r.robot_q = Some(vec![0.0; 29]);
    let mut r = Rig::primed_with(r);
    activate(&mut r, 0.3);
    let out = r.plain(0.8, true, 1);
    let a = match out.telemetry["blend_alpha"] { Telemetry::F64(a) => a, _ => panic!() };
    assert!((0.3..0.7).contains(&a), "alpha {a}");
    assert_eq!(out.telemetry["blend_active"], Telemetry::I64(1));
    // A dual-stick hold mid-blend follows the real ESTOP path.
    assert_eq!(r.stop_chord(0.82, true, 1).events, vec![events::ESTOP]);
    // another rig: alpha 1 at blend_in_s, then inactive
    let mut r = Rig::with_blend(1.0);
    r.robot_q = Some(vec![0.0; 29]);
    let mut r = Rig::primed_with(r);
    activate(&mut r, 0.3);
    let mut t = 0.34;
    let mut alphas = Vec::new();
    while t < 1.6 {
        let o = r.plain(t, true, 1);
        alphas.push(match o.telemetry["blend_alpha"] { Telemetry::F64(a) => a, _ => panic!() });
        t += 0.02;
    }
    assert!(alphas.windows(2).all(|w| w[1] >= w[0] || w[1] == -1.0));
    assert!(alphas.contains(&1.0) && *alphas.last().unwrap() == -1.0);
}

#[test]
fn blend_off_is_bitwise_the_raw_window_even_with_robot_state() {
    let mut r = Rig::new();
    r.robot_q = Some(vec![0.5; 29]);
    let mut r = Rig::primed_with(r);
    let out = r.plain(0.26, true, 1);
    let (j, root) = hd_adapters::holomotion::window_of(out.frame.as_ref().unwrap(), 29).unwrap().unwrap();
    for k in 0..13 {
        let i = k as i64 + 2; // newest frame 14
        let q = qpos(i, i as f64);
        assert_eq!(j.row(k), &q[7..]);
        assert_eq!(root.row(k), &q[..7]);
    }
    assert_eq!(out.telemetry["blend_active"], Telemetry::I64(0));
}

#[test]
fn recovery_blends_from_the_frozen_pose() {
    let mut r = Rig::with_blend(0.5);
    r.robot_q = Some(vec![0.0; 29]);
    let mut r = Rig::primed_with(r);
    activate(&mut r, 0.3);
    let mut t = 0.34;
    while t < 1.0 {
        r.plain(t, true, 1); // activation blend finishes
        t += 0.02;
    }
    let frozen = current_dof0(&r.plain(t, true, 1));
    r.plain(t + 0.02, false, 0);
    let mut t = t + 0.04;
    let mut last = frozen;
    let mut resumed = false;
    for _ in 0..40 {
        let o = r.plain(t, true, 1);
        if !stale(&o) {
            let v = current_dof0(&o);
            if !resumed {
                assert!((v - frozen).abs() < 1e-9, "first resumed frame {v} != frozen {frozen}");
                resumed = true;
            }
            assert!((v - last).abs() < 2.5, "step {}", v - last);
            last = v;
        }
        t += 0.02;
    }
    assert!(resumed && last > frozen + 20.0, "{last} vs {frozen}");
}

#[test]
fn skeleton_decode_round_trips_and_heartbeats_never_repeat_an_old_grip() {
    let m = golden_msg();
    let d = SkeletonMsg::decode(&m.encode(SKELETON_TOPIC.as_bytes()), SKELETON_TOPIC.as_bytes()).unwrap();
    assert_eq!(d, m);
    assert_eq!((d.analog_of(false, 1), d.analog_of(true, 0)), (0.75, 1.0));
    assert!(SkeletonMsg::decode(&m.encode(b"other"), SKELETON_TOPIC.as_bytes()).is_err());
    // the sidecar-style minimal packet (no analog matrix): grips / triggers from the scalars
    let p = pack_message(b"body_poses", &[
        WireField::f32("body_poses", &[24, 7], vec![0.0; 168]),
        WireField::i64("frame_seq", &[1], [5]),
        WireField::f32("grip_left", &[1], [0.5]),
        WireField::f32("trigger_right", &[1], [0.25]),
    ]).unwrap();
    let d = SkeletonMsg::decode(&p, b"body_poses").unwrap();
    assert_eq!((d.frame_seq, d.tracking_valid, d.analog), (5, false, [[0.0, 0.5, 0.0, 0.0], [0.25, 0.0, 0.0, 0.0]]));

    // heartbeats: analog only from a fresh frame with that controller's input present
    let mut p = SkeletonPublisher::new("godot_world", 0.2, 10.0);
    let mut snap = snapshot(3, 3_000_000);
    Arc::make_mut(&mut snap.frame).controllers.left.as_mut().unwrap().input.values.insert("grip".into(), 0.9);
    Arc::make_mut(&mut snap.frame).body.as_mut().unwrap().active = false; // body lost, controllers fine
    let hb = p.decide(Some(&snap), true, 0.01, clock(1.0)).unwrap();
    assert!(!hb.tracking_valid && hb.analog[0][1] == 0.9, "fresh controllers keep driving the grip");
    let hb = p.decide(Some(&snap), true, 0.5, clock(1.2)).unwrap(); // stale frame
    assert_eq!(hb.analog, [[0.0; 4]; 2]);
    let hb = p.decide(Some(&snap), false, 0.01, clock(1.4)).unwrap(); // disconnected
    assert_eq!(hb.analog, [[0.0; 4]; 2]);
    snap.input_present = Some([false, true]);
    let hb = p.decide(Some(&snap), true, 0.01, clock(1.6)).unwrap(); // left controller input absent
    assert_eq!(hb.analog[0], [0.0; 4]);
}

#[test]
fn headset_a_and_b_do_not_require_grip_and_are_debounced() {
    use super::tests::batch;
    let mut r = Rig::primed();
    let out = r.tick(0.30, true, 1, |s| batch(s, &[("right", "ax_button", true)], 0.0));
    assert_eq!(out.events, vec![events::COLLECT_TOGGLE], "{:?}", out.notices);
    assert!(r.plain(0.32, true, 1).events.is_empty(), "held A must not repeat");
    r.tick(0.34, true, 1, |s| batch(s, &[("right", "ax_button", false)], 0.0));
    assert!(r.tick(0.38, true, 1, |s| batch(s, &[("right", "ax_button", true)], 0.0)).events.is_empty());
    r.tick(0.40, true, 1, |s| batch(s, &[("right", "ax_button", false)], 0.0));
    assert_eq!(r.tick(1.41, true, 1, |s| batch(s, &[("right", "by_button", true)], 0.0)).events,
        vec![events::COLLECT_FAILURE]);
}

#[test]
fn left_click_cycles_only_the_guard_modes_that_actually_exist() {
    let mut r = Rig::primed();
    // PASSIVE / DAMPING / ESTOP: the headset prepares the robot (headset-only operation).
    let mut t = 0.26;
    for mode in ["PASSIVE", "DAMPING", "ESTOP"] {
        r.s.notify_fsm(mode);
        r.plain(t, true, 1); // neutral re-arm
        assert_eq!(r.click(t + 0.04, true, 1).events, [events::STANDUP], "{mode}");
        t += 0.1;
    }
    r.s.notify_fsm("STANDUP");
    assert!(r.click(t, true, 1).events.is_empty(), "preparation is not yet complete");
    r.s.notify_fsm("HOLD"); // HoloMotion: stand on the default pose first (no tracking needed)
    assert_eq!(r.click(t + 0.05, true, 1).events, [events::STAND]);
    r.s.notify_fsm("ACTIVE");
    assert_eq!(r.click(t + 0.10, true, 1).events, [events::STAND], "teleop only toggles to stand");
    r.s.notify_fsm("STAND"); // runtime stand sub-mode: the click asks for teleop
    assert_eq!(r.click(t + 0.15, true, 1).events, [events::ACTIVATE]);
}

#[test]
fn stand_never_freezes_or_requests_hold_without_tracking() {
    let mut r = Rig::primed();
    activate(&mut r, 0.3);
    r.s.notify_fsm("STAND");
    for k in 0..200 {
        let out = r.plain(0.4 + 0.02 * k as f64, false, 0);
        assert!(out.events.is_empty(), "{:?}", out.events);
        assert_eq!(out.telemetry["frozen"], Telemetry::I64(0));
    }
}

#[test]
fn frozen_controller_samples_cannot_complete_a_stop_chord() {
    let mut r = Rig::primed();
    activate(&mut r, 0.30);
    r.tick(0.34, true, 1, |seq| super::tests::batch(seq,
        &[("left", "primary_click", true), ("right", "primary_click", true)], 0.0));
    let input_stamp = r.seq * 1_000_000;
    for k in 1..18 {
        r.seq += 1;
        let mut snap = snapshot(r.seq, r.seq * 1_000_000);
        let f = Arc::make_mut(&mut snap.frame);
        for c in [&mut f.controllers.left, &mut f.controllers.right].into_iter().flatten() {
            c.input.sample_timestamp_ns = input_stamp;
            c.input.values.insert("primary_click".into(), 1.0);
        }
        let out = r.s.poll(OperatorTick { snapshot: Some(&snap), stats: &stats(), inputs: &[], age_s: 0.0,
            invalidation: None, ingress_loss: 0, state: None, now_ns: 0, now: r.t0 + 0.34 + k as f64 * 0.02 });
        assert!(!out.events.iter().any(|e| e == events::ESTOP), "a stale input is not a confirmed hold");
    }
}


#[test]
fn publisher_preserves_50_hz_body_samples_and_deduplicates_only_body_clock() {
    let mut publisher = SkeletonPublisher::new("godot_world", 0.2, 10.0);
    let mut published = Vec::new();
    // Worker polls at 500 Hz. Each of 500 body samples lasts 20 ms.
    // Constant geometry is valid: source sample identity, not pose difference, counts.
    for poll in 0..5000u64 {
        let sample = poll / 10;
        let snap = snapshot(poll + 1, 1_000_000_000 + sample * 20_000_000);
        if let Some(msg) = publisher.decide(Some(&snap), true, 0.0, clock(poll as f64 * 0.002)) {
            assert!(msg.tracking_valid);
            published.push(msg.frame_seq);
        }
    }
    assert_eq!(published.len(), 500);
    assert!(published.windows(2).all(|w| w[1] - w[0] == 10));
}

#[test]
fn upstream_30_hz_reset_to_now_limiter_on_72_hz_ticks_produces_24_hz() {
    // Mirrors read-only Operator xr_tracking_source.gd::_refresh_slow_tracking:
    // interval=33333 us, _last_body_sample_us=now_us on refresh. No interpolation.
    let mut publisher = SkeletonPublisher::new("godot_world", 0.2, 10.0);
    let (mut last_us, mut stamp, mut sent) = (-33333i64, 0u64, 0usize);
    for tick in 0..720u64 {
        let now_us = (tick * 1_000_000 / 72) as i64;
        if now_us - last_us >= 33333 {
            last_us = now_us;
            stamp = 1_000_000_000 + now_us as u64 * 1000;
        }
        let snap = snapshot(tick + 1, stamp);
        if let Some(msg) = publisher.decide(Some(&snap), true, 0.0, clock(now_us as f64 * 1e-6)) {
            assert!(msg.tracking_valid);
            sent += 1;
        }
    }
    assert_eq!(sent, 240); // 10 seconds of 72 Hz snapshots contain only 240 body samples.
}

/// Sticks -> `velocity` for the controller's stand-walk (left move, right turn); the
/// dual-stick stop chord never walks.
#[test]
fn sticks_drive_the_stand_walk_velocity() {
    let mut r = Rig::primed();
    r.s.notify_fsm("STAND");
    let vel = |o: &SourceOutput| o.frame.as_ref().unwrap().velocity.unwrap();
    assert_eq!(vel(&r.plain(0.30, true, 1)), [0.0; 3]);
    let mut pad = snapshot(1, 1).frame.controllers.clone();
    let set = |pad: &mut operator_xr::xr_state::ControllerPair, side: &str, action: &str, v: f64| {
        let c = if side == "left" { &mut pad.left } else { &mut pad.right };
        c.as_mut().unwrap().input.values.insert(action.into(), v);
    };
    set(&mut pad, "left", "primary_y", 1.0);
    set(&mut pad, "left", "primary_x", -1.0);
    set(&mut pad, "right", "primary_x", 1.0);
    r.pad = Some(pad.clone());
    // default mapper: max_speed 0.8, lateral 0.5, yaw_rate 1.2; stick left = +y, stick right = turn right
    let v = vel(&r.plain(0.32, false, 1)); // body tracking lost: sticks still drive
    assert!((v[0] - 0.8).abs() < 1e-6 && (v[1] - 0.5).abs() < 1e-6 && (v[2] + 1.2).abs() < 1e-6, "{v:?}");
    set(&mut pad, "left", "primary_click", 1.0);
    set(&mut pad, "right", "primary_click", 1.0);
    r.pad = Some(pad);
    assert_eq!(vel(&r.plain(0.34, true, 1)), [0.0; 3]);
}

#[test]
fn xr_lateral_profile() {
    let cfg: serde_yaml::Value = serde_yaml::from_str(include_str!("../../../../../configs/profiles/real_g1_holomotion_v21_operator.yaml")).unwrap();
    let mut rig = Rig::new();
    let mut op = OperatorConfig { mode: "holomotion".into(), ..OperatorConfig::default() };
    op.mapper = cfg["sources"]["operator"]["mapper"].clone();
    op.holomotion.blend_in_s = 0.0;
    rig.s = OperatorState::new("operator", op).unwrap();
    rig.s.notify_fsm("HOLD");
    let mut r = Rig::primed_with(rig);
    r.s.notify_fsm("STAND");
    for (i, x) in [-1.0, 0.0, 1.0].into_iter().enumerate() {
        let mut pad = snapshot(1, 1).frame.controllers.clone();
        pad.left.as_mut().unwrap().input.values.insert("primary_x".into(), x);
        r.pad = Some(pad);
        let v = r.plain(0.30 + 0.02 * i as f64, true, 1).frame.unwrap().velocity.unwrap();
        assert_eq!(v, [0.0, (-x * 0.6) as f32 as f64, 0.0]);
    }
}
