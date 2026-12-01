use super::*;
use hd_core::{events, FrameMode};
use operator_xr::{xr_state::{BodyState, ControllerInput, ControllerPair, ControllerState, TrackedJoint, TrackedPose}, XrStateFrame};
use state::{OperatorState, OperatorTick};

pub(super) fn snapshot(seq: u64, stamp: u64) -> FrameSnapshot {
    let pose = || TrackedPose { valid: true, sample_timestamp_ns: stamp,
        position: [0.0, 1.0, 0.0], ..TrackedPose::default() };
    let controller = || ControllerState {
        pose: pose(), input: ControllerInput { sample_timestamp_ns: stamp,
            values: ["primary_y", "primary_x", "ax_button", "by_button", "primary_click", "grip", "trigger"].into_iter().map(|k| (k.into(), 0.0)).collect() },
        interaction_profile: "pico".into(),
    };
    FrameSnapshot {
        generation: 1, connection_generation: 1, receive_sequence: seq,
        received_timestamp_ns: 1_000_000_000, connected: true, input_present: Some([true, true]),
        frame: Arc::new(XrStateFrame {
            frame_id: seq, timestamp_ns: stamp, coordinate_space: "godot_world".into(),
            controllers: ControllerPair { left: Some(controller()), right: Some(controller()) },
            body: Some(BodyState { active: true, sample_timestamp_ns: stamp,
                joint_set: "pico_bd_24".into(), body_flags: 0,
                joints: (0..24).map(|i| TrackedJoint {
                    joint: i, flags: 3, tracked: true, radius_m: 0.0,
                    pose: TrackedPose { position: [i as f64 * 0.01, 1.0, 0.0], ..pose() },
                }).collect(),
            }), ..XrStateFrame::default()
        }), ..FrameSnapshot::default()
    }
}
fn stats() -> SessionStats {
    SessionStats { running: true, connected: true, generation: 1, connection_generation: 1,
        ..SessionStats::default() }
}
pub(super) fn batch(seq: u64, actions: &[(&str, &str, bool)], grip: f64) -> Vec<InputEvent> {
    let mut pair = snapshot(seq, seq).frame.controllers.clone();
    pair.left.as_mut().unwrap().input.values.insert("grip".into(), grip);
    for (hand, action, pressed) in actions {
        let c = if *hand == "left" { &mut pair.left } else { &mut pair.right };
        c.as_mut().unwrap().input.values.insert((*action).into(), f64::from(*pressed));
    }
    let context = Arc::new(pair);
    actions.iter().enumerate().map(|(i, (hand, action, pressed))| InputEvent {
        generation: 1, connection_generation: 1, receive_sequence: seq,
        frame_id: seq, timestamp_ns: seq, received_timestamp_ns: 1_000_000_000,
        hand: (*hand).into(), action: (*action).into(), pressed: *pressed,
        context: Some(context.clone()), context_input_present: [true, true],
        event_index: i, event_count: actions.len(), ..InputEvent::default()
    }).collect()
}
fn edge(seq: u64, hand: &str, action: &str, pressed: bool) -> InputEvent {
    batch(seq, &[(hand, action, pressed)], 0.0).remove(0)
}
fn abxy(seq: u64, pressed: bool) -> Vec<InputEvent> {
    batch(seq, &[("left", "ax_button", pressed), ("left", "by_button", pressed),
        ("right", "ax_button", pressed), ("right", "by_button", pressed)], 0.0)
}
fn poll(s: &mut OperatorState, snap: &FrameSnapshot, stats: &SessionStats, input: &[InputEvent], now: f64) -> SourceOutput {
    let input: Vec<_> = input.iter().cloned().map(|event| ReceivedInput { event, age_s: 0.0, sampled_at: now }).collect();
    s.poll(OperatorTick { snapshot: Some(snap), stats, inputs: &input, age_s: 0.0, invalidation: None,
        ingress_loss: 0, state: Some(&RobotState::at_pose(&[0.0; 29])), now_ns: 10, now })
}
fn calibrated() -> OperatorState {
    let mut s = OperatorState::new("operator", OperatorConfig { controls: "legacy".into(), ..OperatorConfig::default() }).unwrap();
    s.notify_fsm("HOLD");
    assert!(!poll(&mut s, &snapshot(1, 1), &stats(), &[], 1.0).active);
    let out = poll(&mut s, &snapshot(2, 2), &stats(), &abxy(2, true), 1.01);
    assert!(out.events.contains(&events::ACTIVATE.into()));
    assert!(out.active && s.ready().is_ok());
    s.notify_fsm("ACTIVE");
    poll(&mut s, &snapshot(3, 3), &stats(), &abxy(3, false), 1.02);
    s
}

#[test]
fn measured_calibration_planner_and_takeover() {
    let mut s = calibrated();
    let mut snap = snapshot(4, 4);
    Arc::make_mut(&mut snap.frame).controllers.left.as_mut().unwrap().input.values.insert("primary_y".into(), 1.0);
    let out = poll(&mut s, &snap, &stats(), &[edge(4, "left", "primary_click", true)], 1.03);
    assert!(out.active && out.engaged);
    let f = out.frame.unwrap();
    assert_eq!(f.mode, FrameMode::Teleop);
    assert!(f.locomotion.unwrap().speed > 0.0);
    let actual = f.vr_3point.unwrap();
    let reference = s.fk.poses(&[0.0; 29]).unwrap();
    for (a,e) in actual.left_wrist.pos.iter().zip(reference[0].pos) { assert!((a-e).abs() < 1e-10); }
    poll(&mut s, &snapshot(5, 5), &stats(), &[edge(5,"left","primary_click",false)], 1.04);
    let out = poll(&mut s, &snapshot(6, 6), &stats(), &[edge(6,"left","primary_click",true)], 1.05);
    assert!(out.active && !out.engaged);
    assert!(out.frame.unwrap().vr_3point.is_none());
    assert!(out.events.contains(&events::REINIT_HEADING.into()));
}

#[test]
fn disconnect_stale_and_reconnect_require_explicit_calibration() {
    let mut s = calibrated();
    let mut off = stats(); off.connected = false;
    let out = poll(&mut s, &snapshot(4, 4), &off, &[], 1.03);
    assert_eq!(out.events, vec![events::DAMP]);
    assert!(!out.active && !out.engaged && s.ready().is_err());
    // A retained old frame cannot restore readiness.
    let out = poll(&mut s, &snapshot(4, 4), &stats(), &[], 1.04);
    assert!(!out.active);
    assert!(out.events.is_empty());
    s.notify_fsm("HOLD");
    let mut replacement = snapshot(5, 5);
    replacement.connection_generation = 2;
    let mut newer = stats(); newer.connection_generation = 2;
    let out = poll(&mut s, &replacement, &newer, &abxy(2, true), 1.05);
    assert!(!out.events.contains(&events::ACTIVATE.into()));
    assert!(!out.active);
    poll(&mut s, &replacement, &newer, &[], 1.055); // neutral sample re-arms controls
    let mut fresh_edges = abxy(5, true);
    for e in &mut fresh_edges { e.connection_generation = 2; }
    let out = poll(&mut s, &replacement, &newer, &fresh_edges, 1.06);
    assert!(out.active);
    // Frame age uses the host receiver clock, not headset time.
    let out = s.poll(OperatorTick { snapshot: Some(&replacement), stats: &newer, inputs: &[],
        age_s: 0.44, invalidation: None, ingress_loss: 0, state: None, now_ns: 0, now: 1.5 });
    assert!(!out.active && s.ready().is_err());
}

#[test]
fn changed_epoch_while_active_damps_even_if_new_frame_is_valid() {
    let mut s = calibrated();
    let mut replacement = snapshot(4, 4); replacement.connection_generation = 2;
    let mut newer = stats(); newer.connection_generation = 2;
    let out = poll(&mut s, &replacement, &newer, &[], 1.03);
    assert_eq!(out.events, vec![events::DAMP]);
    assert!(!out.active);
}

#[test]
fn held_buttons_on_new_connection_do_not_activate() {
    let mut s = OperatorState::new("operator", OperatorConfig { controls: "legacy".into(), ..OperatorConfig::default() }).unwrap();
    s.notify_fsm("HOLD");
    let mut snap = snapshot(1, 1);
    let frame = Arc::make_mut(&mut snap.frame);
    for c in [&mut frame.controllers.left, &mut frame.controllers.right].into_iter().flatten() {
        c.input.values.extend([("ax_button".into(), 1.0), ("by_button".into(), 1.0)]);
    }
    let out = poll(&mut s, &snap, &stats(), &abxy(1, true), 1.0);
    assert!(!out.active && out.events.is_empty());
    poll(&mut s, &snapshot(2, 2), &stats(), &abxy(2, false), 1.01);
    assert!(poll(&mut s, &snapshot(3, 3), &stats(), &abxy(3, true), 1.02).active);
}

#[test]
fn frozen_body_bad_layout_and_event_overflow_fail_closed() {
    let mut s = calibrated();
    let mut frozen = snapshot(4, 4);
    Arc::make_mut(&mut frozen.frame).body.as_mut().unwrap().sample_timestamp_ns = 3;
    let out = poll(&mut s, &frozen, &stats(), &[], 1.3);
    assert!(!out.active && out.events.contains(&events::DAMP.into()));
    let mut s = calibrated();
    let mut bad = snapshot(4, 4);
    Arc::make_mut(&mut bad.frame).body.as_mut().unwrap().joints[23].joint = 22;
    let out = poll(&mut s, &bad, &stats(), &[], 1.03);
    assert!(!out.active && s.ready().is_err());
    let mut s = calibrated();
    let mut lost = stats(); lost.input_events_dropped = 1;
    let out = poll(&mut s, &snapshot(4, 4), &lost, &abxy(4, true), 1.03);
    assert_eq!(out.events, vec![events::DAMP]);
    assert!(!out.active);
}

#[test]
fn short_press_queue_is_consumed_once_without_latest_button_levels() {
    let mut s = calibrated();
    let input = vec![edge(4,"left","primary_click",true), edge(5,"left","primary_click",false)];
    let out = poll(&mut s, &snapshot(5, 5), &stats(), &input, 1.04);
    assert!(out.engaged); // latest snapshot already has neutral controller levels
    let out = poll(&mut s, &snapshot(5, 5), &stats(), &[], 1.05);
    assert!(out.engaged);
    assert!(out.events.is_empty());
}

#[test]
fn calibration_tracks_quaternion_sign_and_robot_order() {
    let mut s = calibrated();
    let mut snap = snapshot(4, 4);
    let frame = Arc::make_mut(&mut snap.frame);
    for j in &mut frame.body.as_mut().unwrap().joints { j.pose.rotation[3] = -1.0; }
    assert!(poll(&mut s, &snap, &stats(), &[], 1.03).active);
    let mut robot = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
    assert!(s.fk.validate_robot(&robot).is_ok());
    robot.joint_names.swap(0, 1);
    assert!(s.fk.validate_robot(&robot).is_err());
}

#[test]
fn config_rejects_unknown_keys_invalid_timeout_and_missing_body_request() {
    for text in ["{kind: operator_xr, host: localhost}", "{kind: operator_xr, timeout_s: 0}",
                 "{kind: operator_xr, coordinate_space: unknown}",
                 "{kind: operator_xr, session: {streams: [controllers]}}"] {
        assert!(OperatorConfig::from_value(&serde_yaml::from_str(text).unwrap()).is_err(), "{text}");
    }
}

#[test]
fn frame_chords_take_precedence_over_recording_and_report_unsupported_smpl() {
    let mut s = calibrated();
    let mut snap = snapshot(4, 4);
    Arc::make_mut(&mut snap.frame).controllers.left.as_mut().unwrap().input.values.insert("grip".into(), 1.0);
    let out = poll(&mut s, &snap, &stats(), &abxy(4, true), 1.03);
    assert_eq!(out.events, vec![events::DAMP]);
    let mut s = calibrated();
    let out = poll(&mut s, &snapshot(4, 4), &stats(),
        &batch(4, &[("left","ax_button",true), ("right","ax_button",true)], 0.0), 1.03);
    assert!(out.notices.iter().any(|n| n.contains("SMPL")));
    assert!(out.active && !out.engaged && out.events.is_empty());
}

#[test]
fn historical_grip_and_chord_priority_are_independent_of_latest_and_edge_order() {
    let mut s = calibrated();
    let mut queued = batch(4, &[("right", "ax_button", true)], 1.0);
    queued.extend(batch(5, &[("right", "ax_button", false)], 0.0));
    let out = poll(&mut s, &snapshot(6, 6), &stats(), &queued, 1.04);
    assert_eq!(out.events, vec![events::EPISODE_TOGGLE]);
    assert!(poll(&mut s, &snapshot(7, 7), &stats(), &[], 1.05).events.is_empty());
    let mut queued = batch(8, &[("left", "ax_button", true), ("left", "by_button", true),
        ("right", "ax_button", true), ("right", "by_button", true)], 1.0);
    queued.reverse();
    queued.extend(batch(9, &[("right", "ax_button", true)], 1.0));
    let out = poll(&mut s, &snapshot(9, 9), &stats(), &queued, 1.06);
    assert_eq!(out.events, vec![events::DAMP]);
    assert!(!out.active);
}

#[test]
fn partial_groups_wait_for_completion_and_bad_metadata_damps() {
    let mut s = calibrated();
    let mut group = abxy(4, true);
    group.reverse();
    let out = poll(&mut s, &snapshot(4, 4), &stats(), &group[..2], 1.03);
    assert!(out.active && out.events.is_empty());
    let out = poll(&mut s, &snapshot(5, 5), &stats(), &group[2..], 1.04);
    assert_eq!(out.events, vec![events::DAMP]);
    for case in 0..5 {
        let mut s = calibrated();
        let mut group = abxy(4, true);
        match case {
            0 => group[1].event_index = group[0].event_index,
            1 => group[1].context_input_present = [false, true],
            2 => group[1].context = Some(Arc::new(snapshot(5, 5).frame.controllers.clone())),
            3 => group[0].event_count = 0,
            _ => { group.truncate(1); group.push(edge(5, "left", "primary_click", true)); }
        }
        let out = poll(&mut s, &snapshot(5, 5), &stats(), &group, 1.04);
        assert_eq!(out.events, vec![events::DAMP], "case {case}");
        assert!(!out.active && s.ready().is_err());
    }
}

#[test]
fn missing_empty_and_legacy_inputs_require_neutral_then_new_calibration() {
    for case in 0..5 {
        let mut s = calibrated();
        let mut snap = snapshot(4, 4);
        match case {
            0 => snap.input_present = None,
            1 => snap.input_present = Some([false, true]),
            2 => Arc::make_mut(&mut snap.frame).controllers.left.as_mut().unwrap().input.values.clear(),
            3 => { Arc::make_mut(&mut snap.frame).controllers.left.as_mut().unwrap().input.values.remove("ax_button"); }
            _ => Arc::make_mut(&mut snap.frame).controllers.left = None,
        }
        assert_eq!(poll(&mut s, &snap, &stats(), &[], 1.03).events, vec![events::DAMP]);
        s.notify_fsm("HOLD");
        let mut held = snapshot(5, 5);
        let ctx = abxy(5, true)[0].context.clone().unwrap();
        Arc::make_mut(&mut held.frame).controllers = (*ctx).clone();
        assert!(!poll(&mut s, &held, &stats(), &abxy(5, true), 1.04).active);
        poll(&mut s, &snapshot(6, 6), &stats(), &abxy(6, false), 1.05);
        assert!(poll(&mut s, &snapshot(7, 7), &stats(), &abxy(7, true), 1.06).active);
    }
}

#[test]
fn baseline_exhaustion_and_resume_clear_active_state() {
    for resume in [false, true] {
        let mut s = calibrated();
        let mut health = stats();
        health.input_baseline_exhausted = !resume;
        health.input_baseline_overflows = u64::from(!resume);
        let out = s.poll(OperatorTick { snapshot: Some(&snapshot(4, 4)), stats: &health,
            inputs: &[], age_s: 0.0, invalidation: resume.then_some("host resumed"), ingress_loss: 0,
            state: None, now_ns: 0, now: 1.03 });
        assert_eq!(out.events, vec![events::DAMP]);
        assert!(!out.active && s.ready().is_err());
    }
}

#[test]
fn stale_event_group_cannot_act_on_a_fresh_latest_snapshot() {
    let mut s = calibrated();
    let input = [ReceivedInput { event: edge(4, "left", "primary_click", true),
        age_s: 0.3, sampled_at: 1.03 }];
    let out = s.poll(OperatorTick { snapshot: Some(&snapshot(5, 5)), stats: &stats(), inputs: &input,
        age_s: 0.0, invalidation: None, ingress_loss: 0, state: None, now_ns: 0, now: 1.03 });
    assert_eq!(out.events, vec![events::DAMP]);
    assert!(!out.engaged && !out.active);
}

#[test]
fn held_abxy_after_damp_requires_neutral_then_a_new_press() {
    let mut s = calibrated();
    assert_eq!(poll(&mut s, &snapshot(4, 4), &stats(), &abxy(4, true), 1.03).events, vec![events::DAMP]);
    s.notify_fsm("DAMPING");
    s.notify_fsm("STANDUP");
    s.notify_fsm("HOLD");
    // SDK observes no new ABXY transition: only primary_click rises while
    // the original ABXY chord remains held across the mode changes.
    let mut group = batch(5, &[("left", "ax_button", true), ("left", "by_button", true),
        ("right", "ax_button", true), ("right", "by_button", true),
        ("left", "primary_click", true)], 0.0);
    let mut click = group.pop().unwrap();
    click.event_index = 0; click.event_count = 1;
    let mut held = snapshot(5, 5);
    Arc::make_mut(&mut held.frame).controllers = (**click.context.as_ref().unwrap()).clone();
    let out = poll(&mut s, &held, &stats(), &[click], 1.04);
    assert!(!out.events.contains(&events::ACTIVATE.into()), "held ABXY reactivated: {:?}", out.events);
    assert!(!out.active && !out.engaged && s.ready().is_err());
    // Releasing only one key is not a complete neutral sample.
    let pair = Arc::make_mut(&mut held.frame);
    pair.controllers.left.as_mut().unwrap().input.values.insert("ax_button".into(), 0.0);
    held.receive_sequence = 6;
    assert!(!poll(&mut s, &held, &stats(), &[], 1.05).active);
    let out = poll(&mut s, &snapshot(7, 7), &stats(), &abxy(7, false), 1.06);
    assert!(!out.active && out.events.is_empty());
    let out = poll(&mut s, &snapshot(8, 8), &stats(), &abxy(8, true), 1.07);
    assert!(out.active && s.ready().is_ok());
    assert_eq!(out.events, vec![events::ACTIVATE]);
    assert!(poll(&mut s, &snapshot(8, 8), &stats(), &[], 1.08).events.is_empty());
}

#[test]
fn external_protective_modes_require_neutral_then_new_calibration() {
    for mode in ["DAMPING", "ESTOP", "PASSIVE"] {
        let mut s = calibrated();
        s.notify_fsm(mode);
        assert!(s.ready().is_err(), "{mode}");
        s.notify_fsm("STANDUP");
        s.notify_fsm("HOLD");
        let mut held = snapshot(4, 4);
        Arc::make_mut(&mut held.frame).controllers = (**abxy(4, true)[0].context.as_ref().unwrap()).clone();
        let out = poll(&mut s, &held, &stats(), &abxy(4, true), 1.03);
        assert!(!out.active && out.events.is_empty(), "{mode}");
        assert!(s.ready().is_err(), "{mode}");
        let out = poll(&mut s, &snapshot(5, 5), &stats(), &abxy(5, false), 1.04);
        assert!(!out.active && out.events.is_empty(), "{mode}");
        let out = poll(&mut s, &snapshot(6, 6), &stats(), &abxy(6, true), 1.05);
        assert!(out.active && s.ready().is_ok(), "{mode}");
        assert_eq!(out.events, vec![events::ACTIVATE], "{mode}");
        assert_eq!(out.info["contract_version"], CONTRACT_VERSION);
        assert_eq!(CONTRACT_VERSION, "holodeploy.operator_xr/7");
    }
}
