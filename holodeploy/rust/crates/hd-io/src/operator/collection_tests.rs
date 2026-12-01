//! Shared collection gestures and SONIC mode adapter, with validated native SDK contexts.
use super::*;
use super::tests::{snapshot, batch};
use hd_core::{events, RobotState};
use state::{OperatorState, OperatorTick};

struct Rig { state: OperatorState, seq: u64, levels: std::collections::BTreeSet<(String, String)> }
impl Rig {
    fn new(mode: &str) -> Self {
        let mut state = OperatorState::new("operator", OperatorConfig { mode: mode.into(), ..Default::default() }).unwrap();
        state.notify_fsm("HOLD");
        let mut rig = Self { state, seq: 0, levels: Default::default() };
        rig.tick(1.0, &[], true);
        rig
    }
    fn tick(&mut self, at: f64, edges: &[(&str, &str, bool)], tracking: bool) -> SourceOutput {
        self.seq += 1;
        for (hand, action, down) in edges {
            let key = (hand.to_string(), action.to_string());
            if *down { self.levels.insert(key); } else { self.levels.remove(&key); }
        }
        let mut snap = snapshot(self.seq, self.seq);
        let frame = Arc::make_mut(&mut snap.frame);
        frame.body.as_mut().unwrap().active = tracking;
        for (hand, action) in &self.levels {
            let c = if hand == "left" { &mut frame.controllers.left } else { &mut frame.controllers.right };
            c.as_mut().unwrap().input.values.insert(action.clone(), 1.0);
        }
        let context = Arc::new(frame.controllers.clone());
        let inputs: Vec<_> = batch(self.seq, edges, 0.0).into_iter().map(|mut event| {
            event.context = Some(context.clone());
            ReceivedInput { event, age_s: 0.0, sampled_at: at }
        }).collect();
        let stats = SessionStats { running: true, connected: true, generation: 1, connection_generation: 1,
            ..Default::default() };
        self.state.poll(OperatorTick { snapshot: Some(&snap), stats: &stats, inputs: &inputs, age_s: 0.0,
            invalidation: None, ingress_loss: 0, state: Some(&RobotState::at_pose(&[0.0; 29])), now_ns: 0, now: at })
    }
    fn click(&mut self, at: f64) -> SourceOutput {
        assert!(self.tick(at, &[("left", "primary_click", true)], true).events.is_empty());
        self.tick(at + 0.02, &[("left", "primary_click", false)], true)
    }
}

#[test]
fn both_policies_emit_the_same_collection_events_without_grips() {
    for mode in ["sonic", "holomotion", "buttons"] {
        let mut r = Rig::new(mode);
        assert_eq!(r.tick(1.1, &[("right", "ax_button", true)], true).events, [events::COLLECT_TOGGLE]);
        assert!(r.tick(1.2, &[], true).events.is_empty());
        r.tick(1.3, &[("right", "ax_button", false)], true);
        assert!(r.tick(1.4, &[("right", "ax_button", true)], true).events.is_empty());
        r.tick(1.5, &[("right", "ax_button", false)], true);
        assert_eq!(r.tick(2.2, &[("right", "by_button", true)], true).events, [events::COLLECT_FAILURE]);
    }
}

#[test]
fn sonic_cycles_planner_and_vr_on_left_release_with_explicit_hold_calibration() {
    let mut r = Rig::new("sonic");
    let out = r.click(1.1);
    assert_eq!(out.events, [events::ACTIVATE]);
    assert!(r.state.ready().is_ok());
    r.state.notify_fsm("ACTIVE");
    let out = r.click(1.2);
    assert_eq!(out.events, [events::REINIT_HEADING]);
    assert!(out.engaged && out.frame.unwrap().vr_3point.is_some());
    let out = r.click(1.3);
    assert_eq!(out.events, [events::REINIT_HEADING]);
    assert!(!out.engaged && out.frame.unwrap().vr_3point.is_none());
    r.state.notify_fsm("DAMPING");
    r.state.notify_fsm("HOLD");
    assert!(r.tick(1.4, &[("left", "primary_click", true)], true).events.is_empty());
    assert!(r.tick(1.42, &[("left", "primary_click", false)], true).events.is_empty());
    assert_eq!(r.click(1.5).events, [events::ACTIVATE]);
}

#[test]
fn dual_stick_stop_is_common_cancels_mode_and_works_with_missing_body_tracking() {
    for mode in ["sonic", "holomotion", "buttons"] {
        let mut r = Rig::new(mode);
        assert!(r.tick(1.1, &[("left", "primary_click", true)], false).events.is_empty());
        assert!(r.tick(1.2, &[("right", "primary_click", true)], false).events.is_empty());
        assert!(r.tick(1.49, &[], false).events.is_empty());
        assert_eq!(r.tick(1.51, &[], false).events, [events::ESTOP]);
        assert!(r.tick(1.6, &[("left", "primary_click", false), ("right", "primary_click", false)], true).events.is_empty());
    }
}


#[test]
fn sonic_tracking_loss_damps_and_cannot_resume_from_a_held_mode_button() {
    let mut r = Rig::new("sonic");
    assert_eq!(r.click(1.1).events, [events::ACTIVATE]);
    r.state.notify_fsm("ACTIVE");
    let out = r.tick(1.2, &[("left", "primary_click", true)], false);
    assert_eq!(out.events, [events::DAMP]);
    assert!(!out.active && r.state.ready().is_err());
    r.state.notify_fsm("DAMPING");
    r.state.notify_fsm("HOLD");
    assert!(r.tick(1.3, &[], true).events.is_empty());
    assert!(r.tick(1.4, &[("left", "primary_click", false)], true).events.is_empty());
    assert_eq!(r.click(1.5).events, [events::ACTIVATE]);
}

#[test]
fn left_click_stands_up_from_passive_damping_or_estop() {
    // Headset-only operation: the left click prepares the robot (STANDUP) like the remote start.
    for mode in ["sonic", "holomotion"] {
        let mut r = Rig::new(mode);
        let mut t = 1.1;
        for fsm in ["PASSIVE", "DAMPING", "ESTOP"] {
            r.state.notify_fsm(fsm);
            r.tick(t - 0.04, &[], true); // neutral sample re-arms the controls after disarm
            assert_eq!(r.click(t).events, [events::STANDUP], "{mode}/{fsm}");
            t += 0.1;
        }
        r.state.notify_fsm("STANDUP");
        assert!(r.click(t).events.is_empty(), "{mode}: STANDUP ignores repeated clicks");
        t += 0.1;
        r.state.notify_fsm("HOLD");
        let want = if mode == "sonic" { events::ACTIVATE } else { events::STAND };
        assert_eq!(r.click(t).events, [want], "{mode}");
        r.state.notify_fsm("ACTIVE");
        let out = r.click(t + 0.1);
        let want = if mode == "sonic" { events::REINIT_HEADING } else { events::STAND };
        assert_eq!(out.events, [want], "{mode}");
    }
}

#[test]
fn planner_never_walks_while_both_sticks_are_clicked() {
    let mut r = Rig::new("sonic");
    assert_eq!(r.click(1.1).events, [events::ACTIVATE]);
    r.state.notify_fsm("ACTIVE");
    // forward stick only: the planner walks
    let walk = r.tick(1.2, &[("left", "primary_y", true)], true);
    assert!(walk.frame.as_ref().unwrap().locomotion.as_ref().unwrap().speed > 0.0);
    // both stick clicks (start of the 0.3 s ESTOP hold) with the stick still deflected
    let out = r.tick(1.25, &[("left", "primary_click", true), ("right", "primary_click", true)], true);
    let loco = out.frame.as_ref().unwrap().locomotion.unwrap();
    assert!(loco.speed <= 0.0 && loco.movement == [0.0; 3], "{loco:?}");
    assert!(!out.events.iter().any(|e| e == events::ESTOP), "not yet 0.3 s");
}

#[test]
fn buttons_mode_cycles_standup_play_hold_without_a_frame_or_tracking() {
    // replay (docs/teleop/holomotion_replay.md): stand up -> play -> rewind -> play ... (never `hold`)
    let mut r = Rig::new("buttons");
    let mut t = 1.1;
    for (fsm, want) in [("PASSIVE", events::STANDUP), ("DAMPING", events::STANDUP),
                        ("ESTOP", events::STANDUP), ("HOLD", events::ACTIVATE),
                        ("ACTIVE", events::HEADSET_CYCLE), ("STAND", events::HEADSET_CYCLE),
                        ("ACTIVE", events::HEADSET_CYCLE),
                        ("HOLD", events::ACTIVATE)] {
        r.state.notify_fsm(fsm);
        r.tick(t - 0.04, &[], false); // neutral sample (re-arms after a protective disarm); no body tracking
        let out = r.tick(t, &[("left", "primary_click", true)], false);
        assert!(out.events.is_empty(), "{fsm}: acts on release only");
        let out = r.tick(t + 0.02, &[("left", "primary_click", false)], false);
        assert_eq!(out.events, [want], "{fsm}");
        assert!(out.frame.is_none() && !out.active && !out.engaged, "{fsm}: never a command frame");
        assert_eq!(out.info["input_status"], state::BUTTONS_READY);
        t += 0.1;
    }
    r.state.notify_fsm("STANDUP");
    assert!(r.click(t).events.is_empty(), "STANDUP ignores clicks");
}

#[test]
fn buttons_mode_never_gates_activation_and_never_damps_on_headset_loss() {
    let mut r = Rig::new("buttons");
    r.state.notify_fsm("ACTIVE");
    let snap = super::tests::snapshot(r.seq + 1, r.seq + 1);
    let lost = SessionStats { running: true, connected: false, generation: 1, connection_generation: 1,
        ..Default::default() };
    let out = r.state.poll(OperatorTick { snapshot: Some(&snap), stats: &lost, inputs: &[], age_s: 0.0,
        invalidation: None, ingress_loss: 0, state: None, now_ns: 0, now: 2.0 });
    assert!(out.events.is_empty(), "headset loss: no DAMP / HOLD (the remote keeps the control)");
    assert!(out.frame.is_none());
    assert_eq!(out.info["input_status"], "Operator disconnected");
    assert!(r.state.ready().is_ok(), "the remote's A must stay possible without the headset");
    // reconnect: a held left click cannot fire; a neutral sample re-arms
    assert!(r.tick(2.1, &[("left", "primary_click", true)], false).events.is_empty());
    assert!(r.tick(2.12, &[("left", "primary_click", false)], false).events.is_empty());
    assert_eq!(r.click(2.2).events, [events::HEADSET_CYCLE]);
}

#[test]
fn buttons_mode_config_is_checked() {
    let cfg = |extra: &str| serde_yaml::from_str::<serde_yaml::Value>(&format!(
        "{{kind: operator_xr, role: human, mode: buttons{extra}}}")).unwrap();
    assert!(OperatorConfig::from_value(&cfg("")).is_ok());
    assert!(OperatorConfig::from_value(&cfg(", controls: legacy")).is_err());
    let session = |streams: &str| format!(", session: {{name: holodeploy, streams: [{streams}]}}");
    assert!(OperatorConfig::from_value(&cfg(&session("head, controllers"))).is_ok());
    assert!(OperatorConfig::from_value(&cfg(&session("head, body"))).is_err());
}
