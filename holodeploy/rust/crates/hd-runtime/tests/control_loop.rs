//! Control-loop behaviour with NullHal + MockController + ScriptedSource + MemorySink.

use std::collections::BTreeMap;
use std::time::Duration;

use hd_core::{CommandSource, RobotSpec, RuntimeHandle};
use hd_runtime::testing::{MemorySink, MockController, MockProbe};
use hd_runtime::{CommandArbiter, ControlLoop, Mode, NullHal, NullHalProbe, ScriptedSource};
use serde_yaml::Value;

const HZ: f64 = 50.0;

fn g1() -> RobotSpec {
    RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap()
}

fn yaml(s: &str) -> Value {
    serde_yaml::from_str(s).unwrap()
}

struct Sys {
    lp: ControlLoop,
    hal: NullHalProbe,
    ctrl: MockProbe,
    sink: MemorySink,
}

/// Lockstep system. `sources`: list of `(name, yaml cfg)`.
fn build(sources: &[(&str, &str)], arbiter: &str, runtime: &str, knee_offset: f64) -> Sys {
    let g = g1();
    let mut dq = g.stand_q.clone();
    dq[3] += knee_offset;
    let ctrl = MockController::new("mock", HZ, dq, g.stand_kp.clone(), g.stand_kd.clone());
    let cprobe = ctrl.probe();
    let hal = NullHal::new(&g).lockstep(true);
    let hprobe = hal.probe();
    let srcs: Vec<Box<dyn CommandSource>> = sources
        .iter()
        .map(|(n, c)| Box::new(ScriptedSource::from_value(n, &yaml(c)).unwrap()) as Box<dyn CommandSource>)
        .collect();
    let arb = CommandArbiter::for_sources(&yaml(arbiter), &srcs).unwrap();
    let sink = MemorySink::new();
    let mut rt = yaml(runtime);
    if rt.is_null() {
        rt = yaml("{}");
    }
    rt.as_mapping_mut().unwrap().insert("verbose".into(), false.into());
    let lp = ControlLoop::new(g, Box::new(hal), Box::new(ctrl), srcs, arb, Some(Box::new(sink.clone())), &rt)
        .unwrap();
    Sys { lp, hal: hprobe, ctrl: cprobe, sink }
}

fn run_s(lp: &mut ControlLoop, s: f64) {
    for _ in 0..(s * HZ).round() as usize {
        lp.tick();
    }
}

const STANDUP_ACTIVATE: &str = "{role: human, steps: [{t: 0.1, events: [standup]}, {t: 3.5, events: [activate, episode_start]}]}";

#[test]
fn standup_hold_activate_restand() {
    let script = "{role: human, steps: [{t: 0.1, events: [standup]}, {t: 3.5, events: [activate]}, \
                  {t: 5.0, events: [hold]}, {t: 9.0, events: [activate]}]}";
    let mut s = build(&[("script", script)], "{}", "{}", 0.3);
    let stand = s.lp.robot().stand_q.clone();
    // PASSIVE: nothing commanded, lockstep HAL gets zero torque
    run_s(&mut s.lp, 0.1);
    assert_eq!(s.lp.mode(), Mode::Passive);
    assert!(s.lp.last_cmd().is_none());
    assert!(s.hal.lock().last_cmd.as_ref().unwrap().kd.iter().all(|&k| k == 0.0));
    // standup at t=0.1; smoothstep midpoint after 1.5 s
    run_s(&mut s.lp, 0.02);
    assert_eq!(s.lp.mode(), Mode::Standup);
    run_s(&mut s.lp, 1.5);
    let q = &s.lp.last_cmd().unwrap().q;
    assert!((q[3] - (stand[3] + 0.15)).abs() < 1e-9, "midpoint {}", q[3] - stand[3]);
    assert_eq!(s.lp.last_cmd().unwrap().kp, s.lp.robot().stand_kp);
    run_s(&mut s.lp, 1.6);
    assert_eq!(s.lp.mode(), Mode::Hold);
    assert!((s.lp.last_cmd().unwrap().q[3] - (stand[3] + 0.3)).abs() < 1e-12);
    run_s(&mut s.lp, 0.4); // t = 3.62
    assert_eq!(s.lp.mode(), Mode::Active);
    assert_eq!(s.ctrl.lock().resets, 1);
    run_s(&mut s.lp, 1.5); // hold at 5.0 -> STANDUP (restand) -> HOLD at 8.0
    assert_eq!(s.lp.mode(), Mode::Standup);
    run_s(&mut s.lp, 3.0);
    assert_eq!(s.lp.mode(), Mode::Hold);
    run_s(&mut s.lp, 1.0);
    assert_eq!(s.lp.mode(), Mode::Active);
    assert_eq!(s.ctrl.lock().resets, 2);
    let tr = &s.lp.stats().transitions;
    assert_eq!(
        tr,
        &[
            "PASSIVE -> STANDUP (standup)",
            "STANDUP -> HOLD (standup complete)",
            "HOLD -> ACTIVE (activate)",
            "ACTIVE -> STANDUP (hold)",
            "STANDUP -> HOLD (standup complete)",
            "HOLD -> ACTIVE (activate)",
        ]
    );
    assert_eq!(s.hal.lock().modes, ["STANDUP", "HOLD", "ACTIVE", "STANDUP", "HOLD", "ACTIVE"]);
}

#[test]
fn estop_on_controller_error_then_passive() {
    let mut s = build(&[("script", STANDUP_ACTIVATE)], "{}", "{}", 0.0);
    run_s(&mut s.lp, 4.0);
    assert_eq!(s.lp.mode(), Mode::Active);
    s.ctrl.lock().fail_step = true;
    s.lp.tick();
    assert_eq!(s.lp.mode(), Mode::Estop);
    assert_eq!(s.lp.stats().last_fault.as_deref(), Some("controller: injected controller failure"));
    let c = s.lp.last_cmd().unwrap();
    assert!(c.kp.iter().all(|&k| k == 0.0) && c.kd == s.lp.robot().damping_kd);
    // latched: damp ignored during the damping window, then PASSIVE
    s.lp.post_event("damp", BTreeMap::new());
    s.lp.tick();
    assert_eq!(s.lp.mode(), Mode::Estop);
    run_s(&mut s.lp, 2.0);
    assert_eq!(s.lp.mode(), Mode::Passive);
    assert!(s.lp.last_cmd().is_none());
    // episode auto-stopped with failure on the fault
    let sk = s.sink.lock();
    assert_eq!(sk.episodes.len(), 1);
    assert_eq!(sk.episodes[0].outcome.as_deref(), Some("failure"));
    assert!(sk.episodes[0].finished);
}

#[test]
fn estop_on_controller_panic_and_nan() {
    let mut s = build(&[("script", STANDUP_ACTIVATE)], "{}", "{}", 0.0);
    run_s(&mut s.lp, 4.0);
    s.ctrl.lock().panic_step = true;
    s.lp.tick();
    assert_eq!(s.lp.mode(), Mode::Estop);
    assert!(s.lp.stats().last_fault.as_deref().unwrap().contains("panic"));

    let mut s = build(&[("script", STANDUP_ACTIVATE)], "{}", "{}", 0.0);
    run_s(&mut s.lp, 4.0);
    s.ctrl.lock().nan_output = true;
    s.lp.tick();
    assert_eq!(s.lp.mode(), Mode::Estop);
    assert_eq!(s.lp.stats().last_fault.as_deref(), Some("non-finite joint command"));
    assert!(s.hal.lock().last_cmd.as_ref().unwrap().is_finite());
}

#[test]
fn estop_on_tilt_only_when_active() {
    let mut s = build(&[("script", STANDUP_ACTIVATE)], "{}", "{}", 0.0);
    s.hal.lock().base_quat = [0.5, 0.866, 0.0, 0.0]; // ~120 deg
    run_s(&mut s.lp, 3.4);
    assert_eq!(s.lp.mode(), Mode::Hold); // tilt is only checked while ACTIVE
    // level for the activation (guard.activate_max_tilt_rad refuses a tilted body),
    // tilt again once ACTIVE
    s.hal.lock().base_quat = [1.0, 0.0, 0.0, 0.0];
    run_s(&mut s.lp, 0.2);
    assert_eq!(s.lp.mode(), Mode::Active);
    s.hal.lock().base_quat = [0.5, 0.866, 0.0, 0.0];
    run_s(&mut s.lp, 0.1);
    assert_eq!(s.lp.mode(), Mode::Estop);
    assert!(s.lp.stats().last_fault.as_deref().unwrap().starts_with("tilt 120 deg > 57"));
    assert!(s.lp.stats().transitions.last().unwrap().contains("ACTIVE -> ESTOP (fault: tilt"));
}

#[test]
fn estop_on_stale_or_missing_state() {
    let mut s = build(&[("script", STANDUP_ACTIVATE)], "{}", "{}", 0.0);
    run_s(&mut s.lp, 1.0);
    assert_eq!(s.lp.mode(), Mode::Standup);
    s.hal.lock().stamp_lag_ns = 200_000_000;
    s.lp.tick();
    assert_eq!(s.lp.mode(), Mode::Estop);
    assert_eq!(s.lp.stats().last_fault.as_deref(), Some("robot state stale (200 ms)"));

    let mut s = build(&[("script", STANDUP_ACTIVATE)], "{}", "{}", 0.0);
    run_s(&mut s.lp, 1.0);
    s.hal.lock().no_state = true;
    s.lp.tick();
    assert_eq!(s.lp.mode(), Mode::Estop);
    assert_eq!(s.lp.stats().last_fault.as_deref(), Some("no robot state"));
    assert!(s.lp.last_cmd().is_none());
}

#[test]
fn activation_refused_when_far_from_default() {
    let mut s = build(&[("script", STANDUP_ACTIVATE)], "{}", "{activate_max_error_rad: 0.4}", 0.0);
    run_s(&mut s.lp, 3.3);
    assert_eq!(s.lp.mode(), Mode::Hold);
    let mut q = s.lp.target_q().to_vec();
    q[3] += 0.45;
    q[20] += 2.0; // arms are not checked
    s.hal.lock().q = Some(q);
    run_s(&mut s.lp, 0.5);
    assert_eq!(s.lp.mode(), Mode::Hold);
    let last = s.lp.fsm().history.last().unwrap();
    assert_eq!(last.reason, "activate refused: left_knee_joint off default by 0.45 rad");
    assert_eq!((last.src, last.dst), (Mode::Hold, Mode::Hold));
    // back near default -> activation accepted
    let mut q = s.lp.target_q().to_vec();
    q[3] += 0.3;
    s.hal.lock().q = Some(q);
    s.lp.post_event("activate", BTreeMap::new());
    s.lp.tick();
    assert_eq!(s.lp.mode(), Mode::Active);
}

#[test]
fn activate_waits_for_controller_readiness() {
    let mut s = build(&[("script", STANDUP_ACTIVATE)], "{}", "{activate_wait_s: 1.0}", 0.0);
    run_s(&mut s.lp, 3.3);
    assert_eq!(s.lp.mode(), Mode::Hold);
    s.ctrl.lock().not_ready = Some("planner plan not ready (preparing)".into());
    run_s(&mut s.lp, 0.5); // activate at 3.5 is held
    assert_eq!(s.lp.mode(), Mode::Hold);
    s.ctrl.lock().not_ready = None; // plan ready -> the held activate goes through
    s.lp.tick();
    assert_eq!(s.lp.mode(), Mode::Active);
    assert_eq!(s.ctrl.lock().resets, 1);
    // never ready -> refused after activate_wait_s, with the controller's reason
    s.lp.post_event("hold", BTreeMap::new());
    run_s(&mut s.lp, 3.2);
    assert_eq!(s.lp.mode(), Mode::Hold);
    s.ctrl.lock().not_ready = Some("planner plan stale".into());
    s.lp.post_event("activate", BTreeMap::new());
    run_s(&mut s.lp, 0.9);
    assert_eq!(s.lp.mode(), Mode::Hold);
    run_s(&mut s.lp, 0.2);
    assert_eq!(s.lp.mode(), Mode::Hold);
    assert_eq!(s.lp.fsm().history.last().unwrap().reason, "activate refused: planner plan stale");
    assert_eq!(s.ctrl.lock().resets, 1);
}

#[test]
fn episodes_auto_stop_and_handle_events() {
    let script = "{role: human, steps: [{t: 0.1, events: [standup]}, {t: 3.5, events: [activate, episode_start]}, \
                  {t: 4.0, events: [hold]}, {t: 7.5, events: [activate]}, {t: 8.0, events: [damp]}]}";
    let mut s = build(&[("script", script)], "{}", "{}", 0.0);
    let h = s.lp.handle();
    run_s(&mut s.lp, 7.0);
    // ACTIVE -> STANDUP (hold) keeps recording
    assert!(s.sink.lock().current.is_some());
    run_s(&mut s.lp, 1.1); // damp from ACTIVE -> stop with outcome None
    assert_eq!(s.lp.mode(), Mode::Damping);
    {
        let sk = s.sink.lock();
        assert!(sk.current.is_none());
        assert_eq!(sk.episodes[0].outcome, None);
        assert_eq!(sk.episodes[0].meta.mode, "teleop");
        // recorded outside ACTIVE too (record_outside_active default true)
        assert!(sk.episodes[0].ticks.iter().any(|t| t.fsm == Mode::Standup.code()));
        assert!(sk.episodes[0].ticks.iter().all(|t| t.joint_cmd.is_some()));
    }
    // label via handle (queued, applied next tick)
    assert!(h.label_last("success"));
    // start with payload via handle, stop via toggle
    h.post_event("episode_start", BTreeMap::from([("task".into(), "pick".into()), ("operator".into(), "yy".into())]));
    s.lp.tick();
    assert_eq!(s.sink.lock().episodes[0].outcome.as_deref(), Some("success"));
    let st: serde_json::Value = serde_json::from_str(&h.status_json()).unwrap();
    assert_eq!(st["recording"], true);
    assert_eq!(st["episode"], "ep0001");
    assert_eq!(st["last_episode"], "ep0000");
    h.post("episode_toggle");
    s.lp.tick();
    h.post("episode_failure"); // not recording -> labels last
    s.lp.tick();
    let sk = s.sink.lock();
    assert_eq!(sk.episodes[1].meta.task.as_deref(), Some("pick"));
    assert_eq!(sk.episodes[1].meta.operator.as_deref(), Some("yy"));
    assert_eq!(sk.episodes[1].outcome.as_deref(), Some("failure"));
    // operator events logged, posted episode events are not
    let ops: Vec<&str> =
        sk.events.iter().filter(|(k, _)| k == "operator").map(|(_, d)| d["event"].as_str()).collect();
    assert_eq!(ops, ["standup", "activate", "episode_start", "hold", "activate", "damp"]);
}

#[test]
fn auto_record_and_record_only_active() {
    let script = "{role: human, steps: [{t: 0.1, events: [standup]}, {t: 3.5, events: [activate]}, {t: 4.0, events: [hold]}]}";
    let mut s = build(&[("script", script)], "{}", "{auto_record_on_activate: true, record_outside_active: false}", 0.0);
    run_s(&mut s.lp, 5.0);
    let sk = s.sink.lock();
    assert_eq!(sk.episodes.len(), 1);
    assert!(sk.current.is_none(), "an auto-started episode ends when leaving ACTIVE");
    let e = &sk.episodes[0];
    assert!(e.finished && e.meta.auto);
    assert_eq!(e.meta.sources, ["script"]);
    assert!(e.ticks.iter().all(|t| t.fsm == Mode::Active.code()));
    assert!((e.ticks.len() as i64 - 25).abs() <= 1, "{}", e.ticks.len());
    assert!(e.ticks.iter().all(|t| t.controller.contains_key("steps")));
    assert!(e.ticks.iter().all(|t| t.controller_stepped));
    let hs = e.ticks[0].human_source.as_ref().expect("human source recorded");
    assert_eq!(hs.index, 0);
}

#[test]
fn auto_record_per_activation_and_manual_toggles() {
    // activate -> hold (restand) -> activate -> toggle (stop) -> toggle (start, manual)
    // -> hold (manual episode survives, also HOLD -> DAMPING: only leaving ACTIVE stops it)
    let script = "{role: human, steps: [{t: 0.1, events: [standup]}, {t: 3.5, events: [activate]}, \
                  {t: 4.0, events: [hold]}, {t: 7.5, events: [activate]}, \
                  {t: 8.0, events: [episode_toggle]}, \
                  {t: 8.5, events: [episode_toggle]}, {t: 9.0, events: [hold]}, {t: 13.0, events: [damp]}]}";
    let mut s = build(&[("script", script)], "{}", "{auto_record_on_activate: true}", 0.0);
    run_s(&mut s.lp, 7.4);
    assert_eq!(s.sink.lock().episodes.len(), 1);
    assert!(s.sink.lock().current.is_none());
    run_s(&mut s.lp, 0.3);
    assert_eq!(s.lp.mode(), Mode::Active);
    assert_eq!(s.sink.lock().episodes.len(), 2, "second activation -> second episode");
    run_s(&mut s.lp, 0.5); // t = 8.2: toggle stopped the auto episode
    assert!(s.sink.lock().current.is_none());
    run_s(&mut s.lp, 1.0); // t = 9.2: manual episode running, robot re-standing
    assert_eq!(s.lp.mode(), Mode::Standup);
    let sk = s.sink.lock();
    assert_eq!(sk.episodes.len(), 3);
    assert!(sk.current == Some(2) && !sk.episodes[2].meta.auto && sk.episodes[1].meta.auto);
    drop(sk);
    run_s(&mut s.lp, 4.5);
    let sk = s.sink.lock();
    assert_eq!(sk.current, Some(2), "manual episodes only stop when leaving ACTIVE");
    assert_eq!(sk.episodes.len(), 3);
    let hold_ticks = sk.episodes[2].ticks.iter().any(|t| t.fsm == Mode::Hold.code());
    assert!(hold_ticks, "manual episode kept HOLD ticks");
}

/// Source reporting telemetry + one notice, like `SonicManagerSource`.
struct DiagSource {
    n: i64,
}

impl CommandSource for DiagSource {
    fn name(&self) -> &str {
        "pico"
    }
    fn role(&self) -> hd_core::SourceRole {
        hd_core::SourceRole::Human
    }
    fn poll(&mut self, _state: Option<&hd_core::RobotState>, now_ns: i64) -> hd_core::SourceOutput {
        self.n += 1;
        let mut frame = hd_core::CommandFrame::idle("pico");
        frame.stamp_ns = now_ns;
        let loco = hd_core::LocomotionCommand { mode: 2, movement: [0.0, 1.0, 0.0], ..Default::default() };
        frame.locomotion = Some(loco);
        let mut out =
            hd_core::SourceOutput { frame: Some(frame), active: true, engaged: true, ..Default::default() };
        out.info.insert("stream_mode".into(), "PLANNER_VR_3PT".into());
        out.telemetry.insert("stream_mode".into(), hd_core::Telemetry::I64(5));
        out.telemetry.insert("rx_planner".into(), hd_core::Telemetry::I64(self.n));
        if self.n == 3 {
            out.notices.push("stream mode PLANNER -> PLANNER_VR_3PT".into());
        }
        out
    }
}

#[test]
fn source_telemetry_notices_recorded_and_in_status() {
    let script = "{role: human, active: false, steps: [{t: 0.1, events: [standup]}, \
                  {t: 3.5, events: [activate, episode_start]}]}";
    let g = g1();
    let ctrl = MockController::new("mock", HZ, g.stand_q.clone(), g.stand_kp.clone(), g.stand_kd.clone());
    let script_src = ScriptedSource::from_value("script", &yaml(script)).unwrap();
    let srcs: Vec<Box<dyn CommandSource>> = vec![Box::new(script_src), Box::new(DiagSource { n: 0 })];
    let arb = CommandArbiter::for_sources(&yaml("{human_priority: [pico, script]}"), &srcs).unwrap();
    let sink = MemorySink::new();
    let hal = NullHal::new(&g).lockstep(true);
    let rt = yaml("{verbose: false}");
    let sink_box: Box<dyn hd_core::EpisodeSink> = Box::new(sink.clone());
    let mut lp = ControlLoop::new(g, Box::new(hal), Box::new(ctrl), srcs, arb, Some(sink_box), &rt).unwrap();
    run_s(&mut lp, 4.0);
    let sk = sink.lock();
    let notes: Vec<_> = sk.events.iter().filter(|(k, _)| k == "source").collect();
    assert_eq!(notes.len(), 1);
    assert_eq!(notes[0].1["source"], "pico");
    assert_eq!(notes[0].1["message"], "stream mode PLANNER -> PLANNER_VR_3PT");
    let t = sk.episodes[0].ticks.last().unwrap();
    let hs = t.human_source.as_ref().unwrap();
    assert_eq!((hs.index, hs.active, hs.engaged), (1, true, true));
    assert_eq!(hs.telemetry["stream_mode"], hd_core::Telemetry::I64(5));
    assert!(t.controller_stepped);
    assert_eq!(t.command.locomotion.unwrap().movement, [0.0, 1.0, 0.0]);
    drop(sk);
    let st = lp.status().to_json();
    assert_eq!(st["human_source"], "pico");
    assert_eq!(st["sources"]["pico"]["stream_mode"], "PLANNER_VR_3PT");
    assert_eq!(st["sources"]["pico"]["stream_mode_code"], 5);
    assert_eq!(st["sources"]["pico"]["active"], true);
    assert_eq!(st["sources"]["pico"]["rx_planner"], 200);
    assert!(st["controller_telemetry"]["steps"].as_i64().unwrap() > 0);
}

#[test]
fn dagger_takeover_handback_records_intervention_and_blend() {
    let human = "{role: human, steps: [{t: 0.1, events: [standup]}, {t: 3.5, events: [activate, episode_start]}, \
                 {t: 6.0, events: [takeover], locomotion: {mode: 0, speed: 0}, active: true}, \
                 {t: 8.0, events: [handback]}, {t: 10.0, events: [episode_success]}]}";
    let policy = "{role: policy, steps: [{t: 0.0, locomotion: {mode: 2, movement: [1, 0, 0]}, active: true}]}";
    let mut s = build(
        &[("script", human), ("learner", policy)],
        "{mode: dagger, takeover: event, blend_s: 0.2}",
        "{}",
        0.0,
    );
    run_s(&mut s.lp, 10.5);
    let sk = s.sink.lock();
    assert_eq!(sk.episodes.len(), 1);
    let e = &sk.episodes[0];
    assert_eq!(e.outcome.as_deref(), Some("success"));
    assert_eq!(e.meta.mode, "dagger");
    let iv: Vec<usize> = (0..e.ticks.len()).filter(|&i| e.ticks[i].intervention).collect();
    assert_eq!(iv.len(), 100, "2 s of intervention at 50 Hz");
    assert!(iv.windows(2).all(|w| w[1] == w[0] + 1), "one contiguous intervention");
    for &i in &iv {
        let t = &e.ticks[i];
        assert_eq!(t.actor, 1);
        assert!(t.policy.is_some() && t.human.is_some());
        assert_eq!(t.policy.as_ref().unwrap().locomotion.unwrap().mode, 2); // shadow proposal
        assert_eq!(t.command.locomotion.unwrap().mode, 0); // human label drives
    }
    // before takeover the policy drives
    assert_eq!(e.ticks[iv[0] - 1].actor, 2);
    assert_eq!(e.ticks[iv[0] - 1].command.locomotion.unwrap().mode, 2);
    // blend alpha: 0 at the switch, +0.1 per tick (0.2 s at 50 Hz), then 1
    let alphas: Vec<f64> = (0..12).map(|k| e.ticks[iv[0] + k].blend_alpha).collect();
    for (k, a) in alphas.iter().enumerate() {
        let want = (k as f64 * 0.1).min(1.0);
        assert!((a - want).abs() < 1e-9, "alpha[{k}] = {a}, want {want}");
    }
    // handback blends too
    let after = iv[iv.len() - 1] + 1;
    assert_eq!(e.ticks[after].actor, 2);
    assert_eq!(e.ticks[after].blend_alpha, 0.0);
    let ops: Vec<&str> =
        e.events.iter().filter(|(k, _)| k == "operator").map(|(_, d)| d["event"].as_str()).collect();
    assert!(ops.contains(&"takeover") && ops.contains(&"handback"));
}

#[test]
fn reinit_heading_reaches_controller_and_status_keys() {
    let mut s = build(&[("script", STANDUP_ACTIVATE)], "{}", "{}", 0.0);
    run_s(&mut s.lp, 4.0);
    s.lp.post_event("reinit_heading", BTreeMap::new());
    s.lp.tick();
    s.lp.tick();
    assert_eq!(s.ctrl.lock().reinit_heading_seen, 1);
    let st: serde_json::Value = serde_json::from_str(&s.lp.handle().status_json()).unwrap();
    for k in [
        "fsm", "actor", "intervention", "arbiter_mode", "policy_available", "recording", "episode",
        "episode_ticks", "last_episode", "controller", "ticks", "overruns", "max_step_ms", "last_fault",
        "sources",
    ] {
        assert!(st.get(k).is_some(), "missing status key {k}");
    }
    assert_eq!(st["fsm"], "ACTIVE");
    assert_eq!(st["actor"], "human");
    assert_eq!(st["controller"], "mock");
    assert_eq!(st["ticks"], 202);
    assert_eq!(st["recording"], true);
}

#[test]
fn lockstep_run_and_shutdown_damps() {
    let mut s = build(&[("script", STANDUP_ACTIVATE)], "{}", "{}", 0.0);
    s.lp.run(Some(5.0)).unwrap();
    assert_eq!(s.lp.stats().ticks, 250);
    assert_eq!(s.lp.mode(), Mode::Active);
    let p = s.hal.lock();
    assert!(p.started && p.stopped);
    assert!(p.last_cmd.as_ref().unwrap().kp.iter().all(|&k| k == 0.0)); // left damped
    assert!(s.ctrl.lock().closed);
    assert!(s.sink.lock().closed);
}

/// Real-time runner: 200 Hz for 1 s on the dedicated thread with a busy
/// controller (1 ms per step). Reports wake-up jitter and step latency.
#[test]
fn realtime_runner_timing() {
    let g = g1();
    let ctrl = MockController::new("busy", 200.0, g.stand_q.clone(), g.stand_kp.clone(), g.stand_kd.clone());
    let cp = ctrl.probe();
    cp.lock().busy_us = 1000;
    let hal = NullHal::new(&g); // real-time clock, like Python NullHAL
    let srcs: Vec<Box<dyn CommandSource>> = vec![Box::new(
        ScriptedSource::from_value("script", &yaml("{steps: [{t: 0.0, events: [standup]}, {t: 0.3, events: [activate]}]}"))
            .unwrap(),
    )];
    let arb = CommandArbiter::for_sources(&Value::Null, &srcs).unwrap();
    // short standup so the busy controller runs for most of the second
    let mut g2 = g.clone();
    g2.safety.as_mapping_mut().unwrap().insert("stand_duration_s".into(), 0.2.into());
    let rt = yaml("{verbose: true, rt_priority: 80, cpu_affinity: [2], shutdown_damp_s: 0.0}");
    let lp = ControlLoop::new(g2, Box::new(hal), Box::new(ctrl), srcs, arb, None, &rt).unwrap();
    let running = lp.spawn(Some(1.0)).unwrap();
    std::thread::sleep(Duration::from_millis(500));
    let mid: serde_json::Value = serde_json::from_str(&running.handle.status_json()).unwrap();
    assert_eq!(mid["running"], true);
    let (lp, res) = running.join().unwrap();
    res.unwrap();
    let st = lp.stats();
    let w = st.wake_latency.summary();
    let k = st.step_latency.summary();
    eprintln!(
        "realtime 200 Hz/1 s: ticks={} overruns={} active_steps={} | wake jitter us: p50={:.0} p99={:.0} \
         max={:.0} | step us: p50={:.0} p99={:.0} max={:.0} | rt={:?}",
        st.ticks,
        st.overruns,
        cp.lock().steps,
        w.p50_us,
        w.p99_us,
        w.max_us,
        k.p50_us,
        k.p99_us,
        k.max_us,
        lp.rt_setup()
    );
    assert!((195..=202).contains(&st.ticks), "ticks {}", st.ticks);
    assert!(cp.lock().steps > 120);
    assert!(k.p50_us >= 1000.0);
    assert!(st.overruns <= 5, "overruns {}", st.overruns);
    // lenient: without SCHED_FIFO on a shared dev box preemption spikes of 1-2 ms happen
    assert!(w.p99_us < 5000.0, "p99 wake jitter {} us", w.p99_us);
    let s = lp.status();
    assert!(!s.running && s.timing.step.count == st.ticks);
}

#[test]
fn realtime_stop_via_handle() {
    let g = g1();
    let ctrl = MockController::for_robot(&g, 100.0);
    let arb = CommandArbiter::for_sources(&Value::Null, &[]).unwrap();
    let lp = ControlLoop::new(g.clone(), Box::new(NullHal::new(&g)), Box::new(ctrl), vec![], arb, None, &yaml("{verbose: false}"))
        .unwrap();
    let running = lp.spawn(None).unwrap();
    let h = running.handle();
    std::thread::sleep(Duration::from_millis(200));
    h.post("standup");
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(h.fsm(), "STANDUP");
    h.request_stop();
    let (lp, res) = running.join().unwrap();
    res.unwrap();
    assert!(lp.stats().ticks >= 25);
    assert!(!h.running());
}

#[test]
fn episode_postroll_records_the_response_after_leaving_active() {
    // activate -> damp at 4.0 s: with a 1 s post-roll the episode keeps the DAMPING ticks
    // (the robot sinking into the gantry on the real robot) and ends 1 s later
    let script = "{role: human, steps: [{t: 0.1, events: [standup]}, {t: 3.5, events: [activate]}, \
                  {t: 4.0, events: [damp]}]}";
    let mut s = build(&[("script", script)], "{}", "{auto_record_on_activate: true, episode_postroll_s: 1.0}", 0.0);
    run_s(&mut s.lp, 4.5);
    assert_eq!(s.lp.mode(), Mode::Damping);
    assert!(s.sink.lock().current.is_some(), "still recording during the post-roll");
    run_s(&mut s.lp, 1.0);
    let sk = s.sink.lock();
    assert!(sk.current.is_none(), "post-roll over");
    let e = &sk.episodes[0];
    let damping = e.ticks.iter().filter(|t| t.fsm == Mode::Damping.code()).count();
    assert!((45..=55).contains(&damping), "~1 s of DAMPING ticks, got {damping}");
    assert_eq!(e.outcome, None);
}

#[test]
fn episode_postroll_ends_early_on_a_new_activation() {
    // hold (auto episode ends with a 5 s post-roll) -> re-activate after 3.5 s: the old
    // episode is closed before the new one starts
    let script = "{role: human, steps: [{t: 0.1, events: [standup]}, {t: 3.5, events: [activate]}, \
                  {t: 4.0, events: [hold]}, {t: 7.5, events: [activate]}]}";
    let mut s = build(&[("script", script)], "{}", "{auto_record_on_activate: true, episode_postroll_s: 5.0}", 0.0);
    run_s(&mut s.lp, 7.8);
    assert_eq!(s.lp.mode(), Mode::Active);
    let sk = s.sink.lock();
    assert_eq!(sk.episodes.len(), 2, "second activation -> second episode");
    assert!(sk.episodes[0].finished);
    assert_eq!(sk.current, Some(1));
}

#[test]
fn tilted_body_refuses_activation_embedded_guard() {
    let mut s = build(&[("script", STANDUP_ACTIVATE)], "{}", "{}", 0.0);
    let h = 0.15f64; // 0.30 rad: hanging askew on the gantry
    s.hal.lock().base_quat = [h.cos(), h.sin(), 0.0, 0.0];
    run_s(&mut s.lp, 4.0);
    assert_eq!(s.lp.mode(), Mode::Hold, "activate refused while tilted");
}

/// Records `notify_refused` (the Operator Blueprint alert hook) around a scripted source.
struct RefusalSpy {
    inner: ScriptedSource,
    refused: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}
impl CommandSource for RefusalSpy {
    fn name(&self) -> &str { self.inner.name() }
    fn role(&self) -> hd_core::SourceRole { self.inner.role() }
    fn poll(&mut self, state: Option<&hd_core::RobotState>, now_ns: i64) -> hd_core::SourceOutput { self.inner.poll(state, now_ns) }
    fn notify_fsm(&mut self, mode: &str) { self.inner.notify_fsm(mode) }
    fn notify_refused(&mut self, reason: &str) { self.refused.lock().unwrap().push(reason.into()) }
}

#[test]
fn refused_fsm_requests_reach_the_sources_display_hook() {
    let g = g1();
    let ctrl = MockController::new("mock", HZ, g.stand_q.clone(), g.stand_kp.clone(), g.stand_kd.clone());
    let hal = NullHal::new(&g).lockstep(true);
    let hprobe = hal.probe();
    let refused = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let spy = RefusalSpy { inner: ScriptedSource::from_value("script", &yaml(STANDUP_ACTIVATE)).unwrap(), refused: refused.clone() };
    let srcs: Vec<Box<dyn CommandSource>> = vec![Box::new(spy)];
    let arb = CommandArbiter::for_sources(&yaml("{}"), &srcs).unwrap();
    let mut lp = ControlLoop::new(g, Box::new(hal), Box::new(ctrl), srcs, arb, None,
                                  &yaml("{verbose: false, activate_max_error_rad: 0.4}")).unwrap();
    run_s(&mut lp, 3.3);
    let mut q = lp.target_q().to_vec();
    q[3] += 0.45;
    hprobe.lock().q = Some(q);
    run_s(&mut lp, 0.5);
    assert_eq!(lp.mode(), Mode::Hold, "the hook changes nothing about the refusal");
    assert_eq!(*refused.lock().unwrap(), ["activate refused: left_knee_joint off default by 0.45 rad"]);
}

struct AnnounceSpy(std::sync::Arc<std::sync::Mutex<Vec<String>>>);
impl hd_core::Announcer for AnnounceSpy {
    fn announce(&mut self, key: &str) { self.0.lock().unwrap().push(key.into()) }
}

#[test]
fn announcer_hears_modes_stand_teleop_and_refusals() {
    let script = "{role: human, steps: [{t: 0.1, events: [standup]}, {t: 3.5, events: [activate]}, \
                  {t: 4.0, events: [stand]}, {t: 4.5, events: [activate]}, {t: 5.0, events: [hold]}, \
                  {t: 5.5, events: [stand]}]}";
    let mut s = build(&[("script", script)], "{}", "{}", 0.0);
    let keys = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    s.lp.set_announcer(Box::new(AnnounceSpy(keys.clone())));
    run_s(&mut s.lp, 6.0);
    assert_eq!(*keys.lock().unwrap(), ["ready", "STANDUP", "HOLD", "ACTIVE", "STAND", "ACTIVE", "STANDUP", "refused"]);
}

#[test]
fn announcer_hears_manual_episodes_only() {
    let script = "{role: human, steps: [{t: 0.2, events: [episode_start]}, {t: 0.6, events: [episode_toggle]}, \
                  {t: 0.8, events: [standup]}, {t: 4.2, events: [activate]}, {t: 4.6, events: [episode_stop]}, \
                  {t: 5.0, events: [damp]}]}";
    let mut s = build(&[("script", script)], "{}", "{auto_record_on_activate: true}", 0.0);
    let keys = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    s.lp.set_announcer(Box::new(AnnounceSpy(keys.clone())));
    run_s(&mut s.lp, 5.5);
    assert_eq!(s.sink.lock().episodes.len(), 2, "manual + auto episode (stopped explicitly) recorded");
    assert_eq!(*keys.lock().unwrap(), ["ready", "episode_started", "episode_stopped", "STANDUP", "HOLD", "ACTIVE", "DAMPING"]);
}
