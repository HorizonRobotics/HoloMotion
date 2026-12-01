//! Native SDK wire peer, independent of xr-bridge internals and Python adapters.
use super::*;
use super::tests::snapshot;
use hd_core::{events, Telemetry};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Instant;

fn send(peer: &mut TcpStream, name: &str, payload: &serde_json::Value) {
    let data = serde_json::to_vec(payload).unwrap();
    peer.write_all(&(name.len() as i32).to_le_bytes()).unwrap();
    peer.write_all(name.as_bytes()).unwrap();
    peer.write_all(&(data.len() as i32).to_le_bytes()).unwrap();
    peer.write_all(&data).unwrap();
}
fn receive(peer: &mut TcpStream) -> String {
    let mut len = [0; 4];
    peer.read_exact(&mut len).unwrap();
    let mut name = vec![0; i32::from_le_bytes(len) as usize];
    peer.read_exact(&mut name).unwrap();
    peer.read_exact(&mut len).unwrap();
    let mut data = vec![0; i32::from_le_bytes(len) as usize];
    peer.read_exact(&mut data).unwrap();
    String::from_utf8(name).unwrap()
}
fn connect(port: u16) -> TcpStream {
    let mut peer = TcpStream::connect(("127.0.0.1", port)).unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    peer.set_nodelay(true).unwrap();
    send(&mut peer, "Hello", &serde_json::json!({"version":"2.0","capabilities":["xr_state_v1"]}));
    assert_eq!(receive(&mut peer), "DeviceDescriptor");
    peer
}
fn frame(peer: &mut TcpStream, seq: u64, abxy: bool, click: bool) {
    let mut snap = snapshot(seq, seq * 1_000_000);
    let f = Arc::make_mut(&mut snap.frame);
    for c in [&mut f.controllers.left, &mut f.controllers.right].into_iter().flatten() {
        c.input.values.extend([("ax_button".into(), abxy as u8 as f64), ("by_button".into(), abxy as u8 as f64)]);
    }
    f.controllers.left.as_mut().unwrap().input.values.insert("primary_click".into(), click as u8 as f64);
    send(peer, "XrStateFrame", &serde_json::to_value(&*snap.frame).unwrap());
}
fn wait_for(source: &OperatorSource, predicate: impl Fn(&Ingress) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if predicate(&source.ingress.lock()) { return; }
        assert!(Instant::now() < deadline, "native SDK ingress timed out");
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn tick(source: &mut OperatorSource) -> SourceOutput {
    source.poll(Some(&RobotState::at_pose(&[0.0; 29])), 0)
}

#[test]
fn native_session_wire_short_press_disconnect_reconnect_and_port_release() {
    let probe = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let cfg: Value = serde_yaml::from_str(&format!(
        "{{kind: operator_xr, controls: legacy, timeout_s: 2, session: {{streams: [head, controllers, body], pose_port: {port}, telemetry_port: 0, discovery_port: 0, pose_udp_port: 0}}}}"
    )).unwrap();
    let mut source = OperatorSource::from_value("operator-wire", &cfg).unwrap();
    source.start().unwrap();
    source.notify_fsm("HOLD");
    let mut peer = connect(port);
    frame(&mut peer, 1, false, false);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 1));
    let out = tick(&mut source);
    assert!(!out.active);
    assert!(out.notices.contains(&super::NOTICE_CONNECTED.into()), "{:?}", out.notices);
    frame(&mut peer, 2, true, false);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 2) && i.events.len() == 4);
    let out = tick(&mut source);
    assert!(out.active && out.events.contains(&events::ACTIVATE.into()));
    source.notify_fsm("ACTIVE");
    frame(&mut peer, 3, false, false);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 3) && i.events.len() == 4);
    tick(&mut source);

    // Both click edges arrive before the control loop reads the latest frame.
    frame(&mut peer, 4, false, true);
    frame(&mut peer, 5, false, false);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 5) && i.events.len() == 2);
    let out = tick(&mut source);
    assert!(out.engaged && out.frame.unwrap().vr_3point.is_some());
    assert!(tick(&mut source).events.is_empty());
    drop(peer);
    wait_for(&source, |i| !i.stats.connected);
    let out = tick(&mut source);
    assert_eq!(out.events, vec![events::DAMP]);
    assert!(out.notices.contains(&super::NOTICE_DISCONNECTED.into()), "{:?}", out.notices);
    assert!(!out.active && source.activation_ready().is_err());

    source.notify_fsm("HOLD");
    let mut peer = connect(port);
    // Reused headset frame IDs and held keys cannot activate a replacement session.
    frame(&mut peer, 5, true, false);
    wait_for(&source, |i| i.stats.connection_generation == 2 && i.snapshot.as_ref().is_some_and(|s| s.connected && s.connection_generation == 2));
    assert!(!tick(&mut source).active);
    assert!(!tick(&mut source).active);
    frame(&mut peer, 6, false, false);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 6));
    assert!(!tick(&mut source).active);
    frame(&mut peer, 7, true, false);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 7) && i.events.len() == 4);
    let out = tick(&mut source);
    assert!(out.active);
    assert_eq!(out.telemetry["connection_generation"], Telemetry::I64(2));
    source.stop();
    drop(peer);
    // Restart the actual SDK listener: a bare std listener has different
    // SO_REUSEADDR semantics and can fail on a closed connection's TIME_WAIT.
    source.start().unwrap();
    let mut restarted = connect(port);
    frame(&mut restarted, 1, false, false);
    wait_for(&source, |i| i.stats.connected && i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 1));
    drop(restarted);
    source.stop();
}

fn live_source() -> (OperatorSource, TcpStream) {
    let probe = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let cfg: Value = serde_yaml::from_str(&format!(
        "{{kind: operator_xr, controls: legacy, timeout_s: 2, session: {{streams: [head, controllers, body], pose_port: {port}, telemetry_port: 0, discovery_port: 0, pose_udp_port: 0}}}}"
    )).unwrap();
    let mut source = OperatorSource::from_value("operator-wire", &cfg).unwrap();
    source.start().unwrap();
    source.notify_fsm("HOLD");
    let mut peer = connect(port);
    frame(&mut peer, 1, false, false);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 1));
    tick(&mut source);
    frame(&mut peer, 2, true, false);
    wait_for(&source, |i| i.events.len() == 4);
    assert!(tick(&mut source).active);
    source.notify_fsm("ACTIVE");
    frame(&mut peer, 3, false, false);
    wait_for(&source, |i| i.events.len() == 4);
    tick(&mut source);
    (source, peer)
}

#[test]
fn native_session_historical_grip_unknown_input_and_baseline_exhaustion() {
    let (mut source, mut peer) = live_source();
    let mut value = serde_json::to_value(&*snapshot(4, 4_000_000).frame).unwrap();
    value["controllers"]["left"]["input"]["values"]["grip"] = 1.0.into();
    value["controllers"]["right"]["input"]["values"]["ax_button"] = 1.0.into();
    send(&mut peer, "XrStateFrame", &value);
    frame(&mut peer, 5, false, false);
    frame(&mut peer, 6, false, false);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 6) && i.events.len() == 2);
    assert_eq!(tick(&mut source).events, vec![events::EPISODE_TOGGLE]);
    frame(&mut peer, 7, false, true);
    wait_for(&source, |i| i.events.len() == 1);
    assert!(tick(&mut source).engaged);
    let mut missing = serde_json::to_value(&*snapshot(8, 8_000_000).frame).unwrap();
    missing["controllers"]["left"].as_object_mut().unwrap().remove("input");
    send(&mut peer, "XrStateFrame", &missing);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 8));
    assert_eq!(source.ingress.lock().snapshot.as_ref().unwrap().input_present, Some([false, true]));
    assert_eq!(tick(&mut source).events, vec![events::DAMP]);
    frame(&mut peer, 9, false, true); // same held click returns after unknown
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 9));
    assert!(source.ingress.lock().events.is_empty()); // SDK did not replay press
    assert!(!tick(&mut source).active); // downstream still requires re-arm
    let mut empty = serde_json::to_value(&*snapshot(10, 10_000_000).frame).unwrap();
    empty["controllers"]["left"]["input"] = serde_json::json!({});
    send(&mut peer, "XrStateFrame", &empty);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 10));
    assert_eq!(source.ingress.lock().snapshot.as_ref().unwrap().input_present, Some([true, true]));
    assert!(!tick(&mut source).active); // present is not proof of valid input
    let mut crowded = serde_json::to_value(&*snapshot(11, 11_000_000).frame).unwrap();
    let keys = crowded["controllers"]["left"]["input"]["values"].as_object_mut().unwrap();
    for i in 0..1100 { keys.insert(format!("extra_{i}_button"), 0.0.into()); }
    send(&mut peer, "XrStateFrame", &crowded);
    wait_for(&source, |i| i.stats.input_baseline_exhausted);
    assert!(!tick(&mut source).active);
    assert!(source.activation_ready().unwrap_err().contains("baseline exhausted"));
}

#[test]
fn cached_snapshot_ages_when_worker_stops_and_clock_domains_cannot_be_reused() {
    let (mut source, _peer) = live_source();
    source.trace_xr = true;
    source.running.store(false, Ordering::Release);
    source.worker.take().unwrap().join().unwrap();
    let snap = source.session.latest_snapshot().unwrap().unwrap();
    let mut wrong = snap.clone();
    wrong.time_domain_id.push_str("-other");
    assert!(source.session.snapshot_age_ns(&wrong).is_err());
    let before = source.session.snapshot_age_ns(&snap).unwrap();
    // Inject elapsed local time, without waiting or changing machine clocks.
    source.ingress.lock().age_sampled_at -= 3.0;
    assert!(source.session.snapshot_age_ns(&snap).unwrap() >= before);
    let out = tick(&mut source);
    assert_eq!(out.events, vec![events::DAMP]);
    let diagnosis = out.notices.iter().find(|notice| notice.starts_with("XR diagnostics")).unwrap();
    assert!(diagnosis.contains(&format!("frame_id={}", snap.frame.frame_id)));
    assert!(diagnosis.contains("handoff_age_ms="));

    assert!(!out.active && source.activation_ready().is_err());
}

#[test]
fn native_held_abxy_after_damp_requires_neutral_then_a_new_press() {
    let (mut source, mut peer) = live_source();
    frame(&mut peer, 4, true, false);
    wait_for(&source, |i| i.events.len() == 4);
    assert_eq!(tick(&mut source).events, vec![events::DAMP]);
    source.notify_fsm("DAMPING");
    source.notify_fsm("STANDUP");
    source.notify_fsm("HOLD");
    // All four keys are still held; the only new edge is stick click.
    frame(&mut peer, 5, true, true);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 5) && i.events.len() == 1);
    let out = tick(&mut source);
    assert!(!out.events.contains(&events::ACTIVATE.into()), "unexpected activation from held chord: {:?}", out.events);
    assert!(!out.active && !out.engaged && source.activation_ready().is_err());
    // SDK sees real release edges, then a fresh chord. Only the latter activates.
    frame(&mut peer, 6, false, false);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 6) && i.events.len() == 5);
    let out = tick(&mut source);
    assert!(!out.active && out.events.is_empty());
    frame(&mut peer, 7, true, false);
    wait_for(&source, |i| i.snapshot.as_ref().is_some_and(|s| s.frame.frame_id == 7) && i.events.len() == 4);
    let out = tick(&mut source);
    assert!(out.active && source.activation_ready().is_ok());
    assert_eq!(out.events, vec![events::ACTIVATE]);
    assert!(tick(&mut source).events.is_empty());
}
