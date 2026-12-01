//! `operator_xr` `mode: holomotion` end to end over loopback sockets: a native Operator
//! SDK headset peer (TCP, XrStateFrame JSON) streams a skeleton; an in-test fake
//! HoloRetarget sidecar (SUB body_poses -> PUB reference_qpos at 50 Hz, stops on
//! `tracking_valid = 0`) answers; the source assembles windows. Covers activation via
//! the headset left click / dual-stick stop, tracking loss -> freeze -> hold after 2 s, recovery inside
//! the freeze window, and (with the model) the HoloMotion controller on a null HAL.
#![cfg(feature = "xr")]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use hd_adapters::holomotion::{window_of, WINDOW_FRAMES};
use hd_core::{events, CommandSource, SourceOutput, Telemetry};
use hd_io::holomotion_ref::{encode_packet, unpack_message, RefPacket, QPOS_DIM, STALE_EXTRA};
use operator_xr::xr_state::{BodyState, ControllerInput, ControllerPair, ControllerState, TrackedJoint, TrackedPose};
use operator_xr::XrStateFrame;

fn free_port() -> u16 {
    let probe = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    probe.local_addr().unwrap().port()
}

// ---------------------------------------------------------------- headset peer
fn send(peer: &mut TcpStream, name: &str, payload: &serde_json::Value) -> std::io::Result<()> {
    let data = serde_json::to_vec(payload).unwrap();
    peer.write_all(&(name.len() as i32).to_le_bytes())?;
    peer.write_all(name.as_bytes())?;
    peer.write_all(&(data.len() as i32).to_le_bytes())?;
    peer.write_all(&data)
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

fn xr_frame(seq: u64, tracking: bool, left: bool, right: bool, empty_left: bool) -> serde_json::Value {
    let stamp = seq * 1_000_000;
    let pose = || TrackedPose { valid: true, sample_timestamp_ns: stamp, position: [0.0, 1.0, 0.0], ..TrackedPose::default() };
    let controller = |click: bool| ControllerState {
        pose: pose(),
        input: ControllerInput {
            sample_timestamp_ns: stamp,
            values: [("primary_x", 0.0), ("primary_y", 0.0), ("ax_button", 0.0), ("by_button", 0.0),
                     ("primary_click", click as u8 as f64), ("grip", 0.25), ("trigger", 0.5)]
                .into_iter().map(|(k, v)| (k.into(), v)).collect(),
        },
        interaction_profile: "pico".into(),
    };
    let mut frame = XrStateFrame {
        frame_id: seq, timestamp_ns: stamp, coordinate_space: "godot_world".into(),
        controllers: ControllerPair { left: Some(controller(left)), right: Some(controller(right)) },
        body: Some(BodyState {
            active: tracking, sample_timestamp_ns: stamp, joint_set: "pico_bd_24".into(), body_flags: 0,
            joints: (0..24).map(|i| TrackedJoint {
                joint: i, flags: 3, tracked: true, radius_m: 0.0,
                pose: TrackedPose { position: [i as f64 * 0.01, 1.0, 0.0], ..pose() },
            }).collect(),
        }),
        ..XrStateFrame::default()
    };
    if empty_left {
        frame.controllers.left.as_mut().unwrap().input.values.clear();
    }
    serde_json::to_value(&frame).unwrap()
}

/// Headset streaming at 50 Hz; `tracking` / stick clicks are switched by the test.
struct Headset { tracking: Arc<AtomicBool>, left: Arc<AtomicBool>, right: Arc<AtomicBool>, empty_left: Arc<AtomicBool>, stop: Arc<AtomicBool>, thread: Option<thread::JoinHandle<()>> }

impl Headset {
    fn start(port: u16) -> Self {
        let (tracking, left, right, stop) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let empty_left = Arc::new(AtomicBool::new(false));
        let empty_left_tx = empty_left.clone();
        let (t, l, r, s) = (tracking.clone(), left.clone(), right.clone(), stop.clone());
        let thread = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut peer = loop {
                match TcpStream::connect(("127.0.0.1", port)) {
                    Ok(p) => break p,
                    Err(_) if Instant::now() < deadline => thread::sleep(Duration::from_millis(20)),
                    Err(e) => panic!("headset connect: {e}"),
                }
            };
            peer.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            peer.set_nodelay(true).unwrap();
            send(&mut peer, "Hello", &serde_json::json!({"version":"2.0","capabilities":["xr_state_v1"]})).unwrap();
            assert_eq!(receive(&mut peer), "DeviceDescriptor");
            let t0 = Instant::now();
            let mut seq = 0u64;
            while !s.load(Ordering::Relaxed) {
                seq += 1;
                if send(&mut peer, "XrStateFrame", &xr_frame(seq, t.load(Ordering::Relaxed), l.load(Ordering::Relaxed), r.load(Ordering::Relaxed), empty_left_tx.load(Ordering::Relaxed))).is_err() {
                    break;
                }
                thread::sleep((t0 + Duration::from_millis(20 * seq)).saturating_duration_since(Instant::now()));
            }
        });
        Self { tracking, left, right, empty_left, stop, thread: Some(thread) }
    }

    /// Hold the left click for 100 ms, then release (no polling: the system's
    /// control loop runs on its own thread).
    fn press_left(&self) {
        self.left.store(true, Ordering::Relaxed);
        thread::sleep(Duration::from_millis(100));
        self.left.store(false, Ordering::Relaxed);
    }
}

impl Drop for Headset {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

// ---------------------------------------------------------------- fake sidecar
#[derive(Default)]
struct SidecarStats { valid: AtomicU64, heartbeats: AtomicU64, published: AtomicU64, last_seq: AtomicI64, grip_ok: AtomicBool }

/// SUB skeleton (connect), PUB reference (bind, random port). Publishes the standing
/// pose at 50 Hz while the newest skeleton is valid and < 0.2 s old; a
/// `tracking_valid = 0` message stops output immediately (like V2).
struct Sidecar { endpoint: String, stats: Arc<SidecarStats>, stop: Arc<AtomicBool>, thread: Option<thread::JoinHandle<()>> }

impl Sidecar {
    fn start(skeleton_endpoint: &str, stand: [f64; QPOS_DIM]) -> Self {
        let ctx = zmq::Context::new();
        let publ = ctx.socket(zmq::PUB).unwrap();
        publ.set_linger(0).unwrap();
        publ.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publ.get_last_endpoint().unwrap().unwrap();
        let sub = ctx.socket(zmq::SUB).unwrap();
        sub.set_linger(0).unwrap();
        sub.set_conflate(true).unwrap();
        sub.set_subscribe(b"body_poses").unwrap();
        sub.connect(skeleton_endpoint).unwrap();
        let (stats, stop) = (Arc::new(SidecarStats::default()), Arc::new(AtomicBool::new(false)));
        let (st, sp) = (stats.clone(), stop.clone());
        let thread = thread::spawn(move || {
            let _ctx = ctx;
            let mut live_until: Option<Instant> = None;
            let mut index = 0i64;
            let t0 = Instant::now();
            let mut tick = 0u64;
            while !sp.load(Ordering::Relaxed) {
                while let Ok(msg) = sub.recv_bytes(zmq::DONTWAIT) {
                    let fields = unpack_message(&msg, b"body_poses").expect("skeleton packet");
                    let get = |n: &str| fields.iter().find(|f| f.name == n).unwrap_or_else(|| panic!("field {n}"));
                    assert_eq!(get("body_poses").shape, vec![24, 7]);
                    if get("tracking_valid").to_i64()[0] == 1 {
                        st.valid.fetch_add(1, Ordering::Relaxed);
                        st.last_seq.store(get("frame_seq").scalar_i64().unwrap(), Ordering::Relaxed);
                        let g = get("grip_left").to_f64().unwrap()[0];
                        let a = get("controller_analog").to_f64().unwrap();
                        st.grip_ok.store(g == 0.25 && a[0] == 0.5 && a[1] == 0.25, Ordering::Relaxed);
                        live_until = Some(Instant::now() + Duration::from_millis(200));
                    } else {
                        st.heartbeats.fetch_add(1, Ordering::Relaxed);
                        live_until = None;
                    }
                }
                if live_until.is_some_and(|t| Instant::now() < t) {
                    index += 1;
                    let p = RefPacket {
                        retarget_ms: Some(1.5),
                        source_frame_seq: Some(st.last_seq.load(Ordering::Relaxed)),
                        ..RefPacket::new(stand, Some(index))
                    };
                    publ.send(encode_packet(b"reference_qpos", &p), 0).unwrap();
                    st.published.fetch_add(1, Ordering::Relaxed);
                }
                tick += 1;
                thread::sleep((t0 + Duration::from_millis(20 * tick)).saturating_duration_since(Instant::now()));
            }
        });
        Self { endpoint, stats, stop, thread: Some(thread) }
    }
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn stand_qpos() -> [f64; QPOS_DIM] {
    let robot = hd_core::RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
    let mut q = [0.0; QPOS_DIM];
    q[2] = 0.757;
    q[3] = 1.0;
    q[7..].copy_from_slice(&robot.stand_q);
    q
}

fn source_yaml(pose_port: u16, skeleton_port: u16, reference_endpoint: &str) -> String {
    format!(
        "{{kind: operator_xr, mode: holomotion, timeout_s: 0.2, \
          session: {{streams: [head, controllers, body], pose_port: {pose_port}, telemetry_port: 0, discovery_port: 0, pose_udp_port: 0}}, \
          holomotion: {{skeleton_endpoint: 'tcp://127.0.0.1:{skeleton_port}', reference_endpoint: '{reference_endpoint}'}}}}"
    )
}

fn tel(o: &SourceOutput, k: &str) -> f64 {
    match o.telemetry.get(k) {
        Some(Telemetry::I64(v)) => *v as f64,
        Some(Telemetry::F64(v)) => *v,
        other => panic!("telemetry {k}: {other:?}"),
    }
}

fn stale(o: &SourceOutput) -> bool {
    o.frame.as_ref().unwrap().extras.get(STALE_EXTRA).is_some_and(|v| v[0] != 0.0)
}

/// Poll at 50 Hz until `pred` (returns the matching output) or panic after `timeout`.
fn poll_until(src: &mut Box<dyn CommandSource>, timeout: f64, what: &str, mut pred: impl FnMut(&SourceOutput) -> bool) -> (SourceOutput, Vec<SourceOutput>) {
    let t0 = Instant::now();
    let mut seen = Vec::new();
    loop {
        let o = src.poll(None, 0);
        if pred(&o) {
            return (o, seen);
        }
        seen.push(o);
        assert!(t0.elapsed().as_secs_f64() < timeout, "timed out waiting for {what}: {:?}", seen.last().map(|o| &o.info));
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn loopback_headset_sidecar_activation_freeze_keep_and_recovery() {
    let (pose_port, skeleton_port) = (free_port(), free_port());
    let sidecar = Sidecar::start(&format!("tcp://127.0.0.1:{skeleton_port}"), stand_qpos());
    let cfg: serde_yaml::Value = serde_yaml::from_str(&source_yaml(pose_port, skeleton_port, &sidecar.endpoint)).unwrap();
    let mut src = hd_app::create_source("operator", &cfg).unwrap();
    src.start().unwrap();
    src.notify_fsm("HOLD");
    let headset = Headset::start(pose_port);

    // gates: connected + tracking + 13-frame reference window
    let (o, _) = poll_until(&mut src, 5.0, "ready window", |o| o.active && src_ready(o));
    assert!(!stale(&o));
    let f = o.frame.as_ref().unwrap();
    let (j, _) = window_of(f, 29).unwrap().unwrap();
    assert_eq!(j.rows, WINDOW_FRAMES);
    assert_eq!(f.reference_identity.frame_index, Some(tel(&o, "ref_frame_index") as i64 - 11));
    assert!(f.reference_identity.source_frame_seq.is_some());
    assert!(tel(&o, "ref_frames") >= 13.0 && tel(&o, "skeleton_sent") > 0.0);
    assert_eq!(tel(&o, "retarget_ms"), 1.5);
    assert!(tel(&o, "ref_source_frame_seq") > 0.0);
    assert!(src.activation_ready().is_ok());
    assert!(sidecar.stats.grip_ok.load(Ordering::Relaxed), "grip / analog fields");

    // Left-click release in HOLD -> stand; in STAND -> activate teleop (no zero-pose calibration)
    assert_eq!(press(&mut src, &headset), vec![events::STAND]);
    src.notify_fsm("ACTIVE");
    src.notify_fsm("STAND");
    assert_eq!(press(&mut src, &headset), vec![events::ACTIVATE]);
    src.notify_fsm("ACTIVE");

    // short loss inside the freeze window: freeze, recover with a fresh window, no hold/damp
    assert!(run_for(&mut src, 0.2).iter().all(|o| o.events.is_empty() && !stale(o)));
    headset.tracking.store(false, Ordering::Relaxed);
    let (_, before) = poll_until(&mut src, 1.0, "freeze", stale);
    assert!(before.iter().all(|o| o.events.is_empty()));
    assert!(run_for(&mut src, 0.4).iter().all(|o| o.events.is_empty() && stale(o)));
    headset.tracking.store(true, Ordering::Relaxed);
    let (o, during) = poll_until(&mut src, 2.0, "recovery", |o| !stale(o));
    assert!(during.iter().all(|o| o.events.is_empty()), "{:?}", during.iter().map(|o| &o.events).collect::<Vec<_>>());
    assert_eq!(tel(&o, "recoveries"), 1.0);

    // long loss: freeze, KEEP after freeze_timeout_s (2 s): hold the last pose, never damp
    let hb0 = sidecar.stats.heartbeats.load(Ordering::Relaxed);
    headset.tracking.store(false, Ordering::Relaxed);
    let (_, _) = poll_until(&mut src, 1.0, "freeze", stale);
    let frozen_at = Instant::now();
    let (_, seen) = poll_until(&mut src, 4.0, "keep", |o| tel(o, "keep") == 1.0);
    let waited = frozen_at.elapsed().as_secs_f64();
    assert!((1.8..2.6).contains(&waited), "keep after {waited:.2} s");
    assert!(seen.iter().all(|o| o.events.is_empty()), "KEEP requests nothing");
    assert!(sidecar.stats.heartbeats.load(Ordering::Relaxed) > hb0, "tracking_valid=0 heartbeats");

    // recovered tracking: KEEP stays (stale window, no automatic resume) until a left-click
    headset.tracking.store(true, Ordering::Relaxed);
    poll_until(&mut src, 3.0, "keep ready", |o| o.info["input_status"] == "HoloMotion keep (ready)");
    assert!(run_for(&mut src, 0.3).iter().all(|o| stale(o) && o.events.is_empty() && tel(o, "keep") == 1.0));
    assert!(press(&mut src, &headset).is_empty(), "KEEP -> teleop is source-local");
    let o = src.poll(None, 0);
    assert!(!stale(&o) && tel(&o, "keep") == 0.0);
    // Dual-stick hold in ACTIVE triggers ESTOP, also while tracking is lost
    headset.tracking.store(false, Ordering::Relaxed);
    assert!(run_for(&mut src, 0.2).iter().all(|o| o.events.is_empty()));
    assert_eq!(stop(&mut src, &headset), vec![events::ESTOP]);
    src.stop();
    drop(headset);
    drop(sidecar);
}

/// Poll at 50 Hz for `secs` (a control loop never stops polling).
fn run_for(src: &mut Box<dyn CommandSource>, secs: f64) -> Vec<SourceOutput> {
    let t0 = Instant::now();
    let mut out = Vec::new();
    while t0.elapsed().as_secs_f64() < secs {
        out.push(src.poll(None, 0));
        thread::sleep(Duration::from_millis(20));
    }
    out
}

/// Left click held for 100 ms while polling; returns the events of the next 0.4 s.
fn press(src: &mut Box<dyn CommandSource>, headset: &Headset) -> Vec<String> {
    headset.left.store(true, Ordering::Relaxed);
    let mut out = run_for(src, 0.1);
    headset.left.store(false, Ordering::Relaxed);
    out.extend(run_for(src, 0.3));
    out.into_iter().flat_map(|o| o.events).collect()
}

/// Confirm the stop remains idle below the threshold and reaches ESTOP above it.
fn stop(src: &mut Box<dyn CommandSource>, headset: &Headset) -> Vec<String> {
    headset.left.store(true, Ordering::Relaxed);
    headset.right.store(true, Ordering::Relaxed);
    let mut out = run_for(src, 0.28);
    assert!(out.iter().all(|o| o.events.is_empty()));
    out.extend(run_for(src, 0.16));
    headset.left.store(false, Ordering::Relaxed);
    headset.right.store(false, Ordering::Relaxed);
    out.extend(run_for(src, 0.1));
    out.into_iter().flat_map(|o| o.events).collect()
}

fn src_ready(o: &SourceOutput) -> bool {
    o.info.get("input_status").is_some_and(|s| s == "HoloMotion live")
}

#[test]
fn supermimic_headset_sidecar_loss_requires_explicit_reactivation() {
    let pose_port = free_port();
    let skeleton_port = free_port();
    let sidecar = Sidecar::start(&format!("tcp://127.0.0.1:{skeleton_port}"), stand_qpos());
    let mut operator: serde_yaml::Value = serde_yaml::from_str(
        &source_yaml(pose_port, skeleton_port, &sidecar.endpoint),
    ).unwrap();
    operator["holomotion"]["blend_in_s"] = serde_yaml::to_value(0.0).unwrap();
    let mut config: serde_yaml::Value = serde_yaml::from_str(&format!(
        "kind: supermimic_live\nendpoint: '{}'", sidecar.endpoint,
    )).unwrap();
    config["operator"] = operator;
    let mut source = hd_app::create_source("live", &config).unwrap();
    source.start().unwrap();
    source.notify_fsm("HOLD");
    let headset = Headset::start(pose_port);
    let (ready, _) = poll_until(&mut source, 5.0, "SuperMimic XR ready", |output| output.active);
    let frame = ready.frame.unwrap();
    assert_eq!(frame.joint_reference.unwrap().rows, 1);
    assert_eq!(frame.extras["supermimic_reference_v1"].len(), 1334);
    assert!(source.activation_ready().is_ok());
    assert!(sidecar.stats.valid.load(Ordering::Relaxed) > 0);
    assert_eq!(press(&mut source, &headset), vec![events::STAND]);
    source.notify_fsm("STAND");
    assert_eq!(press(&mut source, &headset), vec![events::ACTIVATE]);
    source.notify_fsm("ACTIVE");
    headset.tracking.store(false, Ordering::Relaxed);
    let (lost, _) = poll_until(&mut source, 1.0, "SuperMimic protective HOLD", |output|
        output.events.contains(&events::HOLD.to_string()));
    assert!(stale(&lost));
    assert!(!lost.frame.unwrap().extras.contains_key("supermimic_reference_v1"));
    headset.tracking.store(true, Ordering::Relaxed);
    let recovery = run_for(&mut source, 1.0);
    assert!(recovery.iter().all(|output| !output.active));
    assert!(source.activation_ready().is_err());
    source.notify_fsm("HOLD");
    poll_until(&mut source, 3.0, "SuperMimic fresh recovery window", |output| output.active);
    assert_eq!(press(&mut source, &headset), vec![events::STAND]);
    source.notify_fsm("STAND");
    assert_eq!(press(&mut source, &headset), vec![events::ACTIVATE]);
    source.notify_fsm("ACTIVE");
    headset.tracking.store(false, Ordering::Relaxed);
    poll_until(&mut source, 1.0, "SuperMimic second protective HOLD", |output|
        output.events.contains(&events::HOLD.to_string()));
    assert!(stop(&mut source, &headset).contains(&events::ESTOP.to_string()));
    source.stop();
}

#[test]
fn holomotion_1_5_rejects_missing_left_controls_without_an_xr_timeout() {
    let (pose_port, skeleton_port) = (free_port(), free_port());
    let sidecar = Sidecar::start(&format!("tcp://127.0.0.1:{skeleton_port}"), stand_qpos());
    let mut operator: serde_yaml::Value = serde_yaml::from_str(
        &source_yaml(pose_port, skeleton_port, &sidecar.endpoint),
    ).unwrap();
    operator["holomotion"]["blend_in_s"] = serde_yaml::to_value(0.0).unwrap();
    let mut config: serde_yaml::Value = serde_yaml::from_str(&format!(
        "kind: supermimic_live\nreference_layout: holomotion_1_5\nendpoint: '{}'", sidecar.endpoint,
    )).unwrap();
    config["operator"] = operator;
    let mut source = hd_app::create_source("live", &config).unwrap();
    source.start().unwrap();
    source.notify_fsm("HOLD");
    let headset = Headset::start(pose_port);
    poll_until(&mut source, 5.0, "valid HoloMotion-1.5 reference", |out| out.active);
    source.notify_fsm("ACTIVE");

    assert!(headset.tracking.load(Ordering::Relaxed));
    headset.empty_left.store(true, Ordering::Relaxed);
    let (lost, seen) = poll_until(&mut source, 1.0, "protective HOLD", |out|
        out.events.contains(&events::HOLD.to_string()));
    assert!(seen.iter().chain([&lost]).any(|out| out.notices.iter().any(|notice|
        notice.contains("left:ax_button") && notice.contains("reported left keys: {}"))));
    assert_eq!(tel(&lost, "xr_frame_timeout"), 0.);
    assert!(!lost.active);
    headset.empty_left.store(false, Ordering::Relaxed);
    let resumed = run_for(&mut source, 0.5);
    assert!(resumed.iter().all(|out| !out.events.contains(&events::ACTIVATE.to_string())));
    source.stop();
}

/// HoloMotion backpack controller on a real-time null HAL: scripted standup, headset
/// Left-click HOLD -> STAND -> teleop, 3.5 s tracking loss -> freeze -> KEEP (stays ACTIVE),
/// Left-click KEEP -> teleop after tracking returns.
#[test]
#[cfg(feature = "holomotion")]
fn holomotion_controller_on_null_hal_via_operator() {
    let model = hd_core::config::resolve_path("models/holomotion_v141_backpack/model_22000.onnx");
    if !model.is_file() || !hd_infer::runtime_available() {
        eprintln!("skipping: {} / ONNX Runtime missing", model.display());
        return;
    }
    let (pose_port, skeleton_port) = (free_port(), free_port());
    let sidecar = Sidecar::start(&format!("tcp://127.0.0.1:{skeleton_port}"), stand_qpos());
    let cfg = hd_app::load_profile(
        "profiles/sim_holomotion_v141_backpack_operator.yaml",
        &[
            "hal.kind=\"null\"".into(),
            "hal.lockstep=false".into(),
            "recording.enabled=false".into(),
            "runtime.verbose=false".into(),
            "sources.operator.timeout_s=0.2".into(),
            format!("sources.operator.session.pose_port={pose_port}"),
            "sources.operator.session.telemetry_port=0".into(),
            "sources.operator.session.discovery_port=0".into(),
            "sources.operator.session.pose_udp_port=0".into(),
            format!("sources.operator.teleop_stream.endpoint=\"tcp://127.0.0.1:{skeleton_port}\""),
            format!("sources.operator.holomotion.reference_endpoint=\"{}\"", sidecar.endpoint),
        ],
    )
    .unwrap();
    let mut system = hd_app::build_system(&cfg, hd_app::BuildOptions::default()).unwrap();
    let mut names = system.source_names.clone();
    names.sort();
    assert_eq!(names, vec!["operator", "script"]);
    let running = system.spawn(Some(15.5)).unwrap();
    let t0 = Instant::now();
    let at = |s: f64| thread::sleep((t0 + Duration::from_secs_f64(s)).saturating_duration_since(Instant::now()));
    let headset = Headset::start(pose_port);
    at(4.0);
    headset.press_left(); // HOLD -> STAND (ACTIVE on the default-pose reference)
    at(5.5);
    headset.press_left(); // STAND -> teleop
    at(7.0);
    headset.tracking.store(false, Ordering::Relaxed); // freeze, KEEP at ~9 s
    at(10.5);
    headset.tracking.store(true, Ordering::Relaxed);
    at(12.0);
    headset.press_left(); // KEEP -> teleop
    let s = running.join().unwrap();
    drop(headset);
    let published = sidecar.stats.published.load(Ordering::Relaxed);
    drop(sidecar);
    assert!(s.error.is_none(), "{:?}", s.error);
    assert!(s.last_fault.is_none(), "{:?}", s.last_fault);
    let tr = &s.transitions;
    assert_eq!(tr.iter().filter(|t| t.contains("HOLD -> ACTIVE")).count(), 1, "{tr:?}");
    assert!(!tr.iter().any(|t| t.contains("ACTIVE -> ")), "KEEP stays ACTIVE: {tr:?}");
    assert!(!tr.iter().any(|t| t.contains("DAMPING") || t.contains("ESTOP")), "{tr:?}");
    assert!(published > 300, "sidecar published {published}");
}
