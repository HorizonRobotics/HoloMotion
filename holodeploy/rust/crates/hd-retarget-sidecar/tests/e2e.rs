//! End to end over ZMQ: in-process sidecar with the Rust IK, and the `holodeploy-retarget-rs`
//! binary (status file, exit codes, SIGTERM), mirroring python/tests/test_retarget_sidecar.py.

use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use hd_protocol::teleop::SkeletonMsg;
use hd_retarget_sidecar::status::read_status;
use hd_retarget_sidecar::util::mono_ns;
use hd_retarget_sidecar::wire::{REFERENCE_TOPIC, SKELETON_TOPIC};
use hd_retarget_sidecar::{synth, RetargetCore, Sidecar, SidecarConfig};

const BIN: &str = env!("CARGO_BIN_EXE_holodeploy-retarget-rs");

fn ipc(dir: &Path, name: &str) -> String {
    format!("ipc://{}", dir.join(name).display())
}

fn skeleton(seq: i64) -> Vec<u8> {
    SkeletonMsg {
        body_poses: synth::standing_pose(std::f64::consts::PI),
        frame_seq: seq,
        sample_t_ns: 0,
        mono_ns: mono_ns(),
        coordinate_space: 1,
        tracking_valid: true,
        analog: [[0.0; 4]; 2],
    }
    .encode(SKELETON_TOPIC.as_bytes())
}

#[test]
fn streams_on_the_50hz_grid_and_stops_when_stale() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = SidecarConfig::default();
    cfg.skeleton.endpoint = ipc(dir.path(), "skel");
    cfg.reference.endpoint = ipc(dir.path(), "ref");
    let ctx = zmq::Context::new();
    let skel_pub = ctx.socket(zmq::PUB).unwrap();
    skel_pub.bind(&cfg.skeleton.endpoint).unwrap(); // holodeploy-rs binds 6003
    let r = hd_retarget::Retargeter::new(&cfg.holoretarget).unwrap();
    let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
    let core = RetargetCore::new(cfg.clone(), r, None, Box::new(|_| {}));
    let mut sidecar = Sidecar::new(core, stop, Box::new(|_| {})).unwrap();
    let ref_sub = ctx.socket(zmq::SUB).unwrap();
    ref_sub.set_subscribe(REFERENCE_TOPIC.as_bytes()).unwrap();
    ref_sub.connect(&cfg.reference.endpoint).unwrap();
    let side = std::thread::spawn(move || sidecar.run(Some(2.0)));

    std::thread::sleep(Duration::from_millis(300));
    let t0 = Instant::now();
    let mut seq = 0;
    while t0.elapsed() < Duration::from_millis(1000) {
        seq += 1;
        skel_pub.send(skeleton(seq), 0).unwrap();
        std::thread::sleep(Duration::from_micros(13_900)); // ~72 Hz
    }
    let stopped_ns = mono_ns();
    let summary = side.join().unwrap();

    let mut pkts = Vec::new();
    while let Ok(m) = ref_sub.recv_bytes(zmq::DONTWAIT) {
        pkts.push(hd_protocol::holomotion_ref::decode(&m, REFERENCE_TOPIC.as_bytes()).unwrap());
    }
    assert!(pkts.len() >= 40, "only {} reference packets", pkts.len());
    let idx: Vec<i64> = pkts.iter().map(|p| p.frame_index.unwrap()).collect();
    assert!(
        idx.windows(2).all(|w| w[1] == w[0] + 1),
        "frame_index not consecutive: {idx:?}"
    );
    for p in &pkts {
        assert!(p.qpos.iter().all(|v| v.is_finite()));
        assert!((0.3..1.3).contains(&p.qpos[2]));
    }
    // output stops within stale_timeout (+ a tick) after the skeleton stops
    let last_mono = pkts.last().unwrap().timestamp_monotonic.unwrap();
    let stale_s = (last_mono - stopped_ns as f64 * 1e-9).max(0.0);
    assert!(
        stale_s <= cfg.stale_timeout_s + 0.03,
        "published {stale_s:.3}s after the skeleton stopped"
    );
    let c = &summary["counters"];
    assert_eq!(c["published"].as_u64().unwrap() as usize, pkts.len());
    assert_eq!(c["activations"], 1);
    assert_eq!(c["nonfinite"], 0);
    assert!(c["stale_ticks"].as_u64().unwrap() > 0);
    assert!(summary["retarget_ms"]["p50"].as_f64().unwrap() < 5.0);
}

fn wait_status(path: &Path, states: &[&str], timeout: Duration) -> serde_json::Value {
    let t0 = Instant::now();
    loop {
        if let Some(s) = read_status(path) {
            if states.contains(&s["state"].as_str().unwrap_or("")) {
                return s;
            }
        }
        assert!(
            t0.elapsed() < timeout,
            "status {states:?} not reached: {:?}",
            read_status(path)
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn binary_status_ready_and_sigterm() {
    let dir = tempfile::tempdir().unwrap();
    let status = dir.path().join("retarget.status.json");
    let stats = dir.path().join("stats.json");
    let mut child = Command::new(BIN)
        .args([
            "--skeleton-endpoint",
            &ipc(dir.path(), "skel"),
            "--reference-endpoint",
            &ipc(dir.path(), "ref"),
        ])
        .arg("--status-file")
        .arg(&status)
        .arg("--stats-json")
        .arg(&stats)
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let s = wait_status(&status, &["ready"], Duration::from_secs(10));
    assert_eq!(s["pid"], child.id());
    assert_eq!(s["backend"], "rust");
    // SAFETY: plain kill(2) on our child.
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let code = child.wait().unwrap();
    assert_eq!(code.code(), Some(0));
    assert_eq!(read_status(&status).unwrap()["state"], "stopped");
    let st: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&stats).unwrap()).unwrap();
    assert!(st["startup"]["total_s"].as_f64().unwrap() < 5.0);
    assert_eq!(st["startup"]["warmup_calls"], 100);
}

#[test]
fn binary_warmup_only() {
    let dir = tempfile::tempdir().unwrap();
    let status = dir.path().join("s.json");
    let out = Command::new(BIN)
        .arg("--warmup-only")
        .arg("--status-file")
        .arg(&status)
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let s = read_status(&status).unwrap();
    assert_eq!(
        (s["state"].as_str(), s["detail"].as_str()),
        (Some("stopped"), Some("warmup-only"))
    );
}

#[test]
fn binary_fatal_init_exits_3() {
    let dir = tempfile::tempdir().unwrap();
    let status = dir.path().join("s.json");
    let bad = dir.path().join("bad.yaml");
    std::fs::write(&bad, "rate_hz: 50\nbogus_key: 1\n").unwrap();
    let out = Command::new(BIN)
        .arg("--config")
        .arg(&bad)
        .arg("--status-file")
        .arg(&status)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
    let s = read_status(&status).unwrap();
    assert_eq!(s["state"], "error");
    assert!(s["detail"].as_str().unwrap().contains("config"));
}

#[test]
fn binary_port_in_use_exits_3() {
    let dir = tempfile::tempdir().unwrap();
    let status = dir.path().join("s.json");
    let ctx = zmq::Context::new();
    let squat = ctx.socket(zmq::PUB).unwrap();
    squat.bind("tcp://127.0.0.1:*").unwrap();
    let ep = squat.get_last_endpoint().unwrap().unwrap();
    let out = Command::new(BIN)
        .args([
            "--skeleton-endpoint",
            &ipc(dir.path(), "skel"),
            "--reference-endpoint",
            &ep,
        ])
        .arg("--status-file")
        .arg(&status)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
    let s = read_status(&status).unwrap();
    assert_eq!(s["state"], "error");
    assert!(s["detail"].as_str().unwrap().contains("ZMQ"), "{s}");
}
