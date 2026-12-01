//! Loopback Operator XR headset (development only, no device).
//!
//! Connects to the Operator SDK pose port of a running `operator_xr` source (native SDK
//! wire: Hello -> DeviceDescriptor, then `XrStateFrame` JSON, the same peer as
//! tests/operator_holomotion.rs) and streams a synthetic standing `pico_bd_24` skeleton
//! (godot_world, y up, approximate SMPL proportions, identity bone rotations) plus both
//! controllers at 50 Hz. NOT human motion data: it exercises the plumbing (skeleton ->
//! HoloRetarget sidecar -> reference_qpos -> HoloMotion windows). docs/teleop/holomotion_vr_teleop.md.
//!
//! ```text
//! cargo run --release -p hd-app --example operator_loopback_headset -- \
//!     --port 63901 --left-click-at 6 --wave-at 8 --tracking-off-at 15 --tracking-off-for 3 --left-click-at 22
//! ```
//!
//! Data collection rehearsal (scripts/collection_e2e.py --vr): `--episode-at T` = right A
//! (start / stop pending / confirm success), `--failure-at T` =
//! right B (confirm failure), `--estop-at T` holds both sticks for 400 ms, `--trigger-wave P` = both triggers follow a cosine of
//! period P s (right half a period behind; holodeploy-hand grasp input).
//!
//! Headset UI rehearsal (contracts/operator_blueprint.md): the peer advertises
//! `blueprint_v1`; `--blueprint-log F` appends every received `Blueprint` /
//! `BlueprintState` as one JSON line `{"t", "kind", "data"}`, and `--select-task-at T=NAME`
//! confirms task NAME in the task menu (`menu_select`, or its `menu_item` row fallback).
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use clap::Parser;
use operator_xr::xr_state::{BodyState, ControllerInput, ControllerPair, ControllerState, TrackedJoint, TrackedPose};
use operator_xr::XrStateFrame;

/// pico_bd_24 (SMPL order) standing pose, metres, godot_world (x right, y up).
const SKELETON: [[f64; 3]; 24] = [
    [0.00, 0.95, 0.0], [0.09, 0.87, 0.0], [-0.09, 0.87, 0.0], [0.00, 1.06, 0.0],
    [0.10, 0.50, 0.0], [-0.10, 0.50, 0.0], [0.00, 1.19, 0.0], [0.10, 0.08, 0.0],
    [-0.10, 0.08, 0.0], [0.00, 1.25, 0.0], [0.10, 0.02, -0.12], [-0.10, 0.02, -0.12],
    [0.00, 1.45, 0.0], [0.07, 1.38, 0.0], [-0.07, 1.38, 0.0], [0.00, 1.58, 0.0],
    [0.17, 1.40, 0.0], [-0.17, 1.40, 0.0], [0.19, 1.12, 0.0], [-0.19, 1.12, 0.0],
    [0.20, 0.88, 0.0], [-0.20, 0.88, 0.0], [0.20, 0.80, 0.0], [-0.20, 0.80, 0.0],
];

#[derive(Parser)]
#[command(about = "Loopback Operator XR headset (synthetic skeleton, development only)")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// operator_xr session.pose_port
    #[arg(long, default_value_t = 63901)]
    port: u16,
    /// stop after this many seconds (0 = forever)
    #[arg(long, default_value_t = 0.0)]
    duration: f64,
    /// press the ABXY chord for 100 ms at these times (s after connecting), repeatable
    #[arg(long)]
    abxy_at: Vec<f64>,
    /// left stick click for 100 ms (mode changes on release), repeatable
    #[arg(long)]
    left_click_at: Vec<f64>,
    /// both sticks held for 400 ms (ESTOP), repeatable
    #[arg(long)]
    estop_at: Vec<f64>,
    /// start a slow right-arm wave at this time
    #[arg(long)]
    wave_at: Option<f64>,
    /// body tracking lost at these times, repeatable
    #[arg(long)]
    tracking_off_at: Vec<f64>,
    /// tracking loss duration (s)
    #[arg(long, default_value_t = 3.0)]
    tracking_off_for: f64,
    /// keep retrying the connection this long (s)
    #[arg(long, default_value_t = 120.0)]
    wait: f64,
    /// replay `body_poses` f32[N, 24, 7] (pos xyz + quat xyzw) from an npz at its
    /// `rate_hz` (looping) instead of the synthetic standing skeleton
    #[arg(long)]
    replay: Option<std::path::PathBuf>,
    /// coordinate_space written into the frames (must match the source config)
    #[arg(long, default_value = "godot_world")]
    coordinate_space: String,
    /// right A pressed 150 ms: start / stop pending / confirm success (repeatable)
    #[arg(long)]
    episode_at: Vec<f64>,
    /// right B pressed 150 ms: confirm failure of a stopped episode (repeatable)
    #[arg(long, alias = "discard-at")]
    failure_at: Vec<f64>,
    /// both triggers follow 0.5 - 0.5 cos(2 pi t / P), right half a period behind (0 = off)
    #[arg(long, default_value_t = 0.0)]
    trigger_wave: f64,
    /// append received Blueprint / BlueprintState messages here (JSON lines)
    #[arg(long)]
    blueprint_log: Option<std::path::PathBuf>,
    /// confirm a task in the headset task menu: `T=NAME` (repeatable)
    #[arg(long)]
    select_task_at: Vec<String>,
}

/// Controller inputs of one frame besides the ABXY chord.
#[derive(Clone, Copy, Default, PartialEq)]
struct Pad { right_a: bool, right_b: bool, left_click: bool, right_click: bool, trigger: [f64; 2] }

fn pad_at(a: &Args, t: f64) -> Pad {
    let within = |ts: &[f64], lo: f64, hi: f64| ts.iter().any(|s| (s + lo..s + hi).contains(&t));
    let trig = |phase: f64| if a.trigger_wave > 0.0 { 0.5 - 0.5 * (std::f64::consts::TAU * (t / a.trigger_wave + phase)).cos() } else { 0.0 };
    Pad {
        right_a: within(&a.episode_at, 0.0, 0.15),
        right_b: within(&a.failure_at, 0.0, 0.15),
        left_click: within(&a.left_click_at, 0.0, 0.1) || within(&a.estop_at, 0.0, 0.4),
        right_click: within(&a.estop_at, 0.0, 0.4),
        trigger: [trig(0.0), trig(0.5)],
    }
}

/// Replayed skeleton: frames of 24 x (pos xyz, quat xyzw) and their rate.
struct Replay { frames: Vec<[[f64; 7]; 24]>, rate_hz: f64 }

fn load_replay(path: &std::path::Path) -> Replay {
    let arrays = hd_io::npz::read_npz(path).expect("read replay npz");
    let poses = &arrays["body_poses"];
    assert!(poses.shape.len() == 3 && poses.shape[1] == 24 && poses.shape[2] == 7, "body_poses must be N x 24 x 7");
    let flat = poses.to_f64_vec();
    let frames = flat.chunks_exact(24 * 7).map(|c| std::array::from_fn(|j| std::array::from_fn(|k| c[j * 7 + k]))).collect();
    let rate_hz = arrays.get("rate_hz").map(|r| r.to_f64_vec()[0]).unwrap_or(50.0);
    Replay { frames, rate_hz }
}

fn send(peer: &mut TcpStream, name: &str, payload: &serde_json::Value) -> std::io::Result<()> {
    let data = serde_json::to_vec(payload).expect("json");
    peer.write_all(&(name.len() as i32).to_le_bytes())?;
    peer.write_all(name.as_bytes())?;
    peer.write_all(&(data.len() as i32).to_le_bytes())?;
    peer.write_all(&data)
}

fn receive(peer: &mut TcpStream) -> std::io::Result<String> {
    receive_data(peer).map(|(name, _)| name)
}

fn receive_data(peer: &mut TcpStream) -> std::io::Result<(String, Vec<u8>)> {
    let mut len = [0; 4];
    peer.read_exact(&mut len)?;
    let mut name = vec![0; i32::from_le_bytes(len).max(0) as usize];
    peer.read_exact(&mut name)?;
    peer.read_exact(&mut len)?;
    let mut data = vec![0; i32::from_le_bytes(len).max(0) as usize];
    peer.read_exact(&mut data)?;
    Ok((String::from_utf8_lossy(&name).into_owned(), data))
}

/// The task-menu event confirming `name` in Blueprint `bp` (None: no such task / menu).
fn task_event(bp: &serde_json::Value, name: &str, sequence: u64) -> Option<serde_json::Value> {
    let comps = bp["components"].as_array()?;
    let (component, action, value) = if let Some(c) = comps.iter().find(|c| c["type"] == "menu_select") {
        (c["id"].clone(), c["properties"]["action"].clone(), serde_json::json!(name))
    } else {
        let c = comps.iter().find(|c| c["type"] == "menu_item" && c["properties"]["title"] == format!("Task: {name}"))?;
        (c["id"].clone(), c["properties"]["action"].clone(), serde_json::json!(true))
    };
    Some(serde_json::json!({"schema": "operator.blueprint_event.v1", "blueprint_id": bp["blueprint_id"],
        "blueprint_revision": bp["revision"], "sequence": sequence, "timestamp_ns": sequence,
        "component_id": component, "action": action, "value": value}))
}

#[allow(clippy::too_many_arguments)]
fn frame(seq: u64, stamp: u64, space: &str, replay: Option<&[[f64; 7]; 24]>, wave_t: Option<f64>,
         tracking: bool, abxy: bool, pad: Pad) -> serde_json::Value {
    let mut joints = SKELETON;
    let mut rot = [[0.0, 0.0, 0.0, 1.0]; 24];
    if let Some(r) = replay {
        for (j, p) in r.iter().enumerate() {
            joints[j] = [p[0], p[1], p[2]];
            rot[j] = [p[3], p[4], p[5], p[6]];
        }
    }
    if let Some(t) = wave_t {
        // right elbow / wrist / hand swing forward and up
        let a = 0.6 * (1.0 - (t * 1.5).cos());
        for (i, r) in [(19, 0.28), (21, 0.52), (23, 0.60)] {
            joints[i][1] = 1.40 - r * a.cos();
            joints[i][2] = -r * a.sin();
        }
    }
    let pose = |p: [f64; 3]| TrackedPose { valid: true, sample_timestamp_ns: stamp, position: p, ..TrackedPose::default() };
    let b = abxy as u8 as f64;
    let controller = |p: [f64; 3], right: bool| ControllerState {
        pose: pose(p),
        input: ControllerInput {
            sample_timestamp_ns: stamp,
            values: [("ax_button", b.max((right && pad.right_a) as u8 as f64)),
                     ("by_button", b.max((right && pad.right_b) as u8 as f64)),
                     ("primary_click", if right { pad.right_click } else { pad.left_click } as u8 as f64), ("primary_x", 0.0), ("primary_y", 0.0),
                     ("trigger", pad.trigger[right as usize]), ("grip", 0.0)]
                .into_iter().map(|(k, v)| (k.into(), v)).collect(),
        },
        interaction_profile: "pico".into(),
    };
    let f = XrStateFrame {
        frame_id: seq, timestamp_ns: stamp, coordinate_space: space.into(),
        controllers: ControllerPair { left: Some(controller(joints[22], false)), right: Some(controller(joints[23], true)) },
        body: Some(BodyState {
            active: tracking, sample_timestamp_ns: stamp, joint_set: "pico_bd_24".into(), body_flags: 0,
            joints: joints.iter().enumerate().map(|(i, p)| TrackedJoint {
                joint: i as u16, flags: 3, tracked: true, radius_m: 0.0,
                pose: TrackedPose { rotation: rot[i], ..pose(*p) },
            }).collect(),
        }),
        ..XrStateFrame::default()
    };
    serde_json::to_value(&f).expect("frame json")
}

fn main() -> std::io::Result<()> {
    let a = Args::parse();
    let replay = a.replay.as_deref().map(load_replay);
    let period = Duration::from_secs_f64(1.0 / replay.as_ref().map_or(50.0, |r| r.rate_hz));
    let deadline = Instant::now() + Duration::from_secs_f64(a.wait);
    let mut peer = loop {
        match TcpStream::connect((a.host.as_str(), a.port)) {
            Ok(p) => break p,
            Err(e) if Instant::now() > deadline => return Err(e),
            Err(_) => std::thread::sleep(Duration::from_millis(200)),
        }
    };
    peer.set_nodelay(true)?;
    send(&mut peer, "Hello", &serde_json::json!({"version": "2.0", "capabilities": ["xr_state_v1", "blueprint_v1"]}))?;
    let reply = receive(&mut peer)?;
    assert_eq!(reply, "DeviceDescriptor", "unexpected SDK handshake reply");
    // the SDK writes telemetry / Blueprint messages back: keep draining them
    let mut reader = peer.try_clone()?;
    let blueprint = std::sync::Arc::new(std::sync::Mutex::new(serde_json::Value::Null));
    let latest = blueprint.clone();
    let mut log = a.blueprint_log.as_ref().map(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).expect("blueprint log"));
    let t_connect = Instant::now();
    std::thread::spawn(move || while let Ok((name, data)) = receive_data(&mut reader) {
        if name != "Blueprint" && name != "BlueprintState" { continue; }
        let data: serde_json::Value = serde_json::from_slice(&data).unwrap_or_default();
        if name == "Blueprint" { *latest.lock().unwrap() = data.clone(); }
        if let Some(f) = log.as_mut() {
            let line = serde_json::json!({"t": t_connect.elapsed().as_secs_f64(), "kind": name, "data": data});
            let _ = writeln!(f, "{line}");
        }
    });
    let mut selects: Vec<(f64, String)> = a.select_task_at.iter().map(|s| {
        let (t, name) = s.split_once('=').expect("--select-task-at T=NAME");
        (t.parse().expect("--select-task-at time"), name.to_string())
    }).collect();
    println!("connected to {}:{}", a.host, a.port);
    let t0 = Instant::now();
    let mut seq = 0u64;
    let mut last = (true, false);
    let mut last_pad = Pad::default();
    loop {
        let t = t0.elapsed().as_secs_f64();
        if a.duration > 0.0 && t > a.duration {
            break;
        }
        seq += 1;
        let abxy = a.abxy_at.iter().any(|s| (*s..*s + 0.1).contains(&t));
        let tracking = !a.tracking_off_at.iter().any(|s| (*s..*s + a.tracking_off_for).contains(&t));
        if (tracking, abxy) != last {
            println!("t={t:.2} tracking={tracking} abxy={abxy}");
            last = (tracking, abxy);
        }
        if let Some(i) = selects.iter().position(|(at, _)| t >= *at) {
            let (_, name) = selects.remove(i);
            let bp = blueprint.lock().unwrap().clone();
            match task_event(&bp, &name, seq) {
                Some(ev) => { send(&mut peer, "BlueprintEvent", &ev)?; println!("t={t:.2} select task {name:?}"); }
                None => println!("t={t:.2} select task {name:?}: no task menu / task in the Blueprint"),
            }
        }
        let pad = pad_at(&a, t);
        let buttons = |p: &Pad| (p.right_a, p.right_b, p.left_click, p.right_click);
        if buttons(&pad) != buttons(&last_pad) {
            println!("t={t:.2} right_a={} right_b={} left_click={} right_click={}", pad.right_a, pad.right_b, pad.left_click, pad.right_click);
        }
        last_pad = pad;
        let wave = a.wave_at.filter(|w| t >= *w).map(|w| t - w);
        let pose = replay.as_ref().map(|r| &r.frames[(seq as usize - 1) % r.frames.len()]);
        let stamp = (period * seq as u32).as_nanos() as u64;
        send(&mut peer, "XrStateFrame", &frame(seq, stamp, &a.coordinate_space, pose, wave, tracking, abxy, pad))?;
        std::thread::sleep((t0 + period * seq as u32).saturating_duration_since(Instant::now()));
    }
    Ok(())
}
