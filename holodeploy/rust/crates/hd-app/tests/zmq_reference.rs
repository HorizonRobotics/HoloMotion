//! `kind: zmq_reference` over loopback TCP: an in-process publisher (HoloMotion wire
//! format, [`hd_app::zmq_reference::encode`]) on a random 127.0.0.1 port, the source
//! polled at 50 Hz like the control loop. Cases: steady stream, dropped packets,
//! jitter / bursts, pause -> stale -> freeze -> ring restart, bad packets; plus the
//! HoloMotion controller on a real-time null HAL (skips without the model).

use std::collections::BTreeSet;
use std::thread;
use std::time::{Duration, Instant};

use hd_app::zmq_reference::{encode, ZmqReferenceSource, NUM_JOINTS, QPOS_DIM, STALE_EXTRA};
use hd_adapters::holomotion::{window_of, CURRENT_INDEX, WINDOW_FRAMES};
use hd_core::{CommandSource, SourceOutput, Telemetry};

const TOPIC: &[u8] = b"reference_qpos";

fn qpos(k: i64) -> [f64; QPOS_DIM] {
    let mut v = [0.0; QPOS_DIM];
    v[0] = k as f64 * 0.01;
    v[2] = 0.75;
    v[3] = 1.0;
    v[7] = k as f64; // frame tag in dof 0
    v
}

fn tel(o: &SourceOutput, k: &str) -> i64 {
    match o.telemetry.get(k) {
        Some(Telemetry::I64(v)) => *v,
        other => panic!("telemetry {k}: {other:?}"),
    }
}

/// Window rows as frame tags (None = no window).
fn tags(o: &SourceOutput) -> Option<Vec<i64>> {
    let f = o.frame.as_ref().unwrap();
    window_of(f, NUM_JOINTS).unwrap().map(|(j, _)| (0..WINDOW_FRAMES).map(|k| j.row(k)[0] as i64).collect())
}

fn stale(o: &SourceOutput) -> bool {
    o.frame.as_ref().unwrap().extras.get(STALE_EXTRA).is_some_and(|v| v[0] != 0.0)
}

struct Rig {
    _ctx: zmq::Context,
    publ: Option<zmq::Socket>,
    src: ZmqReferenceSource,
}

/// Publisher bound to a random port, source connected; returns once the subscription
/// is live (frame 0 published until the source saw it).
fn rig(extra_cfg: &str) -> Rig {
    let ctx = zmq::Context::new();
    let publ = ctx.socket(zmq::PUB).unwrap();
    publ.set_sndhwm(10_000).unwrap();
    publ.bind("tcp://127.0.0.1:*").unwrap();
    let ep = publ.get_last_endpoint().unwrap().unwrap();
    let cfg: serde_yaml::Value =
        serde_yaml::from_str(&format!("kind: zmq_reference\nendpoint: {ep}\n{extra_cfg}")).unwrap();
    let mut src = ZmqReferenceSource::from_value("ref", &cfg).unwrap();
    src.start().unwrap();
    let t0 = Instant::now();
    loop {
        publ.send(encode(TOPIC, &qpos(0), Some(0), None), 0).unwrap();
        thread::sleep(Duration::from_millis(10));
        let o = src.poll(None, 0);
        if tel(&o, "frames") > 0 {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(5), "subscription never came up");
    }
    Rig { _ctx: ctx, publ: Some(publ), src }
}

/// Publish `(delay_before_ms, index)` items from a thread while polling the source every
/// 20 ms; returns all outputs (polling continues `tail_ms` after the publisher ends) and
/// the slowest poll.
fn run(rig: &mut Rig, schedule: Vec<(u64, Vec<u8>)>, tail_ms: u64) -> (Vec<SourceOutput>, Duration) {
    let publ = rig.publ.take().unwrap();
    let h = thread::spawn(move || {
        for (delay, msg) in schedule {
            thread::sleep(Duration::from_millis(delay));
            publ.send(msg, 0).unwrap();
        }
        publ
    });
    let mut outs = Vec::new();
    let mut worst = Duration::ZERO;
    let mut done_at: Option<Instant> = None;
    let mut next = Instant::now();
    loop {
        let t = Instant::now();
        outs.push(rig.src.poll(None, 0));
        worst = worst.max(t.elapsed());
        if done_at.is_none() && h.is_finished() {
            done_at = Some(Instant::now());
        }
        if done_at.is_some_and(|d| d.elapsed() > Duration::from_millis(tail_ms)) {
            break;
        }
        next += Duration::from_millis(20);
        thread::sleep(next.saturating_duration_since(Instant::now()));
    }
    rig.publ = Some(h.join().unwrap());
    (outs, worst)
}

fn steady(indices: impl IntoIterator<Item = i64>) -> Vec<(u64, Vec<u8>)> {
    indices.into_iter().map(|i| (20, encode(TOPIC, &qpos(i), Some(i), Some(0.0)))).collect()
}

fn consecutive(w: &[i64]) -> bool {
    w.windows(2).all(|p| p[1] == p[0] + 1)
}

#[test]
fn steady_stream_windows_follow_the_ring() {
    let mut r = rig("");
    let (outs, worst) = run(&mut r, steady(1..=60), 100);
    let last = outs.last().unwrap();
    assert_eq!(tel(last, "frames"), 61);
    assert_eq!((tel(last, "gap_frames"), tel(last, "resets"), tel(last, "bad"), tel(last, "overflow")), (0, 0, 0, 0));
    assert_eq!(tel(last, "frame_index"), 60);
    // every window: 13 consecutive frames, current = newest - 11
    let mut windows = 0;
    for o in &outs {
        if let Some(w) = tags(o) {
            assert!(consecutive(&w), "{w:?}");
            windows += 1;
        }
    }
    assert!(windows > 30, "{windows}");
    let w = tags(last).unwrap();
    assert_eq!(w[CURRENT_INDEX], 49);
    assert_eq!(w[WINDOW_FRAMES - 1], 60);
    assert!(last.active && !stale(last));
    // before 13 frames: no window, not active
    assert!(tags(&outs[0]).is_none() && !outs[0].active);
    assert!(worst < Duration::from_millis(5), "slowest poll {worst:?}");
}

#[test]
fn dropped_packets_are_filled_with_the_last_pose() {
    let mut r = rig("");
    let lost: BTreeSet<i64> = [20, 21, 30].into();
    let (outs, _) = run(&mut r, steady((1..=40).filter(|i| !lost.contains(i))), 100);
    let last = outs.last().unwrap();
    assert_eq!(tel(last, "gap_frames"), 3);
    assert_eq!(tel(last, "frames"), 38);
    assert_eq!(tel(last, "resets"), 0);
    // a window spanning the first gap holds 19 for three slots
    let held = outs.iter().filter_map(tags).any(|w| w.windows(4).any(|p| p == [19, 19, 19, 22]));
    assert!(held);
    // newest 40, 12 slots: 29 30->29 31..40
    assert_eq!(tags(last).unwrap(), vec![28, 29, 29, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40]);
}

#[test]
fn jitter_and_bursts_lose_nothing() {
    let mut r = rig("");
    // pairs back-to-back every 40 ms, every 5th pair 15 ms late
    let mut sched = Vec::new();
    for i in 1..=60i64 {
        let delay = if i % 2 == 1 { if i % 10 == 1 { 55 } else { 40 } } else { 0 };
        sched.push((delay, encode(TOPIC, &qpos(i), Some(i), None)));
        // duplicates on top are ignored
        if i % 7 == 0 {
            sched.push((0, encode(TOPIC, &qpos(i), Some(i), None)));
        }
    }
    let (outs, worst) = run(&mut r, sched, 100);
    let last = outs.last().unwrap();
    assert_eq!(tel(last, "frames"), 61);
    assert!(tel(last, "dup") >= 8, "{}", tel(last, "dup")); // + late warm-up duplicates
    assert_eq!((tel(last, "gap_frames"), tel(last, "resets")), (0, 0));
    for w in outs.iter().filter_map(tags) {
        assert!(consecutive(&w), "{w:?}");
    }
    assert_eq!(tags(last).unwrap()[CURRENT_INDEX], 49);
    assert!(worst < Duration::from_millis(5), "slowest poll {worst:?}");
}

#[test]
fn pause_goes_stale_then_restarts_the_ring() {
    let mut r = rig("stale_after_s: 0.2");
    let mut sched = steady(1..=30);
    sched.push((450, encode(TOPIC, &qpos(31), Some(31), None)));
    sched.extend(steady(32..=60));
    let (outs, _) = run(&mut r, sched, 100);
    // stale while paused: window kept, flagged, inactive
    let frozen: Vec<&SourceOutput> = outs.iter().filter(|o| stale(o) && tags(o).is_some()).collect();
    assert!(frozen.len() >= 5, "{}", frozen.len());
    assert!(frozen.iter().all(|o| !o.active && tags(o).unwrap()[WINDOW_FRAMES - 1] == 30));
    assert!(outs.iter().any(|o| o.notices.iter().any(|n| n.contains("stale"))));
    // resume: ring restarted (no window spans the pause), primed again, live
    let last = outs.last().unwrap();
    assert_eq!(tel(last, "resets"), 1);
    let pos = outs.iter().rposition(|o| tags(o).is_some_and(|w| w[12] == 30)).unwrap();
    assert!(outs[pos..].iter().any(|o| tags(o).is_none() && stale(o)), "re-priming without a window");
    for w in outs.iter().filter_map(tags) {
        assert!(consecutive(&w), "{w:?}");
        assert!(w[0] >= 31 || w[12] <= 30, "window spans the pause: {w:?}");
    }
    assert!(last.active && !stale(last));
    assert_eq!(tags(last).unwrap()[CURRENT_INDEX], 49);
}

#[test]
fn bad_packets_are_counted_and_dropped() {
    let mut r = rig("");
    let mut sched = steady(1..=20);
    let mut garbage = TOPIC.to_vec();
    garbage.extend_from_slice(b"not a header");
    sched.insert(5, (0, garbage));
    let mut other = b"reference_qpos2".to_vec(); // prefix-matches the SUB filter
    other.extend_from_slice(&encode(b"", &qpos(99), Some(99), None));
    sched.insert(9, (0, other));
    let mut nan = qpos(7);
    nan[12] = f64::NAN;
    sched.insert(12, (0, encode(TOPIC, &nan, Some(100), None)));
    let (outs, _) = run(&mut r, sched, 1100);
    let last = outs.last().unwrap();
    assert_eq!(tel(last, "bad"), 3);
    assert_eq!((tel(last, "frames"), tel(last, "gap_frames"), tel(last, "resets")), (21, 0, 0));
    assert_eq!(tags(last).unwrap()[WINDOW_FRAMES - 1], 20);
    assert!(outs.iter().any(|o| o.notices.iter().any(|n| n.contains("bad reference packet"))));
}

/// HoloMotion backpack controller on a real-time null HAL fed by a 50 Hz stream of the
/// standing pose: activation only after the window is ready, ACTIVE without fault.
#[test]
#[cfg(feature = "holomotion")]
fn holomotion_zmq_on_null_hal() {
    let model = hd_core::config::resolve_path("models/holomotion_v141_backpack/model_22000.onnx");
    if !model.is_file() || !hd_infer::runtime_available() {
        eprintln!("skipping: {} / ONNX Runtime missing", model.display());
        return;
    }
    let ctx = zmq::Context::new();
    let publ = ctx.socket(zmq::PUB).unwrap();
    publ.bind("tcp://127.0.0.1:*").unwrap();
    let ep = publ.get_last_endpoint().unwrap().unwrap();
    let robot = hd_core::RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
    let mut stand = [0.0; QPOS_DIM];
    stand[2] = 0.757;
    stand[3] = 1.0;
    stand[7..].copy_from_slice(&robot.stand_q);
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    // stream starts 1.5 s late: the 3.5 s activation must still succeed (2 s wait)
    let h = thread::spawn(move || {
        thread::sleep(Duration::from_millis(1500));
        let mut i = 0i64;
        let t0 = Instant::now();
        while !stop2.load(std::sync::atomic::Ordering::Relaxed) {
            publ.send(encode(TOPIC, &stand, Some(i), None), 0).unwrap();
            i += 1;
            thread::sleep((t0 + Duration::from_millis(20 * i as u64)).saturating_duration_since(Instant::now()));
        }
    });
    let cfg = hd_app::load_profile(
        "profiles/sim_holomotion_v141_backpack_zmq.yaml",
        &[
            "hal.kind=\"null\"".into(),
            "hal.lockstep=false".into(),
            format!("sources.ref.endpoint={ep}"),
            "recording.enabled=false".into(),
            "runtime.verbose=false".into(),
        ],
    )
    .unwrap();
    let system = hd_app::build_system(&cfg, hd_app::BuildOptions::default()).unwrap();
    let s = system.run(Some(6.0)).unwrap();
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    h.join().unwrap();
    assert!(s.error.is_none(), "{:?}", s.error);
    assert!(s.transitions.iter().any(|t| t.contains("-> ACTIVE")), "{:?}", s.transitions);
    assert!(s.last_fault.is_none(), "{:?}", s.last_fault);
}
