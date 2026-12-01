//! Tick / state logic, ported from python/tests/test_retarget_sidecar.py (Python sidecar).

use hd_retarget_sidecar::wire::SkeletonFrame;
use hd_retarget_sidecar::{synth, FakeRetargeter, RetargetCore, SidecarConfig};

const MS: i64 = 1_000_000;

fn frame(seq: i64, valid: bool, space: u8, mono_ns: i64) -> SkeletonFrame {
    SkeletonFrame {
        body_poses: synth::standing_pose(std::f64::consts::PI),
        frame_seq: seq,
        sample_t_ns: 0,
        mono_ns,
        coordinate_space: space,
        tracking_valid: valid,
    }
}

fn f(seq: i64) -> SkeletonFrame {
    frame(seq, true, 1, 0)
}

fn core_with(cfg: SidecarConfig, fake: FakeRetargeter) -> RetargetCore<FakeRetargeter> {
    RetargetCore::new(cfg, fake, None, Box::new(|_| {}))
}

fn core() -> RetargetCore<FakeRetargeter> {
    core_with(SidecarConfig::default(), FakeRetargeter::default())
}

#[test]
fn idle_activate_rerun_and_repeat() {
    let mut c = core();
    assert!(c.tick(0).is_none() && c.c.idle_ticks == 1);
    c.on_frame(f(1), 0);
    let r = c.tick(10 * MS).unwrap();
    assert_eq!(r.source_frame_seq, 1);
    assert!(c.active);
    assert_eq!(
        (c.retargeter.resets, c.c.activations),
        (1, 1),
        "reset before the first solve"
    );
    let r2 = c.tick(30 * MS).unwrap(); // no new skeleton: re-run
    assert!(r2.rerun && c.retargeter.calls == 2 && c.c.repeats == 1);

    let cfg = SidecarConfig {
        rerun_on_repeat: false,
        ..Default::default()
    };
    let mut c2 = core_with(cfg, FakeRetargeter::default());
    c2.on_frame(f(1), 0);
    let a = c2.tick(0).unwrap();
    let b = c2.tick(20 * MS).unwrap();
    assert!(c2.retargeter.calls == 1 && !b.rerun);
    assert_eq!(a.qpos, b.qpos);
}

#[test]
fn stale_stops_and_recovery_resets() {
    let mut c = core();
    c.on_frame(f(1), 0);
    assert!(c.tick(100 * MS).is_some());
    assert!(c.tick(199 * MS).is_some());
    assert!(c.tick(201 * MS).is_none() && c.state == "stale" && !c.active);
    assert!(c.tick(400 * MS).is_none() && c.c.stale_ticks == 2);
    let resets = c.retargeter.resets;
    c.on_frame(f(2), 500 * MS); // recovery
    let r = c.tick(505 * MS).unwrap();
    assert_eq!(c.retargeter.resets, resets + 1);
    assert_eq!(c.c.activations, 2);
    assert!((r.source_age_ms - 5.0).abs() < 1e-6);
}

#[test]
fn sender_monotonic_age_is_used() {
    let mut c = core();
    c.on_frame(frame(1, true, 1, 1_000 * MS), 1_050 * MS); // 50 ms transport
    let r = c.tick(1_060 * MS).unwrap();
    assert!((r.source_age_ms - 60.0).abs() < 1e-6);
    c.on_frame(frame(1, true, 1, 1_000 * MS), 1_300 * MS); // same frame_seq re-sent
    assert!(c.tick(1_250 * MS).is_none() && c.state == "stale"); // age from mono_ns: 250 ms
}

#[test]
fn tracking_invalid_and_coordinate_space() {
    let mut c = core();
    c.on_frame(f(1), 0);
    assert!(c.tick(0).is_some());
    c.on_frame(frame(2, false, 1, 0), MS);
    assert!(c.tick(2 * MS).is_none() && c.state == "tracking_invalid");
    c.on_frame(frame(3, true, 2, 0), 3 * MS);
    assert!(
        c.tick(4 * MS).is_some() && c.retargeter.resets == 2,
        "re-activation resets"
    );
    c.on_frame(frame(4, true, 0, 0), 5 * MS);
    assert!(
        c.tick(6 * MS).is_some() && c.retargeter.resets == 3,
        "space change resets"
    );

    let cfg = SidecarConfig {
        accept_coordinate_spaces: vec![1],
        ..Default::default()
    };
    let mut c3 = core_with(cfg, FakeRetargeter::default());
    c3.on_frame(frame(1, true, 0, 0), 0);
    assert!(c3.tick(0).is_none() && c3.state == "coordinate_space");
}

#[test]
fn nan_output_never_published_and_resets() {
    let mut c = core_with(
        SidecarConfig::default(),
        FakeRetargeter {
            nan_on: vec![2, 3],
            ..Default::default()
        },
    );
    c.on_frame(f(1), 0);
    let out: Vec<_> = (0..6).map(|k| c.tick(k * 20 * MS)).collect();
    assert!(out[0].is_some() && out[1].is_none() && out[2].is_none() && out[3].is_some());
    assert_eq!((c.c.nonfinite, c.retargeter.resets), (2, 3));
    assert!(out
        .iter()
        .flatten()
        .all(|r| r.qpos.iter().all(|v| v.is_finite())));
}

#[test]
fn retarget_exception_and_bad_packet_are_counted() {
    let mut c = core_with(
        SidecarConfig::default(),
        FakeRetargeter {
            fail: true,
            ..Default::default()
        },
    );
    c.on_frame(f(1), 0);
    assert!(c.tick(0).is_none() && c.c.retarget_errors == 1);
    c.on_packet(b"garbage", 0);
    assert_eq!(c.c.bad, 1);
}

#[test]
fn real_retargeter_streams_finite_unit_quaternions() {
    let r = hd_retarget::Retargeter::new(&Default::default()).unwrap();
    let (lo, hi) = r.dof_limits();
    let limits = Some((lo.to_vec(), hi.to_vec()));
    let mut c = RetargetCore::new(SidecarConfig::default(), r, limits, Box::new(|_| {}));
    for k in 0..50 {
        c.on_frame(f(k), k * 20 * MS);
        let r = c.tick(k * 20 * MS + MS).unwrap();
        let n: f64 = r.qpos[3..7].iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((n - 1.0).abs() < 1e-9);
        assert!((0.3..1.3).contains(&r.qpos[2]), "root z {}", r.qpos[2]);
    }
    assert_eq!((c.c.limit_out, c.c.root_z_out, c.c.nonfinite), (0, 0, 0));
}

#[test]
fn interpolates_on_the_frame_seq_clock() {
    // 72 Hz frames arriving with transport jitter; pelvis x = 0.01 * seq (FakeRetargeter q[0] = pelvis x).
    let period = 1e9 / 72.0;
    let mut c = core();
    let mut last = 0;
    for k in 0..40i64 {
        let jitter = [0, 6, 2, 9, 1][k as usize % 5] * MS;
        let mut fr = f(k);
        fr.body_poses[0][0] = 0.01 * k as f32;
        last = (k as f64 * period) as i64 + jitter;
        c.on_frame(fr, last);
    }
    let r = c.tick(last).unwrap();
    // lower envelope = jitter-free arrivals: rendered seq = (now - 30 ms) / period
    let want = 0.01 * ((last - 30 * MS) as f64 / period);
    assert!((r.qpos[0] - want).abs() < 2e-3, "{} vs {want}", r.qpos[0]);
    assert!(c.c.interpolated == 1 && r.rerun);
    assert_eq!(r.source_frame_seq, want.div_euclid(0.01) as i64);
    // off: newest wins
    let cfg = SidecarConfig { interp_delay_ms: 0.0, ..Default::default() };
    let mut c0 = core_with(cfg, FakeRetargeter::default());
    let mut fr = f(39);
    fr.body_poses[0][0] = 0.39;
    c0.on_frame(fr, last);
    assert!((c0.tick(last).unwrap().qpos[0] - 0.39).abs() < 1e-6);
}

#[test]
fn interpolation_warmup_never_rewinds_the_reference() {
    let mut core = core();
    let mut previous_position = f64::NEG_INFINITY;
    let mut previous_source = -1;
    for sequence in 0..60 {
        let now = sequence * 20 * MS;
        let mut sample = f(sequence);
        sample.body_poses[0][0] = 0.01 * sequence as f32;
        core.on_frame(sample, now);
        let output = core.tick(now).unwrap();
        assert!(
            output.qpos[0] >= previous_position,
            "sequence {sequence}: reference rewound from {previous_position} to {}",
            output.qpos[0]
        );
        assert!(output.source_frame_seq >= previous_source);
        previous_position = output.qpos[0];
        previous_source = output.source_frame_seq;
    }
    assert!(core.c.interpolated > 0);
    assert!((previous_position - 0.575).abs() < 1e-6);
}

#[test]
fn interpolation_never_mixes_coordinate_spaces() {
    for reset_on_change in [true, false] {
        let config = SidecarConfig {
            reset_on_coordinate_space_change: reset_on_change,
            ..Default::default()
        };
        let mut core = core_with(config, FakeRetargeter::default());
        for sequence in 0..40 {
            let mut sample = f(sequence);
            sample.body_poses[0][0] = 0.01 * sequence as f32;
            core.on_frame(sample, sequence * 20 * MS);
        }
        core.tick(780 * MS).unwrap();
        let mut sample = frame(40, true, 2, 0);
        sample.body_poses[0][0] = 5.0;
        core.on_frame(sample, 800 * MS);
        let output = core.tick(800 * MS).unwrap();
        assert_eq!(output.source_frame_seq, 40);
        assert_eq!(output.qpos[0], 5.0);
        assert_eq!(core.retargeter.resets, if reset_on_change { 2 } else { 1 });
    }
}

#[test]
fn interpolation_discards_history_after_tracking_loss_between_ticks() {
    let mut core = core();
    for sequence in 0..40 {
        let mut sample = f(sequence);
        sample.body_poses[0][0] = 0.01 * sequence as f32;
        core.on_frame(sample, sequence * 20 * MS);
    }
    core.tick(780 * MS).unwrap();
    core.on_frame(frame(39, false, 1, 0), 785 * MS);
    let mut recovered = f(40);
    recovered.body_poses[0][0] = 5.0;
    core.on_frame(recovered, 800 * MS);
    let output = core.tick(800 * MS).unwrap();
    assert_eq!(output.source_frame_seq, 40);
    assert_eq!(output.qpos[0], 5.0);
}

#[test]
fn interpolation_stays_monotonic_with_jitter_and_missing_samples() {
    for source_hz in [24, 48, 50, 72, 90] {
        let mut core = core();
        let mut arrivals = Vec::new();
        let mut previous_arrival = 0;
        for sequence in 0..source_hz * 4 {
            if sequence % 17 == 8 {
                continue;
            }
            let jitter_ms = [0, 6, 2, 35, 1, 0, 19][sequence as usize % 7];
            let arrival =
                (sequence * 1_000 * MS / source_hz + jitter_ms * MS).max(previous_arrival);
            arrivals.push((sequence, arrival));
            previous_arrival = arrival;
        }
        let mut arrivals = arrivals.into_iter().peekable();
        let mut previous_position = f64::NEG_INFINITY;
        let mut previous_source = -1;
        for tick in 0..200 {
            let now = tick * 20 * MS;
            while arrivals.peek().is_some_and(|(_, arrival)| *arrival <= now) {
                let (sequence, arrival) = arrivals.next().unwrap();
                let mut sample = f(sequence);
                sample.body_poses[0][0] = 0.01 * sequence as f32;
                core.on_frame(sample, arrival);
            }
            let output = core.tick(now).unwrap();
            assert!(
                output.qpos[0] >= previous_position,
                "{source_hz} Hz, tick {tick}: {previous_position} -> {}",
                output.qpos[0]
            );
            assert!(output.source_frame_seq >= previous_source);
            previous_position = output.qpos[0];
            previous_source = output.source_frame_seq;
        }
        assert!(core.c.interpolated > 0);
        assert!(core.tick(5_000 * MS).is_none());
        assert_eq!(core.state, "stale");
    }
}

#[test]
fn interpolation_preserves_real_motion_reversal() {
    let mut core = core();
    let mut last_position = 0.0;
    for sequence in 0..80 {
        let mut sample = f(sequence);
        sample.body_poses[0][0] = 0.01 * sequence.min(80 - sequence) as f32;
        core.on_frame(sample, sequence * 20 * MS);
        last_position = core.tick(sequence * 20 * MS).unwrap().qpos[0];
    }
    assert!((last_position - 0.025).abs() < 1e-6);
}

#[test]
fn interpolation_restarts_its_cursor_after_a_session_restart() {
    let mut core = core();
    for sequence in 0..40 {
        let mut sample = f(sequence);
        sample.body_poses[0][0] = 0.01 * sequence as f32;
        core.on_frame(sample, sequence * 20 * MS);
        core.tick(sequence * 20 * MS).unwrap();
    }
    for sequence in 0..40 {
        let now = (sequence + 40) * 20 * MS;
        let mut sample = f(sequence);
        sample.body_poses[0][0] = -2.0 + 0.01 * sequence as f32;
        core.on_frame(sample, now);
        let output = core.tick(now).unwrap();
        if sequence == 0 {
            assert_eq!(output.source_frame_seq, 0);
            assert_eq!(output.qpos[0], -2.0);
        }
        if sequence == 39 {
            assert_eq!(output.source_frame_seq, 37);
            assert!((output.qpos[0] + 1.625).abs() < 1e-6);
        }
    }
}
