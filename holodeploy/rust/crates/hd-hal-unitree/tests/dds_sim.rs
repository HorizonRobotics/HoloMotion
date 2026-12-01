//! Integration test against SONIC's MuJoCo DDS simulator on the loopback interface.
//!
//! NEVER point this at a robot NIC. It only runs on `lo`.
//!
//! ```bash
//! # 1. start the simulator (publishes rt/lowstate on lo, domain 0, elastic band on,
//! #    does not fill the lowstate CRC):
//! cd /home/duino/ws/GR00T-WholeBodyControl && setsid timeout 90 .venv_sim/bin/python \
//!     gear_sonic/scripts/run_sim_loop.py --interface sim --no-enable-onscreen > /tmp/hdsim.log 2>&1 &
//! sleep 15
//! # 2. run the test
//! cd rust && cargo test -p hd-hal-unitree --release --test dds_sim -- --ignored --nocapture
//! ```

use std::time::{Duration, Instant};

use hd_core::{JointCommand, RobotInterface, RobotSpec};
use hd_hal_unitree::{LowCmdMonitor, UnitreeHg};

const NIC: &str = "lo";

fn sleep_until(t: Instant) {
    let now = Instant::now();
    if t > now {
        std::thread::sleep(t - now);
    }
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn cpu_time_s() -> f64 {
    // utime + stime of this process from /proc/self/stat (clock ticks, 100 Hz)
    let s = std::fs::read_to_string("/proc/self/stat").unwrap();
    let rest = &s[s.rfind(')').unwrap() + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    (f[11].parse::<f64>().unwrap() + f[12].parse::<f64>().unwrap()) / 100.0
}

#[test]
#[ignore = "needs SONIC's MuJoCo DDS simulator on lo (see module docs)"]
fn sonic_dds_sim_elbow_tracking() {
    let spec = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
    let hal_cfg: serde_yaml::Value = serde_yaml::from_str(
        "{kind: unitree_hg, network_interface: lo, release_motion_mode: false, check_crc: false}",
    )
    .unwrap();
    let mut hal = UnitreeHg::new(spec.clone(), &hal_cfg).unwrap();
    assert_eq!(hal.config().network_interface, NIC, "safety: integration test runs on lo only");
    let n = spec.num_joints();
    let elbow = spec.index_of("left_elbow_joint").unwrap();

    let cpu0 = cpu_time_s();
    hal.start().unwrap();
    let monitor = LowCmdMonitor::new(0, NIC, "rt/lowcmd").unwrap();

    // ---- 1. lowstate arrives
    let st0 = hal.wait_for_state(Duration::from_secs(20)).expect("no lowstate from the simulator");
    assert_eq!(st0.q.len(), n);
    let raw = hal.raw_state().unwrap();
    eprintln!(
        "first state: tick={} mode_machine={} crc_ok={} quat={:?} elbow q={:.3}",
        st0.tick, raw.mode_machine, raw.crc_ok, st0.base_quat, st0.q[elbow]
    );

    // ---- 2. silent until the first command
    let t = Instant::now();
    let mut ages = vec![];
    let rx0 = hal.stats()["states_received"];
    while t.elapsed() < Duration::from_secs(1) {
        hal.read_state().unwrap();
        ages.push(hal.state_age().unwrap());
        std::thread::sleep(Duration::from_millis(20));
    }
    let state_hz = (hal.stats()["states_received"] - rx0) / t.elapsed().as_secs_f64();
    assert_eq!(hal.writes(), 0, "published before the first write_command");
    assert_eq!(monitor.seen(), 0, "lowcmd on the wire before the first write_command");
    eprintln!("passive 1 s: writes=0, lowcmd on wire=0, lowstate rate {state_hz:.1} Hz");

    // ---- 3. hold the current pose with stand gains, then +0.4 rad on the left elbow over 1 s
    let st = hal.read_state().unwrap();
    let q_hold = st.q.clone();
    let q0 = q_hold[elbow];
    let q1 = (q0 + 0.4).min(spec.q_max[elbow] - 0.05);
    let mut cmd = JointCommand::new(q_hold.clone(), spec.stand_kp.clone(), spec.stand_kd.clone());
    let dt = Duration::from_millis(20); // 50 Hz control loop
    let t0 = Instant::now();
    let mut next = t0;
    let mut max_err_ramp: f64 = 0.0;
    let mut err_final = f64::NAN;
    let mut w_start = None;
    let mut read_us = vec![];
    let mut write_us = vec![];
    loop {
        let el = t0.elapsed().as_secs_f64();
        if el > 3.0 {
            break;
        }
        // 0.5 s settle, 1 s ramp, 1.5 s hold
        let a = ((el - 0.5) / 1.0).clamp(0.0, 1.0);
        let target = q0 + a * (q1 - q0);
        cmd.q[elbow] = target;
        let tr = Instant::now();
        let st = hal.read_state().unwrap();
        read_us.push(tr.elapsed().as_secs_f64() * 1e6);
        ages.push(hal.state_age().unwrap());
        let err = (st.q[elbow] - target).abs();
        if (0.5..1.6).contains(&el) {
            max_err_ramp = max_err_ramp.max(err);
        }
        if el > 2.9 {
            err_final = (st.q[elbow] - q1).abs();
        }
        let tw = Instant::now();
        hal.write_command(&cmd);
        write_us.push(tw.elapsed().as_secs_f64() * 1e6);
        if w_start.is_none() && el > 1.0 {
            w_start = Some((Instant::now(), hal.writes()));
        }
        next += dt;
        sleep_until(next);
    }
    let (tw0, w0) = w_start.unwrap();
    let write_hz = (hal.writes() - w0) as f64 / tw0.elapsed().as_secs_f64();
    let st = hal.read_state().unwrap();
    let others: f64 = (0..n)
        .filter(|&i| i != elbow && i >= 12) // upper body (legs are band-supported)
        .map(|i| (st.q[i] - q_hold[i]).abs())
        .fold(0.0, f64::max);

    let (last, crc_ok) = monitor.last().expect("monitor saw no lowcmd");
    let seen = monitor.seen();
    let stats = hal.stats();
    let cpu = cpu_time_s() - cpu0;
    let mut a2 = ages.clone();
    eprintln!(
        "elbow: q0={q0:.3} -> q1={q1:.3}: max ramp err {max_err_ramp:.4} rad, final err {err_final:.4} rad, \
         other upper-body drift {others:.4} rad"
    );
    eprintln!(
        "writer: {write_hz:.1} Hz (stats write_hz {:.1}), writes {}, overruns {}, publish failures {}, \
         lowcmd on wire {seen}, last crc_ok {crc_ok}, mode_machine {}",
        stats.get("write_hz").copied().unwrap_or(f64::NAN),
        stats["writes"],
        stats["write_overruns"],
        stats["publish_failures"],
        last.mode_machine
    );
    eprintln!(
        "state age: mean {:.2} ms, p50 {:.2} ms, p99 {:.2} ms, max {:.2} ms (n={})",
        ages.iter().sum::<f64>() / ages.len() as f64 * 1e3,
        percentile(&mut a2, 0.5) * 1e3,
        percentile(&mut a2, 0.99) * 1e3,
        percentile(&mut a2, 1.0) * 1e3,
        ages.len()
    );
    eprintln!(
        "read_state p50 {:.1} us max {:.1} us; write_command p50 {:.1} us max {:.1} us",
        percentile(&mut read_us.clone(), 0.5),
        percentile(&mut read_us, 1.0),
        percentile(&mut write_us.clone(), 0.5),
        percentile(&mut write_us, 1.0)
    );
    eprintln!("process CPU during the run: {cpu:.2} s over {:.1} s wall", t.elapsed().as_secs_f64() + 0.0);
    assert!(crc_ok, "lowcmd CRC invalid on the wire");
    assert_eq!(last.mode[elbow], 1);
    assert!((last.q[spec.motor_index[elbow]] as f64 - q1).abs() < 1e-5);
    assert!(err_final < 0.08, "elbow did not track: {err_final}");
    assert!((450.0..=520.0).contains(&write_hz), "write rate {write_hz}");

    // ---- 4. freeze: the control thread stops writing; the writer's watchdog must damp
    //         at the measured pose within ~command_timeout_s and latch.
    let timeout_ms = hal.config().command_timeout_s * 1e3;
    assert_eq!(hal.safety_latch(), None);
    hal.write_command(&cmd);
    let t_last = Instant::now();
    let damped = |p: &hd_hal_unitree::LowCmdPod| {
        spec.motor_index.iter().enumerate().all(|(i, &m)| p.kp[m] == 0.0 && p.kd[m] == spec.damping_kd[i] as f32)
    };
    let t_damp = loop {
        if let Some((p, ok)) = monitor.last() {
            if ok && damped(&p) {
                break Instant::now();
            }
        }
        assert!(t_last.elapsed() < Duration::from_millis(500), "watchdog never damped the frozen command");
        std::thread::sleep(Duration::from_micros(200));
    };
    let trip_ms = (t_damp - t_last).as_secs_f64() * 1e3;
    let why = hal.safety_latch().expect("watchdog must latch");
    eprintln!("freeze: first damping lowcmd {trip_ms:.2} ms after the last command (timeout {timeout_ms:.0} ms); latch: {why}");
    assert!(why.starts_with("watchdog:"), "{why}");
    assert!(trip_ms >= timeout_ms - 1.0 && trip_ms < timeout_ms + 25.0, "trip latency {trip_ms} ms");
    let (p, _) = monitor.last().unwrap();
    let st = hal.read_state().unwrap();
    let m = spec.motor_index[elbow];
    assert!((p.q[m] as f64 - st.q[elbow]).abs() < 0.05, "damping q {} vs measured {}", p.q[m], st.q[elbow]);
    // commands while latched never reach the wire
    for _ in 0..10 {
        hal.write_command(&cmd);
        std::thread::sleep(Duration::from_millis(10));
        let (p, _) = monitor.last().unwrap();
        assert!(damped(&p), "command published while latched");
    }
    assert_eq!(hal.stats()["latched_commands_dropped"], 10.0);
    hal.rearm().expect("rearm (no e-stop buttons in the simulator)");
    assert_eq!(hal.safety_latch(), None);

    // ---- 5. stop: damp 0.5 s, then silence
    let ts = Instant::now();
    hal.stop().unwrap();
    let stop_s = ts.elapsed().as_secs_f64();
    let (last, _) = monitor.last().unwrap();
    assert!(last.kp.iter().all(|&k| k == 0.0), "stop() must end in damping");
    assert_eq!(last.kd[elbow], spec.damping_kd[elbow] as f32);
    std::thread::sleep(Duration::from_millis(100));
    let s1 = monitor.seen();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(monitor.seen(), s1, "still publishing after stop()");
    eprintln!("stop(): {stop_s:.2} s, damping last, no lowcmd afterwards");
}
