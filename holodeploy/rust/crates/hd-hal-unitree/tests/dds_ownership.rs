//! Lowcmd ownership and lowstate liveness on the wire (loopback DDS, no simulator):
//! * our own LowCmd_ samples come back through the local participant and must not
//!   count as foreign; a second writer on the same topic must
//!   (`RobotInterface::foreign_command_samples`, guard `foreign_lowcmd_check`);
//! * a lowstate stream whose `tick` stops advancing ages out like a missing stream
//!   (`hal.tick_freeze_check`), so the guard's stale-state check catches a frozen board.
//!
//! Own DDS domain (93) and topic names: the ChannelFactory is process-wide.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hd_core::{JointCommand, RobotInterface, RobotSpec};
use hd_hal_unitree::{monotonic_now_ns, FakeRobot, LowStatePod, LowStatePublisher, UnitreeHg, HG_MOTORS};

const NIC: &str = "lo";
const DOMAIN: i32 = 93;

fn spec() -> RobotSpec {
    RobotSpec::load("robots/unitree_g1.yaml").unwrap()
}

fn base_state() -> LowStatePod {
    let mut st = LowStatePod { mode_machine: 5, imu_quat: [1.0, 0.0, 0.0, 0.0], ..Default::default() };
    for m in 0..HG_MOTORS {
        st.q[m] = 0.01 * m as f32;
    }
    st.wireless_remote[0] = 0x55;
    st.wireless_remote[1] = 0x51;
    st
}

fn hal(ls: &str, lc: &str, extra: &str) -> UnitreeHg {
    let cfg: serde_yaml::Value = serde_yaml::from_str(&format!(
        "{{kind: unitree_hg, network_interface: {NIC}, domain_id: {DOMAIN}, release_motion_mode: false, \
         check_crc: true, bms_topic: '', lowstate_topic: {ls}, lowcmd_topic: {lc}{extra}}}"
    ))
    .unwrap();
    let h = UnitreeHg::new(spec(), &cfg).unwrap();
    assert_eq!(h.config().network_interface, "lo", "safety: loopback only");
    h
}

fn feed(h: &mut UnitreeHg, cmd: &JointCommand, d: Duration) {
    let t0 = Instant::now();
    while t0.elapsed() < d {
        h.read_state();
        h.write_command(cmd);
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn own_lowcmd_is_not_foreign_a_second_writer_is() {
    let (ls, lc) = ("rt/test_own_lowstate", "rt/test_own_lowcmd");
    let _robot = FakeRobot::start(DOMAIN, NIC, ls, 500.0, base_state()).unwrap();
    let s = spec();
    let mut a = hal(ls, lc, "");
    a.start().unwrap();
    a.wait_for_state(Duration::from_secs(10)).expect("lowstate");
    let stand = JointCommand::new(s.stand_q.clone(), s.stand_kp.clone(), s.stand_kd.clone());
    feed(&mut a, &stand, Duration::from_millis(600));
    let seen = a.stats()["lowcmd_seen"];
    assert!(seen > 100.0, "our own samples must come back through the monitor (seen {seen})");
    assert_eq!(a.foreign_command_samples(), 0, "own samples counted as foreign");

    // a second controller writing the same topic with a different command
    let mut b = hal(ls, lc, ", lowcmd_watch: false");
    b.start().unwrap();
    b.wait_for_state(Duration::from_secs(10)).expect("lowstate (b)");
    let other = JointCommand::damping(&s.damping_kd, Some(&s.stand_q));
    let stop = Arc::new(AtomicBool::new(false));
    let st2 = stop.clone();
    let stand2 = stand.clone();
    let feeder = std::thread::spawn(move || {
        while !st2.load(Ordering::Relaxed) {
            a.read_state();
            a.write_command(&stand2);
            std::thread::sleep(Duration::from_millis(20));
        }
        a
    });
    feed(&mut b, &other, Duration::from_millis(400));
    stop.store(true, Ordering::Relaxed);
    let a = feeder.join().unwrap();
    let foreign = a.foreign_command_samples();
    assert!(foreign > 50, "second writer not detected (foreign {foreign})");
}

#[test]
fn frozen_tick_ages_the_state_out() {
    for (name, check) in [("on", true), ("off", false)] {
        let ls = format!("rt/test_tick_{name}_lowstate");
        let lc = format!("rt/test_tick_{name}_lowcmd");
        let publisher = LowStatePublisher::new(DOMAIN, NIC, &ls).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let st2 = stop.clone();
        // ticks advance for 300 ms, then the board "freezes": same tick, still 500 Hz
        let pubthread = std::thread::spawn(move || {
            let mut st = base_state();
            let t0 = Instant::now();
            while !st2.load(Ordering::Relaxed) {
                if t0.elapsed() < Duration::from_millis(300) {
                    st.tick = st.tick.wrapping_add(2);
                }
                publisher.publish(&st);
                std::thread::sleep(Duration::from_millis(2));
            }
        });
        let mut h = hal(&ls, &lc, &format!(", shadow: true, tick_freeze_check: {check}"));
        h.start().unwrap();
        h.wait_for_state(Duration::from_secs(10)).expect("lowstate");
        std::thread::sleep(Duration::from_millis(700));
        let st = h.read_state().expect("state");
        let age = (monotonic_now_ns() - st.stamp_ns) as f64 * 1e-9;
        stop.store(true, Ordering::Relaxed);
        pubthread.join().unwrap();
        if check {
            assert!(age > 0.3, "frozen tick must age the state out (age {age:.3} s)");
        } else {
            assert!(age < 0.05, "without the check the stamp is the arrival time (age {age:.3} s)");
        }
    }
}
