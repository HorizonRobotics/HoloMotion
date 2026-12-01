//! Watchdog / remote e-stop / latch, verified on the wire over loopback DDS.
//!
//! No simulator needed: a [`FakeRobot`] publishes `LowState_` on `lo` (and refuses any
//! other interface), a [`UnitreeHg`] under test consumes it and publishes `LowCmd_`, a
//! passive [`LowCmdMonitor`] checks what actually goes on the wire.
//!
//! The Unitree ChannelFactory is process-wide and the first `(domain, nic)` wins, so
//! every test in this binary uses DOMAIN on `lo` and its own topic names (tests run in
//! parallel). This binary is a separate process from the unit tests (domain 0).

use std::time::{Duration, Instant};

use hd_core::{JointCommand, RobotInterface, RobotSpec};
use hd_hal_unitree::{FakeRobot, LowCmdMonitor, LowCmdPod, LowStatePod, UnitreeHg, HG_MOTORS};

const NIC: &str = "lo";
const DOMAIN: i32 = 91;
const SELECT: u16 = 1 << 3;
const R2: u16 = 1 << 4;
const L2: u16 = 1 << 5;

struct Rig {
    spec: RobotSpec,
    robot: FakeRobot,
    hal: UnitreeHg,
    monitor: LowCmdMonitor,
}

fn measured_q(m: usize) -> f32 {
    0.01 * m as f32 - 0.1
}

fn rig(name: &str, extra: &str) -> Rig {
    let spec = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
    let ls = format!("rt/test_wd_{name}_lowstate");
    let lc = format!("rt/test_wd_{name}_lowcmd");
    let mut st = LowStatePod { mode_machine: 5, imu_quat: [1.0, 0.0, 0.0, 0.0], ..Default::default() };
    for m in 0..HG_MOTORS {
        st.q[m] = measured_q(m);
    }
    st.wireless_remote[0] = 0x55;
    st.wireless_remote[1] = 0x51;
    let robot = FakeRobot::start(DOMAIN, NIC, &ls, 500.0, st).unwrap();
    let cfg: serde_yaml::Value = serde_yaml::from_str(&format!(
        "{{kind: unitree_hg, network_interface: {NIC}, domain_id: {DOMAIN}, release_motion_mode: false, \
         check_crc: true, lowstate_topic: {ls}, lowcmd_topic: {lc}{extra}}}"
    ))
    .unwrap();
    let mut hal = UnitreeHg::new(spec.clone(), &cfg).unwrap();
    assert_eq!(hal.config().network_interface, "lo", "safety: loopback only");
    let monitor = LowCmdMonitor::new(DOMAIN, NIC, &lc).unwrap();
    hal.start().unwrap();
    let s = hal.wait_for_state(Duration::from_secs(10)).expect("no lowstate from the fake robot");
    assert_eq!(s.q[3], measured_q(3) as f64);
    assert_eq!(hal.crc_errors(), 0, "fake robot CRC must validate");
    Rig { spec, robot, hal, monitor }
}

impl Rig {
    fn stand(&self) -> JointCommand {
        JointCommand::new(self.spec.stand_q.clone(), self.spec.stand_kp.clone(), self.spec.stand_kd.clone())
    }

    /// 50 Hz control loop for `d`; returns the instant of the last write_command.
    fn feed(&mut self, d: Duration) -> Instant {
        let cmd = self.stand();
        let t0 = Instant::now();
        let mut last = t0;
        while t0.elapsed() < d {
            self.hal.read_state();
            self.hal.write_command(&cmd);
            last = Instant::now();
            std::thread::sleep(Duration::from_millis(20));
        }
        last
    }

    fn is_damping(&self, p: &LowCmdPod) -> bool {
        self.spec.motor_index.iter().enumerate().all(|(i, &m)| {
            p.kp[m] == 0.0
                && p.kd[m] == self.spec.damping_kd[i] as f32
                && p.mode[m] == 1
                && p.dq[m] == 0.0
                && p.tau[m] == 0.0
        })
    }

    fn is_stand(&self, p: &LowCmdPod) -> bool {
        self.spec.motor_index.iter().enumerate().all(|(i, &m)| p.kp[m] == self.spec.stand_kp[i] as f32)
    }

    /// Poll the wire until `pred` holds for a CRC-valid sample; returns when it did.
    fn wait_wire(&self, timeout: Duration, pred: impl Fn(&LowCmdPod) -> bool) -> Option<(Instant, LowCmdPod)> {
        let t0 = Instant::now();
        while t0.elapsed() < timeout {
            if let Some((p, ok)) = self.monitor.last() {
                if ok && pred(&p) {
                    return Some((Instant::now(), p));
                }
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        None
    }

    /// No stand (kp > 0) lowcmd on the wire for `d`.
    fn assert_stays_damped(&self, d: Duration) {
        let t0 = Instant::now();
        let s0 = self.monitor.seen();
        while t0.elapsed() < d {
            let (p, ok) = self.monitor.last().unwrap();
            assert!(ok, "lowcmd CRC");
            assert!(self.is_damping(&p), "non-damping lowcmd on the wire while latched: kp {:?}", &p.kp[..6]);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(self.monitor.seen() > s0, "writer stopped publishing damping");
    }
}

/// (a) frozen control thread -> watchdog trips within timeout + a few ms -> damping at
/// the measured pose on the wire -> latched (commands dropped) -> rearm -> accepted.
#[test]
fn watchdog_damps_frozen_control_thread() {
    let mut r = rig("a", "");
    let timeout = r.hal.config().command_timeout_s;
    assert_eq!(timeout, 0.06);
    r.feed(Duration::from_millis(400));
    let (_, p) = r.wait_wire(Duration::from_millis(200), |p| p.kp[0] > 0.0).expect("stand command not on the wire");
    assert!(r.is_stand(&p) && p.mode_machine == 5);
    assert_eq!(r.hal.safety_latch(), None);
    assert!(r.hal.stats()["command_age_ms"] < 25.0);

    // freeze: one last command, then nothing
    let cmd = r.stand();
    r.hal.write_command(&cmd);
    let t_last = Instant::now();
    let (t_damp, p) = r.wait_wire(Duration::from_millis(500), |p| r.is_damping(p)).expect("watchdog never damped");
    let latency = (t_damp - t_last).as_secs_f64() * 1e3;
    eprintln!(
        "watchdog trip latency (last write_command -> first damping lowcmd seen): {latency:.2} ms (timeout {:.0} ms)",
        timeout * 1e3
    );
    assert!(latency >= timeout * 1e3 - 1.0, "tripped before the timeout: {latency} ms");
    assert!(latency < timeout * 1e3 + 25.0, "trip too late: {latency} ms");
    for &m in &r.spec.motor_index {
        assert_eq!(p.q[m], measured_q(m), "damping q must be the measured q (motor {m})");
    }
    for m in r.spec.motor_index.len()..HG_MOTORS {
        assert_eq!((p.mode[m], p.kd[m]), (0, 0.0), "unmapped motor {m}");
    }
    let why = r.hal.safety_latch().expect("latched");
    eprintln!("safety_latch: {why}");
    assert!(why.starts_with("watchdog: no command for ") && why.ends_with("(timeout 60 ms)"), "{why}");

    // latched: the (thawed) control thread's commands never reach the wire
    for _ in 0..10 {
        r.hal.write_command(&cmd);
        std::thread::sleep(Duration::from_millis(10));
    }
    r.assert_stays_damped(Duration::from_millis(100));
    let st = r.hal.stats();
    assert_eq!((st["watchdog_trips"], st["estop_trips"], st["latched"]), (1.0, 0.0, 1.0));
    assert_eq!(st["latched_commands_dropped"], 10.0);
    assert!(st["command_age_ms"] > 150.0);

    // rearm: still damping until the next command, which is accepted again
    r.hal.rearm().unwrap();
    assert_eq!(r.hal.safety_latch(), None);
    assert_eq!(r.hal.stats()["latched"], 0.0);
    r.assert_stays_damped(Duration::from_millis(40));
    r.feed(Duration::from_millis(200));
    r.wait_wire(Duration::from_millis(100), |p| r.is_stand(p)).expect("commands not accepted after rearm");
    assert_eq!(r.hal.safety_latch(), None);
    r.hal.stop().unwrap();
}

/// A stale pure-damping command (runtime stopped writing in PASSIVE) never trips.
#[test]
fn stale_damping_does_not_trip() {
    let mut r = rig("d", "");
    let q: Vec<f64> = (0..r.spec.num_joints()).map(|m| measured_q(m) as f64).collect();
    r.hal.write_command(&JointCommand::damping(&r.spec.damping_kd, Some(&q)));
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(r.hal.safety_latch(), None);
    assert_eq!(r.hal.stats()["watchdog_trips"], 0.0);
    r.assert_stays_damped(Duration::from_millis(20));
    r.hal.write_command(&r.stand());
    r.wait_wire(Duration::from_millis(100), |p| r.is_stand(p)).expect("not latched: command must pass");
    r.hal.stop().unwrap();
}

/// (b) remote e-stop while the control thread is frozen (watchdog off to isolate it),
/// (c) rearm refused while held, accepted after release.
#[test]
fn remote_estop_damps_while_frozen_and_rearm_needs_release() {
    let mut r = rig("b", ", watchdog: false");
    r.feed(Duration::from_millis(300));
    // freeze for longer than any timeout: watchdog is off, so the stand target stays
    std::thread::sleep(Duration::from_millis(150));
    let (p, _) = r.monitor.last().unwrap();
    assert!(r.is_stand(&p), "watchdog disabled: stale target must still be sent");
    assert_eq!(r.hal.safety_latch(), None);

    // half a combo does nothing
    r.robot.set_remote_keys(L2);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(r.hal.safety_latch(), None);
    assert!(r.is_stand(&r.monitor.last().unwrap().0));

    let t_press = Instant::now();
    r.robot.set_remote_keys(L2 | R2);
    let (t_damp, _) = r.wait_wire(Duration::from_millis(500), |p| r.is_damping(p)).expect("e-stop never damped");
    eprintln!(
        "e-stop latency (keys set in fake robot -> damping on the wire): {:.2} ms",
        (t_damp - t_press).as_secs_f64() * 1e3
    );
    assert_eq!(r.hal.safety_latch().as_deref(), Some("remote e-stop: L2+R2"));
    r.hal.write_command(&r.stand());
    r.assert_stays_damped(Duration::from_millis(50));

    // (c) held -> refused
    let e = r.hal.rearm().unwrap_err();
    assert_eq!(e, "remote e-stop buttons still pressed: L2+R2");
    assert!(r.hal.safety_latch().is_some());
    r.robot.set_remote_keys(0);
    std::thread::sleep(Duration::from_millis(30));
    r.hal.rearm().unwrap();
    assert_eq!(r.hal.safety_latch(), None);
    r.feed(Duration::from_millis(100));
    r.wait_wire(Duration::from_millis(100), |p| r.is_stand(p)).expect("commands not accepted after rearm");
    let st = r.hal.stats();
    assert_eq!((st["estop_trips"], st["watchdog_trips"], st["latched"]), (1.0, 0.0, 0.0));
    assert_eq!(st["latched_commands_dropped"], 1.0);
    r.hal.stop().unwrap();
}

/// E-stop before the first command: nothing is ever published, but the latch is
/// recorded and rejects the first command until rearm.
#[test]
fn estop_before_first_command_stays_silent_and_latches() {
    let mut r = rig("c", "");
    r.robot.set_remote_keys(SELECT);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(r.hal.safety_latch().as_deref(), Some("remote e-stop: select"));
    assert_eq!(r.hal.stats()["command_age_ms"], -1.0);
    r.hal.write_command(&r.stand());
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(r.monitor.seen(), 0, "published before any accepted command");
    assert_eq!(r.hal.writes(), 0);
    assert!(r.hal.rearm().unwrap_err().contains("select"));
    r.robot.set_remote_keys(0);
    std::thread::sleep(Duration::from_millis(30));
    r.hal.rearm().unwrap();
    assert_eq!(r.monitor.seen(), 0);
    r.hal.write_command(&r.stand());
    r.wait_wire(Duration::from_millis(200), |p| r.is_stand(p)).expect("first command after rearm not published");
    r.hal.stop().unwrap();
}

/// `holodeploy-voice`'s G1 voice client over loopback DDS without a voice service: a request
/// is queued at once (the RPC runs on the worker) and `close` waits at most one RPC
/// timeout + 0.5 s.
#[test]
fn voice_without_voice_service_never_blocks() {
    use hd_hal_unitree::voice::{Request, Voice, VoiceConfig};
    let cfg = VoiceConfig::from_value(&serde_yaml::from_str("{timeout_s: 0.2}").unwrap()).unwrap();
    let mut v = Voice::g1(&cfg, DOMAIN, NIC).unwrap();
    let t = Instant::now();
    for key in ["HOLD", "ACTIVE", "VR disconnected", "ESTOP", "PASSIVE", "STAND", "refused"] {
        let _ = v.submit(&Request::Key(key.into()));
    }
    assert!(t.elapsed() < Duration::from_millis(20), "submit blocked: {:?}", t.elapsed());
    v.close();
    assert!(t.elapsed() < Duration::from_millis(1000), "close took {:?}", t.elapsed());
}
