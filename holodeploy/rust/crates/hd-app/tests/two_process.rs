//! Two-process deployment and watchdog, end to end over DDS on the loopback
//! interface (no simulator, no robot):
//!
//! * a `FakeRobot` (hd-hal-unitree, refuses anything but `lo`) publishes `LowState_`;
//! * the guard (`hd_guard::GuardServer` + the real `UnitreeHg` HAL) runs on a thread
//!   of this test process and publishes `LowCmd_`;
//! * the policy is a real `holodeploy-rs run` child process, killed with SIGKILL;
//! * a passive `LowCmdMonitor` checks what actually goes on the wire.
//!
//! NEVER point this at a robot NIC: every HAL here is bound to `lo`.

#![cfg(feature = "unitree")]

use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use hd_core::{CommandSource, RobotSpec};
use hd_guard::{GuardConfig, GuardCore, GuardServer, ServerConfig};
use hd_hal_unitree::{FakeRobot, LowCmdMonitor, LowCmdPod, LowStatePod, UnitreeHg};
use hd_runtime::testing::MockController;
use hd_runtime::{CommandArbiter, ControlLoop, LoopConfig, ScriptedSource};

const NIC: &str = "lo";
const DOMAIN: i32 = 93;
const HOLD_KP: f32 = 77.0;

fn spec() -> RobotSpec {
    RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap()
}

/// Fake robot standing at the stand pose, upright.
fn fake_robot(name: &str) -> (FakeRobot, String, String) {
    let g = spec();
    let ls = format!("rt/test_2p_{name}_lowstate");
    let lc = format!("rt/test_2p_{name}_lowcmd");
    let mut st = LowStatePod { mode_machine: 5, imu_quat: [1.0, 0.0, 0.0, 0.0], ..Default::default() };
    st.imu_acc = [0.0, 0.0, 9.81];
    for (i, &m) in g.motor_index.iter().enumerate() {
        st.q[m] = g.stand_q[i] as f32;
        // a healthy board: motors enabled, no error flags (the guard supervises both)
        st.motor_mode[m] = 1;
    }
    st.wireless_remote[0] = 0x55;
    st.wireless_remote[1] = 0x51;
    (FakeRobot::start(DOMAIN, NIC, &ls, 500.0, st).unwrap(), ls, lc)
}

fn hal_yaml(ls: &str, lc: &str) -> String {
    format!(
        "{{kind: unitree_hg, network_interface: {NIC}, domain_id: {DOMAIN}, release_motion_mode: false, \
         check_crc: true, lowstate_topic: {ls}, lowcmd_topic: {lc}, command_timeout_s: 0.06}}"
    )
}

fn last_lowcmd(m: &LowCmdMonitor) -> Option<LowCmdPod> {
    m.last().map(|(p, ok)| {
        assert!(ok, "lowcmd CRC invalid");
        p
    })
}

fn mapped_kp(p: &LowCmdPod) -> Vec<f32> {
    spec().motor_index.iter().map(|&m| p.kp[m]).collect()
}

fn is_damping(p: &LowCmdPod) -> bool {
    let g = spec();
    g.motor_index.iter().all(|&m| p.kp[m] == 0.0) && g.motor_index.iter().any(|&m| p.kd[m] > 0.0)
}

fn wait_for(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) -> Duration {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < timeout, "{what}: not reached within {timeout:?}");
        std::thread::sleep(Duration::from_micros(500));
    }
    t0.elapsed()
}

struct GuardThread {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<GuardServer>>,
}

impl GuardThread {
    fn start(ls: &str, lc: &str, socket: &Path, log: &Path) -> Self {
        let g = spec();
        let hal_cfg: serde_yaml::Value = serde_yaml::from_str(&hal_yaml(ls, lc)).unwrap();
        let hal = UnitreeHg::new(g.clone(), &hal_cfg).unwrap();
        assert_eq!(hal.config().network_interface, "lo", "safety: loopback only");
        let gcfg = GuardConfig { control_hz: Some(50.0), ..GuardConfig::default() };
        let core = GuardCore::new(g.clone(), Box::new(hal), g.stand_q.clone(), gcfg.clone()).unwrap();
        let scfg = ServerConfig {
            socket: socket.to_path_buf(),
            control_hz: 50.0,
            rt_priority: 0,
            cpu_affinity: vec![],
            spin_us: 80.0,
            shadow: false,
            event_log: Some(log.to_path_buf()),
            status_every_s: 0.0,
        };
        let mut server = GuardServer::new(core, gcfg, scfg).unwrap();
        let stop = server.stop_flag();
        let thread = std::thread::spawn(move || {
            server.run(None).unwrap();
            server
        });
        Self { stop, thread: Some(thread) }
    }

    fn stop(mut self) -> GuardServer {
        self.stop.store(true, Ordering::Release);
        self.thread.take().unwrap().join().unwrap()
    }
}

impl Drop for GuardThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// `holodeploy-rs run` with the hold controller (kp 77) in process mode.
fn policy(dir: &Path, n: usize, ls: &str, lc: &str, socket: &Path, script: &str) -> Child {
    let profile = dir.join(format!("policy{n}.yaml"));
    std::fs::write(
        &profile,
        format!(
            "defaults:\n  robot: robots/unitree_g1_backpack.yaml\n\
             controller: {{kind: hold, name: hold77, control_hz: 50, kp: {HOLD_KP}}}\n\
             hal: {}\n\
             guard: {{mode: process, socket: {}}}\n\
             runtime: {{control_hz: 50, verbose: true}}\n\
             sources:\n  script: {script}\n",
            hal_yaml(ls, lc),
            socket.display()
        ),
    )
    .unwrap();
    let out = std::fs::File::create(dir.join(format!("policy{n}.log"))).unwrap();
    Command::new(env!("CARGO_BIN_EXE_holodeploy-rs"))
        .args(["run", profile.to_str().unwrap()])
        .stdout(out.try_clone().unwrap())
        .stderr(out)
        .stdin(Stdio::null())
        .spawn()
        .expect("spawn holodeploy-rs")
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_default()
}

#[test]
fn kill_9_policy_process_damps_and_requires_restandup() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("guard.sock");
    let log = dir.path().join("events.jsonl");
    let (_robot, ls, lc) = fake_robot("kill9");
    let monitor = LowCmdMonitor::new(DOMAIN, NIC, &lc).unwrap();
    let guard = GuardThread::start(&ls, &lc, &socket, &log);
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(monitor.seen(), 0, "PASSIVE guard must publish nothing");

    // policy 1: standup at 0.3 s (3 s ramp), activate at 3.8 s
    let script = "{kind: scripted, role: human, steps: [{t: 0.3, events: [standup]}, {t: 3.8, events: [activate]}]}";
    let mut p1 = policy(dir.path(), 1, &ls, &lc, &socket, script);
    // (HOLD already uses the controller's kp 77: guard.hold_gains = controller)
    wait_for("ACTIVE (hold controller kp 77 on the wire)", Duration::from_secs(15), || {
        read(&log).contains("\"dst\":\"ACTIVE\"")
            && last_lowcmd(&monitor).is_some_and(|p| mapped_kp(&p).iter().all(|&k| k == HOLD_KP))
    });
    std::thread::sleep(Duration::from_millis(500));
    // SIGKILL: no Bye, no shutdown code -- the kernel closes the socket
    let t0 = Instant::now();
    p1.kill().unwrap();
    wait_for("damping after kill -9", Duration::from_millis(500), || last_lowcmd(&monitor).is_some_and(|p| is_damping(&p)));
    let dt = t0.elapsed();
    let _ = p1.wait();
    println!("[two-process] kill -9 policy -> damping on the wire after {:.1} ms", dt.as_secs_f64() * 1e3);
    assert!(dt < Duration::from_millis(60), "damping took {dt:?}");
    let ev = read(&log);
    assert!(ev.contains("policy lost: disconnected"), "{ev}");

    // policy 2 restarts: it must NOT resume ACTIVE; the guard stays damped until the
    // new session's explicit standup (at 3.0 s, after ESTOP -> PASSIVE) and activate (6.5 s)
    let script2 = "{kind: scripted, role: human, steps: [{t: 3.0, events: [standup]}, {t: 6.5, events: [activate]}]}";
    let mut p2 = policy(dir.path(), 2, &ls, &lc, &socket, script2);
    let t_restart = Instant::now();
    wait_for("second session", Duration::from_secs(10), || read(&log).matches("session_open").count() == 2);
    let t_open = t_restart.elapsed();
    while t_restart.elapsed() < t_open + Duration::from_millis(1200) {
        let p = last_lowcmd(&monitor).unwrap();
        assert!(is_damping(&p), "restarted policy must not resume without standup: kp {:?}", mapped_kp(&p));
        std::thread::sleep(Duration::from_millis(5));
    }
    wait_for("ACTIVE again after standup + activate", Duration::from_secs(12), || {
        read(&log).matches("\"dst\":\"ACTIVE\"").count() >= 2
            && last_lowcmd(&monitor).is_some_and(|p| mapped_kp(&p).iter().all(|&k| k == HOLD_KP))
    });
    let ev = read(&log);
    let i_open2 = ev.match_indices("session_open").nth(1).unwrap().0;
    let after = &ev[i_open2..];
    let i_standup = after.find("\"reason\":\"standup\"").expect("standup after reconnect");
    let i_active = after.find("\"dst\":\"ACTIVE\"").expect("ACTIVE after reconnect");
    assert!(i_standup < i_active, "{after}");
    assert!(after.contains("latch cleared") || after.contains("\"reason\":\"standup\""), "{after}");
    // graceful policy exit (SIGTERM -> Bye) also damps + latches
    // SAFETY: plain kill(2) on our own child.
    unsafe { libc::kill(p2.id() as i32, libc::SIGTERM) };
    wait_for("damping after policy exit", Duration::from_secs(3), || last_lowcmd(&monitor).is_some_and(|p| is_damping(&p)));
    let _ = p2.wait();
    let server = guard.stop();
    assert_eq!(server.stats.disconnects, 2);
    println!(
        "[two-process] guard: ticks={} overruns={} rtt p99={:.0}us cmd latency p99={:.0}us",
        server.stats.ticks,
        server.stats.overruns,
        server.stats.rtt.summary().p99_us,
        server.stats.cmd_latency.summary().p99_us
    );
    println!("--- policy1.log ---\n{}", read(&dir.path().join("policy1.log")));
}

#[test]
fn frozen_control_thread_single_process_trips_hal_watchdog() {
    let (_robot, ls, lc) = fake_robot("freeze");
    let monitor = LowCmdMonitor::new(DOMAIN, NIC, &lc).unwrap();
    let g = spec();
    let hal_cfg: serde_yaml::Value = serde_yaml::from_str(&hal_yaml(&ls, &lc)).unwrap();
    let hal = UnitreeHg::new(g.clone(), &hal_cfg).unwrap();
    let ctrl = MockController::new("mock", 50.0, g.stand_q.clone(), vec![HOLD_KP as f64; 29], g.stand_kd.clone());
    let cprobe = ctrl.probe();
    let script: serde_yaml::Value =
        serde_yaml::from_str("{role: human, steps: [{t: 0.2, events: [standup]}, {t: 3.5, events: [activate]}]}").unwrap();
    let srcs: Vec<Box<dyn CommandSource>> = vec![Box::new(ScriptedSource::from_value("script", &script).unwrap())];
    let arb = CommandArbiter::for_sources(&serde_yaml::Value::Null, &srcs).unwrap();
    let lcfg = LoopConfig { verbose: false, ..LoopConfig::default() };
    let lp = ControlLoop::with_config(g.clone(), Box::new(hal), Box::new(ctrl), srcs, arb, None, lcfg).unwrap();
    let handle = lp.handle();
    let running = lp.spawn(Some(12.0)).unwrap();
    wait_for("ACTIVE", Duration::from_secs(10), || {
        last_lowcmd(&monitor).is_some_and(|p| mapped_kp(&p).iter().all(|&k| k == HOLD_KP))
    });
    std::thread::sleep(Duration::from_millis(300));
    // freeze the control thread inside controller.step() for 1.5 s (TensorRT hang)
    cprobe.lock().busy_us = 1_500_000;
    let t0 = Instant::now();
    wait_for("HAL watchdog damping", Duration::from_millis(300), || last_lowcmd(&monitor).is_some_and(|p| is_damping(&p)));
    let dt = t0.elapsed();
    println!("[freeze] control thread frozen -> damping on the wire after {:.1} ms (includes the tick in flight)", dt.as_secs_f64() * 1e3);
    assert!(dt < Duration::from_millis(100), "{dt:?}");
    cprobe.lock().busy_us = 0;
    // the loop wakes up, sees the HAL latch -> ESTOP; its commands stay dropped
    wait_for("FSM ESTOP", Duration::from_secs(3), || hd_core::RuntimeHandle::status_json(&handle).contains("\"fsm\":\"ESTOP\"")
        || hd_core::RuntimeHandle::status_json(&handle).contains("\"fsm\":\"PASSIVE\""));
    std::thread::sleep(Duration::from_millis(300));
    assert!(is_damping(&last_lowcmd(&monitor).unwrap()));
    // operator re-stands (after ESTOP -> PASSIVE): rearm, standup ramp with stand gains
    wait_for("PASSIVE", Duration::from_secs(4), || handle.fsm() == "PASSIVE");
    handle.post("standup");
    wait_for("STANDUP after rearm", Duration::from_secs(2), || handle.fsm() == "STANDUP");
    wait_for("stand gains on the wire", Duration::from_secs(2), || last_lowcmd(&monitor).is_some_and(|p| !is_damping(&p)));
    let (lp, _res) = running.stop().unwrap();
    let st = lp.status();
    println!("[freeze] transitions {:?} latch {:?}", lp.stats().transitions, st.guard_latch);
    assert!(lp.stats().transitions.iter().any(|t| t.contains("ACTIVE -> ESTOP (fault: hal: watchdog")), "{:?}", lp.stats().transitions);
}

#[test]
fn remote_estop_while_control_thread_frozen() {
    let (robot, ls, lc) = fake_robot("estop");
    let monitor = LowCmdMonitor::new(DOMAIN, NIC, &lc).unwrap();
    let g = spec();
    let hal_cfg: serde_yaml::Value = serde_yaml::from_str(&hal_yaml(&ls, &lc)).unwrap();
    // watchdog off: only the remote e-stop can stop a frozen loop here
    let mut hal_cfg = hal_cfg;
    hal_cfg["watchdog"] = false.into();
    let hal = UnitreeHg::new(g.clone(), &hal_cfg).unwrap();
    let ctrl = MockController::new("mock", 50.0, g.stand_q.clone(), vec![HOLD_KP as f64; 29], g.stand_kd.clone());
    let cprobe = ctrl.probe();
    let script: serde_yaml::Value =
        serde_yaml::from_str("{role: human, steps: [{t: 0.2, events: [standup]}, {t: 3.5, events: [activate]}]}").unwrap();
    let srcs: Vec<Box<dyn CommandSource>> = vec![Box::new(ScriptedSource::from_value("script", &script).unwrap())];
    let arb = CommandArbiter::for_sources(&serde_yaml::Value::Null, &srcs).unwrap();
    let lcfg = LoopConfig { verbose: false, ..LoopConfig::default() };
    let lp = ControlLoop::with_config(g, Box::new(hal), Box::new(ctrl), srcs, arb, None, lcfg).unwrap();
    let running = lp.spawn(Some(8.0)).unwrap();
    wait_for("ACTIVE", Duration::from_secs(10), || {
        last_lowcmd(&monitor).is_some_and(|p| mapped_kp(&p).iter().all(|&k| k == HOLD_KP))
    });
    cprobe.lock().busy_us = 2_000_000; // frozen
    std::thread::sleep(Duration::from_millis(200));
    assert!(!is_damping(&last_lowcmd(&monitor).unwrap()), "watchdog is off: still the frozen target");
    let t0 = Instant::now();
    robot.set_remote_keys(1 << 3); // select
    wait_for("remote e-stop damping", Duration::from_millis(100), || last_lowcmd(&monitor).is_some_and(|p| is_damping(&p)));
    println!("[estop] select pressed while frozen -> damping after {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    robot.set_remote_keys(0);
    cprobe.lock().busy_us = 0;
    let handle = running.handle();
    wait_for("loop sees the e-stop latch", Duration::from_secs(4), || matches!(handle.fsm().as_str(), "ESTOP" | "PASSIVE"));
    let (lp, _) = running.stop().unwrap();
    assert!(lp.stats().transitions.iter().any(|t| t.contains("fault: hal: remote e-stop: select")), "{:?}", lp.stats().transitions);
}

#[test]
fn guard_remote_buttons_without_policy_over_dds() {
    const L1: u16 = 1 << 1;
    const START: u16 = 1 << 2;
    const A: u16 = 1 << 8;
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("guard.sock");
    let log = dir.path().join("events.jsonl");
    let (robot, ls, lc) = fake_robot("buttons");
    let monitor = LowCmdMonitor::new(DOMAIN, NIC, &lc).unwrap();
    let guard = GuardThread::start(&ls, &lc, &socket, &log);
    let press = |k: u16| {
        robot.set_remote_keys(k);
        std::thread::sleep(Duration::from_millis(80));
        robot.set_remote_keys(0);
        std::thread::sleep(Duration::from_millis(80));
    };
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(monitor.seen(), 0);
    press(START);
    wait_for("HOLD with stand gains, no policy", Duration::from_secs(6), || {
        read(&log).contains("\"dst\":\"HOLD\"") && last_lowcmd(&monitor).is_some_and(|p| mapped_kp(&p) == spec().stand_kp.iter().map(|&k| k as f32).collect::<Vec<_>>())
    });
    press(A);
    std::thread::sleep(Duration::from_millis(300));
    assert!(!read(&log).contains("\"dst\":\"ACTIVE\""), "A must not activate without a policy");
    press(L1);
    wait_for("damping via guard L1", Duration::from_secs(1), || last_lowcmd(&monitor).is_some_and(|p| is_damping(&p)));
    let server = guard.stop();
    assert_eq!(server.stats.sessions, 0);
    let ev = read(&log);
    assert!(ev.contains("remote start (guard): standup") && ev.contains("remote L1 (guard): damp"), "{ev}");
}

/// The G1 motion board disabling its motors (seen on the robot 2026-09-30: all 29 motors
/// mode 0, waist_pitch motorstate 0x200) while the guard holds the stand pose: the guard
/// must stop sending stand gains (damping, kp = 0) and latch; with an error flag set,
/// a new standup is refused until the flag clears.
#[test]
fn motion_board_disabling_motors_damps_over_dds() {
    const START: u16 = 1 << 2;
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("guard.sock");
    let log = dir.path().join("events.jsonl");
    let (robot, ls, lc) = fake_robot("motors");
    let monitor = LowCmdMonitor::new(DOMAIN, NIC, &lc).unwrap();
    let guard = GuardThread::start(&ls, &lc, &socket, &log);
    let press = |k: u16| {
        robot.set_remote_keys(k);
        std::thread::sleep(Duration::from_millis(80));
        robot.set_remote_keys(0);
        std::thread::sleep(Duration::from_millis(80));
    };
    std::thread::sleep(Duration::from_millis(300));
    press(START);
    wait_for("HOLD with stand gains", Duration::from_secs(6), || {
        read(&log).contains("\"dst\":\"HOLD\"") && last_lowcmd(&monitor).is_some_and(|p| mapped_kp(&p)[0] > 0.0)
    });
    let g = spec();
    let waist = g.motor_index[g.index_of("waist_pitch_joint").unwrap()];
    robot.with_state(|s| {
        s.motor_mode = [0; 35];
        s.motorstate[waist] = 0x200;
    });
    let dt = wait_for("damping after the board disabled the motors", Duration::from_secs(1), || {
        last_lowcmd(&monitor).is_some_and(|p| is_damping(&p))
    });
    eprintln!("board disabled motors -> damping on the wire after {dt:?}");
    assert!(dt < Duration::from_millis(400), "{dt:?}");
    let ev = read(&log);
    assert!(ev.contains("motor error: waist_pitch_joint=0x200"), "{ev}");
    // error flag still set: standup refused, no stand gains
    std::thread::sleep(Duration::from_millis(2300)); // ESTOP -> PASSIVE
    press(START);
    std::thread::sleep(Duration::from_millis(300));
    assert!(read(&log).contains("standup refused: motor error: waist_pitch_joint=0x200"));
    assert!(last_lowcmd(&monitor).is_some_and(|p| mapped_kp(&p).iter().all(|&k| k == 0.0)));
    // board healthy again (power cycle): standup works
    robot.with_state(|s| {
        s.motorstate[waist] = 0;
        for &m in &g.motor_index {
            s.motor_mode[m] = 1;
        }
    });
    press(START);
    wait_for("HOLD again", Duration::from_secs(6), || read(&log).matches("\"dst\":\"HOLD\"").count() >= 2);
    let server = guard.stop();
    assert_eq!(server.core().motor_faults(), 1);
}

/// CycloneDDS threads every participant starts (`holodeploy-voice` / the guard show them).
const DDS_THREADS: [&str; 4] = ["dq.builtins", "tev", "gc", "recvUC"];

fn thread_names(pid: u32) -> Vec<String> {
    std::fs::read_dir(format!("/proc/{pid}/task"))
        .map(|d| {
            d.filter_map(|t| std::fs::read_to_string(t.ok()?.path().join("comm")).ok())
                .map(|s| s.trim().to_string())
                .collect()
        })
        .unwrap_or_default()
}

/// Voice isolation: with `announce.enabled` the process-mode policy only sends UDP keys
/// to `holodeploy-voice`; it never joins DDS (no ChannelFactory, no DDS threads).
#[test]
fn process_mode_policy_announces_over_udp_without_joining_dds() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("guard.sock");
    let log = dir.path().join("events.jsonl");
    let (_robot, ls, lc) = fake_robot("voice");
    let _guard = GuardThread::start(&ls, &lc, &socket, &log);
    let names = thread_names(std::process::id());
    assert!(DDS_THREADS.iter().all(|t| names.iter().any(|n| n == t)), "detector: this process is on DDS: {names:?}");
    let voice = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    voice.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
    let script = format!(
        "{{kind: scripted, role: human, steps: [{{t: 0.3, events: [standup]}}]}}\nannounce: {{enabled: true, endpoint: \"{}\"}}",
        voice.local_addr().unwrap()
    );
    let mut p = policy(dir.path(), 1, &ls, &lc, &socket, &script);
    let mut keys = vec![];
    let t0 = Instant::now();
    while !keys.iter().any(|k: &String| k.contains("HOLD")) && t0.elapsed() < Duration::from_secs(10) {
        let mut buf = [0u8; 256];
        if let Ok(n) = voice.recv(&mut buf) {
            keys.push(String::from_utf8_lossy(&buf[..n]).into_owned());
        }
    }
    let names = thread_names(p.id());
    let _ = p.kill();
    let _ = p.wait();
    assert_eq!(
        keys,
        [r#"{"key":"ready"}"#, r#"{"key":"STANDUP"}"#, r#"{"key":"HOLD"}"#],
        "{}",
        read(&dir.path().join("policy1.log"))
    );
    assert!(!names.is_empty());
    assert!(names.iter().all(|n| !DDS_THREADS.contains(&n.as_str())), "holodeploy-rs joined DDS: {names:?}");
}
