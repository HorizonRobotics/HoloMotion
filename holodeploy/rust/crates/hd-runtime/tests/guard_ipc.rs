//! Guard process loop (`hd_guard::GuardServer`) against real unix-socket clients:
//! a raw protocol client (to kill the connection like `kill -9` would, or to stall)
//! and the real policy loop (`ControlLoop` + `IpcGuard`). The guard runs on a thread
//! with a real-time `NullHal`; nothing touches DDS.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use hd_core::{CommandSource, JointCommand, RobotSpec};
use hd_guard::ipc::Conn;
use hd_guard::proto::{CommandMsg, Hello, Msg, StateMsg};
use hd_guard::{GuardConfig, GuardCore, GuardServer, IpcGuard, IpcGuardConfig, ServerConfig};
use hd_runtime::testing::{MemorySink, MockController};
use hd_runtime::{CommandArbiter, ControlLoop, LoopConfig, Mode, NullHal, NullHalProbe, ScriptedSource};

const HZ: f64 = 50.0;
/// gains of the raw policy's ACTIVE command = its Hello gains (HOLD gains)
const CTRL_KP: f64 = 60.0;
const CTRL_KD: f64 = 2.0;

fn g1() -> RobotSpec {
    RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap()
}

struct Guard {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<GuardServer>>,
    hal: NullHalProbe,
    socket: PathBuf,
    log: PathBuf,
    _dir: tempfile::TempDir,
}

impl Guard {
    fn start() -> Self {
        Self::start_with(tempfile::tempdir().unwrap(), GuardConfig { control_hz: Some(HZ), ..GuardConfig::default() })
    }

    fn start_with(dir: tempfile::TempDir, gcfg: GuardConfig) -> Self {
        let g = g1();
        let hal = NullHal::new(&g);
        let probe = hal.probe();
        let core = GuardCore::new(g.clone(), Box::new(hal), g.stand_q.clone(), gcfg.clone()).unwrap();
        let socket = dir.path().join("guard.sock");
        let log = dir.path().join("events.jsonl");
        let scfg = ServerConfig {
            socket: socket.clone(),
            control_hz: HZ,
            rt_priority: 0,
            cpu_affinity: vec![],
            spin_us: 50.0,
            shadow: false,
            event_log: Some(log.clone()),
            status_every_s: 0.0,
        };
        let mut server = GuardServer::new(core, gcfg, scfg).unwrap();
        let stop = server.stop_flag();
        let thread = std::thread::spawn(move || {
            server.run(None).unwrap();
            server
        });
        Self { stop, thread: Some(thread), hal: probe, socket, log, _dir: dir }
    }

    fn finish(mut self) -> GuardServer {
        self.stop.store(true, Ordering::Release);
        self.thread.take().unwrap().join().unwrap()
    }

    fn events(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// Wait up to 1 s for `needle` in the event log (written by a background thread).
    fn wait_events(&self, needle: &str) {
        let t0 = Instant::now();
        while !self.events().contains(needle) && t0.elapsed() < Duration::from_secs(1) {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn last_cmd(&self) -> Option<JointCommand> {
        self.hal.lock().last_cmd.clone()
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Minimal policy speaking the wire protocol directly.
struct Raw {
    conn: Conn,
    last: Option<Box<StateMsg>>,
    seq: u64,
}

impl Raw {
    /// Connects with the gains of [`active_cmd`] as controller gains.
    fn connect(socket: &Path) -> (Self, hd_guard::proto::Welcome) {
        Self::connect_gains(socket, vec![CTRL_KP; 29], vec![CTRL_KD; 29])
    }

    fn connect_gains(socket: &Path, kp: Vec<f64>, kd: Vec<f64>) -> (Self, hd_guard::proto::Welcome) {
        let g = g1();
        let mut conn = Conn::connect(socket).unwrap();
        conn.send(&Msg::Hello(Hello {
            pid: std::process::id(),
            robot: g.name.clone(),
            num_joints: g.num_joints() as u16,
            controller: "raw".into(),
            control_hz: HZ,
            default_q: g.stand_q.clone(),
            kp,
            kd,
        }))
        .unwrap();
        let w = match conn.recv_timeout(Duration::from_secs(2)).unwrap() {
            Some(Msg::Welcome(w)) => w,
            other => panic!("expected welcome, got {other:?}"),
        };
        (Self { conn, last: None, seq: 0 }, w)
    }

    /// Wait for the next State (panics on timeout).
    fn state(&mut self) -> Box<StateMsg> {
        loop {
            match self.conn.recv_timeout(Duration::from_millis(500)).unwrap() {
                Some(Msg::State(s)) => {
                    self.last = Some(s.clone());
                    return s;
                }
                Some(_) => continue,
                None => panic!("no state from guard"),
            }
        }
    }

    fn reply(&mut self, events: &[&str], cmd: Option<JointCommand>, block: Option<&str>) {
        let s = self.last.as_ref().unwrap();
        self.seq += 1;
        let m = CommandMsg {
            seq: self.seq,
            stamp_ns: hd_guard::monotonic_ns(),
            state_seq: s.seq,
            active_epoch: s.active_epoch,
            events: events.iter().map(|e| e.to_string()).collect(),
            activation_block: block.map(String::from),
            fault: None,
            command: cmd,
        };
        self.conn.send(&Msg::Command(Box::new(m))).unwrap();
    }

    /// Answer States (with `cmd` while ACTIVE) until `pred` holds or `timeout`.
    fn run_until(&mut self, timeout: Duration, cmd: &JointCommand, pred: impl Fn(&StateMsg) -> bool) -> Box<StateMsg> {
        let t0 = Instant::now();
        loop {
            let s = self.state();
            if pred(&s) {
                return s;
            }
            assert!(t0.elapsed() < timeout, "timeout; last state mode {} latch {:?}", s.mode, s.latch);
            let c = (s.mode == Mode::Active.code()).then(|| cmd.clone());
            self.reply(&[], c, None);
        }
    }

    /// standup -> HOLD -> activate -> ACTIVE.
    fn drive_to_active(&mut self, cmd: &JointCommand) {
        self.state();
        self.reply(&["standup"], None, None);
        self.run_until(Duration::from_secs(5), cmd, |s| s.mode == Mode::Hold.code());
        self.reply(&["activate"], None, None);
        self.run_until(Duration::from_secs(1), cmd, |s| s.mode == Mode::Active.code());
    }
}

fn active_cmd() -> JointCommand {
    let g = g1();
    let mut q = g.stand_q.clone();
    q[3] += 0.05;
    JointCommand::new(q, vec![CTRL_KP; 29], vec![CTRL_KD; 29])
}

fn is_damping(c: &JointCommand) -> bool {
    c.kp.iter().all(|&k| k == 0.0) && c.kd.iter().any(|&k| k > 0.0)
}

fn wait_for(timeout: Duration, mut f: impl FnMut() -> bool) -> Duration {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < timeout, "condition not met within {timeout:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
    t0.elapsed()
}

#[test]
fn policy_connection_drop_damps_and_latches() {
    let guard = Guard::start();
    let (mut p, w) = Raw::connect(&guard.socket);
    assert!(w.accepted, "{}", w.reason);
    let cmd = active_cmd();
    p.drive_to_active(&cmd);
    // a few ACTIVE ticks: the guard forwards our target (kp 60)
    p.run_until(Duration::from_secs(1), &cmd, |s| s.stats.get("guard_commands_accepted").copied().unwrap_or(0.0) >= 5.0);
    assert!(guard.last_cmd().unwrap().kp.iter().all(|&k| k == 60.0));
    // "kill -9": the socket closes without a Bye
    let t0 = Instant::now();
    drop(p);
    wait_for(Duration::from_millis(200), || guard.last_cmd().is_some_and(|c| is_damping(&c)));
    let dt = t0.elapsed();
    println!("[guard-ipc] connection drop -> damping written in {:.1} ms", dt.as_secs_f64() * 1e3);
    assert!(dt < Duration::from_millis(40), "damping took {dt:?}");
    // the event log is written by a background thread (non-blocking guard): give it
    // time to reach the file on a loaded machine (the full suite runs in parallel)
    guard.wait_events("\"dst\":\"ESTOP\"");
    let ev = guard.events();
    assert!(ev.contains("\"kind\":\"session_lost\""), "{ev}");
    assert!(ev.contains("policy lost: disconnected"), "{ev}");
    assert!(ev.contains("\"dst\":\"ESTOP\""), "{ev}");

    // a new policy starts where the guard is (ESTOP -> PASSIVE, latched); commands and
    // activate are ignored until an explicit standup
    let (mut p2, w2) = Raw::connect(&guard.socket);
    assert!(w2.accepted, "{}", w2.reason);
    let s = p2.state();
    assert!(s.mode == Mode::Estop.code() || s.mode == Mode::Passive.code(), "mode {}", s.mode);
    assert!(s.latch.as_deref().unwrap().starts_with("policy lost"), "{:?}", s.latch);
    p2.reply(&["activate"], Some(cmd.clone()), None);
    for _ in 0..10 {
        let s = p2.state();
        assert_ne!(s.mode, Mode::Active.code());
        p2.reply(&[], Some(cmd.clone()), None);
    }
    assert!(is_damping(&guard.last_cmd().unwrap()), "no command may pass without standup");
    // after ESTOP -> PASSIVE, standup clears the latch
    p2.run_until(Duration::from_secs(3), &cmd, |s| s.mode == Mode::Passive.code());
    p2.drive_to_active(&cmd);
    let s = p2.run_until(Duration::from_secs(1), &cmd, |s| s.mode == Mode::Active.code());
    assert!(s.latch.is_none(), "{:?}", s.latch);
    drop(p2);
    let server = guard.finish();
    assert_eq!(server.stats.disconnects, 2);
    assert_eq!(server.core().latch_count(), 2);
}

#[test]
fn stalled_policy_times_out_while_active() {
    let guard = Guard::start();
    let (mut p, _) = Raw::connect(&guard.socket);
    let cmd = active_cmd();
    p.drive_to_active(&cmd);
    p.run_until(Duration::from_secs(1), &cmd, |s| s.stats.get("guard_commands_accepted").copied().unwrap_or(0.0) >= 3.0);
    // the policy freezes (e.g. TensorRT hang): keeps the socket open, stops answering
    let t0 = Instant::now();
    wait_for(Duration::from_millis(300), || guard.last_cmd().is_some_and(|c| is_damping(&c)));
    let dt = t0.elapsed();
    println!("[guard-ipc] frozen policy -> damping in {:.1} ms (command_timeout 60 ms)", dt.as_secs_f64() * 1e3);
    assert!(dt >= Duration::from_millis(40) && dt < Duration::from_millis(120), "{dt:?}");
    // it wakes up again: sees the latch, its commands are rejected
    // (States queued while it was frozen come first)
    let mut s = p.state();
    for _ in 0..20 {
        if s.latch.is_some() {
            break;
        }
        s = p.state();
    }
    assert!(s.latch.as_deref().unwrap().contains("command timeout"), "{:?}", s.latch);
    p.reply(&[], Some(cmd.clone()), None);
    std::thread::sleep(Duration::from_millis(50));
    assert!(is_damping(&guard.last_cmd().unwrap()));
    let ev = guard.events();
    assert!(ev.contains("policy command timeout"), "{ev}");
}

fn stand_kp_cmd(c: &JointCommand) -> bool {
    c.kp == g1().stand_kp
}

/// HOLD with the (last) policy's controller gains (`guard.hold_gains: controller`)
fn ctrl_kp_cmd(c: &JointCommand) -> bool {
    c.kp.iter().all(|&k| k == CTRL_KP) && c.kd.iter().all(|&k| k == CTRL_KD)
}

fn press(guard: &Guard, button: &str) {
    guard.hal.lock().buttons = vec![button.to_string()];
    std::thread::sleep(Duration::from_millis(60));
    guard.hal.lock().buttons.clear();
    std::thread::sleep(Duration::from_millis(60));
}

#[test]
fn heartbeat_timeout_in_hold_keeps_standing_and_second_session_refused() {
    let guard = Guard::start();
    let (mut p, _) = Raw::connect(&guard.socket);
    let cmd = active_cmd();
    p.state();
    p.reply(&["standup"], None, None);
    p.run_until(Duration::from_secs(5), &cmd, |s| s.mode == Mode::Hold.code());
    // only one policy session at a time
    let mut c2 = Conn::connect(&guard.socket).unwrap();
    match c2.recv_timeout(Duration::from_secs(1)).unwrap() {
        Some(Msg::Welcome(w)) => assert!(!w.accepted && w.reason.contains("another policy session"), "{w:?}"),
        other => panic!("{other:?}"),
    }
    // silent policy in HOLD -> latch after the 100 ms heartbeat, but keep holding
    std::thread::sleep(Duration::from_millis(400));
    assert!(guard.events().contains("policy heartbeat timeout"));
    assert!(guard.events().contains("keep standing"));
    let c = guard.last_cmd().unwrap();
    assert!(ctrl_kp_cmd(&c) && !is_damping(&c), "HOLD must continue: kp {:?}", c.kp);
    // the policy wakes up: activation refused while latched
    let mut s = p.state();
    while s.latch.is_none() {
        s = p.state();
    }
    p.reply(&["activate"], None, None);
    let s = p.run_until(Duration::from_secs(1), &cmd, |s| !s.refused.is_empty());
    assert!(s.refused.iter().any(|r| r.contains("latched")), "{:?}", s.refused);
    assert_eq!(s.mode, Mode::Hold.code());
    // explicit re-arm: standup again in HOLD (healthy session) -> activation allowed
    p.reply(&["standup"], None, None);
    let s = p.run_until(Duration::from_secs(1), &cmd, |s| s.latch.is_none());
    assert_eq!(s.mode, Mode::Hold.code());
    p.reply(&["activate"], None, None);
    p.run_until(Duration::from_secs(1), &cmd, |s| s.mode == Mode::Active.code());
    assert!(guard.events().contains("re-arm"));
}

#[test]
fn policy_drop_in_hold_and_standup_keeps_standing() {
    let guard = Guard::start();
    let cmd = active_cmd();
    // --- kill in HOLD
    let (mut p, _) = Raw::connect(&guard.socket);
    p.state();
    p.reply(&["standup"], None, None);
    p.run_until(Duration::from_secs(5), &cmd, |s| s.mode == Mode::Hold.code());
    drop(p); // kill -9
    std::thread::sleep(Duration::from_millis(500));
    let c = guard.last_cmd().unwrap();
    assert!(ctrl_kp_cmd(&c) && !is_damping(&c), "must keep HOLD (same gains) after a policy crash");
    assert!(guard.events().contains("policy lost: disconnected"));
    // reconnect: still HOLD, latched, activate refused until re-arm
    let (mut p2, w) = Raw::connect(&guard.socket);
    assert!(w.accepted, "{}", w.reason);
    let s = p2.state();
    assert_eq!(s.mode, Mode::Hold.code());
    assert!(s.latch.as_deref().unwrap().contains("policy lost"));
    p2.reply(&["activate"], None, None);
    let s = p2.run_until(Duration::from_secs(1), &cmd, |s| !s.refused.is_empty());
    assert_eq!(s.mode, Mode::Hold.code());
    // L1 on the remote (guard-parsed) damps; then kill during STANDUP
    press(&guard, "L1");
    let s = p2.run_until(Duration::from_secs(1), &cmd, |s| s.mode == Mode::Damping.code());
    assert!(s.latch.is_some());
    p2.reply(&["standup"], None, None);
    p2.run_until(Duration::from_secs(1), &cmd, |s| s.mode == Mode::Standup.code());
    drop(p2);
    let t0 = Instant::now();
    std::thread::sleep(Duration::from_millis(300));
    assert!(!is_damping(&guard.last_cmd().unwrap()), "STANDUP must continue");
    wait_for(Duration::from_secs(4), || guard.events().matches("\"dst\":\"HOLD\"").count() >= 2);
    println!("[guard-ipc] policy killed during STANDUP -> HOLD reached {:.1} s later", t0.elapsed().as_secs_f64());
    assert!(ctrl_kp_cmd(&guard.last_cmd().unwrap()), "last known controller gains");
}

#[test]
fn controller_gains_blend_in_after_guard_only_standup() {
    let guard = Guard::start();
    press(&guard, "start");
    wait_for(Duration::from_secs(5), || guard.events().contains("\"dst\":\"HOLD\""));
    std::thread::sleep(Duration::from_millis(100));
    assert!(stand_kp_cmd(&guard.last_cmd().unwrap()), "no policy yet: stand gains");
    // invalid gains are refused like an invalid default pose
    let (_, w) = Raw::connect_gains(&guard.socket, vec![CTRL_KP; 28], vec![CTRL_KD; 28]);
    assert!(!w.accepted && w.reason.contains("controller gains"), "{}", w.reason);
    let (_, w) = Raw::connect_gains(&guard.socket, vec![900.0; 29], vec![CTRL_KD; 29]);
    assert!(!w.accepted && w.reason.contains("outside"), "{}", w.reason);
    std::thread::sleep(Duration::from_millis(100));
    assert!(stand_kp_cmd(&guard.last_cmd().unwrap()));
    // a policy connects in HOLD: its gains are blended in over gain_blend_s (1 s)
    let (mut p, w) = Raw::connect(&guard.socket);
    assert!(w.accepted, "{}", w.reason);
    let cmd = active_cmd();
    let s = p.state();
    assert_eq!(s.mode, Mode::Hold.code());
    let stand_knee = g1().stand_kp[3];
    let (mut prev, mut mid, t0) = (stand_knee, false, Instant::now());
    while !ctrl_kp_cmd(&guard.last_cmd().unwrap()) {
        assert!(t0.elapsed() < Duration::from_secs(3), "no blend to the controller gains");
        let k = guard.last_cmd().unwrap().kp[3];
        assert!(k <= prev + 1e-9, "monotone blend: {prev} -> {k}");
        mid |= k < stand_knee && k > CTRL_KP;
        prev = k;
        p.run_until(Duration::from_secs(1), &cmd, |_| true);
        p.reply(&[], None, None);
    }
    assert!(mid, "blended, not switched");
    assert!(t0.elapsed() > Duration::from_millis(700), "blend took {:?}", t0.elapsed());
    assert!(guard.events().contains("blending to the controller gains"), "{}", guard.events());
}

#[test]
fn remote_buttons_without_policy() {
    let guard = Guard::start();
    std::thread::sleep(Duration::from_millis(100));
    assert!(guard.last_cmd().is_none(), "PASSIVE publishes nothing");
    // start (guard-parsed) -> STANDUP -> HOLD without any policy process
    press(&guard, "start");
    wait_for(Duration::from_secs(5), || guard.events().contains("\"dst\":\"HOLD\""));
    let ev = guard.events();
    assert!(ev.contains("remote start (guard): standup"), "{ev}");
    assert!(ev.contains("no policy connected"), "{ev}");
    assert!(stand_kp_cmd(&guard.last_cmd().unwrap()));
    // A has no effect (only a policy can activate; no session)
    press(&guard, "A");
    std::thread::sleep(Duration::from_millis(200));
    assert!(!guard.events().contains("\"dst\":\"ACTIVE\""));
    // start again in HOLD without a policy: re-arm refused
    press(&guard, "start");
    assert!(guard.events().contains("re-arm refused: no healthy policy session"));
    // L1 -> damping
    press(&guard, "L1");
    wait_for(Duration::from_secs(1), || guard.last_cmd().is_some_and(|c| is_damping(&c)));
    assert!(guard.events().contains("\"dst\":\"DAMPING\""));
}

#[test]
fn activation_gate_and_hal_latch() {
    let guard = Guard::start();
    let (mut p, _) = Raw::connect(&guard.socket);
    let cmd = active_cmd();
    p.state();
    p.reply(&["standup"], None, None);
    p.run_until(Duration::from_secs(5), &cmd, |s| s.mode == Mode::Hold.code());
    // policy not ready -> refused by the guard
    p.reply(&["activate"], None, Some("planner plan not ready (preparing)"));
    let s = p.state();
    assert_eq!(s.mode, Mode::Hold.code());
    assert!(s.refused.iter().any(|r| r.contains("planner plan not ready")), "{:?}", s.refused);
    p.reply(&["activate"], None, None);
    p.run_until(Duration::from_secs(1), &cmd, |s| s.mode == Mode::Active.code());
    // the HAL trips (writer watchdog / remote e-stop) -> ESTOP + latch
    guard.hal.lock().latch = Some("remote e-stop: select".into());
    guard.hal.lock().rearm_block = Some("remote e-stop buttons still pressed: select".into());
    let s = p.run_until(Duration::from_secs(1), &cmd, |s| s.mode == Mode::Estop.code());
    assert!(s.latch.as_deref().unwrap().contains("remote e-stop"), "{:?}", s.latch);
    p.run_until(Duration::from_secs(3), &cmd, |s| s.mode == Mode::Passive.code());
    // standup refused while the e-stop is held
    p.reply(&["standup"], None, None);
    let s = p.state();
    assert_eq!(s.mode, Mode::Passive.code());
    assert!(s.refused.iter().any(|r| r.contains("still pressed")), "{:?}", s.refused);
    guard.hal.lock().rearm_block = None;
    p.reply(&["standup"], None, None);
    let s = p.run_until(Duration::from_secs(1), &cmd, |s| s.mode == Mode::Standup.code());
    assert!(s.latch.is_none());
    // every standup from PASSIVE/DAMPING re-arms the HAL (first standup + this one)
    assert_eq!(guard.hal.lock().rearms, 2);
}

#[test]
fn policy_loop_over_ipc() {
    let guard = Guard::start();
    let g = g1();
    let ctrl = MockController::new("mock", HZ, g.stand_q.clone(), g.stand_kp.clone(), g.stand_kd.clone());
    let cprobe = ctrl.probe();
    let script: serde_yaml::Value = serde_yaml::from_str(
        "{role: human, steps: [{t: 0.1, events: [standup]}, {t: 3.4, events: [activate, episode_start]}, {t: 5.5, events: [episode_success]}]}",
    )
    .unwrap();
    let srcs: Vec<Box<dyn CommandSource>> = vec![Box::new(ScriptedSource::from_value("script", &script).unwrap())];
    let arb = CommandArbiter::for_sources(&serde_yaml::Value::Null, &srcs).unwrap();
    let sink = MemorySink::new();
    let port = IpcGuard::new(IpcGuardConfig {
        socket: guard.socket.clone(),
        connect_timeout: Duration::from_secs(2),
        state_timeout: Duration::from_millis(500),
    });
    let lcfg = LoopConfig { verbose: false, ..LoopConfig::default() };
    let lp = ControlLoop::with_port(g, Box::new(port), Box::new(ctrl), srcs, arb, Some(Box::new(sink.clone())), lcfg)
        .unwrap();
    let running = lp.spawn(Some(6.0)).unwrap();
    let (lp, res) = running.join().unwrap();
    res.unwrap();
    let st = lp.stats();
    println!("[guard-ipc] policy loop: ticks={} transitions={:?}", st.ticks, st.transitions);
    assert!(st.transitions.iter().any(|t| t == "HOLD -> ACTIVE (activate)"), "{:?}", st.transitions);
    assert_eq!(cprobe.lock().resets, 1);
    assert!(cprobe.lock().steps > 80, "steps {}", cprobe.lock().steps);
    assert!((290..=305).contains(&st.ticks), "ticks {}", st.ticks);
    assert_eq!(sink.lock().episodes.len(), 1);
    let gs = lp.guard().stats();
    // the policy exits with Bye -> the guard damps and latches
    wait_for(Duration::from_millis(200), || guard.last_cmd().is_some_and(|c| is_damping(&c)));
    let server = guard.finish();
    let s = &server.stats;
    let (c, r) = (s.cmd_latency.summary(), s.rtt.summary());
    println!(
        "[guard-ipc] ipc latency: policy->guard p50={:.0}us p99={:.0}us max={:.0}us | guard->policy p99={:.0}us | state->reply rtt p50={:.0}us p99={:.0}us max={:.0}us | accepted={} rejected={}",
        c.p50_us, c.p99_us, c.max_us, gs["ipc_state_latency_p99_us"], r.p50_us, r.p99_us, r.max_us, s.commands_accepted, s.commands_rejected
    );
    assert!(s.commands_accepted > 80);
    assert_eq!(s.commands_rejected, 0);
    assert!(server.core().latch().unwrap().contains("policy exited"));
}

#[test]
fn auto_record_on_activate_in_process_mode() {
    let guard = Guard::start();
    let g = g1();
    let ctrl = MockController::new("mock", HZ, g.stand_q.clone(), g.stand_kp.clone(), g.stand_kd.clone());
    let script: serde_yaml::Value = serde_yaml::from_str(
        "{role: human, steps: [{t: 0.1, events: [standup]}, {t: 3.4, events: [activate]}, \
         {t: 4.4, events: [hold]}]}",
    )
    .unwrap();
    let script_src = ScriptedSource::from_value("script", &script).unwrap();
    let srcs: Vec<Box<dyn CommandSource>> = vec![Box::new(script_src)];
    let arb = CommandArbiter::for_sources(&serde_yaml::Value::Null, &srcs).unwrap();
    let sink = MemorySink::new();
    let port = IpcGuard::new(IpcGuardConfig {
        socket: guard.socket.clone(),
        connect_timeout: Duration::from_secs(2),
        state_timeout: Duration::from_millis(500),
    });
    let lcfg = LoopConfig { verbose: false, auto_record_on_activate: true, ..LoopConfig::default() };
    let sink_box: Box<dyn hd_core::EpisodeSink> = Box::new(sink.clone());
    let lp =
        ControlLoop::with_port(g, Box::new(port), Box::new(ctrl), srcs, arb, Some(sink_box), lcfg).unwrap();
    let (lp, res) = lp.spawn(Some(5.0)).unwrap().join().unwrap();
    res.unwrap();
    let trs = &lp.stats().transitions;
    assert!(trs.iter().any(|t| t == "HOLD -> ACTIVE (activate)"), "{trs:?}");
    let s = sink.lock();
    assert_eq!(s.episodes.len(), 1, "one episode per activation");
    let e = &s.episodes[0];
    assert!(e.meta.auto && e.finished, "auto-started, stopped on leaving ACTIVE");
    assert_eq!(e.ticks.first().unwrap().fsm, Mode::Active.code(), "recorded from the activation tick");
    assert!((45..=55).contains(&e.ticks.len()), "ticks {}", e.ticks.len());
    drop(s);
    guard.finish();
}

/// HoloMotion Operator stand-in: publishes the xr_ipc state file at 200 Hz (heartbeat
/// every step, a new snapshot only when the buttons change, like `xr_service`).
struct FakeOperator {
    r3: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl FakeOperator {
    fn start(path: PathBuf) -> Self {
        use hd_guard::pico_estop::{encode_state, BUTTON_R3, FLAG_HAS_FRAME};
        let r3 = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let (r3c, stopc) = (r3.clone(), stop.clone());
        let thread = std::thread::spawn(move || {
            let mut seq = 0u64;
            let mut last = None;
            while !stopc.load(Ordering::Acquire) {
                let held = r3c.load(Ordering::Acquire);
                if last != Some(held) {
                    seq += 2;
                    last = Some(held);
                }
                let b = encode_state(seq, hd_guard::monotonic_ns() as u64, if held { BUTTON_R3 } else { 0 }, FLAG_HAS_FRAME, 1);
                // write to a temp name + rename would change the inode; xr_service writes in
                // place, and the reader's seqlock + CRC rejects a half-written copy
                std::fs::write(&path, b).unwrap();
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        Self { r3, stop, thread: Some(thread) }
    }

    fn press(&self, ms: u64) {
        self.r3.store(true, Ordering::Release);
        std::thread::sleep(Duration::from_millis(ms));
        self.r3.store(false, Ordering::Release);
    }
}

impl Drop for FakeOperator {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[test]
fn pico_estop_from_operator_shm_without_policy() {
    let dir = tempfile::tempdir().unwrap();
    let shm = dir.path().join("holomotion_operator_xr_state");
    let gcfg = GuardConfig {
        control_hz: Some(HZ),
        pico_estop: hd_guard::PicoEstopConfig { enabled: true, path: shm.clone(), reopen_s: 0.1, ..Default::default() },
        ..GuardConfig::default()
    };
    let guard = Guard::start_with(dir, gcfg);
    // no Operator yet: one notice, nothing else
    guard.wait_events("PICO e-stop: ");
    assert!(guard.events().contains("not found"), "{}", guard.events());
    let op = FakeOperator::start(shm);
    guard.wait_events("Operator stream up");
    press(&guard, "start");
    wait_for(Duration::from_secs(5), || guard.events().contains("\"dst\":\"HOLD\""));
    // the 1.0 s R3 pulse of the dual stick click -> ESTOP + latch, damping at once
    op.press(1000);
    wait_for(Duration::from_secs(1), || guard.events().contains("\"dst\":\"ESTOP\""));
    // (already latched by "no policy connected": the latch keeps its first reason)
    assert!(guard.events().contains("fault: PICO e-stop (R3, Operator)"), "{}", guard.events());
    assert!(guard.last_cmd().is_some_and(|c| is_damping(&c)));
    // the Operator dies: a notice, never a fault of its own
    drop(op);
    guard.wait_events("heartbeat stale");
    let server = guard.finish();
    let (status, s) = server.core().pico_estop_stats().unwrap();
    assert_eq!(status, Some(hd_guard::PicoStatus::Stale));
    assert_eq!((s.presses, s.estops), (1, 1));
    assert!(s.frames >= 2);
}

#[test]
fn actual_null_transport_origin_survives_guard_ipc_without_pacing_inference() {
    use hd_guard::GuardPort;
    let guard = Guard::start();
    let mut port = IpcGuard::new(IpcGuardConfig {
        socket: guard.socket.clone(),
        connect_timeout: Duration::from_secs(2),
        state_timeout: Duration::from_secs(1),
    });
    assert_eq!(port.feedback_origin(), hd_core::FeedbackOrigin::Unknown);
    let robot = g1();
    port.start(&Hello {
        pid: std::process::id(), robot: robot.name.clone(), num_joints: robot.num_joints() as u16,
        controller: "origin_test".into(), control_hz: HZ,
        default_q: robot.stand_q.clone(), kp: vec![], kd: vec![],
    }).unwrap();
    assert!(!port.lockstep());
    assert!(port.read().unwrap().is_some());
    assert_eq!(port.feedback_origin(), hd_core::FeedbackOrigin::Simulation);
    port.end_tick().unwrap();
    port.close();
}
