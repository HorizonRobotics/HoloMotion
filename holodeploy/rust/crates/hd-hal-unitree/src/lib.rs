//! Unitree "hg" low-level DDS HAL (G1 / H1-2) over the official `unitree_sdk2` (C++),
//! port of `python/holodeploy/hal/unitree_hg.py`.
//!
//! * subscribes `rt/lowstate` (500 Hz) in C++; each sample is copied into a POD on
//!   the DDS thread (no allocation) and converted to `RobotState` lazily in
//!   `read_state()` (control rate);
//! * publishes `rt/lowcmd` from its own `command_hz` writer thread, re-sending the
//!   latest latched target; the `LowCmd_` is only re-encoded (+CRC) when a new
//!   target or a new `mode_machine` arrives;
//! * nothing is published before the first `write_command` (PASSIVE == silent) and
//!   before the first LowState (whose `mode_machine` must be echoed);
//! * `release_motion_mode` asks the MotionSwitcher to release the built-in
//!   sport/AI controller before we take over (robot hanging or damped!);
//! * `stop()` damps (kp = 0, kd = damping_kd at the measured pose) for 0.5 s,
//!   then stops publishing.
//!
//! ## Transport-level safety latch (watchdog + remote e-stop)
//!
//! The writer thread does not trust the control thread to stay alive. Every writer
//! iteration runs [`watchdog::WriterCore::step`] on the latest command slot and the
//! latest lowstate:
//!
//! * **command watchdog** (`watchdog`, default on): if the latest accepted
//!   `write_command` is older than `command_timeout_s` (default 0.06 s) and it is not
//!   pure damping (any kp, tau_ff or dq target != 0), the writer switches by itself to
//!   damping -- kp = 0, kd = `damping_kd`, q = measured q, dq = tau = 0, mode = 1 on
//!   mapped motors. A stale pure-damping command never trips (e.g. PASSIVE after an
//!   ESTOP, where the runtime stops writing);
//! * **remote e-stop** (`remote_estop`, default on): the writer decodes the
//!   `wireless_remote` keys of the latest lowstate itself; if every button of one
//!   `estop_buttons` combo (default `[[select], [L2, R2]]`) is held, it damps the
//!   same way. This works while the control thread is frozen. Before the first
//!   command nothing is published (unchanged), but the latch is still recorded.
//!
//! Either trip LATCHES: `write_command` is ignored (counted as
//! `latched_commands_dropped`), damping keeps being published and
//! [`RobotInterface::safety_latch`] returns the reason (`"watchdog: no command for
//! 63 ms (timeout 60 ms)"`, `"remote e-stop: select"`). Each trip is logged once
//! (`log::error!` + stderr). [`RobotInterface::rearm`] clears the latch and restarts
//! the watchdog clock; it is refused (`"remote e-stop buttons still pressed: ..."`)
//! while a combo is held. After rearm, damping continues until the next
//! `write_command`, which is accepted again (the stale pre-trip target is never
//! re-sent). Shadow mode has no writer thread and publishes nothing, so the latch is
//! inactive there (`safety_latch()` is always None, `rearm()` always Ok).
//!
//! Development safety: only ever run this against the loopback interface `lo` with a
//! simulator. Pointing `network_interface` at the robot NIC actuates the robot.

pub mod fake;
mod motion_mode;
pub mod ffi;
pub mod remote;
pub mod voice;
pub mod watchdog;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use hd_core::config::ValueExt;
use hd_core::{BatteryState, JointCommand, RobotInterface, RobotSpec, RobotState};
use serde_yaml::Value;

pub use fake::{FakeRobot, LowStatePublisher};
pub use ffi::bridge::{BmsPod, LowCmdPod, LowStatePod};
pub use remote::{decode_wireless_remote, remote_keys, BUTTONS};
pub use watchdog::{CmdInfo, LatchReason, Output, WatchdogConfig, WriterAction, WriterCore};

/// Release Unitree's built-in controller before a strict foreign-LowCmd check.
/// Mutates the robot's motion mode: call only after real-start authorization.
/// Creates no LowCmd publisher or writer. Shadow / explicit opt-out do nothing.
/// The caller MUST still verify the bus is free before starting low-level control.
pub fn prepare_motion_mode(cfg: &HgConfig) -> Result<()> {
    if cfg.shadow || !cfg.release_motion_mode {
        return Ok(());
    }
    let hal = open_hal(cfg.domain_id, &cfg.network_interface)?;
    motion_mode::release(
        hal.as_ref().context("empty Unitree HAL")?,
        cfg.motion_switcher_timeout,
    )
}

/// Motor slots in the hg `LowCmd_`/`LowState_` IDL.
pub const HG_MOTORS: usize = 35;

/// Directory holding `libddsc.so` / `libddscxx.so` this crate was linked against
/// (add it to `LD_LIBRARY_PATH` or an rpath for downstream binaries).
pub const DDS_LIB_DIR: &str = env!("HD_UNITREE_DDS_LIB_DIR");

/// Unitree `crc32_core` over little-endian words.
pub fn crc32_core(words: &[u32]) -> u32 {
    ffi::bridge::crc32_core(words)
}

/// CRC of an hg `LowCmd_` with this content (== `unitree_sdk2py` `CRC().Crc(msg)`).
pub fn lowcmd_crc(cmd: &LowCmdPod) -> u32 {
    ffi::bridge::lowcmd_crc(cmd)
}

/// CRC of an hg `LowState_` with this content (ignores `pod.crc`).
pub fn lowstate_crc(st: &LowStatePod) -> u32 {
    ffi::bridge::lowstate_crc(st)
}

/// CLOCK_MONOTONIC in ns (same clock as `RobotState::stamp_ns` from this HAL).
pub fn monotonic_now_ns() -> i64 {
    ffi::bridge::monotonic_now_ns()
}

/// The process-wide Unitree ChannelFactory is initialised once (first domain / NIC
/// wins). Every `Hal` goes through here so the effective setting is known.
static FACTORY: OnceLock<(i32, String)> = OnceLock::new();

/// Effective `(domain_id, network_interface)` of the process-wide ChannelFactory
/// (None before the first HAL / monitor was created).
pub fn channel_factory() -> Option<(i32, String)> {
    FACTORY.get().cloned()
}

pub(crate) fn open_hal(domain_id: i32, nic: &str) -> Result<cxx::UniquePtr<ffi::bridge::Hal>> {
    note_factory(domain_id, nic);
    ffi::bridge::new_hal(domain_id, nic).map_err(|e| anyhow!("{e}"))
}

/// Record (first wins) / warn about the ChannelFactory setting before the shim inits it.
pub(crate) fn note_factory(domain_id: i32, nic: &str) {
    let first = FACTORY.get_or_init(|| (domain_id, nic.to_string()));
    if first.0 != domain_id || first.1 != nic {
        log::warn!(
            "[unitree_hg] ChannelFactory already initialised with domain {} on {}; request for domain {domain_id} on {nic} uses that",
            first.0,
            first.1
        );
    }
}

// ------------------------------------------------------------------ config
/// HAL settings. Each key is looked up in the profile's `hal:` section first, then in
/// the robot's `transport:` section, then defaults (same keys as the Python HAL).
#[derive(Clone, Debug, PartialEq)]
pub struct HgConfig {
    pub network_interface: String,
    pub domain_id: i32,
    pub release_motion_mode: bool,
    /// `check_crc` (hal) / `check_lowstate_crc` (transport)
    pub check_crc: bool,
    pub command_hz: f64,
    pub num_motors: usize,
    pub mode_pr: u8,
    pub lowstate_topic: String,
    pub lowcmd_topic: String,
    /// MotionSwitcher RPC timeout (s)
    pub motion_switcher_timeout: f64,
    /// Shadow mode (`hal.shadow: true`): subscribe to lowstate only. No lowcmd publisher
    /// is created, no writer thread runs and the MotionSwitcher is never called
    /// (`release_motion_mode` is forced off). Commands are only kept in memory.
    pub shadow: bool,
    /// Writer-thread watchdog: damp + latch when the latest non-damping command is
    /// older than this (s), in (0, 1]. Default 0.06.
    pub command_timeout_s: f64,
    /// Enable the command watchdog (default true).
    pub watchdog: bool,
    /// Enable the writer-thread remote e-stop (default true).
    pub remote_estop: bool,
    /// E-stop button combos (names from [`BUTTONS`]); default `[[select], [L2, R2]]`.
    pub estop_buttons: Vec<Vec<String>>,
    /// SCHED_FIFO priority of the lowcmd writer thread (`writer_rt_priority`, 0 =
    /// normal scheduling). The writer carries the watchdog and the remote e-stop, so on
    /// the robot it should run above the guard / control threads.
    pub writer_rt_priority: i32,
    /// Battery topic (`unitree_hg` `BmsState_`, default `rt/lf/bmsstate`; empty = off).
    pub bms_topic: String,
    /// Watch the lowcmd topic for samples this HAL did not publish (default true):
    /// [`RobotInterface::foreign_command_samples`].
    pub lowcmd_watch: bool,
    /// Treat a lowstate whose `tick` stopped advancing as stale: the state timestamp
    /// is the arrival of the last sample with a new tick (default true).
    pub tick_freeze_check: bool,
}

impl HgConfig {
    pub fn from_values(transport: &Value, hal: &Value) -> Result<Self> {
        let get = |hk: &str, tk: &str| -> Option<&Value> {
            hal.at(hk).filter(|v| !v.is_null()).or_else(|| transport.at(tk).filter(|v| !v.is_null()))
        };
        let s = |hk: &str, d: &str| -> String {
            get(hk, hk).and_then(|v| v.as_str()).unwrap_or(d).to_string()
        };
        let f = |hk: &str, tk: &str, d: f64| get(hk, tk).and_then(hd_core::config::as_f64).unwrap_or(d);
        let b = |hk: &str, tk: &str, d: bool| get(hk, tk).and_then(hd_core::config::as_bool).unwrap_or(d);
        let c = HgConfig {
            network_interface: s("network_interface", "eth0"),
            domain_id: f("domain_id", "domain_id", 0.0) as i32,
            release_motion_mode: b("release_motion_mode", "release_motion_mode", true),
            check_crc: b("check_crc", "check_lowstate_crc", true),
            command_hz: f("command_hz", "command_hz", 500.0),
            num_motors: f("num_motors", "num_motors", HG_MOTORS as f64) as usize,
            mode_pr: f("mode_pr", "mode_pr", 0.0) as u8,
            lowstate_topic: s("lowstate_topic", "rt/lowstate"),
            lowcmd_topic: s("lowcmd_topic", "rt/lowcmd"),
            motion_switcher_timeout: f("motion_switcher_timeout", "motion_switcher_timeout", 5.0),
            shadow: hal.at("shadow").and_then(hd_core::config::as_bool).unwrap_or(false),
            command_timeout_s: match get("command_timeout_s", "command_timeout_s") {
                None => 0.06,
                Some(v) => hd_core::config::as_f64(v).ok_or_else(|| anyhow!("unitree_hg: command_timeout_s must be a number, got {v:?}"))?,
            },
            watchdog: strict_bool(get("watchdog", "watchdog"), "watchdog", true)?,
            remote_estop: strict_bool(get("remote_estop", "remote_estop"), "remote_estop", true)?,
            estop_buttons: match get("estop_buttons", "estop_buttons") {
                None => WatchdogConfig::default().estop_buttons,
                Some(v) => parse_estop_buttons(v)?,
            },
            writer_rt_priority: f("writer_rt_priority", "writer_rt_priority", 0.0) as i32,
            bms_topic: s("bms_topic", "rt/lf/bmsstate"),
            lowcmd_watch: strict_bool(get("lowcmd_watch", "lowcmd_watch"), "lowcmd_watch", true)?,
            tick_freeze_check: strict_bool(get("tick_freeze_check", "tick_freeze_check"), "tick_freeze_check", true)?,
        };
        let mut c = c;
        if c.shadow {
            // never touch the robot's motion mode in shadow mode
            c.release_motion_mode = false;
        }
        if c.network_interface.is_empty() {
            bail!("unitree_hg: empty network_interface");
        }
        if !(c.command_hz > 0.0 && c.command_hz <= 2000.0) {
            bail!("unitree_hg: command_hz must be in (0, 2000], got {}", c.command_hz);
        }
        if !c.motion_switcher_timeout.is_finite()
            || c.motion_switcher_timeout <= 0.0
            || c.motion_switcher_timeout > f32::MAX as f64
        {
            bail!("unitree_hg: motion_switcher_timeout must be finite and positive");
        }
        if c.num_motors == 0 || c.num_motors > HG_MOTORS {
            bail!("unitree_hg: num_motors must be 1..={HG_MOTORS} (hg IDL), got {}", c.num_motors);
        }
        if !(c.command_timeout_s > 0.0 && c.command_timeout_s <= 1.0) {
            bail!("unitree_hg: command_timeout_s must be in (0, 1.0], got {}", c.command_timeout_s);
        }
        for combo in &c.estop_buttons {
            watchdog::combo_mask(combo).map_err(|e| anyhow!("unitree_hg: estop_buttons {combo:?}: {e}"))?;
        }
        if c.remote_estop && c.estop_buttons.is_empty() {
            bail!("unitree_hg: remote_estop is on but estop_buttons is empty (set remote_estop: false instead)");
        }
        Ok(c)
    }

    pub fn watchdog_config(&self) -> WatchdogConfig {
        WatchdogConfig {
            command_timeout_s: self.command_timeout_s,
            watchdog: self.watchdog,
            remote_estop: self.remote_estop,
            estop_buttons: self.estop_buttons.clone(),
        }
    }
}

fn strict_bool(v: Option<&Value>, key: &str, d: bool) -> Result<bool> {
    match v {
        None => Ok(d),
        Some(v) => hd_core::config::as_bool(v).ok_or_else(|| anyhow!("unitree_hg: {key} must be a bool, got {v:?}")),
    }
}

/// `[[select], [L2, R2]]`: a list of button-name lists.
fn parse_estop_buttons(v: &Value) -> Result<Vec<Vec<String>>> {
    let bad = || anyhow!("unitree_hg: estop_buttons must be a list of button-name lists (e.g. [[select], [L2, R2]]), got {v:?}");
    let outer = v.as_sequence().ok_or_else(bad)?;
    outer
        .iter()
        .map(|combo| {
            combo.as_sequence().ok_or_else(bad)?.iter().map(|b| b.as_str().map(str::to_string).ok_or_else(bad)).collect()
        })
        .collect()
}

// ------------------------------------------------------------------ conversions
/// Robot-order `JointCommand` -> motor-order `LowCmdPod` (mode = 1 on mapped motors,
/// all other motor slots zero). `mode_machine` is filled by the writer thread.
pub fn command_to_pod(cmd: &JointCommand, motor_index: &[usize], mode_pr: u8, out: &mut LowCmdPod) {
    *out = LowCmdPod { mode_pr, ..LowCmdPod::default() };
    for (i, &m) in motor_index.iter().enumerate() {
        out.mode[m] = 1;
        out.q[m] = cmd.q[i] as f32;
        out.dq[m] = cmd.dq[i] as f32;
        out.kp[m] = cmd.kp[i] as f32;
        out.kd[m] = cmd.kd[i] as f32;
        out.tau[m] = cmd.tau_ff[i] as f32;
    }
}

/// Motor-order `LowStatePod` -> robot-order `RobotState` (reuses `out`'s buffers).
pub fn pod_to_state(pod: &LowStatePod, motor_index: &[usize], out: &mut RobotState) {
    let n = motor_index.len();
    let fill = |v: &mut Vec<f64>, src: &[f32]| {
        v.clear();
        v.extend(motor_index.iter().map(|&m| src[m] as f64));
    };
    fill(&mut out.q, &pod.q);
    fill(&mut out.dq, &pod.dq);
    fill(&mut out.tau, &pod.tau_est);
    let temp = out.motor_temperature.get_or_insert_with(|| Vec::with_capacity(n));
    temp.clear();
    temp.extend(motor_index.iter().map(|&m| pod.temperature[2 * m] as f64));
    let mode = out.motor_mode.get_or_insert_with(|| Vec::with_capacity(n));
    mode.clear();
    mode.extend(motor_index.iter().map(|&m| pod.motor_mode[m]));
    let err = out.motor_error.get_or_insert_with(|| Vec::with_capacity(n));
    err.clear();
    err.extend(motor_index.iter().map(|&m| pod.motorstate[m]));
    let vol = out.motor_voltage.get_or_insert_with(|| Vec::with_capacity(n));
    vol.clear();
    vol.extend(motor_index.iter().map(|&m| pod.vol[m] as f64));
    out.stamp_ns = pod.stamp_ns;
    let qq = pod.imu_quat;
    out.base_quat = [qq[0] as f64, qq[1] as f64, qq[2] as f64, qq[3] as f64];
    out.base_gyro = pod.imu_gyro.map(|x| x as f64);
    out.base_acc = pod.imu_acc.map(|x| x as f64);
    remote::decode_wireless_remote_into(&pod.wireless_remote, &mut out.remote);
    out.tick = pod.tick as u64;
    out.base_pos = None;
    out.base_lin_vel = None;
}

/// Battery report from a BMS sample: pack voltage = sum of the non-zero cell voltages
/// (mV). UNVERIFIED on hardware: check against the Unitree app before relying on it.
pub fn battery_from_pod(b: &BmsPod) -> BatteryState {
    let mv: u64 = b.cell_vol.iter().map(|&c| c as u64).sum();
    BatteryState { soc_pct: b.soc as f64, voltage_v: mv as f64 * 1e-3, stamp_ns: b.stamp_ns }
}

// ------------------------------------------------------------------ monitor
/// Passive `LowCmd_` listener (diagnostics / preflight / tests): counts every lowcmd
/// sample on the wire, from any publisher. Never publishes.
pub struct LowCmdMonitor {
    hal: cxx::UniquePtr<ffi::bridge::Hal>,
}

impl LowCmdMonitor {
    pub fn new(domain_id: i32, nic: &str, topic: &str) -> Result<Self> {
        let hal = open_hal(domain_id, nic).context("ChannelFactory init")?;
        hal.start_lowcmd_monitor(topic).map_err(|e| anyhow!("lowcmd monitor: {e}"))?;
        Ok(Self { hal })
    }

    pub fn seen(&self) -> u64 {
        self.hal.lowcmd_seen()
    }

    /// Latest sample and whether its CRC is valid (None before the first one).
    pub fn last(&self) -> Option<(LowCmdPod, bool)> {
        if self.seen() == 0 {
            return None;
        }
        let mut p = LowCmdPod::default();
        let ok = self.hal.last_lowcmd(&mut p);
        Some((p, ok))
    }
}

// ------------------------------------------------------------------ HAL
struct CmdSlot {
    pod: LowCmdPod,
    /// 0 = never commanded
    generation: u64,
    /// CLOCK_MONOTONIC arrival of the latest accepted command
    stamp_ns: i64,
    pure_damping: bool,
}

impl CmdSlot {
    fn info(&self) -> CmdInfo {
        CmdInfo { generation: self.generation, stamp_ns: self.stamp_ns, pure_damping: self.pure_damping }
    }
}

/// Command slot + latch state, guarded together: `write_command`, the writer thread
/// and `rearm` see one consistent picture.
struct Inner {
    slot: CmdSlot,
    core: WriterCore,
}

struct Shared {
    hal: cxx::UniquePtr<ffi::bridge::Hal>,
    cmd: Mutex<Inner>,
    running: AtomicBool,
    writes: AtomicU64,
    publish_failures: AtomicU64,
    overruns: AtomicU64,
    first_write_ns: AtomicU64,
    /// messages from the writer / rearm path, printed by a background thread (the
    /// writer never blocks on stderr); full queue -> dropped
    notes: std::sync::mpsc::SyncSender<String>,
}

/// Background printer for [`Shared::note`].
fn spawn_printer() -> std::sync::mpsc::SyncSender<String> {
    let (tx, rx) = std::sync::mpsc::sync_channel::<String>(64);
    let _ = std::thread::Builder::new().name("lowcmd-log".into()).spawn(move || {
        while let Ok(m) = rx.recv() {
            log::error!("{m}");
            eprintln!("{m}");
        }
    });
    tx
}

impl Shared {
    fn note(&self, m: String) {
        let _ = self.notes.try_send(m);
    }

    fn hal(&self) -> &ffi::bridge::Hal {
        self.hal.as_ref().expect("hal")
    }

    /// Never panics on poison: the writer must keep damping even if another thread died.
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.cmd.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// What the writer's cached `LowCmd_` currently holds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Filled {
    Nothing,
    Command(u64),
    /// damping pod of trip #n
    Damping(u64),
}

/// Unitree hg DDS HAL (`hal.kind: unitree_hg`).
pub struct UnitreeHg {
    spec: RobotSpec,
    cfg: HgConfig,
    motor_index: Vec<usize>,
    shared: Option<Arc<Shared>>,
    writer: Option<JoinHandle<()>>,
    pod: Box<LowStatePod>,
    state: Option<RobotState>,
    state_seq: u64,
    scratch: LowCmdPod,
    commanded: bool,
    rejected_commands: u64,
    /// shadow mode: number of commands received and the latest one
    shadow_commands: u64,
    shadow_last: Option<JointCommand>,
    bms: Box<BmsPod>,
    battery: Option<BatteryState>,
}

impl UnitreeHg {
    /// `hal` is the profile's `hal:` mapping (may be `Value::Null`).
    pub fn new(spec: RobotSpec, hal: &Value) -> Result<Self> {
        let cfg = HgConfig::from_values(&spec.transport, hal)?;
        Self::with_config(spec, cfg)
    }

    pub fn with_config(spec: RobotSpec, cfg: HgConfig) -> Result<Self> {
        let motor_index = spec.motor_index.clone();
        let mut seen = vec![false; cfg.num_motors];
        if spec.damping_kd.len() != motor_index.len() {
            bail!("{}: damping_kd has {} entries for {} joints", spec.name, spec.damping_kd.len(), motor_index.len());
        }
        for (i, &m) in motor_index.iter().enumerate() {
            if m >= cfg.num_motors {
                bail!("{}: joint {} maps to motor {m} >= num_motors {}", spec.name, spec.joint_names[i], cfg.num_motors);
            }
            if std::mem::replace(&mut seen[m], true) {
                bail!("{}: motor {m} mapped twice", spec.name);
            }
        }
        Ok(Self {
            spec,
            cfg,
            motor_index,
            shared: None,
            writer: None,
            pod: Box::default(),
            state: None,
            state_seq: 0,
            scratch: LowCmdPod::default(),
            commanded: false,
            rejected_commands: 0,
            shadow_commands: 0,
            shadow_last: None,
            bms: Box::default(),
            battery: None,
        })
    }

    pub fn config(&self) -> &HgConfig {
        &self.cfg
    }

    /// True when running in shadow mode (never publishes).
    pub fn is_shadow(&self) -> bool {
        self.cfg.shadow
    }

    /// Shadow mode: the latest command the controller *would* have sent.
    pub fn shadow_last(&self) -> Option<&JointCommand> {
        self.shadow_last.as_ref()
    }

    pub fn spec(&self) -> &RobotSpec {
        &self.spec
    }

    /// Number of lowcmd messages published so far.
    pub fn writes(&self) -> u64 {
        self.shared.as_ref().map_or(0, |s| s.writes.load(Ordering::Relaxed))
    }

    pub fn crc_errors(&self) -> u64 {
        self.shared.as_ref().map_or(0, |s| s.hal().crc_errors())
    }

    /// Seconds since the latest accepted LowState (None before the first one).
    pub fn state_age(&self) -> Option<f64> {
        let s = self.shared.as_ref()?;
        let t = s.hal().last_stamp_ns();
        (t > 0).then(|| (monotonic_now_ns() - t) as f64 * 1e-9)
    }

    /// Raw latest LowState (motor order), refreshed by `read_state()`.
    pub fn raw_state(&self) -> Option<&LowStatePod> {
        (self.state_seq > 0).then_some(&*self.pod)
    }

    /// Block until the first state arrives.
    pub fn wait_for_state(&mut self, timeout: Duration) -> Result<RobotState> {
        let t0 = Instant::now();
        loop {
            if let Some(s) = self.read_state() {
                return Ok(s);
            }
            if t0.elapsed() > timeout {
                bail!("no robot state within {:.1}s on {} ({})", timeout.as_secs_f64(), self.cfg.network_interface, self.cfg.lowstate_topic);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn release_motion_mode(hal: &ffi::bridge::Hal, timeout: f64) -> Result<()> {
        motion_mode::release(hal, timeout)
    }

    /// Best-effort SCHED_FIFO for the calling (writer) thread.
    fn set_fifo(priority: i32) {
        if priority <= 0 {
            return;
        }
        // SAFETY: plain FFI calls with a valid sched_param for the calling thread.
        let rc = unsafe {
            let lo = libc::sched_get_priority_min(libc::SCHED_FIFO);
            let hi = libc::sched_get_priority_max(libc::SCHED_FIFO);
            let param = libc::sched_param { sched_priority: priority.clamp(lo, hi) };
            libc::pthread_setschedparam(libc::pthread_self(), libc::SCHED_FIFO, &param)
        };
        if rc == 0 {
            eprintln!("[unitree_hg] lowcmd writer SCHED_FIFO priority {priority}");
        } else {
            eprintln!(
                "[unitree_hg] WARNING: lowcmd writer SCHED_FIFO {priority} not permitted ({}); normal scheduling",
                std::io::Error::from_raw_os_error(rc)
            );
        }
    }

    fn write_loop(sh: Arc<Shared>, hz: f64, rt_priority: i32) {
        Self::set_fifo(rt_priority);
        let period = Duration::from_secs_f64(1.0 / hz);
        let hal = sh.hal();
        let mut st: Box<LowStatePod> = Box::default();
        let mut local = LowCmdPod::default();
        let mut filled = Filled::Nothing;
        let mut filled_mm = -1i32;
        let mut next = Instant::now();
        while sh.running.load(Ordering::Acquire) {
            // latest lowstate (copied only when new): e-stop keys + measured q
            let have_state = hal.poll_state(&mut st) != 0;
            let keys = have_state.then(|| remote::remote_keys(&st.wireless_remote));
            let q = have_state.then_some(&st.q);
            let mm = hal.mode_machine();
            let now = monotonic_now_ns();
            let mut fresh = false;
            let (want, tripped) = {
                let mut g = sh.lock();
                let Inner { slot, core } = &mut *g;
                let a = core.step(now, slot.info(), keys, q);
                let want = match a.output {
                    Output::Silent => Filled::Nothing,
                    Output::Command => Filled::Command(slot.generation),
                    Output::Damping => Filled::Damping(core.trips()),
                };
                if mm >= 0 && want != Filled::Nothing && (want != filled || mm != filled_mm) {
                    local = if matches!(want, Filled::Damping(_)) { *core.damping_pod() } else { slot.pod };
                    fresh = true;
                }
                // formatted once per trip
                (want, a.tripped.map(|r| (core.describe(r), a.output)))
            };
            if let Some((why, out)) = tripped {
                let what = if out == Output::Silent {
                    "not commanded yet: staying silent, commands rejected until rearm()"
                } else {
                    "damping (kp=0, kd=damping_kd) until rearm()"
                };
                sh.note(format!("[unitree_hg] SAFETY LATCH: {why} -> {what}"));
            }
            if fresh {
                local.mode_machine = mm as u8;
                filled = want;
                filled_mm = mm;
                if let Err(e) = hal.fill_command(&local) {
                    log::error!("[unitree_hg] fill_command: {e}");
                    filled = Filled::Nothing;
                }
            }
            if mm >= 0 && want != Filled::Nothing && filled == want {
                if hal.publish() {
                    if sh.writes.fetch_add(1, Ordering::Relaxed) == 0 {
                        sh.first_write_ns.store(monotonic_now_ns() as u64, Ordering::Relaxed);
                    }
                } else {
                    sh.publish_failures.fetch_add(1, Ordering::Relaxed);
                }
            }
            next += period;
            let now = Instant::now();
            if next > now {
                std::thread::sleep(next - now);
            } else {
                sh.overruns.fetch_add(1, Ordering::Relaxed);
                next = now;
            }
        }
    }

    fn stop_writer(&mut self) {
        if let Some(sh) = &self.shared {
            sh.running.store(false, Ordering::Release);
        }
        if let Some(h) = self.writer.take() {
            let _ = h.join();
        }
    }
}

impl RobotInterface for UnitreeHg {
    fn feedback_origin(&self) -> hd_core::FeedbackOrigin {
        if self.cfg.shadow {
            hd_core::FeedbackOrigin::PhysicalShadow
        } else {
            hd_core::FeedbackOrigin::Physical
        }
    }
    fn start(&mut self) -> Result<()> {
        if self.shared.is_some() {
            return Ok(());
        }
        let c = &self.cfg;
        let core = WriterCore::new(&c.watchdog_config(), &self.motor_index, &self.spec.damping_kd, c.mode_pr)
            .map_err(|e| anyhow!("unitree_hg: {e}"))?;
        let hal = open_hal(c.domain_id, &c.network_interface)
            .with_context(|| format!("ChannelFactory init (domain {}, nic {})", c.domain_id, c.network_interface))?;
        if c.shadow {
            eprintln!(
                "[unitree_hg] SHADOW MODE on {}: subscribe {} only; no lowcmd publisher, \
                 no writer thread, MotionSwitcher untouched",
                c.network_interface, c.lowstate_topic
            );
        } else {
            if c.release_motion_mode {
                Self::release_motion_mode(hal.as_ref().unwrap(), c.motion_switcher_timeout)?;
            }
            hal.start_publisher(&c.lowcmd_topic).map_err(|e| anyhow!("lowcmd publisher: {e}"))?;
        }
        hal.start_subscriber(&c.lowstate_topic, c.check_crc).map_err(|e| anyhow!("lowstate subscriber: {e}"))?;
        if c.lowcmd_watch {
            hal.start_lowcmd_monitor(&c.lowcmd_topic).map_err(|e| anyhow!("lowcmd monitor: {e}"))?;
        }
        if !c.bms_topic.is_empty() {
            // optional diagnostics: a missing BMS must not keep the robot from starting
            if let Err(e) = hal.start_bms_subscriber(&c.bms_topic) {
                eprintln!("[unitree_hg] battery subscriber on {} failed: {e} (battery unknown)", c.bms_topic);
            }
        }
        let sh = Arc::new(Shared {
            hal,
            cmd: Mutex::new(Inner {
                slot: CmdSlot { pod: LowCmdPod::default(), generation: 0, stamp_ns: 0, pure_damping: true },
                core,
            }),
            running: AtomicBool::new(true),
            writes: AtomicU64::new(0),
            publish_failures: AtomicU64::new(0),
            overruns: AtomicU64::new(0),
            first_write_ns: AtomicU64::new(0),
            notes: spawn_printer(),
        });
        if !c.shadow {
            let hz = c.command_hz;
            let prio = c.writer_rt_priority;
            let w = sh.clone();
            self.writer = Some(
                std::thread::Builder::new()
                    .name("lowcmd".into())
                    .spawn(move || Self::write_loop(w, hz, prio))
                    .context("spawning lowcmd writer")?,
            );
        }
        self.shared = Some(sh);
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if self.shared.is_none() {
            return Ok(());
        }
        let st = self.read_state();
        if self.commanded && self.writer.is_some() {
            if let Some(st) = st {
                let damp = JointCommand::damping(&self.spec.damping_kd, Some(&st.q));
                self.write_command(&damp);
                std::thread::sleep(Duration::from_millis(500));
            }
        }
        self.stop_writer();
        if let Some(sh) = &self.shared {
            if !self.cfg.shadow {
                sh.hal().stop_publisher();
            }
        }
        Ok(())
    }

    fn read_state(&mut self) -> Option<RobotState> {
        let sh = self.shared.as_ref()?;
        let seq = sh.hal().poll_state(&mut self.pod);
        if seq == 0 {
            return None;
        }
        let bms_seq = sh.hal().poll_bms(&mut self.bms);
        if bms_seq != 0 && self.battery.is_none_or(|b| b.stamp_ns != self.bms.stamp_ns) {
            self.battery = Some(battery_from_pod(&self.bms));
        }
        if seq != self.state_seq || self.state.is_none() {
            let st = self.state.get_or_insert_with(RobotState::default);
            pod_to_state(&self.pod, &self.motor_index, st);
            self.state_seq = seq;
            if self.cfg.tick_freeze_check {
                // a sample repeating the last tick carries no new information: the
                // stamp is the arrival of the first sample with this tick, so a frozen
                // board ages out like a missing lowstate (tracked per sample in the shim)
                st.stamp_ns = self.pod.tick_stamp_ns;
            }
        }
        if let Some(st) = self.state.as_mut() {
            st.battery = self.battery;
        }
        self.state.clone()
    }

    fn write_command(&mut self, cmd: &JointCommand) {
        let n = self.motor_index.len();
        let sizes = [cmd.q.len(), cmd.dq.len(), cmd.kp.len(), cmd.kd.len(), cmd.tau_ff.len()];
        if sizes.iter().any(|&s| s != n) || !cmd.is_finite() {
            self.rejected_commands += 1;
            log::error!("[unitree_hg] rejected command (sizes {sizes:?}, expected {n}, finite {})", cmd.is_finite());
            return;
        }
        if self.cfg.shadow {
            // never reaches DDS: there is no publisher and no writer thread
            self.shadow_commands += 1;
            match &mut self.shadow_last {
                Some(last) => last.clone_from(cmd),
                None => self.shadow_last = Some(cmd.clone()),
            }
            return;
        }
        let Some(sh) = &self.shared else {
            log::warn!("[unitree_hg] write_command before start() ignored");
            return;
        };
        command_to_pod(cmd, &self.motor_index, self.cfg.mode_pr, &mut self.scratch);
        let pure_damping = watchdog::is_pure_damping(&self.scratch);
        let now = monotonic_now_ns();
        let mut g = sh.lock();
        if !g.core.accept_command() {
            // latched: the writer keeps damping until rearm()
            return;
        }
        g.slot.pod = self.scratch;
        g.slot.generation += 1;
        g.slot.stamp_ns = now;
        g.slot.pure_damping = pure_damping;
        self.commanded = true;
    }

    fn foreign_command_samples(&self) -> u64 {
        match &self.shared {
            Some(sh) if self.cfg.lowcmd_watch => sh.hal().lowcmd_foreign(),
            _ => 0,
        }
    }

    fn safety_latch(&self) -> Option<String> {
        if self.cfg.shadow {
            return None;
        }
        let g = self.shared.as_ref()?.lock();
        g.core.latch().map(|r| g.core.describe(r))
    }

    fn rearm(&mut self) -> std::result::Result<(), String> {
        if self.cfg.shadow {
            return Ok(());
        }
        let Some(sh) = &self.shared else { return Ok(()) };
        let keys = (sh.hal().poll_state(&mut self.pod) != 0).then(|| remote::remote_keys(&self.pod.wireless_remote));
        let mut g = sh.lock();
        let was = g.core.latch().map(|r| g.core.describe(r));
        g.core.rearm(monotonic_now_ns(), keys)?;
        drop(g);
        if let Some(why) = was {
            sh.note(format!("[unitree_hg] safety latch cleared by rearm() (was: {why})"));
        }
        Ok(())
    }

    fn stats(&self) -> BTreeMap<String, f64> {
        let mut m = BTreeMap::new();
        let Some(sh) = &self.shared else { return m };
        let hal = sh.hal();
        let writes = sh.writes.load(Ordering::Relaxed);
        m.insert("writes".into(), writes as f64);
        m.insert("crc_errors".into(), hal.crc_errors() as f64);
        m.insert("state_age".into(), self.state_age().unwrap_or(-1.0));
        m.insert("states_received".into(), hal.received() as f64);
        m.insert("publish_failures".into(), sh.publish_failures.load(Ordering::Relaxed) as f64);
        m.insert("write_overruns".into(), sh.overruns.load(Ordering::Relaxed) as f64);
        m.insert("rejected_commands".into(), self.rejected_commands as f64);
        m.insert("shadow".into(), if self.cfg.shadow { 1.0 } else { 0.0 });
        m.insert("shadow_commands".into(), self.shadow_commands as f64);
        if self.cfg.lowcmd_watch {
            m.insert("lowcmd_seen".into(), hal.lowcmd_seen() as f64);
            m.insert("lowcmd_foreign".into(), hal.lowcmd_foreign() as f64);
        }
        if let Some(b) = &self.battery {
            m.insert("battery_soc".into(), b.soc_pct);
            m.insert("battery_voltage".into(), b.voltage_v);
            m.insert("battery_age_s".into(), (monotonic_now_ns() - b.stamp_ns) as f64 * 1e-9);
            m.insert("bms_bmsvoltage0".into(), self.bms.bmsvoltage[0] as f64);
        }
        {
            let g = sh.lock();
            m.insert("watchdog_trips".into(), g.core.watchdog_trips() as f64);
            m.insert("estop_trips".into(), g.core.estop_trips() as f64);
            m.insert("latched".into(), if g.core.is_latched() { 1.0 } else { 0.0 });
            m.insert("latched_commands_dropped".into(), g.core.dropped_commands() as f64);
            let age = if g.slot.generation == 0 { -1.0 } else { (monotonic_now_ns() - g.slot.stamp_ns) as f64 * 1e-6 };
            m.insert("command_age_ms".into(), age);
        }
        let t0 = sh.first_write_ns.load(Ordering::Relaxed) as i64;
        if writes > 1 && t0 > 0 {
            let dt = (monotonic_now_ns() - t0) as f64 * 1e-9;
            if dt > 0.0 {
                m.insert("write_hz".into(), (writes - 1) as f64 / dt);
            }
        }
        m
    }
}

impl Drop for UnitreeHg {
    fn drop(&mut self) {
        if self.writer.is_some() {
            let _ = self.stop();
        }
        self.stop_writer();
    }
}

#[cfg(test)]
mod tests;
