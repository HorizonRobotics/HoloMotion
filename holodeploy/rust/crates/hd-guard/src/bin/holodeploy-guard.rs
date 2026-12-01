//! `holodeploy-guard`: the safety guard process. Owns the robot transport (lowstate /
//! lowcmd), the robot FSM and every model-independent safety check; the policy
//! process (`holodeploy-rs run` with `guard.mode: process`) connects to it over a unix
//! socket. Start the guard FIRST, then the policy. See docs/controller/deployment_g1_backpack.md.

use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use hd_core::config::ValueExt;
use hd_core::{RobotInterface, RobotSpec};
use hd_guard::{profile, GuardCore, GuardServer, NullHal};
use serde_yaml::Value;

#[derive(Parser)]
#[command(name = "holodeploy-guard", version, about = "holodeploy safety guard (lowcmd owner)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// run the guard for a profile
    Run {
        /// profile yaml
        profile: String,
        /// override a key: --set a.b.c=value (value parsed as YAML); repeatable
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        /// required for profiles that drive a real robot
        #[arg(long)]
        confirm_real: bool,
        /// stop after S seconds
        #[arg(long)]
        duration: Option<f64>,
    },
    /// Release the built-in controller and verify the bus is free; never publishes LowCmd.
    /// May remove active motor support: requires the same real-start authorization as run.
    PrepareControl {
        profile: String,
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        #[arg(long)]
        confirm_real: bool,
    },
    /// print the guard socket path of a profile
    Socket {
        profile: String,
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
    },
}

static SIGNALS: AtomicUsize = AtomicUsize::new(0);

extern "C" fn on_signal(_sig: libc::c_int) {
    SIGNALS.fetch_add(1, Ordering::SeqCst);
}

fn install_signals() {
    // SAFETY: `on_signal` only touches an atomic; sigaction struct is zero-initialized.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_signal as *const () as libc::sighandler_t;
        sa.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let r = match cli.cmd {
        Cmd::Run { profile, set, confirm_real, duration } => run(&profile, &set, confirm_real, duration),
        Cmd::PrepareControl { profile, set, confirm_real } => prepare_control(&profile, &set, confirm_real),
        Cmd::Socket { profile, set } => hd_core::config::load_profile(&profile, &set).map(|cfg| {
            println!("{}", profile::socket_path(&cfg).display());
            0
        }),
    };
    let code = match r {
        Ok(c) => c,
        Err(e) => {
            eprintln!("holodeploy-guard: error: {e:#}");
            1
        }
    };
    fast_exit(code)
}

/// Exit without running C++ static destructors. Everything that matters (damping,
/// recorder flush, HAL stop) is done by now; tearing down the process-wide Unitree
/// ChannelFactory / CycloneDDS participant while its receive threads still deliver
/// callbacks can abort (`EntityDelegate::prevent_callbacks`) or corrupt the heap.
fn fast_exit(code: u8) -> ExitCode {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: _exit terminates the process immediately; no Rust state is used afterwards.
    unsafe { libc::_exit(code as i32) }
}

fn build_hal(robot: &RobotSpec, cfg: &Value) -> Result<Box<dyn RobotInterface>> {
    let hal_cfg = cfg.at("hal").cloned().unwrap_or(Value::Null);
    match profile::hal_kind(cfg).as_str() {
        "null" => {
            if hal_cfg.bool_or("lockstep", false) {
                bail!("holodeploy-guard runs in real time; hal.lockstep must be false");
            }
            Ok(Box::new(NullHal::new(robot)))
        }
        "unitree_hg" => unitree_hal(robot, &hal_cfg),
        k => bail!("holodeploy-guard: unsupported hal.kind '{k}' (unitree_hg, null); MuJoCo runs single-process via hd-py"),
    }
}

#[cfg(feature = "unitree")]
fn unitree_hal(robot: &RobotSpec, hal_cfg: &Value) -> Result<Box<dyn RobotInterface>> {
    Ok(Box::new(hd_hal_unitree::UnitreeHg::new(robot.clone(), hal_cfg)?))
}

#[cfg(not(feature = "unitree"))]
fn unitree_hal(_robot: &RobotSpec, _hal_cfg: &Value) -> Result<Box<dyn RobotInterface>> {
    bail!("holodeploy-guard was built without the `unitree` feature")
}

/// Before creating a lowcmd publisher: nobody else may be commanding the robot.
#[cfg(feature = "unitree")]
fn check_bus_is_free(cfg: &Value, robot: &RobotSpec) -> Result<()> {
    let hal_cfg = cfg.at("hal").cloned().unwrap_or(Value::Null);
    let hc = hd_hal_unitree::HgConfig::from_values(&robot.transport, &hal_cfg)?;
    let mon = hd_hal_unitree::LowCmdMonitor::new(hc.domain_id, &hc.network_interface, &hc.lowcmd_topic)?;
    std::thread::sleep(Duration::from_millis(1500));
    let seen = mon.seen();
    if seen > 0 {
        bail!(
            "{seen} lowcmd messages from another publisher on {} within 1.5 s: someone else is \
             commanding the robot. Stop it first (exactly one lowcmd publisher).",
            hc.network_interface
        );
    }
    eprintln!("[guard] lowcmd bus on {} is free (0 foreign messages in 1.5 s)", hc.network_interface);
    Ok(())
}

#[cfg(not(feature = "unitree"))]
fn check_bus_is_free(_cfg: &Value, _robot: &RobotSpec) -> Result<()> {
    Ok(())
}

#[cfg(feature = "unitree")]
fn release_builtin_mode(cfg: &Value, robot: &RobotSpec) -> Result<()> {
    let hal_cfg = cfg.at("hal").cloned().unwrap_or(Value::Null);
    let hc = hd_hal_unitree::HgConfig::from_values(&robot.transport, &hal_cfg)?;
    hd_hal_unitree::prepare_motion_mode(&hc)
}

#[cfg(not(feature = "unitree"))]
fn release_builtin_mode(_cfg: &Value, _robot: &RobotSpec) -> Result<()> {
    bail!("holodeploy-guard was built without the `unitree` feature")
}

/// Shared by the authorized runtime preparation and direct guard starts.
fn prepare_transport(cfg: &Value, robot: &RobotSpec) -> Result<()> {
    if profile::hal_kind(cfg) != "unitree_hg" {
        return Ok(());
    }
    let conflicts = hd_guard::proc_scan::conflicting_processes();
    if !conflicts.is_empty() {
        bail!(
            "conflicting controller processes on this host: {}",
            conflicts.join("; ")
        );
    }
    if !profile::is_shadow(cfg) {
        release_builtin_mode(cfg, robot)?;
        check_bus_is_free(cfg, robot)?;
    }
    Ok(())
}

fn prepare_control(path: &str, set: &[String], confirm_real: bool) -> Result<u8> {
    let cfg = hd_core::config::load_profile(path, set)?;
    if profile::is_actuating(&cfg) && !confirm_real {
        eprintln!("Refusing to release the real robot's built-in controller: --confirm-real is required; secure the robot and e-stop first.");
        return Ok(2);
    }
    let robot = RobotSpec::from_value(cfg.at("robot").context("profile has no robot")?)?;
    prepare_transport(&cfg, &robot)?;
    println!("[guard] control preparation complete; no LowCmd publisher or writer created");
    Ok(0)
}

fn run(path: &str, set: &[String], confirm_real: bool, duration: Option<f64>) -> Result<u8> {
    let cfg = hd_core::config::load_profile(path, set)?;
    let robot = RobotSpec::from_value(cfg.at("robot").context("profile has no robot")?)?;
    let shadow = profile::is_shadow(&cfg);
    let actuating = profile::is_actuating(&cfg);
    if shadow {
        eprintln!("[guard] SHADOW MODE: lowstate only; no lowcmd publisher, MotionSwitcher untouched");
    }
    if actuating && !confirm_real {
        println!(
            "Refusing to run: this profile drives a REAL robot. Re-run with --confirm-real after \
             checking the gantry, the e-stop and `holodeploy-rs preflight`."
        );
        return Ok(2);
    }
    let kind = profile::hal_kind(&cfg);
    prepare_transport(&cfg, &robot)?;
    let hal = build_hal(&robot, &cfg)?;
    let gcfg = profile::guard_config(&cfg);
    let scfg = profile::server_config(&cfg)?;
    let core = GuardCore::new(robot.clone(), hal, robot.stand_q.clone(), gcfg.clone())?;
    let mut server = GuardServer::new(core, gcfg, scfg.clone())?;
    println!(
        "[guard] robot={} hal={kind}{} control_hz={} socket={} event_log={}",
        robot.name,
        if shadow { " (shadow)" } else { "" },
        scfg.control_hz,
        scfg.socket.display(),
        scfg.event_log.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "none".into())
    );
    println!("[guard] waiting for the policy (holodeploy-rs run <profile>) ...");
    install_signals();
    let stop = server.stop_flag();
    std::thread::Builder::new().name("guard-signals".into()).spawn(move || {
        let mut seen = 0;
        loop {
            let n = SIGNALS.load(Ordering::SeqCst);
            if n > seen {
                seen = n;
                if n == 1 {
                    eprintln!("\n[guard] interrupt: damping and stopping ...");
                }
                stop.store(true, Ordering::Release);
                if n >= 3 {
                    eprintln!("[guard] third interrupt: exiting immediately");
                    std::process::exit(130);
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    })?;
    server.run(duration)?;
    let s = &server.stats;
    println!(
        "[guard] done: ticks={} overruns={} sessions={} latches={} cmds accepted={} rejected={} | ipc cmd latency p99={:.0}us max={:.0}us | rtt p99={:.0}us max={:.0}us",
        s.ticks,
        s.overruns,
        s.sessions,
        server.core().latch_count(),
        s.commands_accepted,
        s.commands_rejected,
        s.cmd_latency.summary().p99_us,
        s.cmd_latency.summary().max_us,
        s.rtt.summary().p99_us,
        s.rtt.summary().max_us,
    );
    Ok(0)
}
