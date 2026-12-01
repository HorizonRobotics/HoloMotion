//! `holodeploy-voice`: speaks status on the G1 loudspeaker for the other holodeploy processes
//! (docs/rust.md "Voice announcements"). With `holodeploy-guard` the only process on the
//! robot DDS; it never touches lowstate / lowcmd and drives no motor. Requests arrive as
//! local UDP datagrams (`hd_hal_unitree::voice`); a missing or hung voice service only
//! affects this process.

use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use hd_core::config::ValueExt;
use hd_core::RobotSpec;
use hd_hal_unitree::voice::{self, Voice, VoiceConfig};
use hd_hal_unitree::HgConfig;
use serde_yaml::Value;

#[derive(Parser)]
#[command(name = "holodeploy-voice", version, about = "holodeploy voice announcements (G1 loudspeaker)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// serve the profile's `announce:` endpoint on the robot NIC's voice service
    Run {
        /// profile yaml (reads hal.network_interface / domain_id and announce:)
        profile: String,
        /// override a key: --set a.b.c=value (value parsed as YAML); repeatable
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
    },
    /// speak once and exit (listening tests: `--speaker 0`, `--speaker 1`, ...); no UDP server
    Say {
        profile: String,
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        /// text to speak (default: the phrase of --key)
        #[arg(long)]
        text: Option<String>,
        /// announce key mapped through the profile's phrases
        #[arg(long, default_value = "HOLD")]
        key: String,
        /// override announce.speaker_id
        #[arg(long)]
        speaker: Option<i32>,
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
    let r = match Cli::parse().cmd {
        Cmd::Run { profile, set } => run(&profile, &set),
        Cmd::Say { profile, set, text, key, speaker } => say(&profile, &set, text, key, speaker),
    };
    let code = match r {
        Ok(c) => c,
        Err(e) => {
            eprintln!("holodeploy-voice: error: {e:#}");
            1
        }
    };
    fast_exit(code)
}

/// Exit without running C++ static destructors (same reason as holodeploy-guard: tearing
/// down the process-wide ChannelFactory while its threads still deliver can abort).
fn fast_exit(code: u8) -> ExitCode {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: _exit terminates the process immediately; no Rust state is used afterwards.
    unsafe { libc::_exit(code as i32) }
}

fn run(profile: &str, set: &[String]) -> Result<u8> {
    let cfg = hd_core::config::load_profile(profile, set)?;
    let announce = cfg.at("announce").cloned().unwrap_or(Value::Null);
    if !announce.bool_or("enabled", false) {
        println!("[voice] announce.enabled is false in {profile}: nothing to do");
        return Ok(0);
    }
    let kind = hal_kind(&cfg);
    if kind != "unitree_hg" {
        println!("[voice] hal.kind={kind}: no G1 voice service (needs unitree_hg): nothing to do");
        return Ok(0);
    }
    let vc = VoiceConfig::from_value(&announce).context("announce")?;
    let robot = RobotSpec::from_value(cfg.at("robot").context("profile has no robot")?)?;
    let hc = HgConfig::from_values(&robot.transport, cfg.at("hal").unwrap_or(&Value::Null))?;
    let socket = voice::bind(&vc.endpoint)?;
    let mut v = Voice::g1(&vc, hc.domain_id, &hc.network_interface)?;
    println!(
        "[voice] udp {} -> G1 voice service on {} (domain {}), speaker {}",
        socket.local_addr()?,
        hc.network_interface,
        hc.domain_id,
        vc.speaker_id
    );
    install_signals();
    let stop = Arc::new(AtomicBool::new(false));
    let st = stop.clone();
    std::thread::Builder::new().name("voice-signals".into()).spawn(move || loop {
        if SIGNALS.load(Ordering::SeqCst) > 0 {
            st.store(true, Ordering::Release);
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    })?;
    voice::serve(&socket, &mut v, &stop)?;
    v.close();
    println!("[voice] stopped");
    Ok(0)
}

fn say(profile: &str, set: &[String], text: Option<String>, key: String, speaker: Option<i32>) -> Result<u8> {
    let cfg = hd_core::config::load_profile(profile, set)?;
    let mut vc = VoiceConfig::from_value(cfg.at("announce").unwrap_or(&Value::Null)).context("announce")?;
    if let Some(s) = speaker {
        vc.speaker_id = s;
    }
    let robot = RobotSpec::from_value(cfg.at("robot").context("profile has no robot")?)?;
    let hc = HgConfig::from_values(&robot.transport, cfg.at("hal").unwrap_or(&Value::Null))?;
    let req = match text {
        Some(t) => voice::Request::Text(t),
        None => voice::Request::Key(key),
    };
    println!("[voice] say {req:?} speaker {} on {} (domain {})", vc.speaker_id, hc.network_interface, hc.domain_id);
    let mut v = Voice::g1(&vc, hc.domain_id, &hc.network_interface)?;
    // DDS discovery of the voice service before the first request
    std::thread::sleep(Duration::from_millis(1500));
    if let Err(why) = v.submit(&req) {
        bail!("not queued: {why}");
    }
    v.close();
    Ok(0)
}

/// `hal.kind` (else `robot.transport.kind`), as `hd_guard::profile::hal_kind` without
/// depending on the guard crate.
fn hal_kind(cfg: &Value) -> String {
    cfg.at("hal.kind")
        .and_then(Value::as_str)
        .or_else(|| cfg.at("robot.transport.kind").and_then(Value::as_str))
        .unwrap_or("mujoco")
        .to_string()
}
