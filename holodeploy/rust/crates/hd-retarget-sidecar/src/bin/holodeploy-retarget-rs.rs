//! `holodeploy-retarget-rs`: run the HoloRetarget sidecar (Rust IK).
//!
//!     holodeploy-retarget-rs --config configs/retarget/holoretarget.yaml
//!     holodeploy-retarget-rs --warmup-only          # build + self-check, print timing, exit
//!     holodeploy-retarget-rs --status-file /tmp/holodeploy/retarget.status.json
//!
//! Same flags, config, status file and exit codes as the Python `holodeploy-retarget`:
//! 0 clean stop (SIGTERM / SIGINT / --duration), 3 fatal init error (status "error":
//! bad config, IK build / warm-up failure, ZMQ port in use), 1 unexpected crash.
//! `--holoretarget-root` / `--warp-cache-dir` are accepted and ignored (Python backend).
//!
//!     holodeploy-retarget-rs --replay in.npz --replay-out out.npz   # offline, no sockets
//!
//! replays `body_poses` [N, 24, 7] frame by frame (`hd_retarget_sidecar::replay`; used by
//! `scripts/retarget_ab.py replay`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use hd_retarget::Retargeter;
use hd_retarget_sidecar::status::{default_status_path, StatusFile};
use hd_retarget_sidecar::util::{log, stdout_log};
use hd_retarget_sidecar::{
    synth, FakeRetargeter, Ik, RetargetCore, Sidecar, SidecarConfig, EXIT_INIT,
};
use serde_json::{json, Value};

#[derive(Parser, Debug)]
#[command(
    name = "holodeploy-retarget-rs",
    about = "HoloRetarget sidecar (Rust IK): body_poses -> reference_qpos at 50 Hz"
)]
struct Args {
    /// Sidecar config (default: <repo>/configs/retarget/holoretarget.yaml when present)
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    skeleton_endpoint: Option<String>,
    #[arg(long)]
    reference_endpoint: Option<String>,
    #[arg(long)]
    rate_hz: Option<f64>,
    #[arg(long)]
    stale_timeout_s: Option<f64>,
    /// Python backend only (ignored)
    #[arg(long)]
    holoretarget_root: Option<String>,
    /// Python backend only (ignored)
    #[arg(long)]
    warp_cache_dir: Option<String>,
    /// Exit after N seconds
    #[arg(long)]
    duration: Option<f64>,
    /// Build the retargeter, run the warm-up self-check, print timing, exit
    #[arg(long)]
    warmup_only: bool,
    /// Write counters / latency / CPU / startup timing on exit
    #[arg(long)]
    stats_json: Option<PathBuf>,
    /// IK-free fake retargeter (tests)
    #[arg(long)]
    fake_backend: bool,
    #[arg(long, hide = true, default_value_t = 0.0)]
    fake_warmup_s: f64,
    /// Offline: retarget `body_poses` [N,24,7] (+ optional `reset` [N]) from this npz ...
    #[arg(long, requires = "replay_out")]
    replay: Option<PathBuf>,
    /// ... and write `qpos` [N,36], `retarget_us`, `accepted` here
    #[arg(long, requires = "replay")]
    replay_out: Option<PathBuf>,
    /// Status JSON (default $XDG_RUNTIME_DIR/holodeploy/retarget.status.json, else
    /// /tmp/holodeploy-<uid>/...; '' = none)
    #[arg(long)]
    status_file: Option<String>,
}

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

fn install_signals() {
    // SAFETY: the handler only touches an atomic; sigaction is zero-initialized.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_signal as *const () as libc::sighandler_t;
        sa.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
    }
}

fn write_json(path: &PathBuf, v: &Value) {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Err(e) = std::fs::write(path, serde_json::to_string_pretty(v).unwrap_or_default()) {
        log(&format!("[retarget] cannot write {}: {e}", path.display()));
    }
}

fn load_config(args: &Args) -> Result<SidecarConfig> {
    let path = args.config.clone().or_else(|| {
        let p = hd_core::config::repo_root().join("configs/retarget/holoretarget.yaml");
        p.is_file().then_some(p)
    });
    let mut cfg = match &path {
        Some(p) => SidecarConfig::load(p)?,
        None => SidecarConfig::default(),
    };
    if let Some(e) = &args.skeleton_endpoint {
        cfg.skeleton.endpoint = e.clone();
    }
    if let Some(e) = &args.reference_endpoint {
        cfg.reference.endpoint = e.clone();
    }
    if let Some(v) = args.rate_hz {
        cfg.rate_hz = v;
    }
    if let Some(v) = args.stale_timeout_s {
        cfg.stale_timeout_s = v;
    }
    cfg.validate()?;
    Ok(cfg)
}

/// Warm-up self-check on the synthetic standing pose (then reset).
fn warmup<R: Ik>(r: &mut R, n: u32, startup: &mut Value) -> Result<()> {
    let body = synth::standing_pose(std::f64::consts::PI);
    let t0 = Instant::now();
    let mut ms = Vec::new();
    let mut q = Vec::new();
    for _ in 0..n.max(1) {
        let t = Instant::now();
        q = r.retarget(&body)?;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    anyhow::ensure!(q.iter().all(|v| v.is_finite()), "warm-up produced NaN/Inf");
    r.reset()?;
    let s = t0.elapsed().as_secs_f64();
    startup["warmup_s"] = json!(s);
    startup["warmup_calls"] = json!(ms.len());
    startup["first_call_ms"] = json!(ms[0]);
    startup["warmup_last_ms"] = json!(ms[ms.len().saturating_sub(5)..]);
    log(&format!(
        "[retarget] warm-up {} calls {:.3}s (first {:.3} ms, last {:.3} ms)",
        ms.len(),
        s,
        ms[0],
        ms[ms.len() - 1]
    ));
    Ok(())
}

fn serve<R: Ik>(
    args: &Args,
    cfg: SidecarConfig,
    mut retargeter: R,
    limits: Option<(Vec<f64>, Vec<f64>)>,
    mut status: StatusFile,
    mut startup: Value,
    t_start: Instant,
) -> i32 {
    if !args.fake_backend {
        status.write("warming", json!({"detail": "warm-up solves"}));
        if let Err(e) = warmup(&mut retargeter, cfg.warmup_iterations, &mut startup) {
            return fatal(&mut status, &format!("warm-up failed: {e:#}"));
        }
    }
    if STOP.load(Ordering::SeqCst) {
        log("[retarget] interrupted while starting");
        status.write("stopped", json!({"detail": "interrupted during warm-up"}));
        return 0;
    }
    let total_s = t_start.elapsed().as_secs_f64();
    startup["total_s"] = json!(total_s);
    if args.warmup_only {
        log(&format!("[retarget] warm-up done in {total_s:.3}s"));
        if let Some(p) = &args.stats_json {
            write_json(p, &json!({"startup": startup}));
        }
        status.write(
            "stopped",
            json!({"detail": "warmup-only", "startup": startup}),
        );
        return 0;
    }
    let core = RetargetCore::new(cfg, retargeter, limits, stdout_log());
    let mut sidecar = match Sidecar::new(core, &STOP, stdout_log()) {
        Ok(s) => s,
        Err(e) => return fatal(&mut status, &format!("cannot open the ZMQ sockets: {e:#}")),
    };
    sidecar.set_status(Some(status), json!({"startup_s": total_s}));
    let mut summary = sidecar.run(args.duration);
    summary["startup"] = startup;
    log(&format!(
        "[retarget] exit: {} ik_ms={} cpu={:.1}%",
        summary["counters"],
        summary["retarget_ms"],
        summary["cpu_percent"].as_f64().unwrap_or(0.0)
    ));
    sidecar.write_status(Some("stopped"));
    if let Some(p) = &args.stats_json {
        write_json(p, &summary);
    }
    0
}

fn fatal(status: &mut StatusFile, msg: &str) -> i32 {
    log(&format!("[retarget] FATAL: {msg}"));
    status.write("error", json!({"detail": msg}));
    EXIT_INIT
}

fn run(args: Args) -> i32 {
    let path = match args.status_file.as_deref() {
        None => Some(default_status_path()),
        Some("") => None,
        Some(p) => Some(PathBuf::from(p)),
    };
    let mut status = StatusFile::new(path);
    log(&format!(
        "[retarget] pid {} status file {}",
        std::process::id(),
        status
            .path
            .as_ref()
            .map_or("none".into(), |p| p.display().to_string())
    ));
    install_signals();
    status.write("warming", json!({"detail": "config"}));
    let cfg = match load_config(&args) {
        Ok(c) => c,
        Err(e) => return fatal(&mut status, &format!("config: {e:#}")),
    };
    if args.holoretarget_root.is_some() || args.warp_cache_dir.is_some() {
        log("[retarget] --holoretarget-root / --warp-cache-dir only apply to the Python backend (ignored)");
    }
    let t_start = Instant::now();
    let mut startup = json!({"backend": "rust"});
    if args.fake_backend {
        status.write("warming", json!({"detail": "fake backend"}));
        std::thread::sleep(std::time::Duration::from_secs_f64(
            args.fake_warmup_s.max(0.0),
        ));
        return serve(
            &args,
            cfg,
            FakeRetargeter::default(),
            None,
            status,
            startup,
            t_start,
        );
    }
    status.write("warming", json!({"detail": "building the retargeter"}));
    let r = match Retargeter::new(&cfg.holoretarget) {
        Ok(r) => r,
        Err(e) => return fatal(&mut status, &format!("retargeter init failed: {e:#}")),
    };
    startup["init_s"] = json!(t_start.elapsed().as_secs_f64());
    startup["assets"] = json!(if cfg.holoretarget.asset_root.is_empty() {
        "embedded"
    } else {
        &cfg.holoretarget.asset_root
    });
    let (lo, hi) = r.dof_limits();
    let limits = Some((lo.to_vec(), hi.to_vec()));
    log(&format!(
        "[retarget] rust retargeter ready ({} residuals, assets {})",
        r.residual_count(),
        startup["assets"]
    ));
    serve(&args, cfg, r, limits, status, startup, t_start)
}

fn replay(args: &Args) -> i32 {
    use hd_retarget_sidecar::replay;
    let (inp, outp) = (
        args.replay.as_ref().expect("checked"),
        args.replay_out.as_ref().expect("checked"),
    );
    let result = (|| -> Result<(usize, f64)> {
        let cfg = load_config(args)?;
        let mut r = Retargeter::new(&cfg.holoretarget)?;
        let input = replay::read_input(inp)?;
        let out = replay::run(&mut r, &input);
        replay::write_output(outp, &out)?;
        let mut us = out.retarget_us.clone();
        us.sort_by(|a, b| a.total_cmp(b));
        Ok((us.len(), us.get(us.len() / 2).copied().unwrap_or(0.0)))
    })();
    match result {
        Ok((n, p50)) => {
            log(&format!(
                "[retarget] replayed {n} frames -> {} (p50 {p50:.1} us)",
                outp.display()
            ));
            0
        }
        Err(e) => {
            log(&format!("[retarget] replay failed: {e:#}"));
            EXIT_INIT
        }
    }
}

fn main() {
    let args = Args::parse();
    if args.replay.is_some() {
        std::process::exit(replay(&args));
    }
    let code = std::panic::catch_unwind(move || run(args)).unwrap_or(1);
    std::process::exit(code);
}
