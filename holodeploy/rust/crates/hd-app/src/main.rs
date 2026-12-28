//! `holodeploy-rs`: Rust port of the `holodeploy` command line (`python/holodeploy/cli.py`).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use hd_app::signals::SignalWatcher;
use hd_core::config::ValueExt;
use hd_core::{CommandFrame, Controller, RobotSpec, RobotState, RuntimeHandle};
use serde_yaml::Value;

#[derive(Parser)]
#[command(name = "holodeploy-rs", version, about = "holodeploy (Rust runtime)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args)]
struct ProfileArgs {
    /// profile yaml (e.g. configs/profiles/dds_sim_holomotion_operator.yaml)
    profile: String,
    /// override a key: --set a.b.c=value (value parsed as YAML); repeatable
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
}

#[derive(Subcommand)]
enum Cmd {
    /// run a profile
    Run {
        #[command(flatten)]
        p: ProfileArgs,
        /// stop after S seconds (lockstep HALs: simulated seconds)
        #[arg(long)]
        duration: Option<f64>,
        /// required for profiles that drive a real robot
        #[arg(long)]
        confirm_real: bool,
    },
    /// print the resolved profile
    Config {
        #[command(flatten)]
        p: ProfileArgs,
    },
    /// one machine-readable line describing a profile (for ops scripts):
    /// `hal=.. nic=.. real=.. shadow=.. actuating=.. guard_mode=.. http_port=.. announce=..`
    ProfileInfo {
        #[command(flatten)]
        p: ProfileArgs,
    },
    /// resolve deployment composition without creating devices or loading models
    Plan {
        #[command(flatten)]
        p: ProfileArgs,
        #[arg(long, default_value = "json", value_parser = ["json", "shell"])]
        format: String,
    },
    /// validate profile composition without creating devices or loading models
    Validate {
        #[command(flatten)]
        p: ProfileArgs,
    },
    /// non-actuating checks
    Preflight {
        #[command(flatten)]
        p: ProfileArgs,
        /// skip the DDS lowstate check
        #[arg(long)]
        skip_dds: bool,
    },
    /// passive lowcmd watcher (never publishes): counts LowCmd_ samples from ANY
    /// publisher on the profile's network / topic, prints once per second. Independent
    /// check that a shadow run puts nothing on the wire. Exit 0 = none seen, 2 = some.
    WatchLowcmd {
        #[command(flatten)]
        p: ProfileArgs,
        /// stop after S seconds
        #[arg(long, default_value_t = 600.0)]
        seconds: f64,
    },
    /// validate controller models, print hashes/latency
    ModelCheck {
        /// controller yaml or profile yaml
        config: String,
        #[arg(long, default_value = "robots/unitree_g1_backpack.yaml")]
        robot: String,
        #[arg(long)]
        print_sha: bool,
    },
    /// exercise joystick walking and replay with no HAL or robot transport
    #[cfg(feature = "holomotion")]
    WalkCheck {
        #[command(flatten)]
        p: ProfileArgs,
    },
    /// list recorded episodes
    Episodes {
        #[arg(default_value = "~/holodeploy_data/episodes")]
        root: String,
        #[arg(long, default_value_t = 30)]
        limit: usize,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let r = match cli.cmd {
        Cmd::Run {
            p,
            duration,
            confirm_real,
        } => cmd_run(&p, duration, confirm_real),
        Cmd::Config { p } => cmd_config(&p),
        Cmd::ProfileInfo { p } => cmd_profile_info(&p),
        Cmd::Plan { p, format } => cmd_plan(&p, &format),
        Cmd::Validate { p } => cmd_plan(&p, "validate"),
        Cmd::Preflight { p, skip_dds } => cmd_preflight(&p, skip_dds),
        Cmd::WatchLowcmd { p, seconds } => cmd_watch_lowcmd(&p, seconds),
        Cmd::ModelCheck {
            config,
            robot,
            print_sha,
        } => cmd_model_check(&config, &robot, print_sha),
        #[cfg(feature = "holomotion")]
        Cmd::WalkCheck { p } => profile(&p).and_then(|cfg| hd_app::walk_check::run(&cfg).map(|()| 0)),
        Cmd::Episodes { root, limit } => cmd_episodes(&root, limit),
    };
    let code = match r {
        Ok(code) => code,
        Err(e) => {
            eprintln!("holodeploy-rs: error: {e:#}");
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

fn profile(p: &ProfileArgs) -> Result<Value> {
    hd_app::load_profile(&p.profile, &p.set)
}

fn cmd_plan(p: &ProfileArgs, format: &str) -> Result<u8> {
    let cfg = profile(p)?;
    let plan = hd_app::deployment::DeploymentPlan::for_launch(&cfg)?;
    match format {
        "shell" => print!("{}", plan.shell()),
        "validate" => println!("valid: profile composition (models/devices not opened)"),
        _ => println!("{}", serde_json::to_string_pretty(&plan.value)?),
    }
    Ok(0)
}

// ------------------------------------------------------------------ run
fn cmd_run(p: &ProfileArgs, duration: Option<f64>, confirm_real: bool) -> Result<u8> {
    let cfg = profile(p)?;
    if hd_app::is_shadow(&cfg) {
        eprintln!(
            "[holodeploy] SHADOW MODE: reading the robot state only; no lowcmd will be published \
             and the robot's motion mode is left untouched."
        );
    }
    if hd_app::is_actuating(&cfg) && !confirm_real {
        println!(
            "Refusing to run: this profile drives a REAL robot. Re-run with --confirm-real \
             after checking the gantry, e-stop and `holodeploy-rs preflight`."
        );
        return Ok(2);
    }
    let process = hd_app::guard_mode(&cfg)? == "process";
    if process {
        println!(
            "[holodeploy] guard.mode=process: connecting to holodeploy-guard at {} (start it first: \
             `holodeploy-guard run {}{}`)",
            hd_guard::profile::socket_path(&cfg).display(),
            p.profile,
            if hd_app::is_actuating(&cfg) {
                " --confirm-real"
            } else {
                ""
            }
        );
    }
    let mut system = match hd_app::build_system(&cfg, hd_app::BuildOptions::default()) {
        Ok(s) => s,
        Err(e) if e.downcast_ref::<hd_app::Refused>().is_some() => {
            println!("{e}");
            return Ok(2);
        }
        Err(e) => return Err(e),
    };
    println!("[holodeploy] {}", system.describe());
    if let Some(ep) = &system.robot_stream_endpoint {
        println!("[holodeploy] robot stream: ZMQ PUB {ep}");
    }
    if let Some(port) = system.server_port() {
        println!("[holodeploy] episode server on :{port}");
    }
    let rt = system
        .control_loop
        .as_ref()
        .expect("fresh system")
        .config()
        .clone();
    if rt.rt_priority > 0 || !rt.cpu_affinity.is_empty() {
        println!(
            "[holodeploy] real-time: rt_priority={} cpu_affinity={:?}",
            rt.rt_priority, rt.cpu_affinity
        );
    }
    let running = system.spawn(duration)?;
    let watcher = SignalWatcher::spawn(Arc::new(running.handle()) as Arc<dyn RuntimeHandle>);
    let s = running.join()?;
    drop(watcher);
    println!(
        "[holodeploy] done: ticks={} overruns={} max_step={:.1}ms last_fault={}",
        s.ticks,
        s.overruns,
        s.max_step_ms,
        s.last_fault.as_deref().unwrap_or("None")
    );
    println!(
        "[holodeploy] step: mean={:.2}ms p50={:.2}ms p99={:.2}ms p99.9={:.2}ms max={:.2}ms | wake late p99={:.0}us max={:.0}us",
        s.step.mean_us / 1e3,
        s.step.p50_us / 1e3,
        s.step.p99_us / 1e3,
        s.step.p999_us / 1e3,
        s.step.max_us / 1e3,
        s.wake.p99_us,
        s.wake.max_us
    );
    println!(
        "[holodeploy] rt: priority={} cpus={:?}{}",
        s.rt.priority
            .map(|p| p.to_string())
            .unwrap_or_else(|| "normal".into()),
        s.rt.cpus,
        if s.rt.warnings.is_empty() {
            String::new()
        } else {
            format!(" warnings={:?}", s.rt.warnings)
        }
    );
    if !s.transitions.is_empty() {
        println!("[holodeploy] transitions: {}", s.transitions.join(" | "));
    }
    if let Some(e) = &s.error {
        eprintln!("[holodeploy] loop error: {e}");
        return Ok(1);
    }
    Ok(0)
}

// ------------------------------------------------------------------ config
fn cmd_config(p: &ProfileArgs) -> Result<u8> {
    print!("{}", serde_yaml::to_string(&profile(p)?)?);
    Ok(0)
}

fn cmd_profile_info(p: &ProfileArgs) -> Result<u8> {
    let cfg = profile(p)?;
    let srv = cfg.at("episode_server").cloned().unwrap_or(Value::Null);
    let port = if srv.bool_or("enabled", false) {
        srv.i64_or("port", 18080).to_string()
    } else {
        "none".into()
    };
    println!(
        "hal={} nic={} real={} shadow={} actuating={} guard_mode={} http_port={} announce={}",
        hd_app::hal_kind(&cfg),
        hd_app::network_interface(&cfg).unwrap_or_else(|| "none".into()),
        hd_app::is_real_robot(&cfg),
        hd_app::is_shadow(&cfg),
        hd_app::is_actuating(&cfg),
        hd_app::guard_mode(&cfg)?,
        port,
        cfg.bool_or("announce.enabled", false),
    );
    Ok(0)
}

// ------------------------------------------------------------------ model-check
enum AnyController {
    Other(Box<dyn Controller>),
}

impl AnyController {
    fn ctrl(&mut self) -> &mut dyn Controller {
        match self {
            AnyController::Other(c) => c.as_mut(),
        }
    }
}

fn sha_status(path: &str, pinned: Option<&String>) -> (Option<String>, &'static str) {
    if !Path::new(path).exists() {
        return (None, "missing");
    }
    match hd_core::sha256_file(Path::new(path)) {
        Err(_) => (None, "unreadable"),
        Ok(sha) => {
            let st = match pinned.filter(|p| !p.is_empty()) {
                None => "UNPINNED",
                Some(p) if *p == sha => "OK",
                Some(_) => "MISMATCH",
            };
            (Some(sha), st)
        }
    }
}

fn cmd_model_check(config: &str, robot_path: &str, print_sha: bool) -> Result<u8> {
    let cfg = hd_core::config::expand_env(&hd_core::config::load_yaml(config)?);
    let (robot, ccfg) = match (cfg.at("controller"), cfg.at("robot")) {
        (Some(c), Some(r)) => (RobotSpec::from_value(r)?, c.clone()),
        _ => (RobotSpec::load(robot_path)?, cfg.clone()),
    };
    let mut ctrl = AnyController::Other(hd_controllers::create_controller(&robot, &ccfg)?);
    let info = ctrl.ctrl().info();
    println!(
        "controller: {} ({})  robot: {}",
        info.name, info.kind, robot.name
    );
    let mut shas = std::collections::BTreeMap::new();
    let mut bad = false;
    let mut missing = false;
    for (k, p) in &info.model_files {
        let (sha, status) = sha_status(p, info.model_sha256.get(k));
        println!("  {k:<18} {status:<9} {p}");
        if print_sha {
            if let Some(s) = &sha {
                println!("      sha256: {s}");
            }
        }
        missing |= sha.is_none();
        bad |= status == "MISMATCH";
        if let Some(s) = sha {
            shas.insert(k.clone(), s);
        }
    }
    if missing {
        return Ok(1);
    }
    #[cfg(feature = "onnx")]
    if info.kind != "hold" {
        if std::env::var("HOLODEPLOY_TRT_BACKEND").as_deref() == Ok("native") {
            println!("  inference backend: native TensorRT 8.5.2");
        } else {
            println!("  onnxruntime: {}", hd_infer::ort_dylib_path().display());
        }
    }
    let load_started = Instant::now();
    ctrl.ctrl().load()?;
    println!(
        "  model load/build: {:.3} s",
        load_started.elapsed().as_secs_f64()
    );
    let q = if info.default_q.is_empty() {
        robot.stand_q.clone()
    } else {
        info.default_q.clone()
    };
    let st = RobotState::at_pose(&q);
    // HoloMotion (v1.4.1 motion + v2.0 link) needs a reference window before it
    // can be activated: a standing one.
    #[cfg(feature = "holomotion")]
    let frame = if matches!(info.kind.as_str(), "holomotion_motion" | "holomotion_link" | "holomotion_v21_flow") {
        hd_controllers::holomotion::static_window_frame(&q, 0.79, 1.0 / info.control_hz)
    } else {
        CommandFrame::default()
    };
    #[cfg(not(feature = "holomotion"))]
    let frame = CommandFrame::default();
    #[cfg(feature = "onnx")]
    let frame = if matches!(info.kind.as_str(), "supermimic_mlp" | "supermimic_transformer" | "supermimic_heft" | "holomotion_1_5" | "supermimic_session") {
        if matches!(info.kind.as_str(), "supermimic_heft" | "holomotion_1_5") { hd_controllers::supermimic::static_heft_frame(&q, st.stamp_ns) } else { hd_controllers::supermimic::static_frame(&q, st.stamp_ns) }
    } else { frame };
    // Same activation sequence as the runtime: prepare during HOLD until the
    // controller reports ready (SONIC: background planner plan), then reset.
    let t_prep = Instant::now();
    loop {
        ctrl.ctrl().observe_command(&frame);
        ctrl.ctrl().prepare(&st);
        match ctrl.ctrl().activation_ready(&st) {
            Ok(()) => break,
            Err(why) if t_prep.elapsed() > Duration::from_secs(30) => {
                println!(
                    "  activation: NOT READY after {:.1} s: {why}",
                    t_prep.elapsed().as_secs_f64()
                );
                ctrl.ctrl().close();
                return Ok(1);
            }
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
    }
    println!(
        "  activation ready after {:.1} ms (prepare)",
        t_prep.elapsed().as_secs_f64() * 1e3
    );
    let t_reset = Instant::now();
    ctrl.ctrl().reset(&st)?;
    println!("  reset: {:.2} ms", t_reset.elapsed().as_secs_f64() * 1e3);
    for _ in 0..10 {
        ctrl.ctrl().step(&st, &frame)?;
    }
    let mut latencies = Vec::with_capacity(500);
    let mut finite = true;
    for _ in 0..500 {
        let tick = Instant::now();
        let cmd = ctrl.ctrl().step(&st, &frame)?;
        latencies.push(tick.elapsed().as_secs_f64() * 1e3);
        finite &= cmd.q.iter().all(|x| x.is_finite());
    }
    let dt = latencies.iter().sum::<f64>() / latencies.len() as f64;
    latencies.sort_by(f64::total_cmp);
    let p50 = latencies[latencies.len() / 2];
    let p99 = latencies[(latencies.len() * 99 / 100).min(latencies.len() - 1)];
    let budget = 1e3 / info.control_hz;

    println!(
        "  step latency: {dt:.2} ms (budget {budget:.1} ms)  finite_output={}",
        if finite { "True" } else { "False" }
    );
    println!("  step p50={p50:.3} ms p99={p99:.3} ms samples=500");
    ctrl.ctrl().close();
    if print_sha {
        println!("sha256:");
        for (k, v) in &shas {
            println!("  {k}: {v}");
        }
    }
    Ok(if bad || !finite || dt > budget * 0.5 || p99 > budget {
        1
    } else {
        0
    })
}

// ------------------------------------------------------------------ preflight
fn port_free(port: u16) -> bool {
    std::net::TcpListener::bind(("0.0.0.0", port)).is_ok()
}

#[cfg(feature = "xr")]
fn udp_port_free(port: u16) -> bool {
    std::net::UdpSocket::bind(("0.0.0.0", port)).is_ok()
}

fn free_gb(path: &Path) -> Option<f64> {
    let c = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: statvfs with a valid NUL-terminated path and out-pointer.
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(c.as_ptr(), &mut s) == 0)
            .then(|| s.f_bavail as f64 * s.f_frsize as f64 / 1e9)
    }
}

fn writable(path: &Path) -> bool {
    let Ok(c) = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()) else {
        return false;
    };
    // SAFETY: access() with a valid NUL-terminated path.
    unsafe { libc::access(c.as_ptr(), libc::W_OK) == 0 }
}

struct Report {
    ok: bool,
}

impl Report {
    fn check(&mut self, name: &str, passed: bool, detail: &str) {
        self.ok &= passed;
        let d = if detail.is_empty() {
            String::new()
        } else {
            format!(": {detail}")
        };
        println!("  [{}] {name}{d}", if passed { "PASS" } else { "FAIL" });
    }
    fn warn(&self, name: &str, detail: &str) {
        println!("  [WARN] {name}: {detail}");
    }
}

fn cmd_preflight(p: &ProfileArgs, skip_dds: bool) -> Result<u8> {
    let cfg = profile(p)?;
    let real = hd_app::is_real_robot(&cfg);
    let mut r = Report { ok: true };
    let robot = RobotSpec::from_value(cfg.at("robot").context("profile has no robot")?)?;
    println!(
        "profile: {}\nrobot:   {}",
        cfg.str_or("_source", "?"),
        robot.name
    );
    let ctrl = hd_controllers::create_controller(
        &robot,
        cfg.at("controller").context("profile has no controller")?,
    )?;
    let info = ctrl.info();
    for (k, path) in &info.model_files {
        let (sha, status) = sha_status(path, info.model_sha256.get(k));
        match status {
            "missing" | "unreadable" => {
                r.check(&format!("model {k}"), false, &format!("{status} {path}"))
            }
            "UNPINNED" => r.check(&format!("model {k} sha256 pinned"), !real, "unpinned"),
            _ => r.check(
                &format!("model {k} sha256"),
                status == "OK" && sha.is_some(),
                path,
            ),
        }
    }
    #[cfg(feature = "onnx")]
    if info.kind != "hold" {
        if std::env::var("HOLODEPLOY_TRT_BACKEND").as_deref() == Ok("native")
            && matches!(cfg.str_or("controller.providers", ""), "tensorrt" | "trt")
        {
            let result = hd_infer::provider_loadable("TensorrtExecutionProvider");
            r.check(
                "native TensorRT 8.5.2",
                result.is_ok(),
                &result.err().unwrap_or_default(),
            );
        } else {
            let lib = hd_infer::ort_dylib_path();
            r.check(
                "onnxruntime library",
                lib.exists(),
                &lib.display().to_string(),
            );
        }
    }
    let ccfg = cfg.at("controller").cloned().unwrap_or(Value::Null);
    for c in hd_app::providers::check_providers(&ccfg, real) {
        r.check(
            &format!("inference providers: {}", c.name),
            c.pass,
            &c.detail,
        );
    }
    if real && ccfg.str_or("kind", "") == "sonic" && ccfg.at("planner.model").is_some() {
        // real robots must never run the 774 MB planner synchronously on the control
        // thread: activation needs the plan prepared in the background during HOLD
        let threaded = ccfg.bool_or("planner.threaded", true);
        let prepare = ccfg.bool_or("planner.prepare", threaded);
        r.check(
            "SONIC planner prepared off the control thread",
            threaded && prepare,
            &format!("planner.threaded={threaded} planner.prepare={prepare}"),
        );
    }
    if real {
        let mode = hd_app::guard_mode(&cfg).unwrap_or_default();
        r.check(
            "guard.mode=process (lowcmd owned by holodeploy-guard)",
            mode == "process",
            &format!("guard.mode={mode}"),
        );
    }
    let rec = cfg.at("recording").cloned().unwrap_or(Value::Null);
    if rec.bool_or("enabled", false) {
        let root = PathBuf::from(hd_core::config::expand_str(
            rec.str_or("root", "~/holodeploy_data"),
        ));
        let _ = std::fs::create_dir_all(&root);
        let root = root.canonicalize().unwrap_or(root);
        r.check(
            "recording dir writable",
            writable(&root),
            &root.display().to_string(),
        );
        let gb = free_gb(&root).unwrap_or(0.0);
        r.check("disk space", gb > 20.0, &format!("{gb:.0} GB free"));
    }
    let srv = cfg.at("episode_server").cloned().unwrap_or(Value::Null);
    if srv.bool_or("enabled", false) {
        let port = srv.i64_or("port", 18080) as u16;
        r.check(
            &format!("episode server port {port} free"),
            port_free(port),
            "",
        );
    }
    let rs = hd_io::RobotStreamConfig::from_value(cfg.at("robot_stream").unwrap_or(&Value::Null));
    if rs.enabled {
        if let Some(port) = rs
            .endpoint
            .strip_prefix("tcp://")
            .and_then(|a| a.rsplit(':').next()?.parse::<u16>().ok())
        {
            r.check(
                &format!("robot stream port {port} free"),
                port_free(port),
                &rs.endpoint,
            );
        }
    }
    if let Some(m) = cfg.at("sources").and_then(Value::as_mapping) {
        for (name, sc) in m {
            if sc.str_or("kind", "") == "supermimic_session_clip" {
                let checked = hd_app::supermimic_session::SessionClipSource::from_value(name.as_str().unwrap_or("clip"), sc);
                r.check("session clips: all pinned files and schemas", checked.is_ok(), &checked.err().map(|error| format!("{error:#}")).unwrap_or_default());
            }
            if sc.str_or("kind", "") == "supermimic_clip" {
                let label = name.as_str().unwrap_or("?");
                match hd_app::supermimic_clip::SuperMimicClipSource::from_value(label, sc) {
                    Ok(source) => r.check(&format!("source {label}: SuperMimic clip"), true, &format!("{} frames, pinned SHA-256, schema v1", source.len())),
                    Err(error) => r.check(&format!("source {label}: SuperMimic clip"), false, &format!("{error:#}")),
                }
            }
            if sc.str_or("kind", "") == "holomotion_clip" {
                let label = name.as_str().unwrap_or("?");
                match hd_app::holomotion_clip::HoloMotionClipSource::from_value(label, sc) {
                    Ok(source) => {
                        let clip = source.clip();
                        r.check(
                            &format!("source {label}: motion clip"),
                            clip.num_joints == robot.num_joints(),
                            &format!(
                                "{} frames, {} Hz, {} joints (robot expects {})",
                                clip.len(), clip.fps, clip.num_joints, robot.num_joints()
                            ),
                        );
                    }
                    Err(error) => r.check(
                        &format!("source {label}: motion clip"),
                        false,
                        &format!("{error:#}"),
                    ),
                }
            }
            #[cfg(feature = "xr")]
            if sc.str_or("kind", "") == "operator_xr" {
                let label = name.as_str().unwrap_or("?");
                match hd_io::operator::OperatorConfig::from_value(sc) {
                    Err(e) => r.check(
                        &format!("{label}: Operator configuration"),
                        false,
                        &format!("{e:#}"),
                    ),
                    Ok(op) => {
                        let valid = hd_app::create_source(label, sc)
                            .and_then(|src| src.validate_robot(&robot));
                        r.check(
                            &format!("{label}: Operator configuration / G1 kinematics"),
                            valid.is_ok(),
                            &valid.err().map(|e| e.to_string()).unwrap_or_default(),
                        );
                        for (port, protocol) in [
                            (op.session.pose_port, "TCP pose"),
                            (op.session.telemetry_port, "TCP telemetry"),
                            (op.session.discovery_port, "UDP discovery"),
                            (op.session.pose_udp_port, "UDP pose"),
                        ] {
                            let free = if protocol.starts_with("TCP") {
                                port_free(port)
                            } else {
                                udp_port_free(port)
                            };
                            r.check(&format!("{label}: {protocol} port {port} free"), free, "");
                        }
                        for feed in &op.session.video_feeds {
                            r.check(
                                &format!(
                                    "{label}: video {} TCP port {} free",
                                    feed.name, feed.tcp_port
                                ),
                                port_free(feed.tcp_port),
                                "",
                            );
                        }
                        if op.session.capture_streams.is_some() {
                            for port in [op.session.media_up_port, op.session.media_down_port] {
                                r.check(
                                    &format!("{label}: media TCP port {port} free"),
                                    port_free(port),
                                    "",
                                );
                            }
                        }
                        let stream = op.teleop_stream.clone().unwrap_or_else(|| {
                            hd_io::operator::teleop::SkeletonStreamConfig {
                                enabled: op.mode == "holomotion",
                                endpoint: op.holomotion.skeleton_endpoint.clone(),
                                mode: op.holomotion.skeleton_mode.clone(),
                                topic: op.holomotion.skeleton_topic.clone(),
                                heartbeat_hz: op.holomotion.heartbeat_hz,
                            }
                        });
                        if stream.enabled && stream.mode == "bind" {
                            // HoloRetarget sidecar link: our skeleton PUB binds, the reference SUB connects
                            let ep = &stream.endpoint;
                            let port = ep.rsplit(':').next().and_then(|p| p.parse::<u16>().ok());
                            r.check(
                                &format!("{label}: teleop skeleton PUB {ep} free"),
                                port.is_some_and(port_free),
                                "",
                            );
                        }
                    }
                }
            }
            #[cfg(not(feature = "xr"))]
            if sc.str_or("kind", "") == "operator_xr" {
                r.check("Operator XR feature", false, "rebuild with --features xr");
            }
        }
    }
    // real-time scheduling (informational: the loop falls back to normal scheduling)
    let lc = hd_runtime::LoopConfig::from_value(&hd_app::runtime_section(&cfg)?);
    if lc.rt_priority > 0 || !lc.cpu_affinity.is_empty() {
        let (prio, cpus) = (lc.rt_priority, lc.cpu_affinity.clone());
        let setup = std::thread::spawn(move || hd_runtime::rt::setup_current_thread(prio, &cpus))
            .join()
            .unwrap_or_default();
        if setup.warnings.is_empty() {
            r.check(
                "real-time scheduling",
                true,
                &format!("SCHED_FIFO {:?} cpus {:?}", setup.priority, setup.cpus),
            );
        } else {
            r.warn("real-time scheduling", &setup.warnings.join("; "));
        }
    }
    if real || hd_app::hal_kind(&cfg) == "unitree_hg" {
        let nic = hd_app::network_interface(&cfg).unwrap_or_else(|| "eth0".into());
        let exists = Path::new(&format!("/sys/class/net/{nic}")).exists();
        r.check(&format!("network interface {nic}"), exists, "");
        if !skip_dds && exists && hd_app::hal_kind(&cfg) == "unitree_hg" {
            preflight_dds(&mut r, &robot, &cfg);
        }
    }
    println!("PREFLIGHT {}", if r.ok { "OK" } else { "FAILED" });
    Ok(if r.ok { 0 } else { 1 })
}

/// Controllers that must not run while we own the robot (hd-guard's list minus the
/// guard itself, plus another policy process).
#[cfg(feature = "unitree")]
fn conflicting_processes() -> Vec<String> {
    let mut pats: Vec<(&str, &str)> = hd_guard::proc_scan::CONFLICTING_PROCESSES
        .iter()
        .copied()
        .filter(|(p, _)| *p != "holodeploy-guard run")
        .collect();
    pats.push(("holodeploy-rs run", "another holodeploy-rs"));
    hd_guard::proc_scan::find_processes(&pats)
}

#[cfg(feature = "unitree")]
fn preflight_dds(r: &mut Report, robot: &RobotSpec, cfg: &Value) {
    use hd_core::RobotInterface;
    let conflicts = conflicting_processes();
    r.check(
        "no conflicting controller process on this host",
        conflicts.is_empty(),
        &conflicts.join("; "),
    );
    let guards = hd_guard::proc_scan::find_processes(&[("holodeploy-guard run", "holodeploy-guard")]);
    if !guards.is_empty() {
        r.warn(
            "holodeploy-guard already running",
            &format!(
                "{} (fine for a policy restart; the lowcmd check below must still pass)",
                guards.join("; ")
            ),
        );
    }
    let mut hal_cfg = cfg
        .at("hal")
        .cloned()
        .unwrap_or(Value::Mapping(Default::default()));
    if let Some(m) = hal_cfg.as_mapping_mut() {
        // Shadow HAL: subscriber only -- no lowcmd writer is even created, and the
        // MotionSwitcher is never called.
        m.insert("shadow".into(), Value::Bool(true));
        m.insert("release_motion_mode".into(), Value::Bool(false));
    }
    let window = Duration::from_secs(3);
    let res = (|| -> Result<()> {
        let mut hal = hd_hal_unitree::UnitreeHg::new(robot.clone(), &hal_cfg)?;
        let hc = hal.config().clone();
        // passive listener for lowcmd from ANY publisher on the robot network
        let monitor = hd_hal_unitree::LowCmdMonitor::new(
            hc.domain_id,
            &hc.network_interface,
            &hc.lowcmd_topic,
        )?;
        hal.start()?;
        std::thread::sleep(Duration::from_millis(500)); // discovery
        let rx0 = hal.stats().get("states_received").copied().unwrap_or(0.0);
        let seen0 = monitor.seen();
        let t0 = Instant::now();
        let mut ages = vec![];
        let mut ticks = vec![];
        while t0.elapsed() < window {
            if let Some(st) = hal.read_state() {
                ticks.push(st.tick);
            }
            if let Some(a) = hal.state_age() {
                ages.push(a * 1e3);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let dt = t0.elapsed().as_secs_f64();
        let stats = hal.stats();
        let rx = stats.get("states_received").copied().unwrap_or(0.0) - rx0;
        let rate = rx / dt;
        let foreign = monitor.seen() - seen0;
        let st = hal.read_state();
        ages.sort_by(|a, b| a.total_cmp(b));
        let p99 = ages
            .get(((ages.len() as f64) * 0.99) as usize)
            .copied()
            .unwrap_or(f64::NAN);
        // G1 motion board: ~1 kHz; SONIC's MuJoCo DDS simulator: ~200 Hz
        let min_hz = cfg.f64_or("preflight.min_lowstate_hz", 150.0);
        r.check(
            "lowstate received",
            st.is_some() && rate >= min_hz,
            &format!(
                "{rate:.0} Hz (min {min_hz:.0}), crc_errors={}, state_age p99={p99:.1} ms",
                hal.crc_errors()
            ),
        );
        if hc.network_interface != "lo" && rate < 400.0 {
            r.warn(
                "lowstate rate",
                &format!("{rate:.0} Hz is below the ~1 kHz of a G1 motion board"),
            );
        }
        let monotonic = ticks.windows(2).all(|w| w[1] >= w[0]);
        r.check(
            "lowstate tick monotonic",
            monotonic && !ticks.is_empty(),
            &format!("{} samples", ticks.len()),
        );
        if let Some(st) = &st {
            let out = hd_app::preflight::joint_position_failures(robot, &st.q);
            r.check(
                "joint positions within limits",
                out.is_empty(),
                &out.join("; "),
            );
            if !out.is_empty() {
                if let Some(raw) = hal.raw_state() {
                    println!(
                        "  [INFO] position sample: lowstate mode_pr={} (0=PR, 1=AB), configured mode_pr={}, tick={}",
                        raw.mode_pr, hc.mode_pr, raw.tick
                    );
                }
            }
            // motor health as reported by the motion board (the guard refuses STANDUP on
            // error flags and damps when motors stay disabled while commanding torque)
            let n = robot.num_joints();
            if let Some(err) = &st.motor_error {
                let bad: Vec<String> = err
                    .iter()
                    .take(n)
                    .enumerate()
                    .filter(|(_, &e)| e != 0)
                    .map(|(i, &e)| format!("{}=0x{e:x}", robot.joint_names[i]))
                    .collect();
                let detail = if bad.is_empty() {
                    String::new()
                } else {
                    format!("{} (power-cycle the robot)", bad.join(", "))
                };
                r.check("motor error flags clear", bad.is_empty(), &detail);
            }
            if let Some(mode) = &st.motor_mode {
                let enabled = mode.iter().take(n).filter(|&&m| m != 0).count();
                let vmin = st.motor_voltage.as_ref().map_or(f64::NAN, |v| {
                    v.iter().take(n).copied().fold(f64::NAN, f64::min)
                });
                // informational: motors are disabled while nobody commands them
                // (debug mode) and enabled while Unitree's own controller runs
                println!("  [INFO] motors: {enabled}/{n} enabled, min supply voltage {vmin:.1} V");
            }
        }
        // Existing writers (e.g. Unitree's own `emergency_stop` on the motion board) are
        // fine; any lowcmd *message* means someone else is controlling the robot.
        r.check(
            "no lowcmd messages from any publisher",
            foreign == 0,
            &format!(
                "{foreign} lowcmd samples seen in {dt:.1} s on {}",
                hc.network_interface
            ),
        );
        r.check(
            "preflight published nothing",
            hal.writes() == 0,
            "shadow HAL",
        );
        hal.stop()?;
        Ok(())
    })();
    if let Err(e) = res {
        r.check("lowstate received", false, &format!("{e:#}"));
    }
}

#[cfg(feature = "unitree")]
fn cmd_watch_lowcmd(p: &ProfileArgs, seconds: f64) -> Result<u8> {
    let cfg = profile(p)?;
    let robot = RobotSpec::from_value(cfg.at("robot").context("profile has no robot")?)?;
    let hal_cfg = cfg
        .at("hal")
        .cloned()
        .unwrap_or(Value::Mapping(Default::default()));
    // config only: the HAL is never started (no publisher, no subscriber)
    let hc = hd_hal_unitree::UnitreeHg::new(robot, &hal_cfg)?
        .config()
        .clone();
    let monitor =
        hd_hal_unitree::LowCmdMonitor::new(hc.domain_id, &hc.network_interface, &hc.lowcmd_topic)?;
    println!(
        "watch-lowcmd: {} on {} (domain {}), passive, {seconds:.0} s",
        hc.lowcmd_topic, hc.network_interface, hc.domain_id
    );
    let t0 = Instant::now();
    let mut last = 0u64;
    while t0.elapsed().as_secs_f64() < seconds {
        std::thread::sleep(Duration::from_secs(1));
        let n = monitor.seen();
        println!(
            "t={:6.0}s lowcmd samples {n} (+{}/s)",
            t0.elapsed().as_secs_f64(),
            n - last
        );
        last = n;
    }
    let n = monitor.seen();
    println!(
        "WATCH lowcmd: {n} samples in {:.0} s -> {}",
        t0.elapsed().as_secs_f64(),
        if n == 0 { "OK (silent)" } else { "PUBLISHED" }
    );
    Ok(if n == 0 { 0 } else { 2 })
}

#[cfg(not(feature = "unitree"))]
fn cmd_watch_lowcmd(_p: &ProfileArgs, _seconds: f64) -> Result<u8> {
    anyhow::bail!("built without the `unitree` feature")
}

#[cfg(not(feature = "unitree"))]
fn preflight_dds(r: &mut Report, _robot: &RobotSpec, _cfg: &Value) {
    r.check(
        "lowstate received",
        false,
        "built without the `unitree` feature",
    );
}

// ------------------------------------------------------------------ episodes
fn cmd_episodes(root: &str, limit: usize) -> Result<u8> {
    let root = PathBuf::from(hd_core::config::expand_str(root));
    let mut rows = vec![];
    if let Ok(rd) = std::fs::read_dir(&root) {
        let mut dirs: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        dirs.sort();
        for d in dirs {
            let Ok(text) = std::fs::read_to_string(d.join("meta.json")) else {
                continue;
            };
            let Ok(m) = serde_json::from_str::<serde_json::Value>(&text) else {
                continue;
            };
            let s = |k: &str| match &m[k] {
                serde_json::Value::Null => "None".to_string(),
                serde_json::Value::String(s) => s.clone(),
                v => v.to_string(),
            };
            rows.push((
                s("episode_id"),
                s("mode"),
                s("outcome"),
                s("num_ticks"),
                s("num_interventions"),
            ));
        }
    }
    for r in &rows[rows.len().saturating_sub(limit)..] {
        println!(
            "{:<48} mode={:<7} outcome={:<9} ticks={:<7} interventions={}",
            r.0, r.1, r.2, r.3, r.4
        );
    }
    println!("{} episodes in {}", rows.len(), root.display());
    Ok(0)
}
