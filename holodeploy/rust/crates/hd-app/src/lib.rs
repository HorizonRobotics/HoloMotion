//! holodeploy application layer (port of `python/holodeploy/runtime/app.py`):
//! assemble a runnable [`System`] (HAL, controller, command sources, arbiter,
//! episode recorder, control loop, HTTP episode server, robot stream) from a profile.
//!
//! ```no_run
//! # fn main() -> anyhow::Result<()> {
//! let cfg = hd_app::load_profile("profiles/sim_holomotion_v141.yaml", &["hal.kind=null".into()])?;
//! let system = hd_app::build_system(&cfg, hd_app::BuildOptions::default())?;
//! let summary = system.run(Some(10.0))?;
//! println!("{}", summary.status_line());
//! # Ok(()) }
//! ```
//!
//! HAL kinds: `unitree_hg` (feature `unitree`, default), `null` (`lockstep: bool`).
//! MuJoCo simulation lives in the Python binding (hd-py), which passes its HAL
//! through [`BuildOptions::hal`]; any `hal.kind` is accepted in that case.
//!
//! Source kinds: hd-io's (`operator_xr`, `remote`, `keyboard`),
//! `scripted` (hd-runtime), `replay` ([`replay::ReplaySource`]), `holomotion_clip`
//! ([`holomotion_clip::HoloMotionClipSource`], offline HoloMotion motion npz) and
//! `zmq_reference` ([`zmq_reference::ZmqReferenceSource`], live HoloMotion
//! `reference_qpos` stream over ZMQ).

pub mod composition;
pub mod deployment;
pub mod preflight;
pub mod source_contract;
pub use composition::{validate_composition, validate_profile_composition};
pub mod holomotion_clip;
pub mod supermimic_clip;
pub mod supermimic_live;
pub mod supermimic_session;
pub mod providers;
pub mod replay;
pub mod signals;
#[cfg(feature = "holomotion")]
pub mod walk_check;
pub mod zmq_reference;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use hd_core::config::ValueExt;
use hd_core::{
    ActionAdapter, CommandRouter, CommandSource, Controller, ControllerInfo, EpisodeSink,
    ObservationProvider, RobotInterface, RobotSpec,
};
use hd_io::{EpisodeRecorder, EpisodeServer, RecorderConfig};
use hd_runtime::{
    CommandArbiter, ControlLoop, LatencySummary, LoopHandle, LoopStats, NullHal, RtSetup,
    RunningLoop, ScriptedSource, StatusSnapshot,
};
use serde_yaml::Value;
use std::collections::BTreeMap;

pub use replay::ReplaySource;

/// HAL kinds [`build_system`] can construct itself.
pub const HAL_KINDS: [&str; 2] = ["unitree_hg", "null"];
/// Command source kinds [`create_source`] knows.
pub const SOURCE_KINDS: [&str; 10] = [
    "operator_xr",
    "remote",
    "keyboard",
    "scripted",
    "replay",
    "holomotion_clip",
    "supermimic_clip",
    "supermimic_live",
    "supermimic_session_clip",
    "zmq_reference",
];

/// Load a profile: compose `defaults`, apply `a.b=value` overrides, expand env
/// (same as Python `load_profile`).
pub fn load_profile(path: &str, overrides: &[String]) -> Result<Value> {
    hd_core::config::load_profile(path, overrides)
}

fn section<'a>(cfg: &'a Value, key: &str) -> &'a Value {
    static NULL: Value = Value::Null;
    cfg.at(key).unwrap_or(&NULL)
}

pub use hd_guard::profile::{
    guard_mode, hal_kind, is_actuating, is_real_robot, is_shadow, network_interface,
};

/// Build one command source from its profile entry.
pub fn create_source(name: &str, cfg: &Value) -> Result<Box<dyn CommandSource>> {
    let kind = cfg.at("kind").and_then(Value::as_str).unwrap_or("");
    Ok(match kind {
        "scripted" => Box::new(ScriptedSource::from_value(name, cfg)?),
        "replay" => Box::new(ReplaySource::from_value(name, cfg)?),
        "supermimic_clip" => Box::new(supermimic_clip::SuperMimicClipSource::from_value(name, cfg)?),
        "supermimic_session_clip" => Box::new(supermimic_session::SessionClipSource::from_value(name, cfg)?),
        "supermimic_live" => Box::new(supermimic_live::SuperMimicLiveSource::from_value(name, cfg)?),
        "holomotion_clip" => Box::new(holomotion_clip::HoloMotionClipSource::from_value(
            name, cfg,
        )?),
        "zmq_reference" => Box::new(zmq_reference::ZmqReferenceSource::from_value(name, cfg)?),
        "operator_xr" | "remote" | "keyboard" => {
            hd_io::create_source(name, cfg)?
        }
        other => bail!(
            "source '{name}': unknown kind '{other}' (known: {})",
            SOURCE_KINDS.join(", ")
        ),
    })
}

/// Build the HAL named by the profile (`unitree_hg`, `null`).
pub fn create_hal(robot: &RobotSpec, cfg: &Value) -> Result<Box<dyn RobotInterface>> {
    let hal_cfg = section(cfg, "hal");
    let kind = hal_kind(cfg);
    match kind.as_str() {
        "null" => Ok(Box::new(
            NullHal::new(robot).lockstep(hal_cfg.bool_or("lockstep", false)),
        )),
        "unitree_hg" => create_unitree(robot, hal_cfg),
        "mujoco" => bail!(
            "hal.kind=mujoco: the MuJoCo simulator is provided through the Python binding \
             (hd-py passes its HAL via BuildOptions.hal); from the Rust CLI use `hal.kind=null` \
             or `unitree_hg` on `lo` against a DDS simulator"
        ),
        other => bail!(
            "unknown hal.kind '{other}' (known: {})",
            HAL_KINDS.join(", ")
        ),
    }
}

#[cfg(feature = "unitree")]
fn create_unitree(robot: &RobotSpec, hal_cfg: &Value) -> Result<Box<dyn RobotInterface>> {
    Ok(Box::new(hd_hal_unitree::UnitreeHg::new(
        robot.clone(),
        hal_cfg,
    )?))
}

#[cfg(not(feature = "unitree"))]
fn create_unitree(_robot: &RobotSpec, _hal_cfg: &Value) -> Result<Box<dyn RobotInterface>> {
    bail!("hal.kind=unitree_hg: hd-app was built without the `unitree` feature")
}

/// The `runtime:` section with `cpu_affinity` given as a string (`"2,3"`, from
/// `${HOLODEPLOY_CPU_AFFINITY:-}`) converted to a list.
pub fn runtime_section(cfg: &Value) -> Result<Value> {
    let mut rt = section(cfg, "runtime").clone();
    if let Some(Value::String(s)) = rt.get("cpu_affinity") {
        let cpus = s
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| t.parse::<u64>().map(Value::from))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| {
                anyhow!("runtime.cpu_affinity: expected CPU numbers like \"2,3\", got {s:?}")
            })?;
        rt["cpu_affinity"] = Value::Sequence(cpus);
    }
    Ok(rt)
}

/// A profile the runtime refuses to run (CLI exit code 2).
#[derive(Debug)]
pub struct Refused(pub String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "refusing to run: {}", self.0)
    }
}

impl std::error::Error for Refused {}

/// A profile that actuates a real robot must run in the two-process layout: lowcmd is
/// owned by `holodeploy-guard`, never by the policy process. Checked by [`build_system`]
/// (every entry point: CLI, hd-py, tests), after `--set` overrides, so neither an
/// override nor a missing `guard.mode` (default `embedded`) can bypass the guard.
/// Simulators, DDS on `lo` and shadow profiles are not affected.
pub fn check_actuation_policy(cfg: &Value, injected_hal: bool) -> Result<()> {
    if !is_actuating(cfg) {
        return Ok(());
    }
    let mode = cfg.str_or("guard.mode", "<unset: embedded>").to_string();
    if injected_hal {
        return Err(Refused(format!(
            "this profile drives a REAL robot ({} on {}) and a HAL was injected into the policy process; \
             real robots only run with guard.mode=process (holodeploy-guard owns lowcmd)",
            hal_kind(cfg),
            network_interface(cfg).unwrap_or_default()
        ))
        .into());
    }
    if mode != "process" {
        return Err(Refused(format!(
            "this profile drives a REAL robot ({} on {}) but guard.mode={mode}; real robots only run \
             with guard.mode=process (start `holodeploy-guard run <profile> --confirm-real` first). \
             The single-process (embedded) guard is for simulators, DDS on `lo` and shadow runs.",
            hal_kind(cfg),
            network_interface(cfg).unwrap_or_default()
        ))
        .into());
    }
    Ok(())
}

/// Policy-side IPC settings of a profile (`guard.socket`, `guard.connect_timeout_s`,
/// `guard.state_timeout_s`).
pub fn ipc_config(cfg: &Value) -> hd_guard::IpcGuardConfig {
    hd_guard::IpcGuardConfig {
        socket: hd_guard::profile::socket_path(cfg),
        connect_timeout: std::time::Duration::from_secs_f64(
            cfg.f64_or("guard.connect_timeout_s", 10.0).max(0.0),
        ),
        state_timeout: std::time::Duration::from_secs_f64(
            cfg.f64_or("guard.state_timeout_s", 0.5).max(0.05),
        ),
    }
}

/// Factories are registered at the application boundary; runtime stays independent
/// of implementation crates. Closures can capture dependency injection context.
pub type ControllerFactory =
    Arc<dyn Fn(&RobotSpec, &Value) -> Result<Box<dyn Controller>> + Send + Sync>;
pub type SourceFactory = Arc<dyn Fn(&str, &Value) -> Result<Box<dyn CommandSource>> + Send + Sync>;
pub type HalFactory =
    Arc<dyn Fn(&RobotSpec, &Value) -> Result<Box<dyn RobotInterface>> + Send + Sync>;
#[derive(Default)]
pub struct ComponentFactories {
    pub controllers: BTreeMap<String, ControllerFactory>,
    pub sources: BTreeMap<String, SourceFactory>,
    pub hals: BTreeMap<String, HalFactory>,
}

/// Options for [`build_system`]. Real actuation always uses the existing guard policy.
pub struct BuildOptions {
    pub hal: Option<Box<dyn RobotInterface>>,
    pub controller: Option<Box<dyn Controller>>,
    pub observation_provider: Option<Arc<dyn ObservationProvider>>,
    pub task_context: Option<hd_core::TaskContextHandle>,
    pub action_adapters: Vec<Box<dyn ActionAdapter>>,
    pub command_router: Option<Box<dyn CommandRouter>>,
    pub factories: ComponentFactories,
    pub load_models: bool,
    pub extra_sources: Vec<Box<dyn CommandSource>>,
}
impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            hal: None,
            controller: None,
            observation_provider: None,
            task_context: None,
            action_adapters: vec![],
            command_router: None,
            factories: ComponentFactories::default(),
            load_models: true,
            extra_sources: vec![],
        }
    }
}

/// An assembled, not yet running system.
pub struct System {
    /// resolved profile
    pub cfg: Value,
    pub robot: RobotSpec,
    pub controller_info: ControllerInfo,
    /// `hal.kind` (or `"external"` when the HAL came from [`BuildOptions::hal`])
    pub hal_kind: String,
    pub arbiter_mode: String,
    pub source_names: Vec<String>,
    /// episode root when recording is enabled
    pub episode_root: Option<PathBuf>,
    /// the loop; taken by [`System::spawn`]
    pub control_loop: Option<ControlLoop>,
    /// HTTP episode server (bound, not yet serving); moved into [`RunningSystem`] by spawn
    pub server: Option<EpisodeServer>,
    /// ZMQ endpoint of the robot stream exporter (`robot_stream.enabled`)
    pub robot_stream_endpoint: Option<String>,
    handle: LoopHandle,
}

/// Assemble a system from a resolved profile (see [`load_profile`]).
pub fn build_system(cfg: &Value, mut opts: BuildOptions) -> Result<System> {
    let robot = RobotSpec::from_value(
        cfg.at("robot")
            .ok_or_else(|| anyhow!("profile has no robot"))?,
    )
    .context("robot")?;
    check_actuation_policy(cfg, opts.hal.is_some())?;
    let ccfg = cfg
        .at("controller")
        .ok_or_else(|| anyhow!("profile has no controller"))?;
    let kind = ccfg.str_or("kind", "");
    let mut controller = match opts.controller.take() {
        Some(c) => c,
        None => match opts.factories.controllers.get(kind) {
            Some(factory) => factory(&robot, ccfg)?,
            None => hd_controllers::create_controller(&robot, ccfg).context("controller")?,
        },
    };
    let info = controller.info();
    // Compatibility must fail before model load, HAL/source startup, or binding services.
    composition::validate_with_dependencies(
        cfg,
        &robot,
        &info,
        opts.observation_provider.is_some(),
    )?;
    composition::validate_adapters(cfg, &info.capabilities, &opts.action_adapters)?;
    let observation = opts.observation_provider.take();
    let mut sources: Vec<Box<dyn CommandSource>> = Vec::new();
    if let Some(m) = cfg.at("sources").and_then(Value::as_mapping) {
        for (name, scfg) in m {
            if scfg.is_null() {
                continue;
            }
            let name = name
                .as_str()
                .ok_or_else(|| anyhow!("source names must be strings"))?;
            let source = if let Some(factory) = opts.factories.sources.get(scfg.str_or("kind", ""))
            {
                factory(name, scfg)?
            } else {
                create_source(name, scfg)?
            };
            let source = source_contract::wrap(source, scfg)?;
            source
                .validate_robot(&robot)
                .with_context(|| format!("source {name}"))?;
            sources.push(source);
        }
    }
    for source in opts.extra_sources {
        source
            .validate_robot(&robot)
            .with_context(|| format!("source {}", source.name()))?;
        sources.push(source);
    }
    composition::validate_source_contracts(
        &robot,
        &info.capabilities,
        &sources,
        &opts.action_adapters,
    )?;
    if opts.load_models {
        composition::verify_local_assets(cfg)?;
        let started = std::time::Instant::now();
        eprintln!(
            "[holodeploy] loading controller models (including SHA-256 and engine verification) ..."
        );
        controller.load().context("loading controller models")?;
        eprintln!(
            "[holodeploy] controller models ready after {:.3} s",
            started.elapsed().as_secs_f64()
        );
    }
    let info = controller.info();
    composition::validate_with_dependencies(cfg, &robot, &info, observation.is_some())?;
    composition::validate_adapters(cfg, &info.capabilities, &opts.action_adapters)?;
    composition::validate_source_contracts(
        &robot,
        &info.capabilities,
        &sources,
        &opts.action_adapters,
    )?;
    let process = opts.hal.is_none() && guard_mode(cfg)? == "process";
    let (hal, hal_kind) = match opts.hal {
        Some(h) => (Some(h), "external".to_string()),
        None if process => (None, format!("{} via holodeploy-guard", hal_kind(cfg))),
        None => {
            let kind = hal_kind(cfg);
            let hal = match opts.factories.hals.get(&kind) {
                Some(factory) => factory(&robot, section(cfg, "hal"))?,
                None => create_hal(&robot, cfg).context("hal")?,
            };
            (Some(hal), kind)
        }
    };
    let arbiter =
        CommandArbiter::for_sources(section(cfg, "arbiter"), &sources).context("arbiter")?;
    let arbiter_mode = arbiter.mode.name().to_string();
    let source_names = arbiter.source_names().to_vec();

    let runtime = &runtime_section(cfg)?;
    let control_hz = runtime
        .at("control_hz")
        .and_then(hd_core::config::as_f64)
        .unwrap_or(info.control_hz);
    let rec = section(cfg, "recording");
    let mut episode_root = None;
    let sink: Option<Box<dyn EpisodeSink>> = if rec.bool_or("enabled", false) {
        let mut rc = RecorderConfig::from_value(rec, control_hz).with_controller(&info);
        rc.base.robot = robot.name.clone();
        rc.base.profile = cfg.str_or("_source", "").to_string();
        episode_root = Some(rc.root.clone());
        if rec.at("cameras").is_some_and(|c| !c.is_null()) {
            log::warn!("recording.cameras is not supported by the Rust recorder (ignored)");
        }
        Some(Box::new(
            EpisodeRecorder::new(rc).context("episode recorder")?,
        ))
    } else {
        None
    };
    let mut lcfg = hd_runtime::LoopConfig::from_value(runtime);
    lcfg.guard = Some(section(cfg, "guard").clone());
    let mut control_loop = match hal {
        Some(hal) => {
            ControlLoop::with_config(robot.clone(), hal, controller, sources, arbiter, sink, lcfg)?
        }
        None => {
            let port = hd_guard::IpcGuard::new(ipc_config(cfg));
            ControlLoop::with_port(
                robot.clone(),
                Box::new(port),
                controller,
                sources,
                arbiter,
                sink,
                lcfg,
            )?
        }
    };
    control_loop.set_action_adapters(opts.action_adapters);
    let router = opts.command_router;
    if let Some(router) = router {
        control_loop.set_command_router(router);
    }
    // per-tick robot stream for the data collector (claw/architecture/collection_design.md §4)
    let mut robot_stream_endpoint = None;
    if let Some(ex) =
        hd_io::robot_stream::create_exporter(section(cfg, "robot_stream"), robot.num_joints())
            .context("robot_stream")?
    {
        robot_stream_endpoint = Some(ex.endpoint().to_string());
        control_loop.set_exporter(Box::new(ex));
    }
    // spoken status: keys to the holodeploy-voice process (local UDP; no DDS in this process)
    if let Some(a) = hd_io::announce::UdpAnnouncer::from_value(section(cfg, "announce")).context("announce")? {
        control_loop.set_announcer(Box::new(a));
    }
    let handle = control_loop.handle();
    handle.set_episode_root(episode_root.clone());

    let srv = section(cfg, "episode_server");
    let server = if srv.bool_or("enabled", false) {
        Some(EpisodeServer::from_value(Arc::new(handle.clone()), srv)?)
    } else {
        None
    };
    Ok(System {
        cfg: cfg.clone(),
        robot,
        controller_info: info,
        hal_kind,
        arbiter_mode,
        source_names,
        episode_root,
        control_loop: Some(control_loop),
        server,
        robot_stream_endpoint,
        handle,
    })
}

impl System {
    /// Thread-safe handle (events, status, stop); valid before and after spawn.
    pub fn handle(&self) -> LoopHandle {
        self.handle.clone()
    }

    /// Bound port of the episode server, if enabled.
    pub fn server_port(&self) -> Option<u16> {
        self.server.as_ref().map(|s| s.port())
    }

    /// One-line description printed by the CLI.
    pub fn describe(&self) -> String {
        format!(
            "robot={} controller={} ({}) hal={} arbiter={} sources={:?}",
            self.robot.name,
            self.controller_info.name,
            self.controller_info.kind,
            self.hal_kind,
            self.arbiter_mode,
            self.source_names
        )
    }

    /// Start the episode server and run the loop on its own (real-time) thread.
    /// `duration_s`: wall seconds (lockstep HALs: simulated seconds).
    pub fn spawn(&mut self, duration_s: Option<f64>) -> Result<RunningSystem> {
        let lp = self
            .control_loop
            .take()
            .ok_or_else(|| anyhow!("system already spawned"))?;
        let mut server = self.server.take();
        if let Some(s) = server.as_mut() {
            s.start()?;
        }
        let running = lp.spawn(duration_s)?;
        Ok(RunningSystem {
            handle: running.handle(),
            running,
            server,
        })
    }

    /// Run to completion (blocking).
    pub fn run(mut self, duration_s: Option<f64>) -> Result<RunSummary> {
        self.spawn(duration_s)?.join()
    }
}

/// A system whose loop runs on the `hd-control` thread.
pub struct RunningSystem {
    pub handle: LoopHandle,
    running: RunningLoop,
    server: Option<EpisodeServer>,
}

impl RunningSystem {
    pub fn handle(&self) -> LoopHandle {
        self.handle.clone()
    }

    pub fn is_finished(&self) -> bool {
        self.running.is_finished()
    }

    /// Wait for the loop to end (duration elapsed / stop requested / error),
    /// stop the server and summarize. A loop error is reported in
    /// [`RunSummary::error`] (the robot has been damped by then).
    pub fn join(self) -> Result<RunSummary> {
        self.join_loop().map(|(_, s)| s)
    }

    /// Like [`join`](Self::join) but also returns the finished loop for inspection.
    pub fn join_loop(mut self) -> Result<(ControlLoop, RunSummary)> {
        let r = self.running.join();
        if let Some(s) = self.server.as_mut() {
            s.stop();
        }
        let (lp, res) = r?;
        let summary = RunSummary::from_loop(&lp, res.err().map(|e| format!("{e:#}")));
        Ok((lp, summary))
    }

    /// Request a graceful (damped) stop and join.
    pub fn stop(self) -> Result<RunSummary> {
        hd_core::RuntimeHandle::request_stop(&self.handle);
        self.join()
    }
}

/// End-of-run statistics.
#[derive(Clone, Debug)]
pub struct RunSummary {
    pub ticks: u64,
    pub overruns: u64,
    pub max_step_ms: f64,
    pub mean_step_ms: f64,
    pub last_fault: Option<String>,
    pub transitions: Vec<String>,
    /// `tick()` duration
    pub step: LatencySummary,
    /// wake-up lateness (real-time pacing only)
    pub wake: LatencySummary,
    pub rt: RtSetup,
    pub status: StatusSnapshot,
    /// loop error (e.g. no robot state), None on a clean run
    pub error: Option<String>,
}

impl RunSummary {
    pub fn from_loop(lp: &ControlLoop, error: Option<String>) -> Self {
        let s: &LoopStats = lp.stats();
        Self {
            ticks: s.ticks,
            overruns: s.overruns,
            max_step_ms: s.max_step_ms,
            mean_step_ms: s.mean_step_ms,
            last_fault: s.last_fault.clone(),
            transitions: s.transitions.clone(),
            step: s.step_latency.summary(),
            wake: s.wake_latency.summary(),
            rt: lp.rt_setup().clone(),
            status: lp.status(),
            error,
        }
    }

    /// `ticks=.. overruns=.. max_step=..ms p99_step=..ms last_fault=..`
    pub fn status_line(&self) -> String {
        format!(
            "ticks={} overruns={} max_step={:.1}ms p99_step={:.2}ms mean_step={:.2}ms last_fault={}",
            self.ticks,
            self.overruns,
            self.max_step_ms,
            self.step.p99_us / 1e3,
            self.step.mean_us / 1e3,
            self.last_fault.as_deref().unwrap_or("None")
        )
    }
}
