//! Profile helpers shared by `holodeploy-guard` and `holodeploy-rs`: HAL kind, real-robot /
//! shadow detection, guard mode and the guard's settings.

use std::path::PathBuf;

use anyhow::{anyhow, Result};
use hd_core::config::{as_bool, as_f64, expand_str, ValueExt};
use serde_yaml::Value;

use crate::core::GuardConfig;
use crate::ipc::default_socket_path;
use crate::server::ServerConfig;

fn section<'a>(cfg: &'a Value, key: &str) -> &'a Value {
    static NULL: Value = Value::Null;
    cfg.at(key).unwrap_or(&NULL)
}

/// HAL kind of a profile: `hal.kind`, else `robot.transport.kind`, else `mujoco`.
pub fn hal_kind(cfg: &Value) -> String {
    cfg.at("hal.kind")
        .and_then(Value::as_str)
        .or_else(|| cfg.at("robot.transport.kind").and_then(Value::as_str))
        .unwrap_or("mujoco")
        .to_string()
}

/// Network interface of a profile (`hal.network_interface`, else the robot transport's).
pub fn network_interface(cfg: &Value) -> Option<String> {
    cfg.at("hal.network_interface")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| cfg.at("robot.transport.network_interface").and_then(Value::as_str))
        .map(String::from)
}

/// True when the profile drives a real robot: any HAL other than `mujoco`/`null`
/// that is not bound to the loopback interface (`lo` = DDS simulator).
pub fn is_real_robot(cfg: &Value) -> bool {
    let kind = hal_kind(cfg);
    !matches!(kind.as_str(), "mujoco" | "null") && network_interface(cfg).as_deref() != Some("lo")
}

/// `hal.shadow: true` on a `unitree_hg` HAL: subscribe only, never publish lowcmd.
pub fn is_shadow(cfg: &Value) -> bool {
    hal_kind(cfg) == "unitree_hg" && cfg.at("hal.shadow").and_then(as_bool).unwrap_or(false)
}

/// Real robot AND commands would actually be published (not shadow mode).
pub fn is_actuating(cfg: &Value) -> bool {
    is_real_robot(cfg) && !is_shadow(cfg)
}

/// `guard.mode`: `embedded` (default; guard core inside the policy process) or
/// `process` (separate `holodeploy-guard`).
pub fn guard_mode(cfg: &Value) -> Result<String> {
    let m = cfg.str_or("guard.mode", "embedded");
    match m {
        "embedded" | "process" => Ok(m.to_string()),
        other => Err(anyhow!("guard.mode must be `embedded` or `process`, got {other:?}")),
    }
}

/// Parse a CPU list given as int, list or string ("2,3").
pub fn cpu_list(v: Option<&Value>) -> Result<Vec<usize>> {
    Ok(match v {
        None | Some(Value::Null) => vec![],
        Some(Value::Sequence(s)) => s.iter().filter_map(as_f64).map(|c| c as usize).collect(),
        Some(Value::String(s)) => s
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| t.parse::<usize>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| anyhow!("expected CPU numbers like \"2,3\", got {s:?}"))?,
        Some(v) => as_f64(v).map(|c| vec![c as usize]).unwrap_or_default(),
    })
}

/// Guard socket path (`guard.socket`, else [`default_socket_path`]).
pub fn socket_path(cfg: &Value) -> PathBuf {
    match cfg.at("guard.socket").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        Some(p) => PathBuf::from(expand_str(p)),
        None => default_socket_path(),
    }
}

/// Control rate the guard runs at: `runtime.control_hz`, else `guard.control_hz`, else 50.
pub fn control_hz(cfg: &Value) -> f64 {
    cfg.at("runtime.control_hz").and_then(as_f64).or_else(|| cfg.at("guard.control_hz").and_then(as_f64)).unwrap_or(50.0)
}

/// [`GuardConfig`] of a profile. Shadow HALs (`hal.shadow: true`) never command
/// torque, so the motion board never enables the motors: the enable-state check
/// (`motor_mode_check`) is forced off there (it would fault every virtual STANDUP);
/// motor error flags are still supervised.
pub fn guard_config(cfg: &Value) -> GuardConfig {
    let mut g = GuardConfig::from_values(section(cfg, "runtime"), section(cfg, "guard"));
    if cfg.at("hal.shadow").and_then(as_bool).unwrap_or(false) {
        g.motor_mode_check = false;
    }
    g
}

/// [`ServerConfig`] of a profile.
pub fn server_config(cfg: &Value) -> Result<ServerConfig> {
    let g = section(cfg, "guard");
    let log = match g.at("event_log").and_then(Value::as_str) {
        Some("") | Some("none") => None,
        Some(p) => Some(PathBuf::from(expand_str(p))),
        None => Some(PathBuf::from(expand_str("${HOLODEPLOY_DATA:-~/holodeploy_data}/guard/events.jsonl"))),
    };
    Ok(ServerConfig {
        socket: socket_path(cfg),
        control_hz: control_hz(cfg),
        rt_priority: g.i64_or("rt_priority", 0) as i32,
        cpu_affinity: cpu_list(g.at("cpu_affinity"))?,
        spin_us: g.f64_or("spin_us", 80.0),
        shadow: is_shadow(cfg),
        event_log: log,
        status_every_s: g.f64_or("status_every_s", 5.0),
    })
}
