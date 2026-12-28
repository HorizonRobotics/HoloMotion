//! Sidecar configuration: `configs/retarget/holoretarget.yaml`, the same file and rules
//! as the Python sidecar (`python/holodeploy/retarget/config.py`): unknown keys are errors,
//! `skeleton` / `reference` may be given partially, `holoretarget:` is
//! [`hd_retarget::RetargetConfig`]. Python-only keys (`holoretarget_root`,
//! `warp_cache_dir`, `warp_device`) are accepted and ignored.

use std::path::Path;

use anyhow::{bail, Context, Result};
use hd_retarget::RetargetConfig;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Bind,
    Connect,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Bind => "bind",
            Mode::Connect => "connect",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Endpoint {
    pub endpoint: String,
    pub mode: Mode,
    pub topic: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Sanity {
    /// Plausible pelvis height of the reference (m); outside: counted + logged.
    pub root_z_min: f64,
    pub root_z_max: f64,
    /// rad, against the MJCF joint limits; outside: counted.
    pub joint_limit_tol: f64,
}

impl Default for Sanity {
    fn default() -> Self {
        Sanity {
            root_z_min: 0.3,
            root_z_max: 1.3,
            joint_limit_tol: 1e-3,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SidecarConfig {
    pub skeleton: Endpoint,
    pub reference: Endpoint,
    pub rate_hz: f64,
    pub stale_timeout_s: f64,
    /// No new skeleton since the last tick: re-run the IK on the newest pose (true) or
    /// repeat the last qpos (false).
    pub rerun_on_repeat: bool,
    /// > 0: retarget the skeleton interpolated at `now - interp_delay_ms` on the
    /// frame_seq clock (see `core.rs`) instead of the newest one; 0 = newest wins.
    pub interp_delay_ms: f64,
    pub accept_coordinate_spaces: Vec<u8>,
    pub reset_on_coordinate_space_change: bool,
    pub max_abs_position_m: f64,
    pub warmup_iterations: u32,
    pub log_every_s: f64,
    pub sndhwm: i32,
    pub holoretarget: RetargetConfig,
    pub sanity: Sanity,
}

impl Default for SidecarConfig {
    fn default() -> Self {
        SidecarConfig {
            skeleton: Endpoint {
                endpoint: "tcp://127.0.0.1:6003".into(),
                mode: Mode::Connect,
                topic: "body_poses".into(),
            },
            reference: Endpoint {
                endpoint: "tcp://127.0.0.1:6002".into(),
                mode: Mode::Bind,
                topic: "reference_qpos".into(),
            },
            rate_hz: 50.0,
            stale_timeout_s: 0.2,
            rerun_on_repeat: true,
            interp_delay_ms: 30.0,
            accept_coordinate_spaces: vec![0, 1, 2],
            reset_on_coordinate_space_change: true,
            max_abs_position_m: 100.0,
            warmup_iterations: 100,
            log_every_s: 5.0,
            sndhwm: 4,
            holoretarget: RetargetConfig::default(),
            sanity: Sanity::default(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EndpointPatch {
    endpoint: Option<String>,
    mode: Option<String>,
    topic: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct RawConfig {
    skeleton: Option<EndpointPatch>,
    reference: Option<EndpointPatch>,
    rate_hz: Option<f64>,
    stale_timeout_s: Option<f64>,
    rerun_on_repeat: Option<bool>,
    interp_delay_ms: Option<f64>,
    accept_coordinate_spaces: Option<Vec<i64>>,
    reset_on_coordinate_space_change: Option<bool>,
    max_abs_position_m: Option<f64>,
    warmup_iterations: Option<u32>,
    log_every_s: Option<f64>,
    sndhwm: Option<i32>,
    // Python backend only (accepted, ignored)
    #[allow(dead_code)]
    holoretarget_root: Option<String>,
    #[allow(dead_code)]
    warp_cache_dir: Option<String>,
    #[allow(dead_code)]
    warp_device: Option<String>,
    holoretarget: Option<RetargetConfig>,
    // Rust sidecar opt-in; kept outside the shared Python HoloRetargetConfig keys.
    rust_auto_leg_length_norm: Option<bool>,
    sanity: Option<Sanity>,
}

fn patch(base: &mut Endpoint, p: Option<EndpointPatch>, key: &str) -> Result<()> {
    let Some(p) = p else { return Ok(()) };
    if let Some(e) = p.endpoint {
        base.endpoint = e;
    }
    if let Some(t) = p.topic {
        base.topic = t;
    }
    if let Some(m) = p.mode {
        base.mode = match m.as_str() {
            "bind" => Mode::Bind,
            "connect" => Mode::Connect,
            other => bail!("{key}.mode must be bind|connect, got {other:?}"),
        };
    }
    Ok(())
}

/// `~` and `$VAR` / `${VAR}` expansion (Python `os.path.expanduser(os.path.expandvars(..))`;
/// unknown variables are left as is).
pub fn expand(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find('$') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        let (name, tail) = if let Some(b) = after.strip_prefix('{') {
            match b.find('}') {
                Some(e) => (&b[..e], &b[e + 1..]),
                None => ("", after),
            }
        } else {
            let e = after
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(after.len());
            (&after[..e], &after[e..])
        };
        match std::env::var(name) {
            Ok(v) if !name.is_empty() => {
                out.push_str(&v);
                rest = tail;
            }
            _ => {
                out.push('$');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    if out == "~" || out.starts_with("~/") {
        if let Ok(home) = std::env::var("HOME") {
            out = format!("{home}{}", &out[1..]);
        }
    }
    out
}

impl SidecarConfig {
    pub fn from_yaml_str(text: &str) -> Result<Self> {
        let v: serde_yaml::Value =
            serde_yaml::from_str(text).context("retarget config is not YAML")?;
        let raw: RawConfig = if v.is_null() {
            RawConfig::default()
        } else {
            serde_yaml::from_value(v)?
        };
        let mut c = SidecarConfig::default();
        patch(&mut c.skeleton, raw.skeleton, "skeleton")?;
        patch(&mut c.reference, raw.reference, "reference")?;
        if let Some(v) = raw.rate_hz {
            c.rate_hz = v;
        }
        if let Some(v) = raw.stale_timeout_s {
            c.stale_timeout_s = v;
        }
        if let Some(v) = raw.rerun_on_repeat {
            c.rerun_on_repeat = v;
        }
        if let Some(v) = raw.interp_delay_ms {
            c.interp_delay_ms = v;
        }
        if let Some(v) = raw.accept_coordinate_spaces {
            c.accept_coordinate_spaces = v
                .into_iter()
                .map(|x| {
                    u8::try_from(x)
                        .with_context(|| format!("accept_coordinate_spaces: {x} out of range"))
                })
                .collect::<Result<_>>()?;
        }
        if let Some(v) = raw.reset_on_coordinate_space_change {
            c.reset_on_coordinate_space_change = v;
        }
        if let Some(v) = raw.max_abs_position_m {
            c.max_abs_position_m = v;
        }
        if let Some(v) = raw.warmup_iterations {
            c.warmup_iterations = v;
        }
        if let Some(v) = raw.log_every_s {
            c.log_every_s = v;
        }
        if let Some(v) = raw.sndhwm {
            c.sndhwm = v;
        }
        if let Some(mut h) = raw.holoretarget {
            h.asset_root = expand(&h.asset_root);
            c.holoretarget = h;
        }
        if let Some(enabled) = raw.rust_auto_leg_length_norm {
            c.holoretarget.auto_leg_length_norm = enabled;
        }
        if let Some(s) = raw.sanity {
            c.sanity = s;
        }
        c.validate()?;
        Ok(c)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_yaml_str(&text).with_context(|| format!("config {}", path.display()))
    }

    pub fn validate(&self) -> Result<()> {
        let positive = |x: f64| x > 0.0; // false for NaN
        if !positive(self.rate_hz) || !positive(self.stale_timeout_s) {
            bail!("rate_hz and stale_timeout_s must be > 0");
        }
        if !positive(self.log_every_s) {
            bail!("log_every_s must be > 0");
        }
        if !(0.0..=200.0).contains(&self.interp_delay_ms) {
            bail!("interp_delay_ms must be in 0..=200");
        }
        self.holoretarget.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_config_is_the_default() {
        let p = hd_core::config::repo_root().join("configs/retarget/holoretarget.yaml");
        assert_eq!(SidecarConfig::load(&p).unwrap(), SidecarConfig::default());
    }

    #[test]
    fn v21_config_only_enables_leg_normalization() {
        let dir = hd_core::config::repo_root().join("configs/retarget");
        let mut common = SidecarConfig::load(&dir.join("holoretarget.yaml")).unwrap();
        assert!(!common.holoretarget.auto_leg_length_norm);
        common.holoretarget.auto_leg_length_norm = true;
        assert_eq!(
            SidecarConfig::load(&dir.join("holoretarget_v21.yaml")).unwrap(),
            common
        );
    }

    #[test]
    fn partial_endpoints_unknown_keys_and_validation() {
        let c = SidecarConfig::from_yaml_str("skeleton: {endpoint: ipc:///tmp/x}\nrate_hz: 25\n")
            .unwrap();
        assert_eq!(c.skeleton.endpoint, "ipc:///tmp/x");
        assert_eq!(c.skeleton.mode, Mode::Connect);
        assert_eq!(c.rate_hz, 25.0);
        assert!(SidecarConfig::from_yaml_str("bogus: 1").is_err());
        assert!(SidecarConfig::from_yaml_str("skeleton: {port: 1}").is_err());
        assert!(SidecarConfig::from_yaml_str("reference: {mode: listen}").is_err());
        assert!(SidecarConfig::from_yaml_str("rate_hz: 0").is_err());
        assert!(
            SidecarConfig::from_yaml_str("holoretarget: {target_table: ik_match_table1}").is_err()
        );
        assert!(SidecarConfig::from_yaml_str("holoretarget: {bogus: 1}").is_err());
        assert_eq!(
            SidecarConfig::from_yaml_str("").unwrap(),
            SidecarConfig::default()
        );
        let c =
            SidecarConfig::from_yaml_str("warp_device: cuda:1\nholoretarget_root: /x\n").unwrap();
        assert_eq!(c, SidecarConfig::default());
    }

    #[test]
    fn expands_home_and_vars() {
        std::env::set_var("HD_RT_TEST_VAR", "abc");
        assert_eq!(expand("$HD_RT_TEST_VAR/x"), "abc/x");
        assert_eq!(expand("${HD_RT_TEST_VAR}y"), "abcy");
        assert_eq!(expand("$HD_RT_UNSET_VAR_Q/x"), "$HD_RT_UNSET_VAR_Q/x");
        let home = std::env::var("HOME").unwrap();
        assert_eq!(expand("~/a"), format!("{home}/a"));
    }
}
