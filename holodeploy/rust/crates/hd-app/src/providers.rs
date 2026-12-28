//! Static inference-provider checks for preflight (no model is loaded).
//!
//! For every ONNX Runtime session a controller will create, report the requested
//! execution provider and whether it can really be used:
//!
//! * `sonic`: `encoder+decoder` (`providers`) and `planner` (`planner.providers`,
//!   only when `planner.model` is set), both governed by `allow_cpu_fallback`;
//! * `onnx_tracker`, `holomotion_motion`: `policy` (`providers`, `allow_cpu_fallback`);
//! * `holomotion_link`: `policy` (string provider alias only, `allow_cpu_fallback`);
//! * `hold`: no sessions.
//!
//! Real profiles (`real = true`) fail when a session is CPU-only, when
//! `allow_cpu_fallback` is true, or when the requested GPU provider library (and its
//! dependency closure, e.g. cuDNN / TensorRT) cannot be loaded
//! ([`hd_infer::provider_loadable`], an `ldd` check that never `dlopen`s anything).
//! Non-real profiles always pass; the detail still says what would happen.
//!
//! Only depends on `hd-core`, `hd-infer` and `serde_yaml`.

use std::fmt;

#[cfg(feature = "onnx")]
use hd_core::config::as_bool;
use hd_core::config::{expand_env, ValueExt};
#[cfg(feature = "onnx")]
use hd_infer::Providers;
use serde_yaml::Value;

/// One preflight line: `[PASS] inference providers: <name> <detail>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderCheck {
    /// session name: `encoder+decoder`, `planner`, `policy`, or `controller`
    pub name: String,
    pub pass: bool,
    /// e.g. `tensorrt (loadable)`, `cpu (cpu-only on a real profile)`
    pub detail: String,
}

impl fmt::Display for ProviderCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] inference providers: {} {}",
            if self.pass { "PASS" } else { "FAIL" },
            self.name,
            self.detail
        )
    }
}

/// Same alias rules as the controllers: string alias, or a raw onnxruntime provider
/// list (best provider it contains); missing = cpu.
#[cfg(feature = "onnx")]
fn parse_providers(v: Option<&Value>) -> Result<Providers, String> {
    match v {
        None | Some(Value::Null) => Ok(Providers::Cpu),
        Some(Value::String(s)) => Providers::parse(s).map_err(|e| e.to_string()),
        Some(Value::Sequence(xs)) => {
            let names: Vec<&str> = xs.iter().filter_map(Value::as_str).collect();
            Ok(if names.contains(&"TensorrtExecutionProvider") {
                Providers::TensorRt
            } else if names.contains(&"CUDAExecutionProvider") {
                Providers::Cuda
            } else {
                Providers::Cpu
            })
        }
        Some(other) => Err(format!("providers must be a string or a list, got {other:?}")),
    }
}

#[cfg(feature = "onnx")]
fn check_session(name: &str, providers: Option<&Value>, allow_cpu_fallback: bool, real: bool) -> ProviderCheck {
    let mk = |pass: bool, detail: String| ProviderCheck { name: name.to_string(), pass, detail };
    let p = match parse_providers(providers) {
        Ok(p) => p,
        Err(e) => return mk(false, format!("invalid ({e})")),
    };
    let fallback = if allow_cpu_fallback { ", allow_cpu_fallback=true" } else { "" };
    if p == Providers::Cpu {
        return if real {
            mk(false, format!("cpu (cpu-only on a real profile{fallback})"))
        } else {
            mk(true, format!("cpu{}", if fallback.is_empty() { "" } else { " (allow_cpu_fallback=true)" }))
        };
    }
    let ep = p.ort_names()[0];
    match hd_infer::provider_loadable(ep) {
        Ok(()) if real && allow_cpu_fallback => {
            mk(false, format!("{p} (loadable, but allow_cpu_fallback must be false on a real profile)"))
        }
        Ok(()) => mk(true, format!("{p} (loadable{fallback})")),
        Err(why) if real => mk(false, format!("{p} (NOT loadable: {why}{fallback})")),
        Err(why) => {
            let then = if allow_cpu_fallback { "would fall back to the CPU" } else { "load will fail" };
            mk(true, format!("{p} (not loadable: {why}; {then})"))
        }
    }
}

/// Check every ONNX session of the (resolved) `controller:` config section. Also
/// accepts a whole profile (uses its `controller:` key). Env vars are expanded.
pub fn check_providers(controller_cfg: &Value, real: bool) -> Vec<ProviderCheck> {
    let raw = match controller_cfg.at("controller") {
        Some(config) if controller_cfg.at("kind").is_none() => config,
        _ => controller_cfg,
    };
    let resolved = expand_env(raw);
    let mut checks = if resolved.str_or("kind", "") == "supermimic_session" {
        match hd_controllers::session::entries(&resolved) {
            Ok(entries) => entries.into_iter().flat_map(|entry| {
                check_primary_providers(&entry.controller, real).into_iter().map(move |mut check| {
                    check.name = format!("policies.{}.{}", entry.id, check.name);
                    check
                })
            }).collect(),
            Err(error) => vec![ProviderCheck { name: "session".into(), pass: false, detail: error.to_string() }],
        }
    } else { check_primary_providers(&resolved, real) };
    match hd_controllers::joystick::walking_config(&resolved) {
        Ok(Some(walking)) => checks.extend(check_primary_providers(&walking, real).into_iter().map(|mut check| {
            check.name = format!("joystick.{}", check.name);
            check
        })),
        Ok(None) => {},
        Err(error) => checks.push(ProviderCheck { name: "joystick".into(), pass: false, detail: error.to_string() }),
    }
    checks
}

#[cfg(feature = "onnx")]
fn check_primary_providers(controller_cfg: &Value, real: bool) -> Vec<ProviderCheck> {
    let raw = match controller_cfg.at("controller") {
        Some(c) if controller_cfg.at("kind").is_none() => c,
        _ => controller_cfg,
    };
    let cfg = expand_env(raw);
    let allow = cfg.at("allow_cpu_fallback").and_then(as_bool).unwrap_or(false);
    if matches!(cfg.str_or("kind", ""), "supermimic_mlp" | "supermimic_transformer" | "supermimic_heft" | "holomotion_1_5")
        && (!matches!(cfg.at("providers"), None | Some(Value::String(_))) || allow)
    {
        return vec![ProviderCheck { name: "policy".into(), pass: false,
            detail: "SuperMimic requires an explicit provider alias without fallback".into() }];
    }
    let kind = cfg.str_or("kind", "");
    if matches!(kind, "holomotion_link" | "holomotion_v21_flow")
        && !matches!(cfg.at("providers"), None | Some(Value::Null) | Some(Value::String(_)))
    {
        return vec![ProviderCheck {
            name: "policy".into(),
            pass: false,
            detail: format!("invalid ({kind} providers must be cpu | cuda | tensorrt)"),
        }];
    }
    match cfg.str_or("kind", "") {
        "sonic" => {
            let mut out = vec![check_session("encoder+decoder", cfg.at("providers"), allow, real)];
            let planner = cfg.at("planner");
            let has_planner = planner
                .and_then(|p| p.at("model"))
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            if has_planner {
                out.push(check_session("planner", planner.and_then(|p| p.at("providers")), allow, real));
            }
            out
        }
        "onnx_tracker" | "holomotion_motion" | "holomotion_link" | "holomotion_v21_flow" | "supermimic_mlp" | "supermimic_transformer" | "supermimic_heft" | "holomotion_1_5" => vec![check_session("policy", cfg.at("providers"), allow, real)],
        "hold" => vec![ProviderCheck {
            name: "controller".into(),
            pass: true,
            detail: "hold (no ONNX sessions)".into(),
        }],
        other => vec![ProviderCheck {
            name: "controller".into(),
            pass: false,
            detail: format!("unknown controller kind '{other}'"),
        }],
    }
}

#[cfg(not(feature = "onnx"))]
fn check_primary_providers(controller_cfg: &Value, _real: bool) -> Vec<ProviderCheck> {
    let cfg = controller_cfg.at("controller").unwrap_or(controller_cfg);
    let kind = cfg.str_or("kind", "");
    vec![ProviderCheck {
        name: "controller".into(),
        pass: kind == "hold",
        detail: if kind == "hold" { "hold (no inference sessions)".into() }
            else { format!("controller '{kind}' requires an inference feature") },
    }]
}

#[cfg(all(test, feature = "onnx"))]
mod tests {
    use super::*;

    fn yaml(s: &str) -> Value {
        serde_yaml::from_str(s).unwrap()
    }

    #[test]
    fn cpu_only_fails_on_real_and_passes_in_sim() {
        let c = yaml("kind: sonic\nproviders: cpu\nplanner: {model: p.onnx, providers: cpu}");
        let real = check_providers(&c, true);
        assert_eq!(real.len(), 2);
        assert!(real.iter().all(|r| !r.pass), "{real:?}");
        assert_eq!(real[1].to_string(), "[FAIL] inference providers: planner cpu (cpu-only on a real profile)");
        let sim = check_providers(&c, false);
        assert!(sim.iter().all(|r| r.pass), "{sim:?}");
        assert_eq!(sim[0].to_string(), "[PASS] inference providers: encoder+decoder cpu");
    }

    #[test]
    fn planner_only_checked_when_configured_and_fallback_flag() {
        let c = yaml("kind: sonic\nproviders: tensorrt\nallow_cpu_fallback: true\nplanner: {model: ''}");
        let r = check_providers(&c, true);
        assert_eq!(r.len(), 1);
        assert!(!r[0].pass, "{r:?}"); // allow_cpu_fallback or not loadable: fails either way
        assert!(r[0].detail.contains("allow_cpu_fallback"), "{r:?}");
        let loadable = hd_infer::provider_loadable("TensorrtExecutionProvider").is_ok();
        let r = check_providers(&yaml("kind: sonic\nproviders: tensorrt"), true);
        assert_eq!(r[0].pass, loadable, "{r:?}");
    }

    #[test]
    fn holomotion_link_provider_gates() {
        let cpu = yaml("kind: holomotion_link\nproviders: cpu");
        let sim = check_providers(&cpu, false);
        assert_eq!(sim.len(), 1);
        assert_eq!(sim[0].name, "policy");
        assert!(sim[0].pass, "{sim:?}");
        let real = check_providers(&cpu, true);
        assert!(!real[0].pass && real[0].detail.contains("cpu-only"), "{real:?}");
        for provider in ["cuda", "tensorrt"] {
            let profile = yaml(&format!("controller: {{kind: holomotion_link, providers: {provider}}}"));
            let real = check_providers(&profile, true);
            let parsed = Providers::parse(provider).unwrap();
            assert_eq!(real[0].pass, hd_infer::provider_loadable(parsed.ort_names()[0]).is_ok(), "{real:?}");
            assert!(check_providers(&profile, false)[0].pass);
            let fallback = yaml(&format!("kind: holomotion_link\nproviders: {provider}\nallow_cpu_fallback: true"));
            assert!(!check_providers(&fallback, true)[0].pass);
        }
        let invalid = check_providers(&yaml("kind: holomotion_link\nproviders: rocm"), false);
        assert!(!invalid[0].pass && invalid[0].detail.starts_with("invalid"), "{invalid:?}");
        for value in ["[CUDAExecutionProvider, CPUExecutionProvider]", "[]", "{}", "true", "42"] {
            let invalid = check_providers(&yaml(&format!("kind: holomotion_link\nproviders: {value}")), false);
            assert!(!invalid[0].pass && invalid[0].detail.starts_with("invalid"), "{invalid:?}");
        }
    }

    #[test]
    fn other_kinds() {
        let r = check_providers(&yaml("kind: onnx_tracker\nproviders: [CUDAExecutionProvider, CPUExecutionProvider]"), false);
        assert_eq!(r[0].name, "policy");
        assert!(r[0].detail.starts_with("cuda"), "{r:?}");
        assert!(check_providers(&yaml("kind: hold"), true)[0].pass);
        assert!(!check_providers(&yaml("kind: nope"), false)[0].pass);
        // whole profile + bad alias
        let r = check_providers(&yaml("controller: {kind: onnx_tracker, providers: rocm}"), false);
        assert!(!r[0].pass && r[0].detail.starts_with("invalid"), "{r:?}");
    }
}
