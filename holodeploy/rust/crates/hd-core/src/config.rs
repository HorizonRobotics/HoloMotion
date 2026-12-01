//! YAML profile loading, identical semantics to `python/holodeploy/core/config.py`:
//!
//! * `defaults:` either a list of files (merged in order, then the file itself on top)
//!   or a map `key -> file` where dotted keys nest (`sources.pico: sources/pico.yaml`);
//! * deep merge of mappings, later wins;
//! * `_source` = path of the top-level file;
//! * `${VAR:-default}`, `${VAR}`, `$VAR`, `~` expansion (applied by `load_profile`);
//! * `a.b.c=value` overrides with YAML-parsed values.
//!
//! The configs directory is shared with the Python implementation.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use regex::Regex;
use serde_yaml::{Mapping, Value};

/// Repository root (the directory containing `configs/`).
///
/// Order: `$HOLODEPLOY_ROOT`, first ancestor of the cwd with `configs/robots`, then the
/// compile-time location of this crate (`rust/crates/hd-core/../../..`).
pub fn repo_root() -> PathBuf {
    if let Ok(r) = std::env::var("HOLODEPLOY_ROOT") {
        return PathBuf::from(r);
    }
    if let Ok(cwd) = std::env::current_dir() {
        for a in cwd.ancestors() {
            if a.join("configs").join("robots").is_dir() {
                return a.to_path_buf();
            }
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap_or_else(|_| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
    })
}

pub fn config_root() -> PathBuf {
    repo_root().join("configs")
}

/// Expand `~`, `${VAR:-default}`, `${VAR}`, `$VAR` (unknown vars stay verbatim, like Python).
pub fn expand_str(s: &str) -> String {
    let re_def = Regex::new(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}").unwrap();
    let s = re_def.replace_all(s, |c: &regex::Captures| {
        std::env::var(&c[1]).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| c[2].to_string())
    });
    let re_var = Regex::new(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)").unwrap();
    let s = re_var.replace_all(&s, |c: &regex::Captures| {
        let name = c.get(1).or_else(|| c.get(2)).unwrap().as_str();
        std::env::var(name).unwrap_or_else(|_| c[0].to_string())
    });
    let s = s.into_owned();
    if s == "~" || s.starts_with("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return format!("{home}{}", &s[1..]);
        }
    }
    s
}

/// Recursively expand every string in a YAML value.
pub fn expand_env(v: &Value) -> Value {
    match v {
        Value::String(s) => {
            let e = expand_str(s);
            // keep type stability: an expanded string stays a string
            Value::String(e)
        }
        Value::Sequence(xs) => Value::Sequence(xs.iter().map(expand_env).collect()),
        Value::Mapping(m) => {
            Value::Mapping(m.iter().map(|(k, v)| (k.clone(), expand_env(v))).collect())
        }
        other => other.clone(),
    }
}

/// Resolve a config-relative path: absolute, else configs/, repo root, cwd.
pub fn resolve_path(p: &str) -> PathBuf {
    resolve_path_in(p, &config_root())
}

pub fn resolve_path_in(p: &str, root: &Path) -> PathBuf {
    let p = PathBuf::from(expand_str(p));
    if p.is_absolute() {
        return p;
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    for base in [root.to_path_buf(), repo_root(), cwd] {
        let c = base.join(&p);
        if c.exists() {
            return c;
        }
    }
    root.join(p)
}

pub fn deep_merge(base: &Value, over: &Value) -> Value {
    match (base, over) {
        (Value::Mapping(b), Value::Mapping(o)) => {
            let mut out = b.clone();
            for (k, v) in o {
                let merged = match out.get(k) {
                    Some(bv @ Value::Mapping(_)) if v.is_mapping() => deep_merge(bv, v),
                    _ => v.clone(),
                };
                out.insert(k.clone(), merged);
            }
            Value::Mapping(out)
        }
        (_, o) => o.clone(),
    }
}

fn nest(key: &str, v: Value) -> Value {
    key.rsplit('.').fold(v, |acc, part| {
        let mut m = Mapping::new();
        m.insert(Value::String(part.to_string()), acc);
        Value::Mapping(m)
    })
}

/// Load a YAML file with `defaults` composition (no env expansion).
pub fn load_yaml(path: &str) -> Result<Value> {
    load_yaml_in(path, &config_root())
}

pub fn load_yaml_in(path: &str, root: &Path) -> Result<Value> {
    let p = resolve_path_in(path, root);
    let text = std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
    let mut data: Value =
        serde_yaml::from_str(&text).with_context(|| format!("parsing {}", p.display()))?;
    if data.is_null() {
        data = Value::Mapping(Mapping::new());
    }
    let Value::Mapping(ref mut m) = data else { bail!("{}: top level must be a mapping", p.display()) };
    let defaults = m.remove("defaults");
    let mut merged = Value::Mapping(Mapping::new());
    match defaults {
        None | Some(Value::Null) => {}
        Some(Value::Sequence(items)) => {
            for it in items {
                let f = it.as_str().ok_or_else(|| anyhow!("defaults list entries must be paths"))?;
                merged = deep_merge(&merged, &load_yaml_in(f, root)?);
            }
        }
        Some(Value::Mapping(dm)) => {
            for (k, f) in dm {
                let k = k.as_str().ok_or_else(|| anyhow!("defaults keys must be strings"))?;
                let f = f.as_str().ok_or_else(|| anyhow!("defaults values must be paths"))?;
                merged = deep_merge(&merged, &nest(k, load_yaml_in(f, root)?));
            }
        }
        Some(_) => bail!("{}: `defaults` must be a list or a mapping", p.display()),
    }
    let mut merged = deep_merge(&merged, &data);
    if let Value::Mapping(ref mut mm) = merged {
        mm.insert("_source".into(), Value::String(p.display().to_string()));
    }
    Ok(merged)
}

/// Apply `a.b.c=value` overrides (value parsed as YAML).
pub fn apply_overrides(cfg: &Value, overrides: &[String]) -> Result<Value> {
    let mut cfg = cfg.clone();
    for o in overrides {
        let (key, raw) = o.split_once('=').ok_or_else(|| anyhow!("override '{o}' must be a.b=value"))?;
        let value: Value = serde_yaml::from_str(raw).unwrap_or(Value::String(raw.to_string()));
        let parts: Vec<&str> = key.split('.').collect();
        let mut node = &mut cfg;
        for part in &parts[..parts.len() - 1] {
            if !node.is_mapping() {
                *node = Value::Mapping(Mapping::new());
            }
            let m = node.as_mapping_mut().unwrap();
            if !m.contains_key(*part) {
                m.insert(Value::String(part.to_string()), Value::Mapping(Mapping::new()));
            }
            node = m.get_mut(*part).unwrap();
        }
        if !node.is_mapping() {
            *node = Value::Mapping(Mapping::new());
        }
        node.as_mapping_mut().unwrap().insert(Value::String(parts[parts.len() - 1].to_string()), value);
    }
    Ok(cfg)
}

/// Load a profile: compose, override, expand environment (same as Python `load_profile`).
pub fn load_profile(path: &str, overrides: &[String]) -> Result<Value> {
    let cfg = apply_overrides(&load_yaml(path)?, overrides)?;
    Ok(expand_env(&cfg))
}

// ---------------------------------------------------------------- typed getters
/// Convenience accessors on YAML values (dotted paths).
pub trait ValueExt {
    fn at(&self, path: &str) -> Option<&Value>;
    fn f64_or(&self, path: &str, d: f64) -> f64;
    fn i64_or(&self, path: &str, d: i64) -> i64;
    fn bool_or(&self, path: &str, d: bool) -> bool;
    fn str_or<'a>(&'a self, path: &str, d: &'a str) -> &'a str;
    fn f64_vec(&self, path: &str) -> Option<Vec<f64>>;
}

/// Parse numbers that may have come through env expansion as strings.
pub fn as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

pub fn as_bool(v: &Value) -> Option<bool> {
    match v {
        Value::Bool(b) => Some(*b),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Some(true),
            "0" | "false" | "no" | "off" | "" => Some(false),
            _ => None,
        },
        Value::Number(n) => n.as_f64().map(|x| x != 0.0),
        _ => None,
    }
}

impl ValueExt for Value {
    fn at(&self, path: &str) -> Option<&Value> {
        let mut node = self;
        for part in path.split('.') {
            node = node.as_mapping()?.get(part)?;
        }
        Some(node)
    }
    fn f64_or(&self, path: &str, d: f64) -> f64 {
        self.at(path).and_then(as_f64).unwrap_or(d)
    }
    fn i64_or(&self, path: &str, d: i64) -> i64 {
        self.at(path).and_then(as_f64).map(|x| x as i64).unwrap_or(d)
    }
    fn bool_or(&self, path: &str, d: bool) -> bool {
        self.at(path).and_then(as_bool).unwrap_or(d)
    }
    fn str_or<'a>(&'a self, path: &str, d: &'a str) -> &'a str {
        self.at(path).and_then(|v| v.as_str()).unwrap_or(d)
    }
    fn f64_vec(&self, path: &str) -> Option<Vec<f64>> {
        self.at(path)?.as_sequence()?.iter().map(as_f64).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_expansion() {
        std::env::remove_var("HD_TEST_X");
        assert_eq!(expand_str("${HD_TEST_X:-a/b}"), "a/b");
        std::env::set_var("HD_TEST_X", "zz");
        assert_eq!(expand_str("${HD_TEST_X:-a/b}/c"), "zz/c");
        assert_eq!(expand_str("$HD_TEST_X/${HD_TEST_X}"), "zz/zz");
        assert_eq!(expand_str("$HD_NOPE_Y"), "$HD_NOPE_Y");
    }

    #[test]
    fn overrides_nest() {
        let v: Value = serde_yaml::from_str("a: {b: 1}").unwrap();
        let v = apply_overrides(&v, &["a.c=2".into(), "x.y.z=[1, 2]".into()]).unwrap();
        assert_eq!(v.f64_or("a.b", 0.0), 1.0);
        assert_eq!(v.f64_or("a.c", 0.0), 2.0);
        assert_eq!(v.f64_vec("x.y.z").unwrap(), vec![1.0, 2.0]);
    }

}
