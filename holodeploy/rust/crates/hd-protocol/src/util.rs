//! Small shared helpers: clocks, host info, YAML config access.

use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_yaml::Value;

/// Seconds on a process-wide monotonic clock (Python `time.monotonic()` analogue).
pub fn monotonic_s() -> f64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Wall clock, seconds since the Unix epoch (Python `time.time()`).
pub fn unix_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Wall clock in nanoseconds (Python `time.time_ns()`).
pub fn unix_ns() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

/// `socket.gethostname()`.
pub fn hostname() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: buf is valid for buf.len() bytes; gethostname NUL-terminates on success.
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) };
    if rc != 0 {
        return String::new();
    }
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

/// Local time formatted with `strftime` (Python `time.strftime(fmt)`).
pub fn local_strftime(fmt: &str, unix: f64) -> String {
    let t = unix.floor() as libc::time_t;
    // SAFETY: zeroed tm is a valid out-parameter; localtime_r is thread-safe.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&t, &mut tm) };
    let cfmt = std::ffi::CString::new(fmt).unwrap_or_default();
    let mut buf = [0u8; 128];
    // SAFETY: buf/cfmt/tm are valid for the duration of the call.
    let n = unsafe {
        libc::strftime(
            buf.as_mut_ptr() as *mut libc::c_char,
            buf.len(),
            cfmt.as_ptr(),
            &tm,
        )
    };
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

/// String form of a scalar YAML value (strings, numbers, bools).
pub fn yaml_scalar_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(if *b { "True" } else { "False" }.to_string()),
        _ => None,
    }
}

/// Top-level string entry of a YAML mapping, stringifying numbers / bools.
pub fn cfg_string(cfg: &Value, key: &str, default: &str) -> String {
    cfg.get(key)
        .and_then(yaml_scalar_string)
        .unwrap_or_else(|| default.to_string())
}

/// Top-level numeric entry (numbers may arrive as strings after env expansion).
pub fn cfg_f64(cfg: &Value, key: &str, default: f64) -> f64 {
    cfg.get(key)
        .and_then(hd_core::config::as_f64)
        .unwrap_or(default)
}

pub fn cfg_bool(cfg: &Value, key: &str, default: bool) -> bool {
    cfg.get(key)
        .and_then(hd_core::config::as_bool)
        .unwrap_or(default)
}

/// Python `bool(cfg.get(key) or {})`-style optional sub-mapping.
pub fn cfg_map<'a>(cfg: &'a Value, key: &str) -> Option<&'a serde_yaml::Mapping> {
    cfg.get(key)
        .and_then(|v| v.as_mapping())
        .filter(|m| !m.is_empty())
}
