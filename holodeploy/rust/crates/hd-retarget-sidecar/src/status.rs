//! Status file (readiness / health), written atomically (tmp + rename); same format and
//! states as `python/holodeploy/retarget/status.py`, read by `ops/runtime/holodeploy_runtime.sh`.
//!
//! States: `warming`, `ready` (sockets open, no usable skeleton yet), `streaming`,
//! `stale` (skeleton stale / tracking lost / coordinate space refused; `detail` says
//! which), `error` (fatal init error, exit code 3), `stopped` (clean exit). Written on
//! every state change and once a second.

use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::util::{mono_ns, realtime_s};

pub const STATES: [&str; 6] = ["warming", "ready", "streaming", "stale", "error", "stopped"];

/// `$XDG_RUNTIME_DIR/holodeploy/retarget.status.json`, else `/tmp/holodeploy-<uid>/...`.
pub fn default_status_path() -> PathBuf {
    if let Ok(run) = std::env::var("XDG_RUNTIME_DIR") {
        if !run.is_empty() && Path::new(&run).is_dir() {
            return Path::new(&run).join("holodeploy").join("retarget.status.json");
        }
    }
    // SAFETY: getuid has no preconditions.
    let uid = unsafe { libc::getuid() };
    PathBuf::from(format!("/tmp/holodeploy-{uid}")).join("retarget.status.json")
}

pub struct StatusFile {
    pub path: Option<PathBuf>,
    started: f64,
    pub state: String,
    pub errors: u64,
}

impl StatusFile {
    /// `None` = no status file.
    pub fn new(path: Option<PathBuf>) -> Self {
        if let Some(p) = &path {
            if let Some(dir) = p.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
        }
        StatusFile {
            path,
            started: realtime_s(),
            state: String::new(),
            errors: 0,
        }
    }

    /// Write `state` + `fields` (a JSON object); I/O errors are counted, never fatal.
    pub fn write(&mut self, state: &str, fields: Value) {
        assert!(STATES.contains(&state), "unknown status state {state}");
        self.state = state.to_string();
        let Some(path) = &self.path else { return };
        let mut doc = Map::new();
        doc.insert("pid".into(), json!(std::process::id()));
        doc.insert("state".into(), json!(state));
        doc.insert("updated_realtime".into(), json!(realtime_s()));
        doc.insert("updated_monotonic".into(), json!(mono_ns() as f64 * 1e-9));
        doc.insert("started_realtime".into(), json!(self.started));
        if let Value::Object(m) = fields {
            doc.extend(m);
        }
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
        let ok = std::fs::write(&tmp, Value::Object(doc).to_string())
            .and_then(|_| std::fs::rename(&tmp, path));
        if ok.is_err() {
            self.errors += 1;
        }
    }
}

pub fn read_status(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}
