//! HTTP episode / operator server (port of `collection/episode_server.py`).
//!
//! ```text
//! GET  /health                      liveness
//! GET  /status                      RuntimeHandle::status_json
//! GET  /episodes?limit=20           recent episodes (meta.json), newest first
//! POST /episodes/start   {task, instruction, operator}
//! POST /episodes/stop    {outcome?: success|failure|discarded}
//! POST /episodes/label   {outcome}   label the last finished episode
//! POST /episodes/discard
//! POST /events           {event}     motion events (standup/activate/zero_torque) are
//!                                    rejected (403) unless allow_motion_events;
//!                                    unknown events 400.
//! ```
//!
//! Every response is JSON with `Access-Control-Allow-Origin: *`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{anyhow, Result};
use hd_core::RuntimeHandle;
use serde_json::{json, Value as Json};
use tiny_http::{Header, Method, Response, Server};

use crate::util::{cfg_bool, cfg_f64, cfg_string};

/// Always accepted over HTTP.
pub const SAFE_EVENTS: [&str; 7] = ["estop", "damp", "hold", "takeover", "handback", "takeover_toggle", "reinit_heading"];
/// Accepted only with `allow_motion_events`.
pub const MOTION_EVENTS: [&str; 4] = ["standup", "activate", "stand", "zero_torque"];

/// Server configuration (profile `episode_server:` keys).
#[derive(Clone, Debug)]
pub struct EpisodeServerConfig {
    pub host: String,
    pub port: u16,
    pub allow_motion_events: bool,
}

impl Default for EpisodeServerConfig {
    fn default() -> Self {
        Self { host: "0.0.0.0".into(), port: 18080, allow_motion_events: false }
    }
}

impl EpisodeServerConfig {
    pub fn from_value(cfg: &serde_yaml::Value) -> Self {
        let d = Self::default();
        Self {
            host: cfg_string(cfg, "host", &d.host),
            port: cfg_f64(cfg, "port", d.port as f64) as u16,
            allow_motion_events: cfg_bool(cfg, "allow_motion_events", d.allow_motion_events),
        }
    }
}

/// HTTP API over a [`RuntimeHandle`].
pub struct EpisodeServer {
    server: Arc<Server>,
    handle: Arc<dyn RuntimeHandle>,
    allow_motion: bool,
    port: u16,
    running: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

/// Recent episodes' `meta.json` under `root`, newest (by directory name) first.
pub fn list_episodes(root: &std::path::Path, limit: usize) -> Vec<Json> {
    let Ok(rd) = std::fs::read_dir(root) else { return vec![] };
    let mut dirs: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join("meta.json").exists()).collect();
    dirs.sort();
    dirs.reverse();
    dirs.into_iter()
        .take(limit)
        .filter_map(|d| serde_json::from_str(&std::fs::read_to_string(d.join("meta.json")).ok()?).ok())
        .collect()
}

fn json_str(v: &Json) -> String {
    match v {
        Json::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Route one request: `(status, JSON body)`.
fn route(handle: &dyn RuntimeHandle, allow_motion: bool, method: &Method, url: &str, body: &Json) -> (u16, String) {
    let (path, query) = url.split_once('?').unwrap_or((url, ""));
    let ok = |v: Json| (200, v.to_string());
    let err = |code: u16, msg: String| (code, json!({ "error": msg }).to_string());
    match (method, path) {
        (Method::Get, "/health") => ok(json!({"ok": true})),
        (Method::Get, "/status") => (200, handle.status_json()),
        (Method::Get, "/episodes") => {
            let limit = query
                .split('&')
                .filter_map(|kv| kv.split_once('='))
                .find(|(k, _)| *k == "limit")
                .map(|(_, v)| v.parse::<usize>())
                .unwrap_or(Ok(20));
            match limit {
                Ok(l) => ok(Json::Array(handle.episode_root().map(|r| list_episodes(&r, l)).unwrap_or_default())),
                Err(_) => err(400, "limit must be an integer".into()),
            }
        }
        (Method::Post, "/episodes/start") => {
            let payload: BTreeMap<String, String> = ["task", "instruction", "operator"]
                .iter()
                .filter_map(|k| body.get(*k).map(|v| (k.to_string(), json_str(v))))
                .collect();
            handle.post_event("episode_start", payload);
            ok(json!({"queued": "episode_start"}))
        }
        (Method::Post, "/episodes/stop") => {
            let ev = match body.get("outcome").and_then(|o| o.as_str()) {
                Some("success") => "episode_success",
                Some("failure") => "episode_failure",
                Some("discarded") => "episode_discard",
                _ => "episode_stop",
            };
            handle.post_event(ev, BTreeMap::new());
            ok(json!({ "queued": ev }))
        }
        (Method::Post, "/episodes/label") => {
            let outcome = body.get("outcome").and_then(|o| o.as_str()).unwrap_or("");
            if !["success", "failure", "discarded"].contains(&outcome) {
                return err(400, "outcome must be success|failure|discarded".into());
            }
            if handle.episode_root().is_none() {
                return err(409, "recording disabled".into());
            }
            handle.label_last(outcome);
            ok(json!({ "labelled": outcome }))
        }
        (Method::Post, "/episodes/discard") => {
            handle.post_event("episode_discard", BTreeMap::new());
            ok(json!({"queued": "episode_discard"}))
        }
        (Method::Post, "/events") => {
            let ev = body.get("event").map(json_str).unwrap_or_default();
            if MOTION_EVENTS.contains(&ev.as_str()) && !allow_motion {
                return err(403, format!("'{ev}' not allowed over HTTP"));
            }
            if !SAFE_EVENTS.contains(&ev.as_str()) && !MOTION_EVENTS.contains(&ev.as_str()) {
                return err(400, format!("unknown event '{ev}'"));
            }
            handle.post_event(&ev, BTreeMap::new());
            ok(json!({ "queued": ev }))
        }
        _ => err(404, "not found".into()),
    }
}

impl EpisodeServer {
    /// Bind `host:port` (port 0 = ephemeral, see [`port`](Self::port)).
    pub fn new(handle: Arc<dyn RuntimeHandle>, cfg: &EpisodeServerConfig) -> Result<Self> {
        let server = Server::http((cfg.host.as_str(), cfg.port)).map_err(|e| anyhow!("episode server bind {}:{}: {e}", cfg.host, cfg.port))?;
        let port = server.server_addr().to_ip().map(|a| a.port()).unwrap_or(cfg.port);
        Ok(Self {
            server: Arc::new(server),
            handle,
            allow_motion: cfg.allow_motion_events,
            port,
            running: Arc::new(AtomicBool::new(false)),
            thread: None,
        })
    }

    pub fn from_value(handle: Arc<dyn RuntimeHandle>, cfg: &serde_yaml::Value) -> Result<Self> {
        Self::new(handle, &EpisodeServerConfig::from_value(cfg))
    }

    /// Bound port.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Serve in a background thread.
    pub fn start(&mut self) -> Result<()> {
        if self.thread.is_some() {
            return Ok(());
        }
        self.running.store(true, Ordering::SeqCst);
        let (server, handle, running, allow) = (self.server.clone(), self.handle.clone(), self.running.clone(), self.allow_motion);
        self.thread = Some(std::thread::Builder::new().name("episode-http".into()).spawn(move || {
            while running.load(Ordering::Relaxed) {
                let mut req = match server.recv_timeout(Duration::from_millis(100)) {
                    Ok(Some(r)) => r,
                    Ok(None) => continue,
                    Err(_) => break,
                };
                let mut raw = String::new();
                let body: Json = if req.as_reader().read_to_string(&mut raw).is_ok() && !raw.is_empty() {
                    serde_json::from_str(&raw).unwrap_or(Json::Object(Default::default()))
                } else {
                    Json::Object(Default::default())
                };
                let body = if body.is_object() { body } else { Json::Object(Default::default()) };
                let (code, text) = route(handle.as_ref(), allow, req.method(), req.url(), &body);
                let resp = Response::from_string(text)
                    .with_status_code(code)
                    .with_header(Header::from_bytes("Content-Type", "application/json").unwrap())
                    .with_header(Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap());
                let _ = req.respond(resp);
            }
        })?);
        Ok(())
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        self.server.unblock();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for EpisodeServer {
    fn drop(&mut self) {
        self.stop();
    }
}
