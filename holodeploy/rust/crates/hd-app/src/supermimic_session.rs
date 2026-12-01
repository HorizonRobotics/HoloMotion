use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::net::UnixDatagram;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{anyhow, ensure, Result};
use hd_core::config::{resolve_path, ValueExt};
use hd_core::{events, CommandSource, RobotState, SourceOutput, SourceRole};
use serde_json::{json, Value as Json};
use serde_yaml::Value;

use crate::supermimic_clip::SuperMimicClipSource;

struct Menu {
    path: PathBuf,
    inode: u64,
    alive: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    requests: mpsc::Receiver<String>,
}

impl Menu {
    fn start(path: PathBuf, status: Arc<Mutex<Json>>, ids: Vec<String>) -> Result<Self> {
        let socket = UnixDatagram::bind(&path)?;
        let inode = fs::symlink_metadata(&path)?.ino();
        let (sender, requests) = mpsc::sync_channel(8);
        let alive = Arc::new(AtomicBool::new(true));
        let running = alive.clone();
        let mut menu = Self {
            path,
            inode,
            alive,
            worker: None,
            requests,
        };
        fs::set_permissions(&menu.path, fs::Permissions::from_mode(0o600))?;
        socket.set_read_timeout(Some(Duration::from_millis(100)))?;
        socket.set_write_timeout(Some(Duration::from_millis(100)))?;
        let worker = std::thread::Builder::new()
            .name("session-menu".into())
            .spawn(move || {
                let mut buffer = [0u8; 1024];
                while running.load(Ordering::Acquire) {
                    let Ok((length, peer)) = socket.recv_from(&mut buffer) else {
                        continue;
                    };
                    let Some(peer) = peer.as_pathname() else {
                        continue;
                    };
                    let request = serde_json::from_slice::<Json>(&buffer[..length]);
                    let reply = match request {
                        Ok(request) if request["version"] == 1 => match request["op"].as_str() {
                            Some("status") => status.lock().unwrap().clone(),
                            Some("select") => {
                                let id = request["policy"].as_str().unwrap_or("");
                                if !ids.iter().any(|candidate| candidate == id) {
                                    json!({"version": 1, "error": "unknown policy"})
                                } else if sender.try_send(id.into()).is_err() {
                                    json!({"version": 1, "error": "request queue full"})
                                } else {
                                    json!({"version": 1, "queued": id, "requires_remote_A": true})
                                }
                            }
                            _ => json!({"version": 1, "error": "only status/select are supported"}),
                        },
                        _ => json!({"version": 1, "error": "invalid version-1 request"}),
                    };
                    if let Ok(bytes) = serde_json::to_vec(&reply) {
                        let _ = socket.send_to(&bytes, peer);
                    }
                }
            })?;
        menu.worker = Some(worker);
        Ok(menu)
    }
}

impl Drop for Menu {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        if fs::symlink_metadata(&self.path).is_ok_and(|metadata| metadata.ino() == self.inode) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub struct SessionClipSource {
    name: String,
    ids: Vec<String>,
    clips: Vec<SuperMimicClipSource>,
    selected: usize,
    mode: String,
    socket: PathBuf,
    menu: Option<Menu>,
    status: Arc<Mutex<Json>>,
    notice: String,
    finished: bool,
}

impl SessionClipSource {
    pub fn from_value(name: &str, config: &Value) -> Result<Self> {
        let entries = hd_controllers::session::entries(config)?;
        let mut ids = Vec::new();
        let mut clips = Vec::new();
        for entry in entries {
            clips.push(SuperMimicClipSource::from_value(name, &entry.clip)?);
            ids.push(entry.id);
        }
        let selected = ids
            .iter()
            .position(|id| id == config.str_or("initial_policy", ""))
            .unwrap();
        ensure!(
            !config.str_or("menu_socket", "").is_empty(),
            "session requires menu_socket"
        );
        let status = Arc::new(Mutex::new(
            json!({"version": 1, "policies": ids, "selected_policy": ids[selected], "mode": "PASSIVE", "notice": "press start, then R1 for walking"}),
        ));
        Ok(Self {
            name: name.into(),
            ids,
            clips,
            selected,
            mode: "PASSIVE".into(),
            socket: resolve_path(config.str_or("menu_socket", "")),
            menu: None,
            status,
            notice: String::new(),
            finished: false,
        })
    }

    fn publish_status(&self) {
        if let Ok(mut status) = self.status.try_lock() {
            status["selected_policy"] = Json::String(self.ids[self.selected].clone());
            status["mode"] = Json::String(self.mode.clone());
            status["notice"] = Json::String(self.notice.clone());
        }
    }
}

impl CommandSource for SessionClipSource {
    fn name(&self) -> &str {
        &self.name
    }
    fn role(&self) -> SourceRole {
        SourceRole::Human
    }
    fn policy_ids(&self) -> &[String] {
        &self.ids
    }
    fn select_policy(&mut self, id: &str) -> Result<()> {
        let selected = self
            .ids
            .iter()
            .position(|candidate| candidate == id)
            .ok_or_else(|| anyhow!("unknown clip policy: {id}"))?;
        self.selected = selected;
        self.clips[selected].notify_fsm(&self.mode);
        self.notice = format!("selected {id}; press remote A after centering sticks");
        self.publish_status();
        Ok(())
    }
    fn start(&mut self) -> Result<()> {
        ensure!(self.menu.is_none(), "session menu already started");
        self.menu = Some(Menu::start(
            self.socket.clone(),
            self.status.clone(),
            self.ids.clone(),
        )?);
        Ok(())
    }
    fn stop(&mut self) {
        self.menu = None;
    }
    fn poll(&mut self, state: Option<&RobotState>, now: i64) -> SourceOutput {
        self.publish_status();
        let mut output = self.clips[self.selected].poll(state, now);
        if output.events.iter().any(|event| event == events::HOLD) {
            output.events.retain(|event| event != events::HOLD);
            self.finished = true;
        }
        if self.finished && self.mode == "ACTIVE" {
            output.events.push(events::SESSION_CLIP_FINISHED.into());
        }
        if let Some(id) = self
            .menu
            .as_ref()
            .and_then(|menu| menu.requests.try_recv().ok())
        {
            output
                .events
                .push(format!("{}{id}", events::POLICY_SELECT_PREFIX));
        }
        output
    }
    fn notify_fsm(&mut self, mode: &str) {
        self.finished = false;
        self.mode = mode.into();
        self.clips[self.selected].notify_fsm(mode);
        self.publish_status();
    }
    fn notify_refused(&mut self, reason: &str) {
        self.notice = format!("refused: {reason}");
        self.publish_status();
    }
}
