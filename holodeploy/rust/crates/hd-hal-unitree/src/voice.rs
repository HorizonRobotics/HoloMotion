//! `holodeploy-voice`: spoken status on the G1 loudspeaker (`announce:`; docs/rust.md
//! "Voice announcements"). Together with `holodeploy-guard` the only process that joins the
//! robot DDS: it alone initialises the ChannelFactory and holds the SDK `g1::AudioClient`.
//!
//! Others ask it over local UDP ([`serve`]): one JSON datagram `{"key": "HOLD"}` (mapped
//! through `phrases`) or `{"text": "..."}` (spoken as is), answered by one ack datagram
//! `{"ok": true, "queued": bool, "reason": "..."}`. [`Voice`] maps keys to phrases, skips
//! the same phrase within `min_interval_s`, queues at most 4 phrases (full -> dropped) for
//! its worker thread that makes the blocking `TtsMaker` RPC, and closes bounded. A missing
//! or hung voice service only affects this process.

use std::collections::HashMap;
use std::net::UdpSocket;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use hd_core::config::ValueExt;
use serde_json::{json, Value as Json};
use serde_yaml::Value;

/// `announce.endpoint` default (loopback only).
pub const DEFAULT_ENDPOINT: &str = "127.0.0.1:18090";

/// Default phrases (G1 `speaker_id` 0 speaks Chinese). `announce.phrases` overrides
/// or adds keys; an empty phrase mutes a key.
pub const DEFAULT_PHRASES: &[(&str, &str)] = &[
    ("ready", "准备就绪"),
    ("PASSIVE", "电机已释放"),
    ("DAMPING", "阻尼模式"),
    ("STANDUP", "开始起立"),
    ("HOLD", "站立保持"),
    ("ACTIVE", "进入全身控制模式"),
    ("STAND", "进入摇杆控制模式"),
    ("HOLD_PREPARE", "正在回站"),
    ("ESTOP", "紧急停止"),
    ("refused", "操作被拒绝"),
    ("guard_lost", "安全守护连接断开"),
    ("VR connected", "头显已连接"),
    ("VR disconnected", "头显已断开"),
    ("collection recording started", "开始录制"),
    ("collection recording stopped", "录制结束"),
    ("collection recording lost", "录制中断"),
    ("episode_started", "开始录制"),
    ("episode_stopped", "录制结束"),
    ("brain_ready", "大脑模型已就绪"),
];

/// `announce:` section (the voice process side; holodeploy-rs only reads `enabled` / `endpoint`).
#[derive(Clone, Debug)]
pub struct VoiceConfig {
    pub endpoint: String,
    pub speaker_id: i32,
    /// 0..=100 set once at start; None leaves the robot volume alone
    pub volume: Option<u8>,
    /// RPC timeout of the voice client
    pub timeout_s: f64,
    /// the same phrase is not repeated within this window
    pub min_interval_s: f64,
    pub phrases: HashMap<String, String>,
}

impl VoiceConfig {
    pub fn from_value(v: &Value) -> Result<Self> {
        let mut phrases: HashMap<String, String> =
            DEFAULT_PHRASES.iter().map(|(k, p)| (k.to_string(), p.to_string())).collect();
        if let Some(m) = v.at("phrases").and_then(Value::as_mapping) {
            for (k, p) in m {
                let (Some(k), Some(p)) = (k.as_str(), p.as_str().or(p.is_null().then_some(""))) else {
                    bail!("announce.phrases must map strings to strings");
                };
                phrases.insert(k.to_string(), p.to_string());
            }
        }
        let volume = match v.at("volume").filter(|x| !x.is_null()) {
            None => None,
            Some(x) => match x.as_u64() {
                Some(n) if n <= 100 => Some(n as u8),
                _ => bail!("announce.volume must be 0..=100"),
            },
        };
        let cfg = Self {
            endpoint: v.str_or("endpoint", DEFAULT_ENDPOINT).to_string(),
            speaker_id: v.at("speaker_id").and_then(Value::as_i64).unwrap_or(0) as i32,
            volume,
            timeout_s: v.f64_or("timeout_s", 2.0),
            min_interval_s: v.f64_or("min_interval_s", 1.0),
            phrases,
        };
        if !(cfg.timeout_s > 0.0 && cfg.min_interval_s >= 0.0) {
            bail!("announce.timeout_s must be > 0 and min_interval_s >= 0");
        }
        Ok(cfg)
    }
}

/// One request: a key mapped through `phrases`, or text spoken as is.
#[derive(Clone, Debug, PartialEq)]
pub enum Request {
    Key(String),
    Text(String),
}

impl Request {
    /// `{"key": ".."}` / `{"text": ".."}`.
    pub fn parse(datagram: &[u8]) -> Result<Self> {
        let v: Json = serde_json::from_slice(datagram)?;
        match (v.get("key").and_then(Json::as_str), v.get("text").and_then(Json::as_str)) {
            (Some(k), None) => Ok(Self::Key(k.into())),
            (None, Some(t)) if !t.is_empty() => Ok(Self::Text(t.into())),
            _ => bail!("expected {{\"key\": ..}} or {{\"text\": ..}}"),
        }
    }
}

/// See the module docs.
pub struct Voice {
    phrases: HashMap<String, String>,
    min_interval: Duration,
    last: Option<(String, Instant)>,
    tx: Option<SyncSender<String>>,
    worker: Option<JoinHandle<()>>,
    /// disconnected when the worker exits
    done: Receiver<()>,
    /// `close` waits this long (one RPC + margin), then leaves the worker behind
    close_wait: Duration,
}

impl Voice {
    /// G1 voice service on `nic` / `domain_id` (initialises the process ChannelFactory).
    pub fn g1(cfg: &VoiceConfig, domain_id: i32, nic: &str) -> Result<Self> {
        crate::note_factory(domain_id, nic);
        let tts = crate::ffi::bridge::new_tts(domain_id, nic, cfg.timeout_s as f32)?;
        if let Some(v) = cfg.volume {
            let rc = tts.set_volume(v);
            if rc != 0 {
                eprintln!("[voice] SetVolume({v}) failed, code {rc}");
            }
        }
        let speaker = cfg.speaker_id;
        Self::with_speaker(cfg, move |text| match tts.say(text, speaker) {
            0 => Ok(()),
            rc => bail!("TtsMaker failed, code {rc}"),
        })
    }

    /// Any speaker (tests, other robots). `speak` runs on the worker thread.
    pub fn with_speaker(
        cfg: &VoiceConfig,
        mut speak: impl FnMut(&str) -> Result<()> + Send + 'static,
    ) -> Result<Self> {
        let (tx, rx): (SyncSender<String>, Receiver<String>) = sync_channel(4);
        let (done_tx, done) = sync_channel::<()>(0);
        let worker = std::thread::Builder::new().name("voice-tts".into()).spawn(move || {
            let _done = done_tx;
            while let Ok(text) = rx.recv() {
                match speak(&text) {
                    Ok(()) => eprintln!("[voice] said '{text}'"),
                    Err(e) => eprintln!("[voice] '{text}': {e:#}"),
                }
            }
        })?;
        Ok(Self {
            phrases: cfg.phrases.clone(),
            min_interval: Duration::from_secs_f64(cfg.min_interval_s),
            last: None,
            tx: Some(tx),
            worker: Some(worker),
            done,
            close_wait: Duration::from_secs_f64(cfg.timeout_s + 0.5),
        })
    }

    /// Queue a request; never blocks. `Err(reason)`: not queued.
    pub fn submit(&mut self, req: &Request) -> std::result::Result<(), &'static str> {
        let text = match req {
            Request::Key(k) => match self.phrases.get(k) {
                None => return Err("unknown key"),
                Some(p) if p.is_empty() => return Err("muted"),
                Some(p) => p.clone(),
            },
            Request::Text(t) => t.clone(),
        };
        let now = Instant::now();
        if self.last.as_ref().is_some_and(|(t, at)| *t == text && now - *at < self.min_interval) {
            return Err("repeated");
        }
        let tx = self.tx.as_ref().ok_or("closed")?;
        tx.try_send(text.clone()).map_err(|_| "queue full")?;
        self.last = Some((text, now));
        Ok(())
    }

    /// Stop taking requests; queued phrases go out if the service answers, never
    /// waiting longer than one RPC timeout + 0.5 s.
    pub fn close(&mut self) {
        drop(self.tx.take());
        if let Some(w) = self.worker.take() {
            if self.done.recv_timeout(self.close_wait) == Err(RecvTimeoutError::Disconnected) {
                let _ = w.join();
            } else {
                eprintln!("[voice] voice service slow: not waiting for queued phrases");
            }
        }
    }
}

impl Drop for Voice {
    fn drop(&mut self) {
        self.close();
    }
}

/// The ack datagram for one received datagram.
pub fn handle(voice: &mut Voice, datagram: &[u8]) -> Json {
    match Request::parse(datagram) {
        Err(e) => json!({"ok": false, "queued": false, "reason": e.to_string()}),
        Ok(req) => match voice.submit(&req) {
            Ok(()) => json!({"ok": true, "queued": true}),
            Err(reason) => json!({"ok": true, "queued": false, "reason": reason}),
        },
    }
}

/// Serve `socket` until `stop` is set (checked every 200 ms): every datagram gets an ack.
pub fn serve(socket: &UdpSocket, voice: &mut Voice, stop: &AtomicBool) -> Result<()> {
    socket.set_read_timeout(Some(Duration::from_millis(200)))?;
    let mut buf = [0u8; 2048];
    while !stop.load(Ordering::Acquire) {
        let (n, peer) = match socket.recv_from(&mut buf) {
            Ok(r) => r,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted
                ) =>
            {
                continue
            }
            Err(e) => {
                eprintln!("[voice] recv: {e}");
                continue;
            }
        };
        let ack = handle(voice, &buf[..n]);
        let _ = socket.send_to(ack.to_string().as_bytes(), peer);
    }
    Ok(())
}

/// Bind `endpoint`; refuses anything but a loopback address.
pub fn bind(endpoint: &str) -> Result<UdpSocket> {
    let socket = UdpSocket::bind(endpoint)?;
    if !socket.local_addr()?.ip().is_loopback() {
        bail!("announce.endpoint {endpoint}: holodeploy-voice listens on loopback only");
    }
    Ok(socket)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn cfg(yaml: &str) -> VoiceConfig {
        VoiceConfig::from_value(&serde_yaml::from_str(yaml).unwrap()).unwrap()
    }

    fn collect(yaml: &str) -> (Voice, Arc<Mutex<Vec<String>>>) {
        let said = Arc::new(Mutex::new(vec![]));
        let s = said.clone();
        let v = Voice::with_speaker(&cfg(yaml), move |t| {
            s.lock().unwrap().push(t.to_string());
            Ok(())
        })
        .unwrap();
        (v, said)
    }

    #[test]
    fn maps_keys_dedupes_overrides_and_speaks_text() {
        let (mut v, said) = collect("{phrases: {HOLD: hold, ESTOP: ''}}");
        let k = |s: &str| Request::Key(s.into());
        assert_eq!(v.submit(&k("HOLD")), Ok(()));
        assert_eq!(v.submit(&k("HOLD")), Err("repeated"));
        assert_eq!(v.submit(&k("unknown notice")), Err("unknown key"));
        assert_eq!(v.submit(&k("ESTOP")), Err("muted"));
        assert_eq!(v.submit(&k("VR connected")), Ok(()));
        assert_eq!(v.submit(&Request::Text("你好".into())), Ok(()));
        v.close();
        assert_eq!(*said.lock().unwrap(), ["hold", "头显已连接", "你好"]);
    }

    #[test]
    fn full_queue_drops_and_close_does_not_wait_for_a_hung_service() {
        let mut v = Voice::with_speaker(&cfg("{timeout_s: 0.1, min_interval_s: 0}"), |_| {
            std::thread::sleep(Duration::from_secs(5));
            Ok(())
        })
        .unwrap();
        let results: Vec<_> = ["HOLD", "ACTIVE", "STAND", "ESTOP", "PASSIVE", "DAMPING", "STANDUP"]
            .iter()
            .map(|k| v.submit(&Request::Key((*k).into())))
            .collect();
        // one taken by the (hung) worker, 4 queued, the rest dropped
        assert!(results.iter().filter(|r| r.is_ok()).count() <= 5, "{results:?}");
        assert!(results.contains(&Err("queue full")), "{results:?}");
        let t = Instant::now();
        v.close();
        assert!(t.elapsed() < Duration::from_secs(1), "close took {:?}", t.elapsed());
    }

    #[test]
    fn udp_acks_every_datagram() {
        let (mut v, said) = collect("{}");
        let server = bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        let th = std::thread::spawn(move || {
            serve(&server, &mut v, &st).unwrap();
            v.close();
        });
        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let ask = |msg: &str| -> Json {
            client.send_to(msg.as_bytes(), addr).unwrap();
            let mut buf = [0u8; 512];
            let n = client.recv(&mut buf).unwrap();
            serde_json::from_slice(&buf[..n]).unwrap()
        };
        assert_eq!(ask(r#"{"key": "brain_ready"}"#), json!({"ok": true, "queued": true}));
        assert_eq!(ask(r#"{"key": "nope"}"#)["reason"], "unknown key");
        assert_eq!(ask("not json")["ok"], false);
        stop.store(true, Ordering::Release);
        th.join().unwrap();
        assert_eq!(*said.lock().unwrap(), ["大脑模型已就绪"]);
        assert!(bind("0.0.0.0:0").is_err(), "loopback only");
    }

    #[test]
    fn rejects_bad_volume() {
        let v = serde_yaml::from_str("{volume: 300}").unwrap();
        assert!(VoiceConfig::from_value(&v).is_err());
        let c = cfg("{}");
        assert!(c.volume.is_none() && c.endpoint == DEFAULT_ENDPOINT);
    }
}
