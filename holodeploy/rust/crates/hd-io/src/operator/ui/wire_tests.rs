//! Blueprint UI over the real SDK session: a loopback headset (native wire) and a
//! fake holodeploy-collect HTTP API. Checks the published Blueprint / state, the task
//! menu round trip, refusal alerts, headsets without Blueprint support, and that a
//! slow collector never delays the control-thread `poll`.
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hd_core::{CommandSource, RobotState};
use parking_lot::Mutex;
use serde_json::{json, Value as Json};

use super::super::tests::snapshot;
use super::super::OperatorSource;
use super::model::*;

fn send(peer: &mut TcpStream, name: &str, payload: &Json) {
    let data = serde_json::to_vec(payload).unwrap();
    peer.write_all(&(name.len() as i32).to_le_bytes()).unwrap();
    peer.write_all(name.as_bytes()).unwrap();
    peer.write_all(&(data.len() as i32).to_le_bytes()).unwrap();
    peer.write_all(&data).unwrap();
}
fn receive(peer: &mut TcpStream) -> std::io::Result<(String, Vec<u8>)> {
    let mut len = [0; 4];
    peer.read_exact(&mut len)?;
    let mut name = vec![0; i32::from_le_bytes(len) as usize];
    peer.read_exact(&mut name)?;
    peer.read_exact(&mut len)?;
    let mut data = vec![0; i32::from_le_bytes(len) as usize];
    peer.read_exact(&mut data)?;
    Ok((String::from_utf8(name).unwrap(), data))
}
fn free_port() -> u16 { TcpListener::bind(("127.0.0.1", 0)).unwrap().local_addr().unwrap().port() }

#[derive(Clone)]
struct FakeCollector { status: Arc<Mutex<Json>>, selects: Arc<Mutex<Vec<String>>>, delay: Duration, port: u16 }
impl FakeCollector {
    fn start(delay: Duration) -> Self {
        let server = Arc::new(tiny_http::Server::http("127.0.0.1:0").unwrap());
        let port = server.server_addr().to_ip().unwrap().port();
        let me = FakeCollector { status: Arc::new(Mutex::new(Json::Null)), selects: Default::default(), delay, port };
        me.set(None, false);
        let c = me.clone();
        std::thread::spawn(move || {
            for mut req in server.incoming_requests() {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                std::thread::sleep(c.delay);
                let reply = match req.url() {
                    "/status/summary" => json!({"ok": true, "data": c.status.lock().clone()}),
                    "/tasks" => json!({"ok": true, "data": {"tasks": [
                        {"id": "pick_place_cup", "name": "Pick and place cup", "instruction": "a"},
                        {"id": "open_drawer", "name": "Open drawer", "instruction": "b"}]}}),
                    "/tasks/select" => {
                        let b: Json = serde_json::from_str(&body).unwrap();
                        assert_eq!(b["require_idle"], true, "headset selections are strict");
                        c.selects.lock().push(b["id"].as_str().unwrap().into());
                        json!({"ok": true, "data": {}})
                    }
                    _ => json!({"ok": false, "error": "unknown"}),
                };
                let _ = req.respond(tiny_http::Response::from_string(reply.to_string()));
            }
        });
        me
    }
    fn set(&self, collecting: Option<&str>, awaiting: bool) {
        let cur = collecting.map(|id| json!({"episode_id": id, "state": "collecting", "finished": false}));
        *self.status.lock() = json!({"server": {"recording_ready": true},
            "episodes": {"current_episode": cur, "awaiting_outcome": awaiting},
            "collector": {"pending_metadata": {"task_id": "pick_place_cup", "task_name": "Pick and place cup"}}});
    }
}

struct Headset { peer: TcpStream, rx: Arc<Mutex<Vec<(String, Json)>>>, seq: u64 }
impl Headset {
    fn connect(port: u16, blueprint: bool) -> Self {
        let mut peer = TcpStream::connect(("127.0.0.1", port)).unwrap();
        peer.set_nodelay(true).unwrap();
        let caps = if blueprint { json!(["xr_state_v1", "blueprint_v1"]) } else { json!(["xr_state_v1"]) };
        send(&mut peer, "Hello", &json!({"version": "2.0", "capabilities": caps}));
        let rx = Arc::new(Mutex::new(Vec::new()));
        let (mut reader, sink) = (peer.try_clone().unwrap(), rx.clone());
        std::thread::spawn(move || while let Ok((name, data)) = receive(&mut reader) {
            sink.lock().push((name, serde_json::from_slice(&data).unwrap_or(Json::Null)));
        });
        Headset { peer, rx, seq: 0 }
    }
    fn frame(&mut self) {
        self.seq += 1;
        let snap = snapshot(self.seq, self.seq * 1_000_000);
        send(&mut self.peer, "XrStateFrame", &serde_json::to_value(&*snap.frame).unwrap());
    }
    fn last(&self, name: &str) -> Option<Json> {
        self.rx.lock().iter().rev().find(|(n, _)| n == name).map(|(_, d)| d.clone())
    }
    fn names(&self) -> Vec<String> { self.rx.lock().iter().map(|(n, _)| n.clone()).collect() }
}

fn source(pose: u16, collect_url: &str, mode: &str) -> OperatorSource {
    let cfg: serde_yaml::Value = serde_yaml::from_str(&format!(
        "{{kind: operator_xr, mode: {mode}, timeout_s: 2, session: {{streams: [head, controllers, body], pose_port: {pose}, telemetry_port: 0, discovery_port: 0, pose_udp_port: 0}},
          teleop_stream: {{enabled: {}, endpoint: 'tcp://127.0.0.1:{}'}},
          blueprint: {{collection: on, collect_url: '{collect_url}', status_period_s: 0.2, http_timeout_s: 1.0}}}}",
        mode == "holomotion", free_port())).unwrap();
    OperatorSource::from_value("operator-ui", &cfg).unwrap()
}

/// Run control ticks at ~50 Hz until `done` or timeout; returns the slowest poll.
fn run_until(src: &mut OperatorSource, hs: &mut Headset, secs: f64, mut done: impl FnMut(&Headset) -> bool) -> Duration {
    let t0 = Instant::now();
    let mut worst = Duration::ZERO;
    while !done(hs) {
        assert!(t0.elapsed().as_secs_f64() < secs, "timed out; headset got {:?}", hs.names().iter().rev().take(5).collect::<Vec<_>>());
        hs.frame();
        let t = Instant::now();
        src.poll(Some(&RobotState::at_pose(&[0.0; 29])), 0);
        worst = worst.max(t.elapsed());
        std::thread::sleep(Duration::from_millis(20));
    }
    worst
}

fn value(hs: &Headset, key: &str) -> Json {
    hs.last("BlueprintState").map(|s| s["values"][key].clone()).unwrap_or(Json::Null)
}

fn event(hs: &mut Headset, component: &str, action: &str, value: Json) {
    let bp = hs.last("Blueprint").unwrap();
    send(&mut hs.peer, "BlueprintEvent", &json!({"schema": "operator.blueprint_event.v1", "blueprint_id": bp["blueprint_id"],
        "blueprint_revision": bp["revision"], "sequence": hs.seq + 1, "timestamp_ns": 1, "component_id": component,
        "action": action, "value": value}));
}

#[test]
fn headset_receives_the_ui_and_the_task_menu_round_trips_through_the_collector() {
    // every collector answer takes 150 ms: the UI thread waits, the control thread must not
    let coll = FakeCollector::start(Duration::from_millis(150));
    let pose = free_port();
    let mut src = source(pose, &format!("http://127.0.0.1:{}", coll.port), "sonic");
    src.start().unwrap();
    src.notify_fsm("HOLD");
    let mut hs = Headset::connect(pose, true);
    // the first Blueprint has no task menu; the catalog arrives with the first status poll
    let mut worst = run_until(&mut src, &mut hs, 10.0, |h| value(h, KEY_COLLECT_STATE) == "idle"
        && value(h, KEY_TASK_OPTIONS) != Json::Null
        && h.last("Blueprint").is_some_and(|b| b["components"].as_array().unwrap().iter().any(|c| c["type"] == "menu_select")));
    let bp = hs.last("Blueprint").unwrap();
    assert_eq!(bp["blueprint_id"], "holodeploy.operator");
    assert_eq!(value(&hs, KEY_CONTROL_STATE), "hold");
    assert_eq!(value(&hs, KEY_TASK_OPTIONS), json!(["Pick and place cup", "Open drawer"]));
    assert_eq!(value(&hs, KEY_TASK_VALUE), "Pick and place cup");
    assert_eq!(value(&hs, KEY_TASK_AVAILABLE), true);
    assert!(value(&hs, KEY_STATUS_TEXT).as_str().unwrap().starts_with("Hold | --Hz | Ready"));
    // menu_select confirm -> POST /tasks/select {"id": "open_drawer", "require_idle": true}
    event(&mut hs, "task_select", "holodeploy.collect.select_task", json!("Open drawer"));
    worst = worst.max(run_until(&mut src, &mut hs, 5.0, |_| !coll.selects.lock().is_empty()));
    assert_eq!(*coll.selects.lock(), ["open_drawer"]);
    // recording: REC timer + episode on the bar, pulsing right lamp, task menu locked
    coll.set(Some("episode_20261015_120000_004"), false);
    src.notify_fsm("ACTIVE");
    worst = worst.max(run_until(&mut src, &mut hs, 5.0, |h| value(h, KEY_COLLECT_STATE) == "recording"
        && value(h, KEY_STATUS_TEXT).as_str().is_some_and(|t| t.contains("Hz | REC 00:0"))));
    assert!(value(&hs, KEY_STATUS_TEXT).as_str().unwrap().contains("#4 episode_20261015_120000_004"));
    assert_eq!(value(&hs, KEY_TASK_AVAILABLE), false);
    assert_eq!(value(&hs, KEY_CONTROL_STATE), "planner");
    event(&mut hs, "task_select", "holodeploy.collect.select_task", json!("Pick and place cup"));
    worst = worst.max(run_until(&mut src, &mut hs, 5.0, |h| value(h, KEY_STATUS_TEXT).as_str().is_some_and(|t| t.contains("Task locked while recording"))));
    assert_eq!(coll.selects.lock().len(), 1, "no request while recording");
    // a refused FSM request pops the alert up
    src.notify_fsm("DAMPING");
    src.notify_refused("standup refused: battery 12% < 20%");
    worst = worst.max(run_until(&mut src, &mut hs, 5.0, |h| value(h, KEY_ALERT_VISIBLE) == true));
    assert_eq!(value(&hs, KEY_ALERT_TEXT), "standup refused: battery 12% < 20%");
    assert!(worst < Duration::from_millis(20), "control poll took {worst:?} while the collector was slow");
    src.stop();
}

#[test]
fn headset_without_blueprint_support_still_streams_and_nothing_errors() {
    let pose = free_port();
    let mut src = source(pose, "http://127.0.0.1:1", "holomotion");
    src.start().unwrap();
    src.notify_fsm("HOLD");
    let mut hs = Headset::connect(pose, false);
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(1500) {
        hs.frame();
        src.poll(Some(&RobotState::at_pose(&[0.0; 29])), 0);
        std::thread::sleep(Duration::from_millis(20));
    }
    let names = hs.names();
    assert!(names.iter().any(|n| n == "DeviceDescriptor"));
    assert!(!names.iter().any(|n| n.starts_with("Blueprint")), "{names:?}");
    let ingress = src.ingress.lock();
    assert!(ingress.stats.connected && !ingress.stats.blueprint_supported);
    assert!(ingress.snapshot.as_ref().is_some_and(|s| s.frame.frame_id > 10));
    drop(ingress);
    src.stop();
}
