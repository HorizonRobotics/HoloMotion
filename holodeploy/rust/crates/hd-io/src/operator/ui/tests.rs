//! Blueprint UI: state mapping, rate / timer formatting, task menu, degradation,
//! publication rate limits and control-thread isolation.
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use operator_xr::{BlueprintEvent, BlueprintPublisher};
use parking_lot::Mutex;
use serde_json::{json, Value as Json};

use super::blueprint::*;
use super::collector::{parse_response, CollectorApi, CollectorError};
use super::model::*;
use super::shared::*;
use super::*;

// ------------------------------------------------------------------ fixtures
fn status(state: Option<&str>, awaiting: bool, ready: bool) -> Json {
    let current = state.map(|s| json!({"episode_id": "episode_20261015_101500_003", "state": s,
        "start_t_ns": 1_000_000_000_000i64, "finished": s != "collecting", "outcome": if s == "collecting" || awaiting { Json::Null } else { json!("success") },
        "metadata": {"task_name": "Open drawer"}}));
    json!({"server": {"ok": true, "recording_ready": ready},
           "episodes": {"current_episode": current, "awaiting_outcome": awaiting, "episode_count": 3},
           "collector": {"pending_metadata": {"task_id": "open_drawer", "task_name": "Open drawer"},
                         "readiness": {"ready": ready, "reasons": if ready { json!([]) } else { json!(["camera/head_left: stale"]) }}}})
}

fn tasks_json() -> Json {
    json!({"tasks": [{"id": "pick_place_cup", "name": "Pick and place cup", "instruction": "x"},
                     {"id": "open_drawer", "name": "Open drawer", "instruction": "y"},
                     {"id": "wipe_table", "name": "", "instruction": "z"}],
           "selected": "open_drawer"})
}

fn tasks() -> Vec<TaskEntry> { parse_tasks(&tasks_json()) }

struct FakeCollector {
    status: Arc<Mutex<Result<Json, CollectorError>>>,
    selects: Arc<Mutex<Vec<String>>>,
    select_result: Arc<Mutex<Option<CollectorError>>>,
    calls: Arc<Mutex<u64>>,
}
impl Default for FakeCollector {
    fn default() -> Self {
        Self { status: Arc::new(Mutex::new(Ok(Json::Null))), selects: Default::default(), select_result: Default::default(), calls: Default::default() }
    }
}
impl FakeCollector {
    fn handles(&self) -> FakeCollector {
        FakeCollector { status: self.status.clone(), selects: self.selects.clone(), select_result: self.select_result.clone(), calls: self.calls.clone() }
    }
}
impl CollectorApi for FakeCollector {
    fn status(&mut self) -> Result<Json, CollectorError> { *self.calls.lock() += 1; self.status.lock().clone() }
    fn tasks(&mut self) -> Result<Json, CollectorError> { *self.calls.lock() += 1; Ok(tasks_json()) }
    fn select_task(&mut self, id: &str) -> Result<Json, CollectorError> {
        *self.calls.lock() += 1;
        self.selects.lock().push(id.to_string());
        match self.select_result.lock().clone() { Some(e) => Err(e), None => Ok(json!({"task_id": id})) }
    }
}

/// Validates like the SDK (the real publisher) and records what was published.
#[derive(Default)]
struct FakeSink {
    publisher: BlueprintPublisher,
    blueprints: Mutex<Vec<Json>>,
    states: Mutex<Vec<BTreeMap<String, Json>>>,
    events: Mutex<VecDeque<BlueprintEvent>>,
    fail_updates: Mutex<bool>,
}
impl BlueprintSink for FakeSink {
    fn set_blueprint(&self, json: &str) -> Result<(), String> {
        self.publisher.set_blueprint_json(json).map_err(|e| e.to_string())?;
        self.blueprints.lock().push(serde_json::from_str(json).unwrap());
        Ok(())
    }
    fn update_values(&self, json: &str, ts: u64) -> Result<(), String> {
        if *self.fail_updates.lock() { return Err("replaced".into()); }
        self.publisher.update_values_json(json, ts).map_err(|e| e.to_string())?;
        self.states.lock().push(serde_json::from_str(json).unwrap());
        Ok(())
    }
    fn poll_event(&self, _: Duration) -> Result<Option<BlueprintEvent>, String> { Ok(self.events.lock().pop_front()) }
    fn clear(&self) { let _ = self.publisher.clear(); }
}

fn event(sink: &FakeSink, component: &str, action: &str, value: Json) -> BlueprintEvent {
    let bp = sink.blueprints.lock().last().cloned().unwrap();
    BlueprintEvent { schema: "operator.blueprint_event.v1".into(), blueprint_id: BLUEPRINT_ID.into(),
        blueprint_revision: bp["revision"].as_u64().unwrap(), sequence: 1, timestamp_ns: 1,
        component_id: component.into(), action: action.into(), value }
}

struct Rig { ui: UiController<FakeSink>, sink: Arc<FakeSink>, coll: FakeCollector, control: Arc<ControlShared> }
fn rig(collection: &str, holomotion: bool) -> Rig {
    rig_with(BlueprintUiConfig { collection: collection.into(), ..Default::default() }, holomotion)
}
fn rig_with(cfg: BlueprintUiConfig, holomotion: bool) -> Rig {
    let sink = Arc::new(FakeSink::default());
    let coll = FakeCollector::default();
    *coll.status.lock() = Ok(status(None, false, true));
    let control = Arc::new(ControlShared::default());
    let ui = UiController::new(cfg, holomotion, sink.clone(), Some(Box::new(coll.handles())), control.clone(), 100);
    Rig { ui, sink, coll, control }
}
impl Rig {
    fn step(&mut self, now: f64) { self.ui.step(now, 1_000_000_000_000 + (now * 1e9) as i64, Duration::ZERO); }
    fn last(&self) -> BTreeMap<String, Json> { self.ui.last_values().cloned().unwrap() }
}

// ------------------------------------------------------------------ pure mapping
#[test]
fn control_state_maps_to_the_left_lamp_for_both_policies() {
    let s = |fsm, holo, vr, frozen, ready| control_view(Some(fsm), holo, vr, frozen, ready, false).state;
    for holo in [false, true] {
        assert_eq!(s("PASSIVE", holo, false, false, false), "passive");
        assert_eq!(s("DAMPING", holo, false, false, false), "damping");
        assert_eq!(s("STANDUP", holo, false, false, false), "standup");
        assert_eq!(s("HOLD", holo, false, false, true), "hold");
        assert_eq!(s("ESTOP", holo, true, true, true), "estop");
        assert_eq!(control_view(Some("ACTIVE"), holo, false, false, true, true).state, "unknown", "stale loop");
        assert_eq!(control_view(None, holo, false, false, true, false).state, "unknown");
    }
    assert_eq!(s("ACTIVE", false, false, false, true), "planner");
    assert_eq!(s("ACTIVE", false, true, false, true), "vr");
    assert_eq!(s("ACTIVE", true, false, false, true), "teleop");
    assert_eq!(s("ACTIVE", true, false, true, true), "frozen");
    assert_eq!(s("STAND", true, false, false, true), "stand");
    assert_eq!(s("KEEP", true, false, true, true), "keep");
    assert_eq!(control_view(Some("KEEP"), true, false, true, true, false).text, "Keep: L-click = teleop");
    assert_eq!(control_view(Some("KEEP"), true, false, true, false, false).text, "Keep: waiting for tracking");
    assert_eq!(control_view(Some("STAND"), true, false, false, true, false).text, "Stand: L-click = teleop");
    assert_eq!(control_view(Some("HOLD"), false, false, false, true, false).text, "Hold: L-click = activate");
    assert_eq!(control_view(Some("HOLD"), false, false, false, false, false).text, "Hold: waiting for tracking");
    // every lamp state has a colour
    for st in ["unknown", "passive", "damping", "standup", "hold", "stand", "keep", "planner", "vr", "teleop", "frozen", "estop"] {
        assert!(CONTROL_COLORS.iter().any(|(k, _)| *k == st), "{st}");
    }
}

#[test]
fn policy_rate_text_and_low_threshold() {
    assert_eq!(format_rate(50.2, 45.0), ("50Hz".into(), false));
    assert_eq!(format_rate(44.6, 45.0), ("45Hz".into(), false), "whole Hz after rounding");
    assert_eq!(format_rate(44.4, 45.0), ("44Hz".into(), true));
    assert_eq!(format_rate(3.0, 45.0), ("3Hz".into(), true));
    assert_eq!(format_rate(-1.0, 45.0), (RATE_TEXT_NOT_RUNNING.into(), false), "not running");
    assert_eq!(format_rate(f64::NAN, 45.0), (RATE_TEXT_UNKNOWN.into(), false), "unknown");
    assert_eq!(format_rate(f64::INFINITY, 45.0), (RATE_TEXT_UNKNOWN.into(), false));
}

#[test]
fn rate_meter_measures_active_ticks_only() {
    let mut m = RateMeter::new(1.0);
    assert_eq!(m.tick(0.0, false), -1.0);
    assert!(m.tick(0.0, true).is_nan(), "first window unknown");
    let mut r = f64::NAN;
    for i in 1..=60 { r = m.tick(i as f64 * 0.02, true); }
    assert!((r - 50.0).abs() < 0.5, "{r}");
    // a stalled loop shows up as a low rate at its next tick
    for i in 1..=10 { r = m.tick(1.2 + i as f64 * 0.1, true); }
    assert!(r < 45.0, "{r}");
    assert_eq!(m.tick(3.0, false), -1.0, "HOLD: not running");
    assert!(m.tick(3.02, true).is_nan(), "re-activation restarts the window");
}

#[test]
fn recording_timer() {
    assert_eq!(format_elapsed(0.0), "00:00");
    assert_eq!(format_elapsed(83.9), "01:23");
    assert_eq!(format_elapsed(3605.0), "60:05");
    assert_eq!(format_elapsed(-3.0), "00:00");
    let start = 1_000_000_000_000i64;
    assert!((recording_elapsed(Some(start), start + 12_500_000_000, 50.0, 51.0) - 12.5).abs() < 1e-9, "collector start time");
    assert_eq!(recording_elapsed(Some(start), start - 1_000_000_000, 50.0, 53.0), 3.0, "clock skew: first sighting");
    assert_eq!(recording_elapsed(None, start, 50.0, 57.0), 7.0);
}

#[test]
fn collector_status_maps_to_one_phase() {
    let d = |j: &Json, m| derive_collection(Ok(j), m);
    let rec = d(&status(Some("collecting"), false, false), CollectionMode::On);
    assert_eq!(rec.phase, Phase::Recording, "recording wins over readiness");
    let ep = rec.current.unwrap();
    assert_eq!((ep.seq, ep.id.as_str(), ep.start_unix_ns), (Some(3), "episode_20261015_101500_003", Some(1_000_000_000_000)));
    assert_eq!(d(&status(Some("stopped"), true, true), CollectionMode::On).phase, Phase::Awaiting);
    let nr = d(&status(None, false, false), CollectionMode::On);
    assert_eq!((nr.phase, nr.message.as_str()), (Phase::NotReady, "Not ready: camera/head_left: stale"));
    let idle = d(&status(Some("stopped"), false, true), CollectionMode::Auto);
    assert_eq!((idle.phase, idle.task_id.as_str(), idle.task_name.as_str()), (Phase::Idle, "open_drawer", "Open drawer"));
    assert_eq!(idle.current.unwrap().outcome.as_deref(), Some("success"));
    let down = CollectorError::Unreachable("refused".into());
    assert_eq!(derive_collection(Err(&down), CollectionMode::Auto).phase, Phase::Off, "make run without a collector");
    assert_eq!(derive_collection(Err(&down), CollectionMode::On).phase, Phase::Error, "make record");
    assert_eq!(d(&status(Some("collecting"), false, true), CollectionMode::Off).phase, Phase::Off);
    assert_eq!(d(&json!({"nope": 1}), CollectionMode::On).phase, Phase::Error);
    assert_eq!(episode_seq("episode_20261015_101500_012"), Some(12));
    assert_eq!(episode_seq("free"), None);
}

#[test]
fn render_status_bar_lamps_and_prompts() {
    let ctl = control_view(Some("ACTIVE"), true, false, false, true, false);
    let rec = derive_collection(Ok(&status(Some("collecting"), false, true)), CollectionMode::On);
    let r = |c: &CollectionView, control, rate: f64, notice: &str, alert: &str| render(&RenderInput {
        control, rate, rate_low_hz: 45.0, collection: c, elapsed_s: 83.0, notice, alert, tasks: &tasks(), task_rows: 3 });
    let v = r(&rec, ctl, 50.0, "", "");
    assert_eq!(v[KEY_STATUS_TEXT], "Teleop | 50Hz | REC 01:23 \u{b7} #3 episode_20261015_101500_003");
    assert_eq!(v[KEY_STATUS_STATE], "recording");
    assert_eq!((&v[KEY_COLLECT_STATE], &v[KEY_COLLECT_TEXT]), (&json!("recording"), &json!("REC 01:23")));
    assert!(COLLECT_PULSE.contains(&"recording"));
    assert_eq!(v[KEY_TASK_AVAILABLE], false, "locked while recording");
    assert_eq!(v[KEY_OUTCOME_VISIBLE], false);
    assert_eq!(v[KEY_ALERT_VISIBLE], false);
    assert_eq!(r(&rec, ctl, 30.0, "", "")[KEY_STATUS_STATE], "error", "slow policy");
    assert_eq!(r(&rec, ctl, -1.0, "", "")[KEY_STATUS_TEXT].as_str().unwrap().split(" | ").nth(1), Some("--Hz"));
    let estop = control_view(Some("ESTOP"), true, false, false, true, false);
    assert_eq!(r(&rec, estop, -1.0, "", "")[KEY_STATUS_STATE], "error");
    let wait = derive_collection(Ok(&status(Some("stopped"), true, true)), CollectionMode::On);
    let v = r(&wait, ctl, 50.0, "", "standup refused: battery");
    assert_eq!(v[KEY_OUTCOME_VISIBLE], true);
    assert_eq!(v[KEY_OUTCOME_TEXT], "Episode #3 stopped\nepisode_20261015_101500_003\nA = Success      B = Failure");
    assert_eq!((&v[KEY_ALERT_VISIBLE], &v[KEY_ALERT_TEXT]), (&json!(true), &json!("standup refused: battery")));
    let idle = derive_collection(Ok(&status(Some("stopped"), false, true)), CollectionMode::On);
    let v = r(&idle, ctl, 50.0, "", "");
    assert_eq!(v[KEY_STATUS_TEXT], "Teleop | 50Hz | Ready \u{b7} Open drawer \u{b7} last #3 success");
    assert_eq!(v[KEY_TASK_AVAILABLE], true);
    assert_eq!(v[KEY_TASK_VALUE], "Open drawer");
    assert_eq!(v[KEY_TASK_OPTIONS], json!(["Pick and place cup", "Open drawer", "wipe_table"]));
    assert_eq!((&v["collect.task_row.0"], &v["collect.task_row.1"]), (&json!(false), &json!(true)));
    assert_eq!(r(&idle, ctl, 50.0, "Task: Open drawer", "")[KEY_STATUS_TEXT], "Teleop | 50Hz | Task: Open drawer");
    assert_eq!(r(&rec, ctl, 50.0, "Task locked while recording", "")[KEY_STATUS_TEXT],
               "Teleop | 50Hz | REC 01:23 \u{b7} #3 episode_20261015_101500_003 \u{b7} Task locked while recording");
    let off = derive_collection(Err(&CollectorError::Unreachable(String::new())), CollectionMode::Auto);
    let v = r(&off, control_view(Some("HOLD"), false, false, false, true, false), -1.0, "", "");
    assert_eq!(v[KEY_STATUS_TEXT], "Hold | --Hz | Not recording");
    assert_eq!((&v[KEY_COLLECT_STATE], &v[KEY_COLLECT_TEXT]), (&json!("off"), &json!("No rec")));
    assert_eq!(v[KEY_TASK_AVAILABLE], false);
}

#[test]
fn task_choice_is_refused_while_recording_or_awaiting_the_outcome() {
    let t = tasks();
    let name = |n: &str| TaskChoice::Name(n.into());
    assert_eq!(decide_task(Phase::Idle, &t, "open_drawer", &name("Pick and place cup")), TaskDecision::Select("pick_place_cup".into()));
    assert_eq!(decide_task(Phase::NotReady, &t, "", &TaskChoice::Row(2)), TaskDecision::Select("wipe_table".into()));
    assert_eq!(decide_task(Phase::Idle, &t, "open_drawer", &name("Open drawer")), TaskDecision::Unchanged);
    for phase in [Phase::Recording, Phase::Awaiting, Phase::Off, Phase::Error, Phase::Connecting] {
        assert!(matches!(decide_task(phase, &t, "", &name("Open drawer")), TaskDecision::Refuse(_)), "{phase:?}");
    }
    assert!(matches!(decide_task(Phase::Idle, &t, "", &name("nope")), TaskDecision::Refuse(_)));
    assert!(matches!(decide_task(Phase::Idle, &t, "", &TaskChoice::Row(9)), TaskDecision::Refuse(_)));
}

#[test]
fn collector_http_envelope() {
    let ok = b"HTTP/1.1 200 OK\r\nContent-Length: 27\r\n\r\n{\"ok\": true, \"data\": {\"a\":1}}";
    assert_eq!(parse_response(ok).unwrap(), json!({"a": 1}));
    let refused = b"HTTP/1.1 409 Conflict\r\n\r\n{\"ok\": false, \"error\": \"task is locked\"}";
    assert_eq!(parse_response(refused), Err(CollectorError::Http(409, "task is locked".into())));
    let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n6\r\n{\"ok\":\r\nb\r\ntrue,\"data\"\r\n4\r\n:[]}\r\n0\r\n\r\n";
    assert_eq!(parse_response(chunked).unwrap(), json!([]));
    assert!(matches!(parse_response(b"garbage"), Err(CollectorError::Invalid(_))));
    assert!(collector::HttpCollector::new("http://127.0.0.1:18080", 0.5).is_ok());
    assert!(collector::HttpCollector::new("https://x:1", 0.5).is_err());
    let mut c = collector::HttpCollector::new("http://127.0.0.1:1", 0.2).unwrap();
    assert!(matches!(c.status(), Err(CollectorError::Unreachable(_))));
}

// ------------------------------------------------------------------ Blueprint / degradation
#[test]
fn blueprint_uses_menu_select_and_drops_unknown_primitives() {
    let t = tasks();
    let spec = BlueprintSpec { revision: 7, video_panel: true, collection: true, tasks: &t, max_task_rows: 2,
        task_menu: TaskMenuKind::Select,
        extra: vec![json!({"id": "future", "type": "holo_widget_v9", "bindings": {"x": "future.x"}})] };
    let b = build(&spec).unwrap();
    // the vendored SDK (Operator main 7a93291) defines menu_select
    assert_eq!(b.task_ui, TaskUi::Select);
    assert_eq!(b.dropped.len(), 1, "{:?}", b.dropped);
    assert!(b.dropped[0].contains("holo_widget_v9"), "{:?}", b.dropped);
    assert!(!b.bound.contains("future.x") && !b.bound.contains("collect.task_row.0"));
    for k in [KEY_STATUS_TEXT, KEY_CONTROL_STATE, KEY_COLLECT_STATE, KEY_OUTCOME_TEXT, KEY_ALERT_TEXT,
              KEY_TASK_OPTIONS, KEY_TASK_VALUE, KEY_TASK_AVAILABLE] {
        assert!(b.bound.contains(k), "{k}");
    }
    // the SDK publisher accepts the definition and only bound state keys
    let p = BlueprintPublisher::new();
    p.set_blueprint_json(&b.json).unwrap();
    let c = derive_collection(Ok(&status(None, false, true)), CollectionMode::On);
    let mut v = render(&RenderInput { control: control_view(Some("HOLD"), false, false, false, true, false), rate: -1.0,
        rate_low_hz: 45.0, collection: &c, elapsed_s: 0.0, notice: "", alert: "", tasks: &t, task_rows: 2 });
    assert!(p.update_values_json(&serde_json::to_string(&v).unwrap(), 1).is_err(), "unbound keys are rejected by the SDK");
    v.retain(|k, _| b.bound.contains(k));
    p.update_values_json(&serde_json::to_string(&v).unwrap(), 1).unwrap();
    let bp: Json = serde_json::from_str(&b.json).unwrap();
    let ids: Vec<&str> = bp["components"].as_array().unwrap().iter().map(|c| c["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["video_panel", "control_lamp", "collect_lamp", "alert_prompt", "outcome_prompt", "task_select"]);
    let lamp = &bp["components"][1];
    assert_eq!((lamp["anchor"].as_str(), lamp["type"].as_str()), (Some("left_controller"), Some("status_lamp")));
    assert_eq!(bp["components"][2]["anchor"], "right_controller");
    let menu = &bp["components"][5];
    assert_eq!((menu["type"].as_str(), menu["properties"]["action"].as_str()), (Some("menu_select"), Some(ACTION_SELECT_TASK)));
    // events of the declared action validate against the published Blueprint
    let ev = BlueprintEvent { schema: "operator.blueprint_event.v1".into(), blueprint_id: BLUEPRINT_ID.into(),
        blueprint_revision: 7, sequence: 1, timestamp_ns: 1, component_id: TASK_SELECT_ID.into(),
        action: ACTION_SELECT_TASK.into(), value: json!("Open drawer") };
    let parsed: operator_xr::Blueprint = serde_json::from_str(&b.json).unwrap();
    parsed.validate_event(&ev).unwrap();
    assert!(parsed.validate_event(&BlueprintEvent { value: json!(true), ..ev }).is_err(), "menu_select values are strings");
}

#[test]
fn task_menu_rows_for_headsets_without_menu_select() {
    let t = tasks();
    let b = build(&BlueprintSpec { revision: 3, video_panel: false, collection: true, tasks: &t, max_task_rows: 2,
        task_menu: TaskMenuKind::Rows, extra: vec![] }).unwrap();
    assert_eq!(b.task_ui, TaskUi::Rows(2));
    assert!(b.dropped.is_empty());
    assert!(b.bound.contains("collect.task_row.1") && !b.bound.contains("collect.task_row.2") && !b.bound.contains(KEY_TASK_OPTIONS));
    let bp: Json = serde_json::from_str(&b.json).unwrap();
    let row = bp["components"].as_array().unwrap().iter().find(|c| c["id"] == "task_row_1").unwrap();
    assert_eq!(row["properties"]["title"], "Task: Open drawer");
    BlueprintPublisher::new().set_blueprint_json(&b.json).unwrap();
}

#[test]
fn make_run_blueprint_has_no_collection_prompts_or_task_menu() {
    let b = build(&BlueprintSpec { revision: 1, video_panel: false, collection: false, tasks: &tasks(), max_task_rows: 12,
        task_menu: TaskMenuKind::Select, extra: vec![] }).unwrap();
    assert_eq!(b.task_ui, TaskUi::None);
    assert!(b.dropped.is_empty());
    assert!(!b.bound.contains(KEY_OUTCOME_VISIBLE) && !b.bound.contains(KEY_STATUS_TEXT));
    assert!(b.bound.contains(KEY_COLLECT_TEXT), "the right lamp says 'No rec'");
}

// ------------------------------------------------------------------ controller
#[test]
fn controller_publishes_blueprint_then_bound_state_and_republishes_on_catalog() {
    let mut r = rig("on", true);
    r.control.publish_tick(fsm_code("HOLD"), FLAG_READY, -1.0, 10.0);
    r.step(10.0);
    // first status poll brings the catalog: the Blueprint is rebuilt with the task menu
    r.step(10.05);
    let bps = r.sink.blueprints.lock().clone();
    assert_eq!(bps.len(), 2, "initial + task catalog");
    assert!(bps[1]["revision"].as_u64() > bps[0]["revision"].as_u64());
    let v = r.last();
    assert_eq!(v[KEY_CONTROL_TEXT], "Hold: L-click = stand");
    assert_eq!(v[KEY_STATUS_TEXT], "Hold | --Hz | Ready \u{b7} Open drawer");
    assert_eq!(v[KEY_TASK_VALUE], "Open drawer");
    assert_eq!(v[KEY_TASK_OPTIONS], json!(["Pick and place cup", "Open drawer", "wipe_table"]));
    assert_eq!(v[KEY_TASK_AVAILABLE], true);
    assert_eq!(r.ui.built().unwrap().task_ui, TaskUi::Select);
    assert!(v.keys().all(|k| r.ui.built().unwrap().bound.contains(k)));
}

#[test]
fn state_publication_is_rate_limited_but_discrete_changes_go_at_once() {
    let mut r = rig("on", true);
    *r.coll.status.lock() = Ok(status(Some("collecting"), false, true));
    r.control.publish_tick(fsm_code("ACTIVE"), FLAG_READY, 50.0, 10.0);
    r.step(10.0);
    r.step(10.01);
    let base = r.ui.stats.publishes;
    // 3 s of 100 Hz UI steps, timer ticking each second: one publication per change
    let mut t = 10.02;
    while t < 13.02 {
        r.control.publish_tick(fsm_code("ACTIVE"), FLAG_READY, 50.0, t);
        r.step(t);
        t += 0.01;
    }
    let n = r.ui.stats.publishes - base;
    assert!((3..=4).contains(&n), "timer changes: {n}");
    // a jittering measured rate (continuous value changing every step) -> publish_hz
    let base = r.ui.stats.publishes;
    let mut i = 0;
    while t < 16.02 {
        r.control.publish_tick(fsm_code("ACTIVE"), FLAG_READY, 48.0 + (i % 4) as f64, t);
        r.step(t);
        t += 0.01;
        i += 1;
    }
    let n = r.ui.stats.publishes - base;
    assert!((5..=7).contains(&n), "continuous changes at publish_hz (2 Hz): {n}");
    // a discrete change (mode) is published at the next step
    let before = r.ui.stats.publishes;
    r.control.publish_tick(fsm_code("DAMPING"), 0, -1.0, t);
    r.step(t + 0.11);
    assert_eq!(r.ui.stats.publishes, before + 1);
    assert_eq!(r.last()[KEY_CONTROL_STATE], "damping");
    // ... but never more often than min_interval_s
    r.control.publish_tick(fsm_code("ESTOP"), 0, -1.0, t);
    r.step(t + 0.12);
    assert_eq!(r.ui.stats.publishes, before + 1);
    r.step(t + 0.25);
    assert_eq!(r.last()[KEY_CONTROL_STATE], "estop");
    // identical state is not republished
    let before = r.ui.stats.publishes;
    for i in 0..50 { r.step(t + 0.3 + i as f64 * 0.001); }
    assert_eq!(r.ui.stats.publishes, before);
}

#[test]
fn stale_control_loop_shows_unknown_mode_and_rate() {
    let mut r = rig("off", false);
    r.control.publish_tick(fsm_code("ACTIVE"), FLAG_READY, 50.0, 10.0);
    r.step(10.1);
    assert_eq!(r.last()[KEY_STATUS_TEXT], "Planner | 50Hz | Not recording");
    r.step(11.5);
    assert_eq!(r.last()[KEY_STATUS_TEXT], "Control ? | ?Hz | Not recording");
    assert_eq!(r.last()[KEY_CONTROL_STATE], "unknown");
    assert_eq!(*r.coll.calls.lock(), 0, "make run: no collector traffic");
}

#[test]
fn task_selection_is_refused_while_recording_and_forwarded_when_idle() {
    for kind in ["select", "rows"] {
        let mut r = rig_with(BlueprintUiConfig { collection: "on".into(), task_menu: kind.into(), ..Default::default() }, false);
        r.control.publish_tick(fsm_code("ACTIVE"), FLAG_READY, 50.0, 10.0);
        r.step(10.0);
        r.step(10.05);
        // the headset's choice of "Pick and place cup" in either menu form
        let pick = if kind == "select" {
            assert_eq!(r.ui.built().unwrap().task_ui, TaskUi::Select);
            event(&r.sink, "task_select", ACTION_SELECT_TASK, json!("Pick and place cup"))
        } else {
            assert_eq!(r.ui.built().unwrap().task_ui, TaskUi::Rows(3));
            event(&r.sink, "task_row_0", "holodeploy.collect.select_task.0", json!(true))
        };
        // recording: refused locally, no request reaches the collector
        *r.coll.status.lock() = Ok(status(Some("collecting"), false, true));
        r.ui.handle_event(&pick, 10.2);
        assert!(r.coll.selects.lock().is_empty());
        assert_eq!(r.ui.stats.task_refusals, 1);
        r.control.publish_tick(fsm_code("ACTIVE"), FLAG_READY, 50.0, 10.3);
        r.step(10.4);
        assert_eq!(r.last()[KEY_STATUS_TEXT], "Planner | 50Hz | REC 00:10 \u{b7} #3 episode_20261015_101500_003 \u{b7} Task locked while recording");
        assert_eq!(r.last()[KEY_TASK_AVAILABLE], false);
        // awaiting the outcome: refused too
        *r.coll.status.lock() = Ok(status(Some("stopped"), true, true));
        r.ui.handle_event(&pick, 10.5);
        assert!(r.coll.selects.lock().is_empty());
        // idle: forwarded
        *r.coll.status.lock() = Ok(status(Some("stopped"), false, true));
        r.ui.handle_event(&pick, 10.6);
        assert_eq!(*r.coll.selects.lock(), ["pick_place_cup"], "{kind}");
        // the collector has the final say (e.g. incomplete strict metadata)
        *r.coll.select_result.lock() = Some(CollectorError::Http(409, "task 'x' has incomplete metadata: instruction".into()));
        r.ui.handle_event(&pick, 11.0);
        r.control.publish_tick(fsm_code("ACTIVE"), FLAG_READY, 50.0, 11.1);
        r.step(11.2);
        assert_eq!(r.last()[KEY_STATUS_TEXT], "Planner | 50Hz | Task change refused: task 'x' has incomplete metadata: instruction");
        // other actions are ignored; nothing but task metadata is reachable from events
        let before = *r.coll.calls.lock();
        r.ui.handle_event(&event(&r.sink, "control_lamp", "activate", json!(true)), 11.3);
        assert_eq!(r.ui.stats.events_ignored, 1);
        assert_eq!(*r.coll.calls.lock(), before);
    }
}

#[test]
fn menu_select_names_map_to_task_ids() {
    let mut r = rig("on", false);
    r.step(10.0);
    r.step(10.05);
    for (value, want) in [("Wipe table?", None), ("wipe_table", Some("wipe_table")), ("Open drawer", None), ("", None)] {
        let before = r.coll.selects.lock().len();
        r.ui.handle_event(&event(&r.sink, "task_select", ACTION_SELECT_TASK, json!(value)), 10.1);
        assert_eq!(r.coll.selects.lock().get(before).map(String::as_str), want, "{value:?}");
    }
}

#[test]
fn make_run_ignores_task_events() {
    let mut r = rig("off", true);
    r.step(1.0);
    for ev in [event(&r.sink, "task_select", ACTION_SELECT_TASK, json!("Open drawer")),
               event(&r.sink, "task_row_0", "holodeploy.collect.select_task.0", json!(true))] {
        r.ui.handle_event(&ev, 1.1);
    }
    assert_eq!((r.ui.stats.events_ignored, *r.coll.calls.lock()), (2, 0));
}

#[test]
fn refusal_alert_pops_up_for_alert_s() {
    let mut r = rig("off", false);
    r.control.publish_tick(fsm_code("DAMPING"), 0, -1.0, 10.0);
    r.step(10.0);
    assert!(r.control.post_alert("standup refused: motor error: 3 (power-cycle the robot)"));
    r.control.publish_tick(fsm_code("DAMPING"), 0, -1.0, 10.2);
    r.step(10.2);
    assert_eq!(r.last()[KEY_ALERT_VISIBLE], true);
    assert_eq!(r.last()[KEY_ALERT_TEXT], "standup refused: motor error: 3 (power-cycle the robot)");
    r.control.publish_tick(fsm_code("DAMPING"), 0, -1.0, 15.0);
    r.step(15.3);
    assert_eq!(r.last()[KEY_ALERT_VISIBLE], false);
}

#[test]
fn a_rejected_state_update_rebuilds_the_blueprint() {
    let mut r = rig("off", false);
    r.step(1.0);
    assert_eq!(r.sink.blueprints.lock().len(), 1);
    *r.sink.fail_updates.lock() = true;
    r.control.publish_tick(fsm_code("HOLD"), 0, -1.0, 1.5);
    r.step(1.5);
    assert_eq!(r.ui.stats.publish_failures, 1);
    *r.sink.fail_updates.lock() = false;
    r.control.publish_tick(fsm_code("HOLD"), 0, -1.0, 2.5);
    r.step(2.6);
    assert_eq!(r.sink.blueprints.lock().len(), 2);
    assert_eq!(r.last()[KEY_CONTROL_STATE], "hold");
}

// ------------------------------------------------------------------ control-thread isolation
#[test]
fn control_side_never_waits_for_the_ui() {
    let shared = Arc::new(ControlShared::default());
    let guard = shared.lock_alert_for_test();
    let t0 = Instant::now();
    for i in 0..10_000 { shared.publish_tick(fsm_code("ACTIVE"), FLAG_READY, 50.0, i as f64); }
    assert!(!shared.post_alert("activate refused: x"), "contended alert is dropped, not waited for");
    assert!(t0.elapsed() < Duration::from_millis(50), "{:?}", t0.elapsed());
    assert_eq!(shared.alerts_dropped(), 1);
    drop(guard);
    assert!(shared.post_alert(&"x".repeat(500)));
    assert_eq!(shared.snapshot().alert.chars().count(), ALERT_MAX_CHARS + 1);
}

#[test]
fn config_defaults_and_validation() {
    let c = BlueprintUiConfig::default();
    c.validate().unwrap();
    assert_eq!((c.publish_hz, c.rate_low_hz, c.collection.as_str()), (2.0, 45.0, "auto"));
    for bad in [BlueprintUiConfig { collection: "maybe".into(), ..Default::default() },
                BlueprintUiConfig { publish_hz: 50.0, ..Default::default() },
                BlueprintUiConfig { min_interval_s: 0.0, ..Default::default() },
                BlueprintUiConfig { collect_url: "ftp://x".into(), ..Default::default() }] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
    BlueprintUiConfig { collection: "off".into(), collect_url: "".into(), ..Default::default() }.validate().unwrap();
}

#[test]
fn recording_edges_reach_the_source_as_notices() {
    use crate::operator::{NOTICE_REC_LOST, NOTICE_REC_STARTED, NOTICE_REC_STOPPED};
    let mut r = rig("on", false);
    let mut t = 10.0;
    let mut phase = |r: &mut Rig, s: Result<Json, CollectorError>| {
        *r.coll.status.lock() = s;
        t += 10.0; // past status_period_s
        r.step(t);
        let mut out = vec![];
        r.control.take_notices(&mut out);
        out
    };
    assert!(phase(&mut r, Ok(status(None, false, true))).is_empty(), "idle at start");
    assert_eq!(phase(&mut r, Ok(status(Some("collecting"), false, true))), [NOTICE_REC_STARTED]);
    assert!(phase(&mut r, Ok(status(Some("collecting"), false, true))).is_empty());
    assert_eq!(phase(&mut r, Ok(status(Some("stopped"), true, true))), [NOTICE_REC_STOPPED], "awaiting outcome");
    assert!(phase(&mut r, Ok(status(Some("stopped"), false, true))).is_empty(), "outcome labelled");
    phase(&mut r, Ok(status(Some("collecting"), false, true)));
    assert_eq!(phase(&mut r, Err(CollectorError::Unreachable("down".into()))), [NOTICE_REC_LOST]);
}
