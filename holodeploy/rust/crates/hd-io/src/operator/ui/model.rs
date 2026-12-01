//! Pure state -> Blueprint value mapping (contracts/operator_blueprint.md). No I/O.
use std::collections::BTreeMap;

use serde_json::{json, Value as Json};

use super::collector::CollectorError;

// ---------------------------------------------------------------- state keys
pub const KEY_VIDEO_VISIBLE: &str = "ui.video_visible";
pub const KEY_STATUS_STATE: &str = "ui.status_state";
pub const KEY_STATUS_TEXT: &str = "ui.status_text";
pub const KEY_CONTROL_STATE: &str = "control.lamp_state";
pub const KEY_CONTROL_TEXT: &str = "control.lamp_text";
pub const KEY_ALERT_VISIBLE: &str = "control.alert_visible";
pub const KEY_ALERT_TEXT: &str = "control.alert_text";
pub const KEY_COLLECT_STATE: &str = "collect.lamp_state";
pub const KEY_COLLECT_TEXT: &str = "collect.lamp_text";
pub const KEY_OUTCOME_VISIBLE: &str = "collect.outcome_visible";
pub const KEY_OUTCOME_TEXT: &str = "collect.outcome_text";
pub const KEY_TASK_OPTIONS: &str = "collect.task_options";
pub const KEY_TASK_VALUE: &str = "collect.task_value";
pub const KEY_TASK_AVAILABLE: &str = "collect.task_available";
/// `menu_item` fallback rows: `collect.task_row.<i>` = selected
pub const KEY_TASK_ROW_PREFIX: &str = "collect.task_row.";

pub const RATE_TEXT_NOT_RUNNING: &str = "--Hz";
pub const RATE_TEXT_UNKNOWN: &str = "?Hz";
/// The collector's episode ids encode the start time; a server start time this far
/// from now is not trusted for the timer (the UI's first sighting is used instead).
pub const RESUME_MAX_AGE_S: f64 = 6.0 * 3600.0;

// ---------------------------------------------------------------- control lamp
pub const CONTROL_COLORS: &[(&str, &str)] = &[
    ("unknown", "#666666"), ("passive", "#8e8e93"), ("damping", "#ff9500"), ("standup", "#ffaa22"),
    ("hold", "#bf5af2"), ("stand", "#30d158"), ("keep", "#ff9f0a"), ("planner", "#20d477"), ("vr", "#269cff"), ("teleop", "#269cff"),
    ("frozen", "#ffd60a"), ("estop", "#ff3b30"),
];
pub const CONTROL_PULSE: &[&str] = &["standup", "frozen", "estop"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlView {
    /// lamp state (`CONTROL_COLORS` key)
    pub state: &'static str,
    /// lamp text: mode plus the existing left-click gesture of that mode
    pub text: &'static str,
    /// short form for the status bar
    pub bar: &'static str,
}

/// Robot control mode for the left-controller lamp. `stale`: no control tick for a
/// while (loop stopped / blocked): the mode is unknown, never the last one shown.
pub fn control_view(fsm: Option<&str>, holomotion: bool, vr: bool, frozen: bool, ready: bool, stale: bool) -> ControlView {
    let v = |state, text, bar| ControlView { state, text, bar };
    if stale {
        return v("unknown", "Control ?", "Control ?");
    }
    match fsm {
        Some("PASSIVE") => v("passive", "Passive: L-click = stand up", "Passive"),
        Some("DAMPING") => v("damping", "Damping: L-click = stand up", "Damping"),
        Some("STANDUP") => v("standup", "Standing up", "Standing up"),
        Some("HOLD") if holomotion => v("hold", "Hold: L-click = stand", "Hold"),
        Some("HOLD") if ready => v("hold", "Hold: L-click = activate", "Hold"),
        Some("HOLD") => v("hold", "Hold: waiting for tracking", "Hold"),
        Some("KEEP") if ready => v("keep", "Keep: L-click = teleop", "Keep"),
        Some("KEEP") => v("keep", "Keep: waiting for tracking", "Keep"),
        Some("STAND") if ready => v("stand", "Stand: L-click = teleop", "Stand"),
        Some("STAND") => v("stand", "Stand: waiting for tracking", "Stand"),
        Some("ACTIVE") if holomotion && frozen => v("frozen", "Frozen: reference lost", "Frozen"),
        Some("ACTIVE") if holomotion => v("teleop", "Teleop: L-click = stand", "Teleop"),
        Some("ACTIVE") if vr => v("vr", "VR 3-point: L-click = planner", "VR"),
        Some("ACTIVE") => v("planner", "Planner: L-click = VR", "Planner"),
        Some("ESTOP") => v("estop", "E-STOP: L-click = stand up", "E-STOP"),
        _ => v("unknown", "Control ?", "Control ?"),
    }
}

/// `(status-bar text, too slow)`. Negative = policy not running (`--Hz`); NaN or
/// anything not finite = unknown (`?Hz`, e.g. first second of ACTIVE or a stalled
/// loop). Otherwise whole Hz, too slow when that is below `low_hz`.
pub fn format_rate(rate: f64, low_hz: f64) -> (String, bool) {
    if !rate.is_finite() {
        return (RATE_TEXT_UNKNOWN.into(), false);
    }
    if rate < 0.0 {
        return (RATE_TEXT_NOT_RUNNING.into(), false);
    }
    let hz = rate.round();
    (format!("{hz:.0}Hz"), hz < low_hz)
}

/// `mm:ss`, minutes keep counting past 59.
pub fn format_elapsed(elapsed_s: f64) -> String {
    let s = if elapsed_s.is_finite() { elapsed_s.max(0.0) as u64 } else { 0 };
    format!("{:02}:{:02}", s / 60, s % 60)
}

/// Recording time: from the collector's episode start (same host, unix clock) when
/// plausible, else from when this UI first saw the episode recording.
pub fn recording_elapsed(start_unix_ns: Option<i64>, now_unix_ns: i64, first_seen: f64, now: f64) -> f64 {
    if let Some(start) = start_unix_ns {
        let age = (now_unix_ns - start) as f64 * 1e-9;
        if (0.0..=RESUME_MAX_AGE_S).contains(&age) {
            return age;
        }
    }
    (now - first_seen).max(0.0)
}

// ---------------------------------------------------------------- collection
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CollectionMode {
    /// collector optional: unreachable = "not recording"
    #[default]
    Auto,
    /// `make record`: unreachable = error
    On,
    /// `make run`: no collection elements
    Off,
}

impl CollectionMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s { "auto" => Some(Self::Auto), "on" => Some(Self::On), "off" => Some(Self::Off), _ => None }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Phase {
    /// not recording (`make run`, or no collector in `auto`)
    Off,
    /// no answer yet
    #[default]
    Connecting,
    Error,
    NotReady,
    Idle,
    Recording,
    Awaiting,
}

impl Phase {
    pub fn lamp(self) -> &'static str {
        match self {
            Phase::Off => "off", Phase::Connecting => "unknown", Phase::Error => "error",
            Phase::NotReady => "not_ready", Phase::Idle => "idle", Phase::Recording => "recording",
            Phase::Awaiting => "awaiting_outcome",
        }
    }
}

pub const COLLECT_COLORS: &[(&str, &str)] = &[
    ("off", "#444444"), ("unknown", "#666666"), ("error", "#b000ff"), ("not_ready", "#ffaa22"),
    ("idle", "#20d477"), ("recording", "#ff3b30"), ("awaiting_outcome", "#269cff"),
];
pub const COLLECT_PULSE: &[&str] = &["recording"];

#[derive(Clone, Debug, PartialEq, Default)]
pub struct EpisodeView {
    pub id: String,
    /// per-session sequence number (the collector's `_NNN` id suffix)
    pub seq: Option<u64>,
    /// success | failure | discarded | aborted | None (not labelled)
    pub outcome: Option<String>,
    pub start_unix_ns: Option<i64>,
    pub finished: bool,
    pub task: String,
}

impl EpisodeView {
    pub fn label(&self) -> String {
        match self.seq { Some(n) => format!("#{n}"), None => self.id.clone() }
    }
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct CollectionView {
    pub phase: Phase,
    pub message: String,
    pub current: Option<EpisodeView>,
    pub task_id: String,
    pub task_name: String,
}

pub fn episode_seq(id: &str) -> Option<u64> {
    id.rsplit('_').next().filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())).and_then(|s| s.parse().ok())
}

fn episode_view(cur: &Json) -> Option<EpisodeView> {
    let id = cur.get("episode_id")?.as_str()?.to_string();
    if id.is_empty() { return None; }
    Some(EpisodeView {
        seq: episode_seq(&id),
        outcome: cur.get("outcome").and_then(Json::as_str).map(String::from),
        start_unix_ns: cur.get("start_t_ns").and_then(Json::as_i64),
        finished: cur.get("finished").and_then(Json::as_bool).unwrap_or(false),
        task: cur.pointer("/metadata/task_name").and_then(Json::as_str).unwrap_or_default().to_string(),
        id,
    })
}

/// Map a collector `GET /status/summary` `data` onto one phase. Precedence as in the
/// HoloMotion collection UI: a recording episode stays stoppable whatever readiness
/// says, an unlabelled one must be labelled before readiness matters again.
pub fn derive_collection(result: Result<&Json, &CollectorError>, mode: CollectionMode) -> CollectionView {
    let view = |phase, message: &str| CollectionView { phase, message: message.into(), ..Default::default() };
    if mode == CollectionMode::Off {
        return view(Phase::Off, "Not recording");
    }
    let data = match result {
        Ok(d) => d,
        Err(CollectorError::Unreachable(_)) if mode == CollectionMode::Auto => return view(Phase::Off, "Not recording"),
        Err(CollectorError::Unreachable(_)) => return view(Phase::Error, "Collector unreachable"),
        Err(e) => return view(Phase::Error, &format!("Collector error: {e}")),
    };
    let (Some(server), Some(episodes)) = (data.get("server").filter(|s| s.is_object()), data.get("episodes").filter(|e| e.is_object())) else {
        return view(Phase::Error, "Collector sent an invalid status");
    };
    let current = episodes.get("current_episode").and_then(episode_view);
    let pending = data.pointer("/collector/pending_metadata");
    let text = |k: &str| pending.and_then(|p| p.get(k)).and_then(Json::as_str).unwrap_or_default().to_string();
    let mut v = CollectionView { current, task_id: text("task_id"), task_name: text("task_name"), ..Default::default() };
    let collecting = episodes.pointer("/current_episode/state").and_then(Json::as_str) == Some("collecting");
    (v.phase, v.message) = if collecting {
        (Phase::Recording, String::new())
    } else if episodes.get("awaiting_outcome") == Some(&Json::Bool(true)) {
        (Phase::Awaiting, "A: success, B: failure".into())
    } else if server.get("recording_ready") != Some(&Json::Bool(true)) {
        let reason = data.pointer("/collector/readiness/reasons/0").and_then(Json::as_str).unwrap_or("");
        (Phase::NotReady, if reason.is_empty() { "Not ready".into() } else { format!("Not ready: {reason}") })
    } else {
        (Phase::Idle, "Ready".into())
    };
    v
}

// ---------------------------------------------------------------- task menu
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskEntry {
    pub id: String,
    pub name: String,
}

/// Parse a collector `GET /tasks` `data` (`{tasks: [{id, name, instruction}], ...}`).
pub fn parse_tasks(data: &Json) -> Vec<TaskEntry> {
    data.get("tasks").and_then(Json::as_array).map(|tasks| tasks.iter().filter_map(|t| {
        let id = t.get("id")?.as_str()?.to_string();
        let name = t.get("name").and_then(Json::as_str).filter(|n| !n.is_empty()).unwrap_or(&id).to_string();
        (!id.is_empty()).then_some(TaskEntry { id, name })
    }).collect()).unwrap_or_default()
}

/// The task menu is usable only between episodes with a reachable collector.
pub fn task_available(phase: Phase, tasks: &[TaskEntry]) -> bool {
    matches!(phase, Phase::Idle | Phase::NotReady) && !tasks.is_empty()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaskChoice {
    /// `menu_select` confirmed option (task display name)
    Name(String),
    /// `menu_item` fallback row index
    Row(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaskDecision {
    /// `POST /tasks/select {"id", "require_idle": true}`
    Select(String),
    /// already the next episode's task
    Unchanged,
    Refuse(String),
}

/// A headset task choice. Collection metadata only; refused while an episode records
/// or awaits its outcome (the collector refuses that too).
pub fn decide_task(phase: Phase, tasks: &[TaskEntry], current_id: &str, choice: &TaskChoice) -> TaskDecision {
    match phase {
        Phase::Recording => return TaskDecision::Refuse("Task locked while recording".into()),
        Phase::Awaiting => return TaskDecision::Refuse("Task locked: label the episode first (A/B)".into()),
        Phase::Off | Phase::Connecting | Phase::Error => return TaskDecision::Refuse("Task unavailable: no collector".into()),
        Phase::Idle | Phase::NotReady => {}
    }
    let task = match choice {
        TaskChoice::Name(n) => tasks.iter().find(|t| &t.name == n).or_else(|| tasks.iter().find(|t| &t.id == n)),
        TaskChoice::Row(i) => tasks.get(*i),
    };
    match task {
        None => TaskDecision::Refuse("Unknown task".into()),
        Some(t) if t.id == current_id => TaskDecision::Unchanged,
        Some(t) => TaskDecision::Select(t.id.clone()),
    }
}

// ---------------------------------------------------------------- render
pub struct RenderInput<'a> {
    pub control: ControlView,
    /// see `format_rate`
    pub rate: f64,
    pub rate_low_hz: f64,
    pub collection: &'a CollectionView,
    /// recording elapsed seconds (only read while recording)
    pub elapsed_s: f64,
    /// short-lived status-bar override ("" = none)
    pub notice: &'a str,
    /// alert popup text ("" = hidden)
    pub alert: &'a str,
    pub tasks: &'a [TaskEntry],
    /// declared `menu_item` fallback rows
    pub task_rows: usize,
}

/// Every state value (the caller drops keys the published Blueprint does not bind).
pub fn render(r: &RenderInput<'_>) -> BTreeMap<String, Json> {
    let c = r.collection;
    let phase = c.phase;
    let ep = c.current.as_ref();
    let (rate_text, rate_low) = format_rate(r.rate, r.rate_low_hz);
    let timer = format_elapsed(r.elapsed_s);
    let last = ep.filter(|e| e.finished).map(|e| match &e.outcome {
        Some(o) => format!("last {} {o}", e.label()),
        None => format!("last {}", e.label()),
    });
    let mut collect_text = match phase {
        Phase::Recording => {
            let mut t = format!("REC {timer}");
            if let Some(e) = ep { t += &format!(" \u{b7} {} {}", e.label(), e.id); }
            t
        }
        Phase::Awaiting => format!("Stopped {} - A: success, B: failure", ep.map(EpisodeView::label).unwrap_or_default()),
        Phase::Idle | Phase::NotReady => {
            let mut parts = vec![c.message.clone()];
            if !c.task_name.is_empty() { parts.push(c.task_name.clone()); }
            parts.extend(last);
            parts.join(" \u{b7} ")
        }
        Phase::Off | Phase::Connecting | Phase::Error => if c.message.is_empty() { "Checking collector".into() } else { c.message.clone() },
    };
    if !r.notice.is_empty() {
        // a recording / unlabelled episode keeps its timer / prompt visible
        collect_text = if matches!(phase, Phase::Recording | Phase::Awaiting) {
            format!("{collect_text} \u{b7} {}", r.notice)
        } else {
            r.notice.to_string()
        };
    }
    let lamp_text = match phase {
        Phase::Off => "No rec".to_string(),
        Phase::Connecting => "...".into(),
        Phase::Error => "Collector error".into(),
        Phase::NotReady => "Not ready".into(),
        Phase::Idle => "Ready".into(),
        Phase::Recording => format!("REC {timer}"),
        Phase::Awaiting => "A ok / B fail".into(),
    };
    let status_state = if r.control.state == "estop" || rate_low || phase == Phase::Error { "error" } else {
        match phase {
            Phase::Off => "not_recording", Phase::Connecting => "connecting", Phase::Error => "error",
            Phase::NotReady => "not_ready", Phase::Idle => "ready", Phase::Recording => "recording",
            Phase::Awaiting => "finishing",
        }
    };
    let awaiting = phase == Phase::Awaiting;
    let outcome_text = if awaiting {
        let (label, id) = ep.map(|e| (e.label(), e.id.clone())).unwrap_or_default();
        format!("Episode {label} stopped\n{id}\nA = Success      B = Failure")
    } else { String::new() };
    let available = task_available(phase, r.tasks);
    let mut v = BTreeMap::from([
        (KEY_VIDEO_VISIBLE.to_string(), json!(true)),
        (KEY_STATUS_STATE.to_string(), json!(status_state)),
        (KEY_STATUS_TEXT.to_string(), json!(format!("{} | {rate_text} | {collect_text}", r.control.bar))),
        (KEY_CONTROL_STATE.to_string(), json!(r.control.state)),
        (KEY_CONTROL_TEXT.to_string(), json!(r.control.text)),
        (KEY_ALERT_VISIBLE.to_string(), json!(!r.alert.is_empty())),
        (KEY_ALERT_TEXT.to_string(), json!(r.alert)),
        (KEY_COLLECT_STATE.to_string(), json!(phase.lamp())),
        (KEY_COLLECT_TEXT.to_string(), json!(lamp_text)),
        (KEY_OUTCOME_VISIBLE.to_string(), json!(awaiting)),
        (KEY_OUTCOME_TEXT.to_string(), json!(outcome_text)),
        (KEY_TASK_OPTIONS.to_string(), json!(r.tasks.iter().map(|t| t.name.as_str()).collect::<Vec<_>>())),
        (KEY_TASK_VALUE.to_string(), json!(c.task_name)),
        (KEY_TASK_AVAILABLE.to_string(), json!(available)),
    ]);
    for (i, t) in r.tasks.iter().take(r.task_rows).enumerate() {
        v.insert(format!("{KEY_TASK_ROW_PREFIX}{i}"), json!(!c.task_id.is_empty() && t.id == c.task_id));
    }
    v
}

/// Values whose change is published at once (mode, phase, prompts, task); anything
/// else (timer text, measured rate) waits for the periodic refresh.
pub const DISCRETE_KEYS: &[&str] = &[
    KEY_STATUS_STATE, KEY_CONTROL_STATE, KEY_CONTROL_TEXT, KEY_ALERT_VISIBLE, KEY_ALERT_TEXT,
    KEY_COLLECT_STATE, KEY_OUTCOME_VISIBLE, KEY_OUTCOME_TEXT, KEY_TASK_OPTIONS, KEY_TASK_VALUE,
    KEY_TASK_AVAILABLE,
];

pub fn discrete_changed(a: &BTreeMap<String, Json>, b: &BTreeMap<String, Json>) -> bool {
    DISCRETE_KEYS.iter().any(|k| a.get(*k) != b.get(*k))
        || a.iter().filter(|(k, _)| k.starts_with(KEY_TASK_ROW_PREFIX)).any(|(k, v)| b.get(k) != Some(v))
}
