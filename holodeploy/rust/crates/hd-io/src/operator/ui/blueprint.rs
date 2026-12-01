//! The robot Blueprint (contracts/operator_blueprint.md) and its degradation to the
//! primitives this Operator SDK build defines (`Blueprint::retain_supported`).
use std::collections::BTreeSet;

use operator_xr::Blueprint;
use serde_json::{json, Map, Value as Json};

use super::model::*;

pub const BLUEPRINT_ID: &str = "holodeploy.operator";
pub const VIDEO_PANEL_ID: &str = "video_panel";
pub const CONTROL_LAMP_ID: &str = "control_lamp";
pub const COLLECT_LAMP_ID: &str = "collect_lamp";
pub const OUTCOME_PROMPT_ID: &str = "outcome_prompt";
pub const ALERT_PROMPT_ID: &str = "alert_prompt";
pub const TASK_SELECT_ID: &str = "task_select";
pub const TASK_ROW_ID_PREFIX: &str = "task_row_";
/// `menu_select` confirm (value: task display name)
pub const ACTION_SELECT_TASK: &str = "holodeploy.collect.select_task";
/// `menu_item` fallback row `<i>` (value: bool, ignored)
pub const ACTION_SELECT_TASK_ROW_PREFIX: &str = "holodeploy.collect.select_task.";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TaskMenuKind {
    #[default]
    Select,
    Rows,
}

/// How the task menu ended up in the published Blueprint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaskUi {
    None,
    Select,
    /// `menu_item` rows for the first n tasks
    Rows(usize),
}

pub struct BuiltBlueprint {
    pub json: String,
    pub revision: u64,
    /// state keys bound by the retained components; values for others are dropped
    pub bound: BTreeSet<String>,
    pub task_ui: TaskUi,
    /// components / properties / bindings this SDK build does not define
    pub dropped: Vec<String>,
}

pub struct BlueprintSpec<'a> {
    pub revision: u64,
    pub video_panel: bool,
    /// collection elements (right lamp, outcome prompt, task menu)
    pub collection: bool,
    pub tasks: &'a [TaskEntry],
    pub max_task_rows: usize,
    /// `select` (menu_select, rows only if the SDK lacks it) or `rows` (menu_item
    /// rows, for headset APKs that predate menu_select: they drop unknown primitives)
    pub task_menu: TaskMenuKind,
    /// extra candidate components (tests: a primitive this build does not know)
    pub extra: Vec<Json>,
}

fn colors(map: &[(&str, &str)]) -> Json {
    Json::Object(map.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<Map<_, _>>())
}

fn lamp(id: &str, anchor: &str, colors_: Json, pulse: &[&str], hz: f64, bindings: Json) -> Json {
    json!({"id": id, "type": "status_lamp", "anchor": anchor,
           "transform": {"position": [0.0, 0.08, 0.0]},
           "properties": {"radius": 0.008, "colors": colors_, "pulse_states": pulse, "pulse_hz": hz, "font_size": 24},
           "bindings": bindings})
}

fn prompt(id: &str, y: f64, color: &str, text_key: &str, visible_key: &str) -> Json {
    json!({"id": id, "type": "label", "anchor": "head", "user_overridable": false,
           "transform": {"position": [0.0, y, -1.0]},
           "properties": {"text": "", "font_size": 40, "pixel_size": 0.001, "outline_size": 10, "color": color, "visible": false},
           "bindings": {"text": text_key, "visible": visible_key}})
}

fn task_rows(tasks: &[TaskEntry], max: usize) -> Vec<Json> {
    tasks.iter().take(max).enumerate().map(|(i, t)| json!({
        "id": format!("{TASK_ROW_ID_PREFIX}{i}"), "type": "menu_item",
        "properties": {"title": format!("Task: {}", t.name), "action": format!("{ACTION_SELECT_TASK_ROW_PREFIX}{i}"),
                       "locked_text": "Select", "unlocked_text": "Selected", "unavailable_text": "Locked"},
        "bindings": {"value": format!("{KEY_TASK_ROW_PREFIX}{i}"), "available": KEY_TASK_AVAILABLE},
    })).collect()
}

/// The candidate component list (newest primitives first choice).
pub fn candidate(spec: &BlueprintSpec<'_>) -> Vec<Json> {
    let mut c = Vec::new();
    if spec.video_panel {
        c.push(json!({"id": VIDEO_PANEL_ID, "type": "video_panel",
            "bindings": {"visible": KEY_VIDEO_VISIBLE, "status_state": KEY_STATUS_STATE, "status_text": KEY_STATUS_TEXT}}));
    }
    c.push(lamp(CONTROL_LAMP_ID, "left_controller", colors(CONTROL_COLORS), CONTROL_PULSE, 4.0,
                json!({"state": KEY_CONTROL_STATE, "text": KEY_CONTROL_TEXT})));
    c.push(lamp(COLLECT_LAMP_ID, "right_controller", colors(COLLECT_COLORS), COLLECT_PULSE, 2.0,
                json!({"state": KEY_COLLECT_STATE, "text": KEY_COLLECT_TEXT})));
    c.push(prompt(ALERT_PROMPT_ID, 0.05, "#ff453a", KEY_ALERT_TEXT, KEY_ALERT_VISIBLE));
    if spec.collection {
        c.push(prompt(OUTCOME_PROMPT_ID, -0.08, "#ffd60a", KEY_OUTCOME_TEXT, KEY_OUTCOME_VISIBLE));
        if !spec.tasks.is_empty() && spec.task_menu == TaskMenuKind::Select {
            c.push(json!({"id": TASK_SELECT_ID, "type": "menu_select",
                "properties": {"title": "Task", "action": ACTION_SELECT_TASK, "dialog_title": "Task for the next episodes",
                               "unavailable_text": "Locked", "empty_text": "Not set"},
                "bindings": {"options": KEY_TASK_OPTIONS, "value": KEY_TASK_VALUE, "available": KEY_TASK_AVAILABLE}}));
        }
    }
    c.extend(spec.extra.iter().cloned());
    c
}

fn parse(revision: u64, components: Vec<Json>) -> Result<Blueprint, String> {
    serde_json::from_value(json!({"schema": "operator.blueprint.v1", "blueprint_id": BLUEPRINT_ID,
                                  "revision": revision, "components": components}))
        .map_err(|e| format!("Blueprint JSON: {e}"))
}

/// Build, drop what this SDK build does not define, fall back from `menu_select` to
/// one `menu_item` row per task (or use rows when configured), validate. Never fails because of a missing optional
/// primitive; an `Err` means the Blueprint itself is invalid (a bug).
pub fn build(spec: &BlueprintSpec<'_>) -> Result<BuiltBlueprint, String> {
    let mut bp = parse(spec.revision, candidate(spec))?;
    let (mut dropped, _) = bp.retain_supported();
    let mut task_ui = if bp.components.iter().any(|c| c.id == TASK_SELECT_ID) { TaskUi::Select } else { TaskUi::None };
    if task_ui == TaskUi::None && spec.collection && !spec.tasks.is_empty() && spec.max_task_rows > 0 {
        let mut components: Vec<Json> = bp.components.iter().map(|c| serde_json::to_value(c).expect("component JSON")).collect();
        let rows = task_rows(spec.tasks, spec.max_task_rows);
        let n = rows.len();
        components.extend(rows);
        bp = parse(spec.revision, components)?;
        let (more, _) = bp.retain_supported();
        dropped.extend(more);
        if bp.components.iter().any(|c| c.id.starts_with(TASK_ROW_ID_PREFIX)) { task_ui = TaskUi::Rows(n); }
    }
    bp.validate()?;
    let bound = bp.binding_specs()?.into_keys().collect();
    let json = serde_json::to_string(&bp).map_err(|e| e.to_string())?;
    Ok(BuiltBlueprint { json, revision: spec.revision, bound, task_ui, dropped })
}
