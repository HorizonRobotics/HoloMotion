//! Plugin interfaces shared by all crates. Implementations live in their own
//! crates (`hd-sonic`, `hd-runtime`, `hd-io`, `hd-hal-unitree`, ...) and are
//! wired together by the application layer from a profile.

use std::collections::BTreeMap;

use anyhow::Result;

use crate::robot::RobotSpec;
use crate::types::{CommandFrame, JointCommand, RobotState};

// ------------------------------------------------------------------ HAL
/// Feedback source declared by the actual transport, never inferred from pacing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum FeedbackOrigin {
    #[default]
    Unknown = 0,
    Physical = 1,
    Simulation = 2,
    PhysicalShadow = 3,
}

impl FeedbackOrigin {
    /// Diagnostic value carried through the guard's extensible stats map.
    pub fn from_stat(value: Option<&f64>) -> Self {
        match value.copied() {
            Some(1.0) => Self::Physical,
            Some(2.0) => Self::Simulation,
            Some(3.0) => Self::PhysicalShadow,
            _ => Self::Unknown,
        }
    }
}
/// Hardware abstraction: turns a transport into `RobotState`s and accepts PD targets.
///
/// Real HALs (`lockstep() == false`) re-send the latched target from their own
/// high-rate thread; nothing may be published before the first `write_command`.
pub trait RobotInterface: Send {
    /// Source identity for collection. Unclassified injected transports stay unknown.
    fn feedback_origin(&self) -> FeedbackOrigin {
        FeedbackOrigin::Unknown
    }
    /// Open the transport. Must not actuate the robot.
    fn start(&mut self) -> Result<()>;
    /// Close the transport; real robots are left damped.
    fn stop(&mut self) -> Result<()>;
    /// Latest state, `None` before the first sample.
    fn read_state(&mut self) -> Option<RobotState>;
    /// Latch a new PD target.
    fn write_command(&mut self, cmd: &JointCommand);
    /// True when `step()` advances simulated time.
    fn lockstep(&self) -> bool {
        false
    }
    /// Advance simulated time (lockstep HALs only).
    fn step(&mut self, _dt: f64) {}
    /// FSM mode changed (sim releases its virtual gantry on ACTIVE).
    fn notify_mode(&mut self, _mode: &str) {}
    /// Transport statistics (writes, crc errors, ...), for status/preflight.
    fn stats(&self) -> BTreeMap<String, f64> {
        BTreeMap::new()
    }
    /// Transport-level safety latch. `Some(reason)` while the HAL has taken the robot
    /// out of the runtime's hands on its own -- command watchdog expired (no fresh
    /// `write_command` within `command_timeout_s`) or the hardware remote e-stop was
    /// pressed -- and is sending damping by itself. While latched, `write_command` is
    /// ignored. The runtime turns a latch into an FSM fault.
    fn safety_latch(&self) -> Option<String> {
        None
    }
    /// Low-level command samples seen on the bus that this HAL did not publish
    /// (cumulative; 0 when the HAL cannot tell). A rising count while the runtime owns
    /// the robot means a second controller is writing commands.
    fn foreign_command_samples(&self) -> u64 {
        0
    }
    /// Clear the safety latch; called by the runtime right before an operator STANDUP.
    /// Returns `Err(reason)` when the latch cannot be cleared yet (e.g. the e-stop
    /// buttons are still held); the STANDUP is then refused.
    fn rearm(&mut self) -> std::result::Result<(), String> {
        Ok(())
    }
}

// ------------------------------------------------------------------ controller
/// Static description of a controller.
#[derive(Clone, Debug, Default)]
pub struct ControllerInfo {
    pub capabilities: crate::actions::ControllerCapabilities,
    pub name: String,
    pub kind: String,
    pub control_hz: f64,
    /// default pose (robot order) the FSM stands up to before activation
    pub default_q: Vec<f64>,
    pub kp: Vec<f64>,
    pub kd: Vec<f64>,
    /// logical name -> file path
    pub model_files: BTreeMap<String, String>,
    /// logical name -> pinned sha256 (may be empty = unpinned)
    pub model_sha256: BTreeMap<String, String>,
    pub compatible_robots: Vec<String>,
}

/// Telemetry value recorded per tick.
#[derive(Clone, Debug, PartialEq)]
pub enum Telemetry {
    F64(f64),
    I64(i64),
    Vec(Vec<f64>),
    Str(String),
}

/// Low-level whole-body controller ("cerebellum"). Called from the control thread.
pub trait Controller: Send {
    fn info(&self) -> ControllerInfo;
    fn policy_ids(&self) -> &[String] { &[] }
    fn selected_policy(&self) -> Option<&str> { None }
    fn select_policy(&mut self, _id: &str, _state: &RobotState) -> Result<()> {
        anyhow::bail!("controller does not support policy selection")
    }
    /// Load weights and warm up. Must not talk to the robot.
    fn load(&mut self) -> Result<()>;
    /// Called when the controller takes over the robot (FSM enters ACTIVE).
    fn reset(&mut self, state: &RobotState) -> Result<()>;
    /// One control tick.
    fn step(&mut self, state: &RobotState, frame: &CommandFrame) -> Result<JointCommand>;
    /// Called on every tick while the robot waits in HOLD for activation. Must not
    /// block: use it to precompute expensive activation work (e.g. SONIC's initial
    /// planner run) in the background so `reset()` stays within one control period.
    fn prepare(&mut self, _state: &RobotState) {}
    /// Called on every tick, in every FSM mode, with the arbitrated command frame,
    /// right after arbitration and before `activation_ready` / `reset` / `step`. Lets
    /// a controller whose activation depends on the command stream (e.g. HoloMotion
    /// motion tracking: a reference window must have been received) track it before
    /// ACTIVE. Must not block or allocate in steady state.
    fn observe_command(&mut self, _frame: &CommandFrame) {}
    /// Whether `reset(state)` can run within one control period right now. Checked
    /// before an `activate` request is forwarded to the FSM; `Err(reason)` refuses the
    /// activation (e.g. "planner plan not ready"). Must not block.
    fn activation_ready(&mut self, _state: &RobotState) -> std::result::Result<(), String> {
        Ok(())
    }
    /// Whether the controller can enter / run its built-in stand reference (ACTIVE `stand`
    /// sub-mode: a static standing pose instead of the command stream). Must not block.
    fn stand_ready(&mut self, _state: &RobotState) -> std::result::Result<(), String> {
        Err("controller has no stand mode".into())
    }
    /// Switch the stand sub-mode (only called after `stand_ready` succeeded, in ACTIVE).
    fn set_stand(&mut self, _on: bool) {}
    /// Typed execution provenance; consumers must not recover semantics from telemetry names.
    fn execution_trace(&self) -> crate::actions::ControllerTrace<'_> {
        crate::actions::ControllerTrace::default()
    }
    /// Per-tick internals worth recording.
    fn telemetry(&self) -> BTreeMap<String, Telemetry> {
        BTreeMap::new()
    }
    /// Current frame of the reference window used by the last `step` (HoloMotion:
    /// qpos 36 = root pos 3 + root quat wxyz 4 + 29 dof, robot order). Exported by the
    /// robot stream; None = the controller has no reference (default).
    fn reference_qpos(&self) -> Option<&[f32]> {
        None
    }
    /// Source IDs paired with `reference_qpos`, including the retained IDs while frozen.
    fn reference_identity(&self) -> crate::ReferenceIdentity {
        crate::ReferenceIdentity::default()
    }
    /// State published back to teleop front-ends (e.g. SONIC `g1_debug`: `body_q_measured`).
    fn feedback(&self) -> BTreeMap<String, Vec<f64>> {
        BTreeMap::new()
    }
    fn close(&mut self) {}
}

// ------------------------------------------------------------------ command sources
/// FSM events.
pub mod events {
    pub const SESSION_CLIP_FINISHED: &str = "session_clip_finished";
    pub const POLICY_SELECT_PREFIX: &str = "select_policy/";
    pub const STANDUP: &str = "standup";
    pub const ACTIVATE: &str = "activate";
    /// HOLD -> ACTIVE on the controller's standing reference, or ACTIVE teleop -> stand.
    /// Not a guard event: the runtime forwards an `activate` to the FSM when needed.
    pub const STAND: &str = "stand";
    pub const HOLD: &str = "hold";
    pub const DAMP: &str = "damp";
    pub const ESTOP: &str = "estop";
    pub const ZERO_TORQUE: &str = "zero_torque";
    pub const FSM: &[&str] = &[STANDUP, ACTIVATE, HOLD, DAMP, ESTOP, ZERO_TORQUE];

    pub const EPISODE_TOGGLE: &str = "episode_toggle";
    pub const EPISODE_START: &str = "episode_start";
    pub const EPISODE_STOP: &str = "episode_stop";
    pub const EPISODE_SUCCESS: &str = "episode_success";
    pub const EPISODE_FAILURE: &str = "episode_failure";
    pub const EPISODE_DISCARD: &str = "episode_discard";
    pub const EPISODE: &[&str] = &[
        EPISODE_TOGGLE,
        EPISODE_START,
        EPISODE_STOP,
        EPISODE_SUCCESS,
        EPISODE_FAILURE,
        EPISODE_DISCARD,
    ];

    /// Data-collection episode events for holodeploy-collect only (robot stream
    /// `episode_event` codes 7 / 8, with legacy 6 / 5): the control loop forwards them on the stream and logs
    /// them, but its own recorder ignores them (on real profiles it records every
    /// activation, which collection gestures must not cut). Emitted by the headset in
    /// `operator_xr` for either policy (right A / B without grip).
    /// Legacy start / stop + success event, retained for compatible producers.
    /// Start a collection episode, or stop the recording one and label it success.
    pub const COLLECT_TOGGLE_SUCCESS: &str = "collect_toggle_success";
    /// Stop the recording collection episode and label it discarded (or label a stopped one).
    pub const COLLECT_DISCARD: &str = "collect_discard";
    /// Right A: start / stop pending outcome / confirm a stopped episode as success.
    pub const COLLECT_TOGGLE: &str = "collect_toggle";
    /// Right B: mark a stopped collection episode as failure.
    pub const COLLECT_FAILURE: &str = "collect_failure";
    /// Headset left click while ACTIVE in `operator_xr` `mode: buttons` (the replay): no FSM
    /// change -- the robot stays ACTIVE on its policy; `holodeploy replay` rewinds smoothly to
    /// the first frame / plays (robot stream code 10; holodeploy-collect ignores it).
    pub const HEADSET_CYCLE: &str = "headset_cycle";
    /// Robot-stream-only events (forwarded and logged, never acted on by the loop).
    pub const COLLECT: &[&str] = &[
        COLLECT_TOGGLE_SUCCESS,
        COLLECT_DISCARD,
        COLLECT_TOGGLE,
        COLLECT_FAILURE,
        HEADSET_CYCLE,
    ];

    pub const TAKEOVER: &str = "takeover";
    pub const HANDBACK: &str = "handback";
    pub const TAKEOVER_TOGGLE: &str = "takeover_toggle";
    pub const REINIT_HEADING: &str = "reinit_heading";
}

/// Spoken operator feedback (the G1 loudspeaker via `holodeploy-voice`). The loop calls `announce` on
/// the control thread with an FSM mode name (`HOLD`, `ACTIVE`, the virtual `STAND`),
/// `ready` (once: first robot state), `refused`, `guard_lost`, `episode_started` / `episode_stopped` (manual episodes) or a
/// source notice; unknown keys are ignored. Must never block.
pub trait Announcer: Send {
    fn announce(&mut self, key: &str);
    /// Finish what is queued (bounded) and stop; called once at loop shutdown.
    fn close(&mut self) {}
}

/// Whether a source is an operator or a learned policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceRole {
    Human,
    Policy,
}

#[derive(Clone, Debug, Default)]
pub struct SourceOutput {
    pub frame: Option<CommandFrame>,
    pub events: Vec<String>,
    /// producing fresh data (operator streaming / policy chunk valid)
    pub active: bool,
    /// operator explicitly engaged (e.g. VR 3-point streaming on) -> DAgger takeover
    pub engaged: bool,
    pub info: BTreeMap<String, String>,
    /// numeric per-tick diagnostics (stream ages, message counters, ...), recorded as
    /// `human_source/<key>` for the chosen human source and shown in `/status`
    pub telemetry: BTreeMap<String, Telemetry>,
    /// one-off operator console lines (state transitions: "stream mode A -> B",
    /// "planner stream stale"); logged by the loop through its non-blocking log queue
    pub notices: Vec<String>,
}

/// Per-tick snapshot of the human source the arbiter chose (recorded as `human_source/*`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceTick {
    /// index into the loop's source list (`meta.notes.sources`)
    pub index: usize,
    pub active: bool,
    pub engaged: bool,
    pub telemetry: BTreeMap<String, Telemetry>,
}

/// Observation packet delivered to policy sources every tick (DAgger protocol `obs`).
#[derive(Clone, Debug)]
pub struct PolicyObservation {
    pub stamp_ns: i64,
    pub state: RobotState,
    pub command: CommandFrame,
    pub actor: String,
    pub fsm: String,
}

/// Anything producing command frames / operator events. `poll` is called once per
/// control tick from the control thread and must never block; network I/O lives in
/// the source's own threads.
pub trait CommandSource: Send {
    fn policy_ids(&self) -> &[String] { &[] }
    fn select_policy(&mut self, _id: &str) -> Result<()> {
        anyhow::bail!("source does not support policy selection")
    }
    /// Explicit brain output contract; None denotes a legacy or event-only source.
    fn action_spec(&self) -> Option<&crate::ActionSpec> {
        None
    }
    fn name(&self) -> &str;
    fn role(&self) -> SourceRole;
    fn start(&mut self) -> Result<()> {
        Ok(())
    }
    fn stop(&mut self) {}
    fn poll(&mut self, state: Option<&RobotState>, now_ns: i64) -> SourceOutput;
    /// Validate model-specific input mapping before starting any transport.
    fn validate_robot(&self, _robot: &RobotSpec) -> Result<()> {
        Ok(())
    }
    /// Additional activation gate (cached, non-blocking). Default sources impose none.
    fn activation_ready(&self) -> std::result::Result<(), String> {
        Ok(())
    }
    /// Controller/runtime feedback (e.g. forwarded to the SONIC manager as `g1_debug`).
    fn publish_feedback(&mut self, _feedback: &BTreeMap<String, Vec<f64>>) {}
    /// Robot FSM entered `mode`.
    fn notify_fsm(&mut self, _mode: &str) {}
    /// An FSM request was refused or cancelled (guard gate, latch, activation gate);
    /// `reason` is the operator log line. Display only (e.g. the Operator Blueprint
    /// alert): called from the control thread, must never block.
    fn notify_refused(&mut self, _reason: &str) {}
    /// Policy sources: latest observation packet.
    fn observe(&mut self, _obs: &PolicyObservation) {}
    /// Policy sources: controller (re)activated -> reset recurrent state server-side.
    fn request_reset(&mut self) {}
}

// ------------------------------------------------------------------ recording
/// One control tick as seen by the recorder (`contracts/episode_schema.md`).
/// Produced by the runtime loop, consumed by an [`EpisodeSink`] (hd-io).
#[derive(Clone, Debug)]
pub struct TickRecord {
    pub t_ns: i64,
    pub wall_ns: i64,
    /// FSM mode code: 0 PASSIVE 1 DAMPING 2 STANDUP 3 HOLD 4 ACTIVE 5 ESTOP
    pub fsm: i8,
    pub state: RobotState,
    /// command actually executed
    pub command: CommandFrame,
    /// operator's command (if a human source exists)
    pub human: Option<CommandFrame>,
    /// policy proposal (DAgger shadow)
    pub policy: Option<CommandFrame>,
    /// 0 none, 1 human, 2 policy
    pub actor: i8,
    pub intervention: bool,
    pub blend_alpha: f64,
    pub policy_available: bool,
    /// post-safety-filter command (None when nothing was commanded)
    pub joint_cmd: Option<JointCommand>,
    pub clamped_joints: u32,
    /// controller telemetry (only while ACTIVE)
    pub controller: BTreeMap<String, Telemetry>,
    /// the chosen human source's flags + telemetry (None without a human source)
    pub human_source: Option<SourceTick>,
    /// `command` was passed to `Controller::step` this tick (ACTIVE, step succeeded)
    pub controller_stepped: bool,
}

/// Metadata attached to a new episode.
#[derive(Clone, Debug, Default)]
pub struct EpisodeStart {
    pub task: Option<String>,
    pub instruction: Option<String>,
    pub operator: Option<String>,
    /// arbiter mode: teleop | policy | dagger
    pub mode: String,
    /// command source names in loop order (`meta.notes.sources`)
    pub sources: Vec<String>,
    /// started automatically on activation (`runtime.auto_record_on_activate`)
    pub auto: bool,
}

/// Episode recorder interface. Implementations must never block the control thread
/// (buffer in memory, write from a background thread).
pub trait EpisodeSink: Send {
    fn recording(&self) -> bool;
    /// Whether `record` wants ticks right now. Default: only while recording; a sink
    /// keeping a pre-roll ring buffer (ticks before the episode start) returns true.
    fn wants_ticks(&self) -> bool {
        self.recording()
    }
    /// Returns the new episode id (or the current one if already recording).
    fn start(&mut self, meta: EpisodeStart) -> Result<String>;
    /// outcome: success | failure | discarded | None (pending). Returns the stopped id.
    fn stop(&mut self, outcome: Option<&str>) -> Option<String>;
    /// Label the last finished episode.
    fn label_last(&mut self, outcome: &str);
    fn record(&mut self, tick: &TickRecord);
    fn log_event(&mut self, kind: &str, data: &BTreeMap<String, String>);
    fn current_id(&self) -> Option<String>;
    fn current_ticks(&self) -> u64;
    fn last_finished_id(&self) -> Option<String>;
    /// Flush and join writer threads.
    fn close(&mut self);
}

// ------------------------------------------------------------------ runtime handle
/// Thread-safe handle to a running control loop, used by the HTTP episode server,
/// CLI and Python bindings.
pub trait RuntimeHandle: Send + Sync {
    /// Queue an operator/episode event with optional string payload (task, instruction, ...).
    fn post_event(&self, name: &str, payload: BTreeMap<String, String>);
    /// Status snapshot as a JSON object string (fsm, actor, intervention, recording, ...).
    fn status_json(&self) -> String;
    /// Label the last finished episode directly (outcome success|failure|discarded).
    fn label_last(&self, outcome: &str) -> bool;
    /// Episode root directory, if recording is configured.
    fn episode_root(&self) -> Option<std::path::PathBuf>;
    fn request_stop(&self);
}
