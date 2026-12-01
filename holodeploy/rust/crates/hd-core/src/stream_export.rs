//! Per-tick robot stream export hook of the control loop (`robot_stream:` in the
//! profile, claw/architecture/collection_design.md §4).
//!
//! The control thread hands one borrowed [`TickExport`] per tick to a [`TickExporter`]
//! (implemented by hd-io's `robot_stream::ZmqRobotStream`). Implementations must never
//! block the caller: encode, `try_send` to a background thread, drop + count when full.

use std::collections::BTreeMap;

use crate::{JointCommand, RobotState};

/// Episode event codes carried by the robot stream (`episode_event`).
pub mod episode_event {
    pub const NONE: u8 = 0;
    pub const TOGGLE: u8 = 1;
    pub const STOP: u8 = 2;
    pub const SUCCESS: u8 = 3;
    pub const FAILURE: u8 = 4;
    /// stop + label discarded (or label a stopped episode discarded): `episode_discard`
    /// (e.g. holodeploy-rs HTTP `/episodes/discard`, SONIC headset B+grip) and `collect_discard`
    pub const DISCARD: u8 = 5;
    /// Legacy start / stop + success: `collect_toggle_success` (v1 headset mapping)
    pub const TOGGLE_SUCCESS: u8 = 6;
    /// HoloMotion headset A: start / stop pending / confirm success.
    pub const HEADSET_TOGGLE: u8 = 7;
    /// HoloMotion headset B: failure answer for a stopped episode.
    pub const HEADSET_FAILURE: u8 = 8;
    /// An explicit ESTOP request also terminates recording while the body is passive.
    pub const ESTOP_REQUEST: u8 = 9;
    /// Headset left click while ACTIVE in `operator_xr` `mode: buttons`: replay rewind / play.
    pub const HEADSET_CYCLE: u8 = 10;

    /// Stream code of an episode event name (`episode_toggle` -> 1, ...); None for
    /// events the stream does not carry (`episode_start`, other FSM events, ...).
    /// Codes 7-9 require robot_stream/2; legacy 1-6 retain their meaning.
    pub fn code(name: &str) -> Option<u8> {
        match name {
            crate::events::EPISODE_TOGGLE => Some(TOGGLE),
            crate::events::EPISODE_STOP => Some(STOP),
            crate::events::EPISODE_SUCCESS => Some(SUCCESS),
            crate::events::EPISODE_FAILURE => Some(FAILURE),
            crate::events::EPISODE_DISCARD | crate::events::COLLECT_DISCARD => Some(DISCARD),
            crate::events::COLLECT_TOGGLE_SUCCESS => Some(TOGGLE_SUCCESS),
            crate::events::COLLECT_TOGGLE => Some(HEADSET_TOGGLE),
            crate::events::COLLECT_FAILURE => Some(HEADSET_FAILURE),
            crate::events::ESTOP => Some(ESTOP_REQUEST),
            crate::events::HEADSET_CYCLE => Some(HEADSET_CYCLE),
            _ => None,
        }
    }
}

/// What the control loop exports every tick (borrowed; the loop allocates nothing).
#[derive(Clone, Copy, Debug)]
pub struct TickExport<'a> {
    /// loop tick counter (1-based: `LoopStats::ticks` after this tick)
    pub tick: u64,
    /// runtime clock of the tick (= episode `TickRecord::t_ns`; CLOCK_MONOTONIC on
    /// real robots, simulated time for lockstep HALs)
    pub mono_ns: i64,
    /// CLOCK_REALTIME at export
    pub t_ns: i64,
    /// FSM mode code (`Mode::code`: 0 PASSIVE .. 5 ESTOP), after the tick
    pub fsm: i8,
    /// robot state of this tick (None before the first state)
    pub state: Option<&'a RobotState>,
    /// command sent to the guard / written to the HAL this tick (robot order)
    pub cmd: Option<&'a JointCommand>,
    /// this tick's `cmd` is a controller action (ACTIVE step forwarded to the guard)
    pub policy_action: bool,
    /// current frame of the controller's reference window used by this tick's step
    /// (HoloMotion: 36 = root pos 3 + root quat wxyz 4 + 29 dof, robot order)
    pub ref_qpos: Option<&'a [f32]>,
    pub reference_identity: crate::ReferenceIdentity,
    /// the controller's reference is frozen (`reference_stale` telemetry)
    pub reference_stale: bool,
    /// ACTIVE on the controller's built-in standing reference (runtime `stand` sub-mode)
    pub stand_reference: bool,
    /// Exact SONIC decoder input for this tick (64 floats).
    /// Only present for a successfully forwarded policy step.
    pub motion_latent: Option<&'a [f64]>,
    /// SONIC origin/mode: -2 external brain, 0 g1, 1 teleop, 2 smpl; otherwise absent.
    pub encoder_mode: Option<i64>,
    /// SONIC encoder completion (external: translated envelope production stamp) /
    /// local decoder invocation, producer CLOCK_REALTIME ns.
    pub token_generated_t_ns: Option<i64>,
    pub token_used_t_ns: Option<i64>,
    /// Producer realtime minus runtime-clock ns, measured at export.
    pub clock_offset_ns: i64,
    /// Actual transport source: 0 unknown, 1 physical HAL arrival, 2 simulation, 3 physical shadow.
    pub state_timestamp_kind: i64,
    /// the guard has a safety latch set
    pub latched: bool,
    /// controller name
    pub controller: &'a str,
    /// Pinned model identities verified by controller load; serialized once by runtime.
    pub model_identity: &'a str,
    /// episode events of this tick ([`episode_event`] codes, from command sources
    /// such as the remote and from posted events), usually empty
    pub episode_events: &'a [u8],
}

/// Non-blocking sink for [`TickExport`].
pub trait TickExporter: Send {
    /// Called from the control thread once per tick. Must never block.
    fn export(&mut self, t: &TickExport<'_>);
    /// Counters for `/status` (`seq`, `sent`, `dropped`, ...).
    fn stats(&self) -> BTreeMap<String, f64>;
    /// Flush what is queued and stop (idempotent).
    fn close(&mut self) {}
}
