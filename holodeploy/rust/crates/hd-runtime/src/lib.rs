//! holodeploy runtime: robot FSM, safety supervisor, human/policy command
//! arbiter and the (real-time) control loop. Port of `python/holodeploy/runtime`
//! and `python/holodeploy/commands/{arbiter,scripted}.py`.
//!
//! Depends only on `hd-core`: the HAL, controller, command sources and episode
//! sink are trait objects wired together by the application layer.
//!
//! ```no_run
//! use hd_runtime::{CommandArbiter, ControlLoop, NullHal, ScriptedSource};
//! use hd_runtime::testing::MockController;
//! # fn main() -> anyhow::Result<()> {
//! let robot = hd_core::RobotSpec::load("robots/unitree_g1.yaml")?;
//! let sources: Vec<Box<dyn hd_core::CommandSource>> = vec![Box::new(ScriptedSource::from_value(
//!     "script",
//!     &serde_yaml::from_str("{steps: [{t: 0.1, events: [standup]}]}")?,
//! )?)];
//! let arbiter = CommandArbiter::for_sources(&serde_yaml::Value::Null, &sources)?;
//! let ctrl = MockController::for_robot(&robot, 50.0);
//! let mut lp = ControlLoop::new(robot.clone(), Box::new(NullHal::new(&robot)), Box::new(ctrl),
//!                               sources, arbiter, None, &serde_yaml::Value::Null)?;
//! let running = lp.spawn(Some(5.0))?;          // dedicated real-time thread
//! println!("{}", hd_core::RuntimeHandle::status_json(&running.handle));
//! let (lp, result) = running.join()?;
//! # let _ = (lp, result); Ok(()) }
//! ```

pub mod arbiter;
pub mod control;
pub mod handle;
pub mod scripted;
pub mod step_stats;
pub mod testing;

// moved to hd-guard (the safety guard owns FSM, safety and the transport clock)
pub use hd_guard::{fsm, null_hal, rt, safety};
pub use hd_guard::{EmbeddedGuard, GuardConfig, GuardCore, GuardPort, IpcGuard, IpcGuardConfig};

pub use arbiter::{blend_frames, Actor, ArbiterConfig, ArbiterMode, CommandArbiter, Decision, Takeover};
pub use control::{ControlLoop, LoopConfig, LoopStats, RunningLoop};
pub use fsm::{Mode, RobotFsm, Transition};
pub use handle::{LoopCommand, LoopHandle, StatusSnapshot, TimingSnapshot};
pub use null_hal::{NullHal, NullHalProbe, NullHalProbeState};
pub use rt::{monotonic_ns, LatencyHistogram, LatencySummary, RtSetup};
pub use safety::{SafetyConfig, SafetyReport, SafetySupervisor};
pub use scripted::{ScriptStep, ScriptedSource};
