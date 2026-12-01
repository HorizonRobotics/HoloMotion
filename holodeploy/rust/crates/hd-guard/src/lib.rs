//! holodeploy safety guard.
//!
//! The guard is the small, model-independent half of the deployment runtime. It owns
//! the robot transport (lowstate / lowcmd, CRC, MotionSwitcher via the HAL), the robot
//! FSM, all safety checks that do not need a model (stale state, NaN, tilt, joint
//! velocity, joint limits, per-tick step, gain caps) and the command watchdog. It has
//! no GPU / onnxruntime dependency.
//!
//! * [`core::GuardCore`] -- FSM + safety + command-by-mode, shared by both deployments;
//! * [`port::GuardPort`] -- what the policy-side control loop (hd-runtime) talks to:
//!   [`port::EmbeddedGuard`] (single process: simulation, lockstep, hd-py) or
//!   [`client::IpcGuard`] (real robot: separate `holodeploy-guard` process);
//! * [`server::GuardServer`] -- the `holodeploy-guard` process loop;
//! * [`proto`] / [`ipc`] -- the wire protocol and the unix-socket transport.
//!
//! `fsm`, `safety`, `rt` and `null_hal` moved here from hd-runtime (which re-exports them).

pub mod client;
pub mod core;
pub mod evlog;
pub mod fsm;
pub mod ipc;
pub mod null_hal;
pub mod pico_estop;
pub mod port;
pub mod proc_scan;
pub mod profile;
pub mod proto;
pub mod rt;
pub mod safety;
pub mod server;

pub use client::{IpcGuard, IpcGuardConfig};
pub use core::{EventOutcome, GuardConfig, GuardCore, MotorHealth};
pub use fsm::{Mode, RobotFsm, Transition};
pub use null_hal::{NullHal, NullHalProbe, NullHalProbeState};
pub use pico_estop::{PicoEstop, PicoEstopConfig, PicoStats, PicoStatus};
pub use port::{EmbeddedGuard, GuardPort};
pub use rt::{monotonic_ns, LatencyHistogram, LatencySummary, RtSetup};
pub use safety::{SafetyConfig, SafetyReport, SafetySupervisor};
pub use server::{GuardServer, ServerConfig, ServerStats};
