//! `holodeploy-retarget-rs`: the HoloRetarget sidecar on the Rust retargeter
//! ([`hd_retarget`]), a drop-in for the Python `holodeploy-retarget`
//! (`python/holodeploy/retarget`, `docs/teleop/holoretarget_sidecar.md`): same config file, wire
//! protocol, 50 Hz clock, stale / reset rules, status file and exit codes; no GPU, no
//! Warp kernel cache, ~0.1 s startup.
//!
//! ```text
//! holodeploy-rs operator_xr (mode: holomotion) --body_poses, ZMQ 6003--> holodeploy-retarget-rs
//!   --reference_qpos, ZMQ 6002--> holodeploy-rs zmq_reference / operator holomotion
//! ```

pub mod config;
pub mod core;
pub mod replay;
pub mod service;
pub mod status;
pub mod synth;
pub mod util;
pub mod wire;

pub use config::SidecarConfig;
pub use core::{Counters, FakeRetargeter, Ik, RetargetCore, TickResult};
pub use service::Sidecar;

/// Exit code of a fatal init error (bad config, IK build failure, port in use).
pub const EXIT_INIT: i32 = 3;
