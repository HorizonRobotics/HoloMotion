//! holodeploy I/O crate: everything that talks to the outside world, wire- and
//! file-compatible with the Python reference implementation (`holodeploy`).
//!
//! * [`remote`], [`joystick`], [`keyboard`] -- operator sources;
//! * [`codec`] -- `CommandFrame` / `RobotState` flat arrays + msgpack `__nd__` encoding;
//! * [`recorder`] -- `holodeploy.episode/2` episode recorder ([`hd_core::EpisodeSink`]);
//! * [`robot_stream`] -- per-tick robot stream (ZMQ PUB, `holodeploy.robot_stream/1`) for the
//!   data collector;
//! * [`episode_server`] -- HTTP operator / episode API over [`hd_core::RuntimeHandle`];
//! * [`ndarray`], [`npz`] -- dtype-tagged arrays and `.npy`/`.npz` I/O;
//! * [`operator_xr`] -- HoloMotion Operator XR shared-memory state (full layout).
//! * [`holomotion_ref`] -- HoloMotion numpy-over-ZMQ codec, `reference_qpos` stream / receiver.
//!
//! ZMQ: the `zmq` crate (libzmq bindings). The host ships only the libzmq5 runtime
//! (no headers / pkg-config file), so `zmq-sys` builds a vendored libzmq 4.3.4 via
//! `zeromq-src` (cc only, no cmake needed).

pub mod announce;
pub mod codec;
pub mod episode_server;
pub mod holomotion_ref;
pub mod joystick;
pub mod keyboard;
pub mod ndarray;
pub mod npz;
#[cfg(feature = "xr")]
pub mod operator;
pub mod operator_xr;
pub mod recorder;
pub mod remote;
pub mod robot_stream;
pub mod util;

pub use episode_server::EpisodeServer;
pub use joystick::LocomotionMapper;
pub use keyboard::KeyboardSource;
pub use ndarray::{DType, FlatArrays, NdArray};
pub use recorder::{EpisodeRecorder, RecorderConfig};
pub use remote::RemoteSource;
pub use robot_stream::{RobotSample, RobotStreamConfig, ZmqRobotStream};

use anyhow::{bail, Result};

/// Build a command source from its profile entry (`kind` selects the implementation:
/// `remote`, `keyboard`, `operator_xr`).
pub fn create_source(
    name: &str,
    cfg: &serde_yaml::Value,
) -> Result<Box<dyn hd_core::CommandSource>> {
    let kind = cfg.get("kind").and_then(|k| k.as_str()).unwrap_or("");
    Ok(match kind {
        #[cfg(feature = "xr")]
        "operator_xr" => Box::new(operator::OperatorSource::from_value(name, cfg)?),
        #[cfg(not(feature = "xr"))]
        "operator_xr" => bail!("operator_xr requires the hd-io xr feature"),
        "remote" => Box::new(RemoteSource::from_value(name, cfg)?),
        "keyboard" => Box::new(KeyboardSource::from_value(name, cfg)?),
        other => bail!("hd-io: unknown command source kind '{other}'"),
    })
}
