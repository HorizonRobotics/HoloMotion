//! The two sidecar messages (`python/holodeploy/retarget/wire.py`) on the HoloMotion
//! numpy-over-ZMQ format of [`hd_protocol::holomotion_ref`].
//!
//! * IN `body_poses` (from holodeploy-rs `operator_xr`, `mode: holomotion`): `body_poses`
//!   f32/f64 [24, 7] (pos xyz + quat xyzw), `frame_seq` (required), `sample_t_ns`,
//!   `mono_ns`, `coordinate_space` (0 godot_world, 1 openxr_stage, 2 xr_origin),
//!   `tracking_valid`; other fields (grips, analogs) are ignored. With `tracking_valid = 1`
//!   the poses must be finite, within `max_abs_position_m`, with non-zero quaternions;
//!   a `tracking_valid = 0` frame is returned unchecked ("tracking lost").
//! * OUT `reference_qpos` (to `zmq_reference` / `operator_xr` holomotion): f32[36] +
//!   `frame_index`, `timestamp_realtime`, `timestamp_monotonic`, `retarget_ms`,
//!   `source_frame_seq`, `source_age_ms`, byte-identical to the Python encoder.

use anyhow::{anyhow, bail, Result};
use hd_protocol::holomotion_ref::{pack_message, unpack_message, RawField, WireDType, WireField};
use hd_retarget::{BodyPoses, QPOS_DIM};

pub const SKELETON_TOPIC: &str = "body_poses";
pub const REFERENCE_TOPIC: &str = "reference_qpos";
pub const COORDINATE_SPACES: [u8; 3] = [0, 1, 2];

/// One validated skeleton sample.
#[derive(Clone, Debug, PartialEq)]
pub struct SkeletonFrame {
    pub body_poses: BodyPoses,
    pub frame_seq: i64,
    pub sample_t_ns: i64,
    /// Sender CLOCK_MONOTONIC ns (same host), 0 = unknown.
    pub mono_ns: i64,
    pub coordinate_space: u8,
    pub tracking_valid: bool,
}

fn scalar(fields: &[RawField], name: &str, default: Option<i64>) -> Result<i64> {
    match fields.iter().find(|f| f.name == name) {
        None => default.ok_or_else(|| anyhow!("missing field {name}")),
        Some(f) => {
            if f.count() != 1 {
                bail!("field {name} must hold one value, got shape {:?}", f.shape);
            }
            Ok(f.to_i64()[0])
        }
    }
}

/// Decode + validate a skeleton packet.
pub fn decode_skeleton(packet: &[u8], topic: &[u8], max_abs_pos_m: f64) -> Result<SkeletonFrame> {
    let fields = unpack_message(packet, topic)?;
    let bp = fields
        .iter()
        .find(|f| f.name == "body_poses")
        .ok_or_else(|| anyhow!("missing field body_poses"))?;
    if bp.shape != [24, 7] || !matches!(bp.dtype, WireDType::F32 | WireDType::F64) {
        bail!(
            "body_poses must be f32[24,7], got {}{:?}",
            bp.dtype.name(),
            bp.shape
        );
    }
    let vals = bp.to_f64()?;
    let mut body_poses = [[0f32; 7]; 24];
    for (j, row) in body_poses.iter_mut().enumerate() {
        for (k, v) in row.iter_mut().enumerate() {
            *v = vals[j * 7 + k] as f32;
        }
    }
    let tracking_valid = scalar(&fields, "tracking_valid", Some(1))? != 0;
    if tracking_valid {
        if body_poses.iter().flatten().any(|v| !v.is_finite()) {
            bail!("body_poses contains NaN/Inf");
        }
        if body_poses
            .iter()
            .any(|r| r[..3].iter().any(|v| (v.abs() as f64) > max_abs_pos_m))
        {
            bail!("body_poses position out of range");
        }
        if body_poses
            .iter()
            .any(|r| r[3..].iter().map(|v| v * v).sum::<f32>().sqrt() < 1e-6)
        {
            bail!("body_poses has a zero quaternion");
        }
    }
    let cs = scalar(&fields, "coordinate_space", Some(0))?;
    let coordinate_space = u8::try_from(cs)
        .ok()
        .filter(|c| COORDINATE_SPACES.contains(c))
        .ok_or_else(|| anyhow!("unknown coordinate_space {cs}"))?;
    Ok(SkeletonFrame {
        body_poses,
        frame_seq: scalar(&fields, "frame_seq", None)?,
        sample_t_ns: scalar(&fields, "sample_t_ns", Some(0))?,
        mono_ns: scalar(&fields, "mono_ns", Some(0))?,
        coordinate_space,
        tracking_valid,
    })
}

/// Metadata of one reference packet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefMeta {
    pub frame_index: i64,
    pub timestamp_realtime: f64,
    pub timestamp_monotonic: f64,
    pub retarget_ms: f64,
    pub source_frame_seq: i64,
    pub source_age_ms: f64,
}

/// `reference_qpos` packet (field order and dtypes of `wire.encode_reference`).
pub fn encode_reference(qpos: &[f64; QPOS_DIM], m: &RefMeta, topic: &[u8]) -> Vec<u8> {
    pack_message(
        topic,
        &[
            WireField::f32(
                "reference_qpos",
                &[QPOS_DIM],
                qpos.iter().map(|v| *v as f32),
            ),
            WireField::i64("frame_index", &[1], [m.frame_index]),
            WireField::f64("timestamp_realtime", &[1], [m.timestamp_realtime]),
            WireField::f64("timestamp_monotonic", &[1], [m.timestamp_monotonic]),
            WireField::f64("retarget_ms", &[1], [m.retarget_ms]),
            WireField::i64("source_frame_seq", &[1], [m.source_frame_seq]),
            WireField::f64("source_age_ms", &[1], [m.source_age_ms]),
        ],
    )
    .expect("reference header fits")
}
