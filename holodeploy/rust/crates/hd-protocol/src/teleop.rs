//! Operator skeleton wire schema; no XR SDK dependency.
use crate::holomotion_ref::{pack_message, WireField};
use anyhow::{ensure, Result};
pub const CONTRACT_VERSION: &str = "holodeploy.operator_teleop/1";
pub const SKELETON_TOPIC: &str = "body_poses";
pub const SKELETON_ENDPOINT: &str = "tcp://127.0.0.1:6003";
pub const BODY_JOINTS: usize = 24;
/// Coordinate spaces, index = wire code.
pub const COORDINATE_SPACES: [&str; 3] = ["godot_world", "openxr_stage", "xr_origin"];
/// One skeleton message.
#[derive(Clone, Debug, PartialEq)]
pub struct SkeletonMsg {
    pub body_poses: [[f32; 7]; BODY_JOINTS],
    pub frame_seq: i64,
    pub sample_t_ns: i64,
    pub mono_ns: i64,
    pub coordinate_space: u8,
    pub tracking_valid: bool,
    /// rows left/right: trigger, grip, primary_x, primary_y
    pub analog: [[f32; 4]; 2],
}

impl SkeletonMsg {
    pub fn encode(&self, topic: &[u8]) -> Vec<u8> {
        let a = self.analog;
        pack_message(
            topic,
            &[
                WireField::f32(
                    "body_poses",
                    &[BODY_JOINTS, 7],
                    self.body_poses.iter().flatten().copied(),
                ),
                WireField::i64("frame_seq", &[1], [self.frame_seq]),
                WireField::i64("sample_t_ns", &[1], [self.sample_t_ns]),
                WireField::i64("mono_ns", &[1], [self.mono_ns]),
                WireField::u8("coordinate_space", &[1], [self.coordinate_space]),
                WireField::u8("tracking_valid", &[1], [self.tracking_valid as u8]),
                WireField::f32("grip_left", &[1], [a[0][1]]),
                WireField::f32("grip_right", &[1], [a[1][1]]),
                WireField::f32("trigger_left", &[1], [a[0][0]]),
                WireField::f32("trigger_right", &[1], [a[1][0]]),
                WireField::f32("controller_analog", &[2, 4], a.iter().flatten().copied()),
            ],
        )
        .expect("skeleton header fits")
    }
}

impl SkeletonMsg {
    /// Decode a skeleton packet (consumers: holodeploy-hand grip, holodeploy-collect raw teleop
    /// recording). `body_poses` f32[24, 7] and `frame_seq` are required; the other fields
    /// default to 0 when absent. Analogs come from `controller_analog` [2, 4] when present,
    /// else from `trigger_*` / `grip_*`. Non-finite analogs are kept (callers sanitize).
    pub fn decode(packet: &[u8], topic: &[u8]) -> Result<SkeletonMsg> {
        let mut m = SkeletonMsg {
            body_poses: [[0.0; 7]; BODY_JOINTS],
            frame_seq: 0,
            sample_t_ns: 0,
            mono_ns: 0,
            coordinate_space: 0,
            tracking_valid: false,
            analog: [[0.0; 4]; 2],
        };
        let (mut poses, mut seq, mut matrix) = (false, false, false);
        let mut split = [[None::<f32>; 2]; 2]; // [trigger, grip] x [left, right]
        let scalar_f32 =
            |f: &crate::holomotion_ref::RawField<'_>| -> Result<f32> { Ok(f.scalar_f64()? as f32) };
        for f in crate::holomotion_ref::unpack_message(packet, topic)? {
            match f.name.as_str() {
                "body_poses" => {
                    ensure!(
                        f.count() == BODY_JOINTS * 7,
                        "body_poses must hold 24 x 7 values, got {:?}",
                        f.shape
                    );
                    for (i, v) in f.to_f64()?.into_iter().enumerate() {
                        m.body_poses[i / 7][i % 7] = v as f32;
                    }
                    poses = true;
                }
                "frame_seq" => {
                    m.frame_seq = f.to_i64().first().copied().unwrap_or(0);
                    seq = true;
                }
                "sample_t_ns" => m.sample_t_ns = f.to_i64().first().copied().unwrap_or(0),
                "mono_ns" => m.mono_ns = f.to_i64().first().copied().unwrap_or(0),
                "coordinate_space" => {
                    m.coordinate_space = f.to_i64().first().copied().unwrap_or(0) as u8
                }
                "tracking_valid" => {
                    m.tracking_valid = f.to_i64().first().copied().unwrap_or(0) != 0
                }
                "trigger_left" => split[0][0] = Some(scalar_f32(&f)?),
                "trigger_right" => split[0][1] = Some(scalar_f32(&f)?),
                "grip_left" => split[1][0] = Some(scalar_f32(&f)?),
                "grip_right" => split[1][1] = Some(scalar_f32(&f)?),
                "controller_analog" => {
                    ensure!(
                        f.count() == 8,
                        "controller_analog must hold 2 x 4 values, got {:?}",
                        f.shape
                    );
                    for (i, v) in f.to_f64()?.into_iter().enumerate() {
                        m.analog[i / 4][i % 4] = v as f32;
                    }
                    matrix = true;
                }
                _ => {}
            }
        }
        ensure!(poses, "missing field body_poses");
        ensure!(seq, "missing field frame_seq");
        if !matrix {
            for (k, axis) in split.iter().enumerate() {
                for (side, v) in axis.iter().enumerate() {
                    m.analog[side][k] = v.unwrap_or(0.0);
                }
            }
        }
        Ok(m)
    }

    /// Controller analog of one side: `axis` 0 trigger, 1 grip, 2 primary_x, 3 primary_y.
    pub fn analog_of(&self, right: bool, axis: usize) -> f32 {
        self.analog[right as usize][axis]
    }
}
