//! IK targets from PICO body poses: the target table (`smplx_to_g1.json`,
//! `ik_match_table2`) and the per-frame conversion of HoloRetarget's
//! `_gpu_targets._pico_to_newton_targets_kernel` (coordinate change, per-limb scaling,
//! rotation offsets, sliding-min ground calibration).

use std::fmt;

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::de::{Deserializer, MapAccess, Visitor};
use serde::Deserialize;
use serde_json::Value;

use crate::math::{Quat, Vec3};
use crate::BodyPoses;

/// HoloRetarget's 24-joint human schema (`SMPLX_BODY_NAMES`, PICO body_poses row order).
pub const HUMAN_BODY_NAMES: [&str; 24] = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
];

/// Unity/PICO (y-up, left-handed) -> HoloRetarget frame: `Rx(+90deg)` on the left ...
const UNITY_TO_RETARGET: Quat = Quat::new(
    std::f64::consts::FRAC_1_SQRT_2,
    std::f64::consts::FRAC_1_SQRT_2,
    0.0,
    0.0,
);
/// ... and `Ry(180deg)` on the right (only in the GPU path; `_engine_impl`'s CPU target
/// functions differ and are not the production path).
const SMPL_JOINT_FRAME: Quat = Quat::new(0.0, 0.0, 1.0, 0.0);

/// A JSON object kept in source order (serde_json's `Map` is sorted without the
/// workspace-wide `preserve_order` feature; the objective order follows the file).
struct Ordered(Vec<(String, Value)>);

impl<'de> Deserialize<'de> for Ordered {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Ordered;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut m: A,
            ) -> std::result::Result<Ordered, A::Error> {
                let mut v = Vec::new();
                while let Some((k, val)) = m.next_entry::<String, Value>()? {
                    v.push((k, val));
                }
                Ok(Ordered(v))
            }
        }
        d.deserialize_map(V)
    }
}

#[derive(Deserialize)]
struct TargetConfigFile {
    human_root_name: String,
    ground_height: f64,
    human_scale_table: std::collections::BTreeMap<String, f64>,
    ik_match_table2: Ordered,
}

#[derive(Clone, Debug)]
pub struct TargetDef {
    /// Robot body (MJCF body name).
    pub robot_body: String,
    pub human_name: String,
    pub human_index: usize,
    pub pos_weight: f64,
    pub rot_weight: f64,
    /// Position offset (target frame), minus the config's ground height.
    pub pos_offset: Vec3,
    /// Rotation offset (normalised).
    pub rot_offset: Quat,
    pub scale: f64,
}

#[derive(Clone, Debug)]
pub struct TargetTable {
    pub defs: Vec<TargetDef>,
    pub root_human_index: usize,
    pub root_scale: f64,
}

fn num(v: &Value, what: &str) -> Result<f64> {
    v.as_f64()
        .ok_or_else(|| anyhow!("{what}: expected a number, got {v}"))
}

fn nums(v: &Value, n: usize, what: &str) -> Result<Vec<f64>> {
    let a = v
        .as_array()
        .ok_or_else(|| anyhow!("{what}: expected an array"))?;
    ensure!(a.len() == n, "{what}: expected {n} numbers");
    a.iter().map(|x| num(x, what)).collect()
}

fn human_index(name: &str) -> Result<usize> {
    HUMAN_BODY_NAMES
        .iter()
        .position(|n| *n == name)
        .ok_or_else(|| anyhow!("unknown human body {name:?}"))
}

impl TargetTable {
    /// Parse `smplx_to_g1.json`. Only `ik_match_table2` (HoloMotion's production table)
    /// is supported; entries with both weights zero are dropped like upstream.
    pub fn from_json(text: &str, table: &str) -> Result<Self> {
        if table != "ik_match_table2" {
            bail!("target_table {table:?} is not supported (only ik_match_table2 is ported)");
        }
        let cfg: TargetConfigFile =
            serde_json::from_str(text).context("parsing the target config JSON")?;
        let mut defs = Vec::new();
        for (robot_body, entry) in cfg.ik_match_table2.0 {
            let what = format!("ik_match_table2.{robot_body}");
            let e = entry
                .as_array()
                .ok_or_else(|| anyhow!("{what}: expected an array"))?;
            ensure!(
                e.len() == 5,
                "{what}: expected [human, pos_w, rot_w, pos_offset, rot_offset]"
            );
            let human_name = e[0]
                .as_str()
                .ok_or_else(|| anyhow!("{what}: human name"))?
                .to_string();
            let (pos_weight, rot_weight) = (num(&e[1], &what)?, num(&e[2], &what)?);
            if pos_weight == 0.0 && rot_weight == 0.0 {
                continue;
            }
            let po = nums(&e[3], 3, &what)?;
            let ro = nums(&e[4], 4, &what)?;
            let scale = cfg
                .human_scale_table
                .get(&human_name)
                .copied()
                .unwrap_or(1.0);
            defs.push(TargetDef {
                robot_body,
                human_index: human_index(&human_name)?,
                human_name,
                pos_weight,
                rot_weight,
                pos_offset: Vec3::new(po[0], po[1], po[2] - cfg.ground_height),
                rot_offset: Quat::new(ro[0], ro[1], ro[2], ro[3]).normalized(),
                scale,
            });
        }
        let root_scale = *cfg
            .human_scale_table
            .get(&cfg.human_root_name)
            .ok_or_else(|| anyhow!("human_scale_table has no root {:?}", cfg.human_root_name))?;
        Ok(TargetTable {
            defs,
            root_human_index: human_index(&cfg.human_root_name)?,
            root_scale,
        })
    }
}

/// Sliding-window minimum ground calibration (`ground_calibration_mode: sliding_min`).
#[derive(Clone, Debug)]
pub struct GroundCalibration {
    frames: usize,
    height: f64,
    lift_only: bool,
    buf: Vec<f64>,
    count: usize,
}

impl GroundCalibration {
    pub fn new(frames: usize, height: f64, lift_only: bool) -> Self {
        GroundCalibration {
            frames,
            height,
            lift_only,
            buf: vec![0.0; frames.max(1)],
            count: 0,
        }
    }
    pub fn reset(&mut self) {
        self.buf.iter_mut().for_each(|x| *x = 0.0);
        self.count = 0;
    }
    /// Push this frame's minimum target height; returns the z offset to add.
    pub fn update(&mut self, min_z: f64) -> f64 {
        if self.frames == 0 {
            return 0.0;
        }
        self.buf[self.count % self.frames] = min_z;
        self.count += 1;
        let active = self.count.min(self.frames);
        let window_min = self.buf[..active]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let offset = self.height - window_min;
        if self.lift_only && offset < 0.0 {
            0.0
        } else {
            offset
        }
    }
}

/// Per-frame target generator.
/// Automatic standing leg-chain length normalizer.
///
/// Measures the 4-segment 3D leg bone chain (`pelvis -> hip -> knee -> ankle -> foot`,
/// averaged across left and right) over the initial `calibration_frames` of a sequence,
/// takes the median, and locks `scale = clamp(standard_leg_m / measured_m, min_scale, max_scale)`.
/// Because 3D bone segment lengths are invariant to knee flexion and body lean, this
/// normalizes operator stature to the standard 1.8m human assumption without washing out
/// intentional squats.
#[derive(Clone, Debug)]
pub struct LegChainNormalizer {
    frames: usize,
    standard_leg_m: f64,
    min_scale: f64,
    max_scale: f64,
    samples: Vec<f64>,
    locked_scale: Option<f64>,
}

impl LegChainNormalizer {
    pub fn new(frames: usize, standard_leg_m: f64, min_scale: f64, max_scale: f64) -> Self {
        LegChainNormalizer {
            frames,
            standard_leg_m,
            min_scale,
            max_scale,
            samples: Vec::with_capacity(frames.max(1)),
            locked_scale: if frames == 0 { Some(1.0) } else { None },
        }
    }

    pub fn reset(&mut self) {
        self.samples.clear();
        self.locked_scale = if self.frames == 0 { Some(1.0) } else { None };
    }

    pub fn current_scale(&self) -> f64 {
        self.locked_scale.unwrap_or(1.0)
    }

    fn measure_leg_chain(pos: &[Vec3; 24]) -> f64 {
        // SMPL indices: 0=pelvis, 1=L_hip, 4=L_knee, 7=L_ankle, 10=L_foot;
        //               2=R_hip, 5=R_knee, 8=R_ankle, 11=R_foot
        let left = (pos[1] - pos[0]).norm()
            + (pos[4] - pos[1]).norm()
            + (pos[7] - pos[4]).norm()
            + (pos[10] - pos[7]).norm();
        let right = (pos[2] - pos[0]).norm()
            + (pos[5] - pos[2]).norm()
            + (pos[8] - pos[5]).norm()
            + (pos[11] - pos[8]).norm();
        0.5 * (left + right)
    }

    pub fn update(&mut self, pos: &[Vec3; 24]) -> f64 {
        if let Some(s) = self.locked_scale {
            return s;
        }
        let len = Self::measure_leg_chain(pos);
        // Degenerate synthetic all-zero skeleton or invalid measurement -> keep 1.0
        if !len.is_finite() || len < 0.35 {
            return 1.0;
        }
        self.samples.push(len);
        let mut tmp = self.samples.clone();
        tmp.sort_by(|a, b| a.total_cmp(b));
        let med = if tmp.len() % 2 == 1 {
            tmp[tmp.len() / 2]
        } else {
            0.5 * (tmp[tmp.len() / 2 - 1] + tmp[tmp.len() / 2])
        };
        let scale = (self.standard_leg_m / med).clamp(self.min_scale, self.max_scale);
        if self.samples.len() >= self.frames {
            self.locked_scale = Some(scale);
        }
        scale
    }
}

#[derive(Clone, Debug)]
pub struct TargetGenerator {
    pub table: TargetTable,
    /// Targets that take part in the ground minimum.
    pub ground_mask: Vec<bool>,
    pub ground: GroundCalibration,
    pub leg_norm: LegChainNormalizer,
    body_pos: [Vec3; 24],
    body_rot: [Quat; 24],
}

impl TargetGenerator {
    pub fn new(table: TargetTable, scope_all: bool, ground: GroundCalibration, leg_norm: LegChainNormalizer) -> Self {
        let feet: Vec<bool> = table
            .defs
            .iter()
            .map(|d| d.human_name.contains("foot"))
            .collect();
        let ground_mask = if scope_all || !feet.iter().any(|f| *f) {
            vec![true; feet.len()]
        } else {
            feet
        };
        TargetGenerator {
            table,
            ground_mask,
            ground,
            leg_norm,
            body_pos: [Vec3::ZERO; 24],
            body_rot: [Quat::IDENTITY; 24],
        }
    }

    /// Fill `pos`/`rot` (one per target def, before the ground offset) and return the
    /// ground z offset for this frame (also advances the calibration window).
    pub fn compute(&mut self, body: &BodyPoses, pos: &mut [Vec3], rot: &mut [Quat]) -> f64 {
        for (j, b) in body.iter().enumerate() {
            let raw = Quat::new(b[6] as f64, b[3] as f64, b[4] as f64, b[5] as f64).normalized();
            self.body_rot[j] = (UNITY_TO_RETARGET * raw * SMPL_JOINT_FRAME).normalized();
            self.body_pos[j] = Vec3::new(b[0] as f64, -(b[2] as f64), b[1] as f64);
        }
        let norm_scale = self.leg_norm.update(&self.body_pos);
        let root = self.body_pos[self.table.root_human_index] * norm_scale;
        let scaled_root = root * self.table.root_scale;
        let mut min_z = f64::INFINITY;
        for (t, d) in self.table.defs.iter().enumerate() {
            let body_p = self.body_pos[d.human_index] * norm_scale;
            let scaled = (body_p - root) * d.scale + scaled_root;
            let u = (self.body_rot[d.human_index] * d.rot_offset).normalized();
            pos[t] = scaled + u.rotate(d.pos_offset);
            rot[t] = u;
            if self.ground_mask[t] {
                min_z = min_z.min(pos[t].z);
            }
        }
        self.ground.update(min_z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_table() {
        let t = TargetTable::from_json(crate::BUILTIN_TARGET_CONFIG, "ik_match_table2").unwrap();
        assert_eq!(t.defs.len(), 16);
        assert_eq!(t.defs[0].robot_body, "pelvis");
        assert_eq!(t.defs.iter().filter(|d| d.rot_weight != 0.0).count(), 14);
        let hand = t.defs.iter().find(|d| d.human_name == "left_hand").unwrap();
        assert_eq!(hand.scale, 1.0);
        assert_eq!(t.root_scale, 0.9);
        assert!(TargetTable::from_json(crate::BUILTIN_TARGET_CONFIG, "ik_match_table1").is_err());
    }

    #[test]
    fn ground_window() {
        let mut g = GroundCalibration::new(3, 0.0, false);
        assert_eq!(g.update(0.5), -0.5);
        assert_eq!(g.update(0.2), -0.2);
        assert_eq!(g.update(0.4), -0.2);
        assert_eq!(g.update(0.6), -0.2); // window [0.6, 0.2, 0.4]
        assert_eq!(g.update(0.7), -0.4); // 0.2 left the window
        let mut lift = GroundCalibration::new(3, 0.0, true);
        assert_eq!(lift.update(0.5), 0.0);
        assert_eq!(lift.update(-0.1), 0.1);
    }

    #[test]
    fn leg_chain_normalizer_scales_short_and_locks() {
        let mut n = LegChainNormalizer::new(3, 1.028, 0.75, 1.35);
        let mut pos = [Vec3::ZERO; 24];
        // Construct a 0.834m leg chain (pelvis=0.74, hip=0.66, knee=0.35, ankle=0.04, foot=0.0 + 0.114 fwd)
        for (h, k, a, f) in [(1, 4, 7, 10), (2, 5, 8, 11)] {
            pos[0] = Vec3::new(0.0, 0.0, 0.74);
            pos[h] = Vec3::new(0.0, 0.0, 0.66); // 0.08
            pos[k] = Vec3::new(0.0, 0.0, 0.35); // 0.31
            pos[a] = Vec3::new(0.0, 0.0, 0.04); // 0.31
            pos[f] = Vec3::new(0.126, 0.0, 0.0); // ~0.132 -> sum ~0.832
        }
        let s0 = n.update(&pos);
        assert!((s0 - 1.028 / 0.8321778656).abs() < 1e-4, "s0={s0}");
        let _ = n.update(&pos);
        let s2 = n.update(&pos);
        // Frame 4 with different length must stay locked to s2!
        pos[0] = Vec3::new(0.0, 0.0, 0.90);
        assert_eq!(n.update(&pos), s2);
        n.reset();
        assert_ne!(n.update(&pos), s2);
    }
}
