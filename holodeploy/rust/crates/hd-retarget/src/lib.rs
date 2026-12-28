//! `hd-retarget`: HoloRetarget (HoloMotion v1.4.1 online retargeter) in Rust.
//!
//! PICO / XRoboToolkit `body_poses[24,7]` (Unity frame, `px py pz qx qy qz qw`, SMPL joint
//! order) -> G1 reference `qpos[36]` (`root xyz`, `root quat wxyz`, 29 joints in
//! [`G1_29DOF_NAMES`] order), at the configuration the Python sidecar runs
//! (`configs/retarget/holoretarget.yaml`). Pure computation, no I/O besides optional asset
//! loading; f64 on the CPU (~0.1 ms per call on an Orin NX core).
//!
//! Per call ([`Retargeter::retarget`]):
//! 1. targets ([`targets`]): Unity -> z-up frame, per-limb scaling about the pelvis,
//!    rotation offsets, sliding-min ground calibration, root seeded from the pelvis target;
//! 2. one Levenberg-Marquardt step of newton's IK ([`ik`]) over 16 position + 14 rotation
//!    objectives + joint limits, warm-started from the previous output;
//! 3. packing ([`pack`]): 2*pi branch / limit projection, `max_joint_step`, root quaternion
//!    sign continuity.
//!
//! Parity with the GPU implementation: `tests/parity.rs` against
//! `tests/golden/data/holoretarget_v141.json` (`scripts/holoretarget_golden.py`). The
//! algorithm is chaotic under tiny perturbations on adversarial input (joints clamped exactly
//! onto a limit get extra damping on the next call), so long free-running sequences only
//! match on smooth input; see `claw/architecture/hd_retarget.md`.

pub mod ik;
pub mod kinematics;
pub mod math;
pub mod mjcf;
pub mod pack;
pub mod targets;

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};

use ik::{IkSolver, PositionObjective, RotationObjective};
pub use ik::{LmParams, SolveStats};
use kinematics::KinematicModel;
use math::{Quat, Vec3};
use pack::Projector;
use targets::{GroundCalibration, LegChainNormalizer, TargetGenerator, TargetTable};

pub const QPOS_DIM: usize = 36;
pub const DOF_DIM: usize = 29;
pub const BODY_JOINTS: usize = 24;

/// One PICO skeleton sample: 24 rows of `px py pz qx qy qz qw` (Unity frame).
pub type BodyPoses = [[f32; 7]; BODY_JOINTS];
/// `root xyz, root quat wxyz, 29 joint positions`.
pub type Qpos = [f32; QPOS_DIM];

/// Joint order of `qpos[7:]` (HoloRetarget `UNITREE_G1_29DOF_NAMES`).
pub const G1_29DOF_NAMES: [&str; DOF_DIM] = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
];

/// Embedded HoloMotion v1.4.1 assets (`assets/retarget/holoretarget/`, see SOURCE.md).
pub const BUILTIN_MJCF: &str =
    include_str!("../../../../assets/retarget/holoretarget/unitree_g1/g1_mocap_29dof.xml");
pub const BUILTIN_TARGET_CONFIG: &str =
    include_str!("../../../../assets/retarget/holoretarget/target_configs/smplx_to_g1.json");

/// The `holoretarget:` block of `configs/retarget/holoretarget.yaml`: the fields and
/// defaults of `holoretarget.HoloRetargetConfig` (v1.4.1). GPU-only knobs are accepted and
/// ignored so the same YAML drives both implementations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RetargetConfig {
    /// Directory containing `target_configs/smplx_to_g1.json` and
    /// `unitree_g1/g1_mocap_29dof.xml`; "" = the embedded copies.
    pub asset_root: String,
    pub robot: String,
    pub target_table: String,
    pub robot_asset: String,
    pub newton_iterations: u32,
    pub newton_step_size: f64,
    /// "pelvis" (seed the floating base from the pelvis target every call) or "off".
    pub root_seed_mode: String,
    pub max_joint_step: f64,
    pub joint_limit_weight: f64,
    /// GPU only (ignored).
    pub use_cuda_graph: bool,
    pub ground_calibration_frames: u32,
    pub ground_calibration_mode: String,
    /// "all" or "feet".
    pub ground_target_scope: String,
    pub ground_lift_only: bool,
    pub ground_height: f64,
    /// Python profiling switch (ignored).
    pub profile_timing: bool,
    /// Auto-normalize human skeleton 3D positions by initial standing leg-chain length.
    pub auto_leg_length_norm: bool,
    /// Number of initial frames per sequence to measure median 3D leg-chain length before locking.
    pub leg_norm_calibration_frames: u32,
    /// Standard human 3D leg-chain length (pelvis->hip->knee->ankle->foot, m) for 1.8m assumption.
    pub standard_leg_chain_m: f64,
    /// Safety clamp lower bound on leg normalization scale.
    pub leg_norm_min_scale: f64,
    /// Safety clamp upper bound on leg normalization scale.
    pub leg_norm_max_scale: f64,
}

impl Default for RetargetConfig {
    fn default() -> Self {
        RetargetConfig {
            asset_root: String::new(),
            robot: "unitree_g1".into(),
            target_table: "ik_match_table2".into(),
            robot_asset: "holoretarget_mjcf".into(),
            newton_iterations: 1,
            newton_step_size: 0.75,
            root_seed_mode: "pelvis".into(),
            max_joint_step: 0.5,
            joint_limit_weight: 8.0,
            use_cuda_graph: true,
            ground_calibration_frames: 50,
            ground_calibration_mode: "sliding_min".into(),
            ground_target_scope: "all".into(),
            ground_lift_only: false,
            ground_height: 0.0,
            profile_timing: false,
            auto_leg_length_norm: false,
            leg_norm_calibration_frames: 30,
            standard_leg_chain_m: 1.028,
            leg_norm_min_scale: 0.75,
            leg_norm_max_scale: 1.35,
        }
    }
}

impl RetargetConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.robot == "unitree_g1",
            "robot {:?} is not supported",
            self.robot
        );
        ensure!(
            self.target_table == "ik_match_table2",
            "target_table {:?} is not supported (only ik_match_table2 is ported)",
            self.target_table
        );
        ensure!(
            self.robot_asset == "holoretarget_mjcf",
            "robot_asset {:?} is not supported (only holoretarget_mjcf is ported)",
            self.robot_asset
        );
        ensure!(
            matches!(self.root_seed_mode.as_str(), "pelvis" | "off"),
            "root_seed_mode must be pelvis|off, got {:?}",
            self.root_seed_mode
        );
        ensure!(
            self.ground_calibration_frames == 0 || self.ground_calibration_mode == "sliding_min",
            "ground_calibration_mode {:?} is not supported (only sliding_min, as in the GPU path)",
            self.ground_calibration_mode
        );
        ensure!(
            matches!(self.ground_target_scope.as_str(), "all" | "feet"),
            "ground_target_scope must be all|feet, got {:?}",
            self.ground_target_scope
        );
        ensure!(
            self.newton_iterations >= 1,
            "newton_iterations must be >= 1"
        );
        ensure!(
            self.newton_step_size.is_finite() && self.newton_step_size > 0.0,
            "newton_step_size must be > 0"
        );
        ensure!(
            self.max_joint_step.is_finite() && self.max_joint_step >= 0.0,
            "max_joint_step must be >= 0"
        );
        ensure!(
            self.joint_limit_weight.is_finite() && self.joint_limit_weight >= 0.0,
            "joint_limit_weight must be >= 0"
        );
        ensure!(
            self.ground_height.is_finite(),
            "ground_height must be finite"
        );
        ensure!(
            self.standard_leg_chain_m.is_finite() && self.standard_leg_chain_m > 0.0,
            "standard_leg_chain_m must be finite and > 0"
        );
        ensure!(
            self.leg_norm_min_scale.is_finite()
                && self.leg_norm_max_scale.is_finite()
                && self.leg_norm_min_scale > 0.0
                && self.leg_norm_min_scale <= self.leg_norm_max_scale,
            "leg_norm_min_scale..=leg_norm_max_scale must be finite and > 0"
        );
        Ok(())
    }

    fn lm_params(&self) -> LmParams {
        LmParams {
            iterations: self.newton_iterations as usize,
            step_size: self.newton_step_size,
            ..LmParams::default()
        }
    }
}

/// Stateful retargeter (warm start, ground window, output continuity).
#[derive(Clone, Debug)]
pub struct Retargeter {
    cfg: RetargetConfig,
    model: KinematicModel,
    targets: TargetGenerator,
    solver: IkSolver,
    projector: Projector,
    params: LmParams,
    /// newton `joint_q` (36 coords: root `p, q_xyzw`, 29 hinges).
    q: Vec<f64>,
    /// Per target def (before the ground offset).
    target_pos: Vec<Vec3>,
    target_rot: Vec<Quat>,
    /// Objective targets (ground offset applied to positions).
    obj_pos: Vec<Vec3>,
    obj_rot: Vec<Quat>,
    pos_defs: Vec<usize>,
    rot_defs: Vec<usize>,
    root_seed_def: Option<usize>,
    ground_offset: f64,
    stats: SolveStats,
}

impl Retargeter {
    /// Build from `cfg` (embedded assets when `asset_root` is empty).
    pub fn new(cfg: &RetargetConfig) -> Result<Self> {
        if cfg.asset_root.is_empty() {
            return Self::from_sources(cfg, BUILTIN_MJCF, BUILTIN_TARGET_CONFIG);
        }
        let root = Path::new(&cfg.asset_root);
        let read = |rel: &str| {
            std::fs::read_to_string(root.join(rel))
                .with_context(|| format!("reading {}", root.join(rel).display()))
        };
        let mjcf = read("unitree_g1/g1_mocap_29dof.xml")?;
        let table = read("target_configs/smplx_to_g1.json")?;
        Self::from_sources(cfg, &mjcf, &table)
    }

    /// Build from MJCF and target-config text.
    pub fn from_sources(
        cfg: &RetargetConfig,
        mjcf_xml: &str,
        target_config_json: &str,
    ) -> Result<Self> {
        cfg.validate()?;
        let model = mjcf::parse(mjcf_xml).context("parsing the robot MJCF")?;
        ensure!(
            model.coord_count == QPOS_DIM,
            "MJCF must have {QPOS_DIM} coordinates, got {}",
            model.coord_count
        );
        let names = model.revolute_names();
        if names
            .iter()
            .map(String::as_str)
            .ne(G1_29DOF_NAMES.iter().copied())
        {
            bail!("MJCF hinge order {names:?} differs from G1_29DOF_NAMES");
        }
        let table = TargetTable::from_json(target_config_json, &cfg.target_table)?;
        let mut pos = Vec::new();
        let mut rot = Vec::new();
        let (mut pos_defs, mut rot_defs) = (Vec::new(), Vec::new());
        for (i, d) in table.defs.iter().enumerate() {
            let body = model.body_index(&d.robot_body).with_context(|| {
                format!(
                    "robot body {:?} of the target table is not in the MJCF",
                    d.robot_body
                )
            })?;
            let dofs = model.ancestor_dofs(body);
            if d.pos_weight != 0.0 {
                pos.push(PositionObjective {
                    body,
                    offset: Vec3::ZERO,
                    weight: d.pos_weight,
                    dofs: dofs.clone(),
                });
                pos_defs.push(i);
            }
            if d.rot_weight != 0.0 {
                rot.push(RotationObjective {
                    body,
                    weight: d.rot_weight,
                    dofs,
                });
                rot_defs.push(i);
            }
        }
        let root_human = table.root_human_index;
        let root_seed_def = match cfg.root_seed_mode.as_str() {
            "pelvis" => table.defs.iter().position(|d| d.human_index == root_human),
            _ => None,
        };
        let ndefs = table.defs.len();
        let ground = GroundCalibration::new(
            cfg.ground_calibration_frames as usize,
            cfg.ground_height,
            cfg.ground_lift_only,
        );
        let leg_frames = if cfg.auto_leg_length_norm {
            cfg.leg_norm_calibration_frames as usize
        } else {
            0
        };
        let leg_norm = LegChainNormalizer::new(
            leg_frames,
            cfg.standard_leg_chain_m,
            cfg.leg_norm_min_scale,
            cfg.leg_norm_max_scale,
        );
        let targets = TargetGenerator::new(table, cfg.ground_target_scope == "all", ground, leg_norm);
        let solver = IkSolver::new(&model, pos, rot, cfg.joint_limit_weight);
        let projector = Projector::new(
            &model.limit_lower[6..],
            &model.limit_upper[6..],
            cfg.max_joint_step,
        );
        Ok(Retargeter {
            cfg: cfg.clone(),
            q: model.q0.clone(),
            obj_pos: vec![Vec3::ZERO; pos_defs.len()],
            obj_rot: vec![Quat::IDENTITY; rot_defs.len()],
            target_pos: vec![Vec3::ZERO; ndefs],
            target_rot: vec![Quat::IDENTITY; ndefs],
            model,
            targets,
            solver,
            projector,
            params: cfg.lm_params(),
            pos_defs,
            rot_defs,
            root_seed_def,
            ground_offset: 0.0,
            stats: SolveStats::default(),
        })
    }

    pub fn config(&self) -> &RetargetConfig {
        &self.cfg
    }

    pub fn model(&self) -> &KinematicModel {
        &self.model
    }

    /// Joint limits of the 29 output joints (`G1_29DOF_NAMES` order).
    pub fn dof_limits(&self) -> (&[f64], &[f64]) {
        (&self.model.limit_lower[6..], &self.model.limit_upper[6..])
    }

    /// Statistics of the last solve.
    pub fn last_stats(&self) -> SolveStats {
        self.stats
    }

    /// Ground z offset applied in the last call.
    pub fn last_ground_offset(&self) -> f64 {
        self.ground_offset
    }

    /// Start a new sequence (HoloRetarget `reset_sequence`): initial pose, empty ground
    /// window, no output history.
    pub fn reset(&mut self) {
        self.q.copy_from_slice(&self.model.q0);
        self.targets.ground.reset();
        self.targets.leg_norm.reset();
        self.projector.reset();
        self.ground_offset = 0.0;
        self.stats = SolveStats::default();
    }

    /// Current locked/active leg-chain normalization scale.
    pub fn leg_norm_scale(&self) -> f64 {
        self.targets.leg_norm.current_scale()
    }

    /// Retarget one skeleton sample. Inputs are not validated (callers reject non-finite
    /// poses); a failed linear solve keeps the seed and is reported in [`Self::last_stats`].
    pub fn retarget(&mut self, body: &BodyPoses) -> Qpos {
        self.set_targets(body);
        self.solve();
        self.pack()
    }

    // --- stages (used by the parity tests; `retarget` = set_targets + solve + pack) ---

    /// Stage 1: compute the objective targets for `body` and seed the floating base.
    pub fn set_targets(&mut self, body: &BodyPoses) {
        self.ground_offset = self
            .targets
            .compute(body, &mut self.target_pos, &mut self.target_rot);
        let lift = Vec3::new(0.0, 0.0, self.ground_offset);
        for (k, &d) in self.pos_defs.iter().enumerate() {
            self.obj_pos[k] = self.target_pos[d] + lift;
        }
        for (k, &d) in self.rot_defs.iter().enumerate() {
            self.obj_rot[k] = self.target_rot[d];
        }
        if let Some(d) = self.root_seed_def {
            let p = self.target_pos[d] + lift;
            self.q[..3].copy_from_slice(&p.to_array());
            self.q[3..7].copy_from_slice(&self.target_rot[d].to_xyzw());
        }
    }

    /// Stage 2: LM solve from the current state.
    pub fn solve(&mut self) -> SolveStats {
        self.stats = self.solver.solve(
            &self.model,
            &mut self.q,
            &self.obj_pos,
            &self.obj_rot,
            &self.params,
        );
        self.stats
    }

    /// Stage 3: project + pack (updates the warm start and the output history).
    pub fn pack(&mut self) -> Qpos {
        self.projector.pack(&mut self.q)
    }

    /// The IK state (newton `joint_q` layout).
    pub fn joint_q(&self) -> &[f64] {
        &self.q
    }

    pub fn set_joint_q(&mut self, q: &[f64]) {
        self.q.copy_from_slice(q);
    }

    /// Objective targets: positions (with ground offset) and rotations.
    pub fn objectives(&self) -> (&[Vec3], &[Quat]) {
        (&self.obj_pos, &self.obj_rot)
    }

    pub fn set_objectives(&mut self, pos: &[Vec3], rot: &[Quat]) {
        self.obj_pos.copy_from_slice(pos);
        self.obj_rot.copy_from_slice(rot);
    }

    /// Output history used by [`Self::pack`] (`None` = first frame of a sequence).
    pub fn set_previous_output(&mut self, prev: Option<&Qpos>) {
        self.projector.set_previous(prev);
    }

    pub fn residual_count(&self) -> usize {
        self.solver.residual_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_matches_sidecar_yaml() {
        // the `holoretarget:` block of configs/retarget/holoretarget.yaml
        let cfg: RetargetConfig = serde_json::from_value(serde_json::json!({
            "asset_root": "", "newton_iterations": 1, "use_cuda_graph": true, "max_joint_step": 0.5,
            "joint_limit_weight": 8.0, "ground_calibration_frames": 50, "ground_calibration_mode": "sliding_min"
        }))
        .unwrap();
        assert_eq!(cfg, RetargetConfig::default());
        assert!(serde_json::from_str::<RetargetConfig>("{\"bogus\": 1}").is_err());
    }

    #[test]
    fn builds_with_builtin_assets_and_rejects_unported_options() {
        let r = Retargeter::new(&RetargetConfig::default()).unwrap();
        assert_eq!(r.residual_count(), 16 * 3 + 14 * 3 + 35);
        for bad in [
            RetargetConfig {
                target_table: "ik_match_table1".into(),
                ..Default::default()
            },
            RetargetConfig {
                robot_asset: "newton_builtin".into(),
                ..Default::default()
            },
            RetargetConfig {
                ground_calibration_mode: "initial_mean".into(),
                ..Default::default()
            },
            RetargetConfig {
                root_seed_mode: "pelvis_yaw".into(),
                ..Default::default()
            },
        ] {
            assert!(Retargeter::new(&bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn standing_pose_is_finite_and_converges() {
        let mut r = Retargeter::new(&RetargetConfig::default()).unwrap();
        // identity rotations, pelvis at 0.93 m (y-up Unity frame)
        let mut body = [[0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]; BODY_JOINTS];
        body[0][1] = 0.93;
        let mut costs = Vec::new();
        for _ in 0..30 {
            let q = r.retarget(&body);
            assert!(q.iter().all(|x| x.is_finite()));
            assert!(r.last_stats().accepted == 1);
            costs.push(r.last_stats().cost_final);
        }
        assert!(
            costs[29] < costs[0],
            "repeated pose should converge: {costs:?}"
        );
    }
}
