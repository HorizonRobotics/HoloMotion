//! HoloMotion v2.1 Flow-BFM motion tracking (`kind: holomotion_v21_flow`).
//!
//! Runs an exported complete 5-step Euler Flow ONNX graph (Prior6 + Flow5 or
//! MoE-Flow5) against the existing 13-frame HoloMotion reference window:
//!
//! ```text
//! window      <- CommandFrame.joint_reference (13 x 29) + root_reference (13 x 7)
//! proprio[93] <- [projected_gravity(3), gyro(3), q - default_q(29), dq(29), last_action(29)]
//! history     <- oldest-to-current ring [1, 10, 93] (first tick after reset fills all 10 slots)
//! commands    <- 5 future frames [1, 5, 143]:
//!                [0..126]   14-link target (pos3 + rot6d_xz6) in measured pelvis axes (masked links = 0)
//!                [126..140] 14-link spatial mode mask (WholeBody-14 / VR-5 / VR-3 / Pelvis-1 / custom)
//!                [140]      frame offset (1..=5)
//!                [141]      slot validity (1.0)
//!                [142]      compatibility / reference height channel (default 0.0 for Prior6)
//! noise       <- standard-normal latent [1, 5, 228] (fixed per reset or per-step seeded)
//! actions     <- onnx(history, commands, noise) -> [1, 29]
//! action_clip <- clamp(actions, -clip_actions, clip_actions)
//! q_target    <- (default_joint_pos + action_scale * action_clip)[policy -> robot]
//! ```

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Result};
use hd_adapters::holomotion::{window_of, CURRENT_INDEX, ROOT_DIM, WINDOW_FRAMES};
use hd_adapters::link_fk::LinkKinematics;
use hd_core::config::{as_f64, expand_env, resolve_path, ValueExt};
use hd_core::math::{quat_conj, quat_mul, quat_normalize, quat_rotate, quat_to_matrix};
use hd_core::{
    CommandFrame, Controller, ControllerInfo, JointCommand, Pose, RobotSpec, RobotState,
    Telemetry,
};
use hd_infer::{InferOptions, OnnxModel, Providers, TensorIn};
use serde_yaml::Value;

use crate::gait::{StandWalk, WalkState};
use crate::holomotion::{
    nlerp, smoothstep, tilt_only, yaw_alignment, Metadata, NJ, QPOS_DIM, STALE_EXTRA,
};
use crate::{common_init, compatible_robots, f32_vec};

/// Proprioceptive history length (`TrajectoryContract.history_steps`).
pub const FLOW_HISTORY_STEPS: usize = 10;
/// Single-frame proprioceptive width (`3 + 3 + 29 + 29 + 29`).
pub const FLOW_PROPRIO_DIM: usize = 93;
/// Future command slots (`TrajectoryContract.command_frames`).
pub const FLOW_COMMAND_FRAMES: usize = 5;
/// Commanded body links (`TrajectoryContract.num_links`).
pub const FLOW_NUM_LINKS: usize = 14;
/// Per-slot command width (`14 * 9 + 14 + 1 + 1 + 1`).
pub const FLOW_COMMAND_DIM: usize = 143;
/// Flow generation horizon (`TrajectoryContract.horizon` in complete Flow5 exports).
pub const FLOW_HORIZON: usize = 5;
/// State + action token width (`199 + 29`).
pub const FLOW_TOKEN_DIM: usize = 228;

const HISTORY_LEN: usize = FLOW_HISTORY_STEPS * FLOW_PROPRIO_DIM;
const COMMANDS_LEN: usize = FLOW_COMMAND_FRAMES * FLOW_COMMAND_DIM;
const NOISE_LEN: usize = FLOW_HORIZON * FLOW_TOKEN_DIM;

/// Canonical v2.1 MJLab policy joint order (`TrajectoryContract.joint_names`).
pub const DEFAULT_JOINT_NAMES: [&str; NJ] = [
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

/// Canonical v2.1 MJLab nominal joint angles (`robot.init_state.default_joint_angles`).
pub const DEFAULT_JOINT_POS: [f32; NJ] = [
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0, 0.0, 0.0, 0.1,
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
];

/// Canonical v2.1 MJLab PD action scales (`robot.actuators.action_scale`).
pub const DEFAULT_ACTION_SCALE: [f32; NJ] = [
    0.548, 0.351, 0.548, 0.351, 0.439, 0.439, 0.548, 0.351, 0.548, 0.351, 0.439, 0.439, 0.548,
    0.439, 0.439, 0.439, 0.439, 0.439, 0.439, 0.439, 0.075, 0.075, 0.439, 0.439, 0.439, 0.439,
    0.439, 0.075, 0.075,
];

/// Canonical v2.1 MJLab actuator stiffness (`native_g1_actuator_parameters`).
pub const DEFAULT_JOINT_KP: [f32; NJ] = [
    40.179237, 99.09843, 40.179237, 99.09843, 28.501245, 28.501245, 40.179237, 99.09843,
    40.179237, 99.09843, 28.501245, 28.501245, 40.179237, 28.501245, 28.501245, 14.250623,
    14.250623, 14.250623, 14.250623, 14.250623, 16.778328, 16.778328, 14.250623, 14.250623,
    14.250623, 14.250623, 14.250623, 16.778328, 16.778328,
];

/// Canonical v2.1 MJLab actuator damping (`native_g1_actuator_parameters`).
pub const DEFAULT_JOINT_KD: [f32; NJ] = [
    2.55789, 6.3088017, 2.55789, 6.3088017, 1.8144457, 1.8144457, 2.55789, 6.3088017, 2.55789,
    6.3088017, 1.8144457, 1.8144457, 2.55789, 1.8144457, 1.8144457, 0.90722287, 0.90722287,
    0.90722287, 0.90722287, 0.90722287, 1.0681415, 1.0681415, 0.90722287, 0.90722287, 0.90722287,
    0.90722287, 0.90722287, 1.0681415, 1.0681415,
];

/// Canonical 14-link command names (`DEFAULT_COMMAND_LINK_NAMES`).
pub const COMMAND_LINK_NAMES: [&str; FLOW_NUM_LINKS] = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
];

type Q = [f64; 4];
type V = [f64; 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowNoiseMode {
    /// Draw one standard-normal `[1, 5, 228]` tensor at `reset()` and reuse it every step.
    Fixed,
    /// Draw a fresh deterministic standard-normal tensor on every step (`seed + step * 1009`).
    PerStep,
    /// Zero initial Flow state (`0.0`).
    Zero,
}

impl FlowNoiseMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim() {
            "fixed" => Ok(Self::Fixed),
            "per_step" => Ok(Self::PerStep),
            "zero" => Ok(Self::Zero),
            other => bail!("noise_mode must be fixed | per_step | zero, got '{other}'"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::PerStep => "per_step",
            Self::Zero => "zero",
        }
    }
}

/// Resolve named spatial-control modes (`holomotion/src/core/representation/command_masks.py`)
/// or an explicit `active_links` list into a 14-element binary mask.
pub fn resolve_command_mask(mode: &str, active_links: Option<&Value>) -> Result<[f32; FLOW_NUM_LINKS]> {
    if let Some(links) = active_links.filter(|v| !v.is_null()) {
        ensure!(
            mode == "custom",
            "active_links requires command_mode: custom (got '{mode}')"
        );
        let seq = links
            .as_sequence()
            .ok_or_else(|| anyhow!("active_links must be a non-empty list of link names"))?;
        ensure!(!seq.is_empty(), "active_links must not be empty");
        let mut mask = [0.0f32; FLOW_NUM_LINKS];
        for item in seq {
            let name = item
                .as_str()
                .ok_or_else(|| anyhow!("active_links entries must be strings"))?;
            let idx = COMMAND_LINK_NAMES
                .iter()
                .position(|candidate| *candidate == name)
                .ok_or_else(|| {
                    anyhow!(
                        "unknown active_links entry '{name}' (known: {:?})",
                        COMMAND_LINK_NAMES
                    )
                })?;
            ensure!(mask[idx] == 0.0, "active_links repeats '{name}'");
            mask[idx] = 1.0;
        }
        return Ok(mask);
    }
    let active: &[usize] = match mode {
        "WholeBody-14" => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        "VR-5" => &[0, 3, 6, 10, 13],
        "VR-3" => &[0, 10, 13],
        "Pelvis-1" => &[0],
        "custom" => bail!("command_mode: custom requires a non-empty active_links list"),
        other => bail!(
            "unknown command_mode '{other}' (expected WholeBody-14 | VR-5 | VR-3 | Pelvis-1 | custom)"
        ),
    };
    let mut mask = [0.0f32; FLOW_NUM_LINKS];
    for &idx in active {
        mask[idx] = 1.0;
    }
    Ok(mask)
}

/// Deterministic SplitMix64 + Box-Muller standard-normal generator (`N(0, 1)`).
pub fn fill_standard_normal(seed: u64, out: &mut [f32]) {
    let mut state = seed;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut next_open01 = || -> f64 {
        // Strictly in (0, 1) with 53-bit resolution.
        (((next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    };
    let mut chunks = out.chunks_exact_mut(2);
    for pair in &mut chunks {
        let u1 = next_open01();
        let u2 = next_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        pair[0] = (r * theta.cos()) as f32;
        pair[1] = (r * theta.sin()) as f32;
    }
    if let [last] = chunks.into_remainder() {
        let u1 = next_open01();
        let u2 = next_open01();
        *last = ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32;
    }
}

#[inline]
fn projected_gravity(q: [f32; 4]) -> [f32; 3] {
    [
        2.0 * (-q[3] * q[1] + q[0] * q[2]),
        -2.0 * (q[3] * q[2] + q[0] * q[1]),
        1.0 - 2.0 * (q[0] * q[0] + q[3] * q[3]),
    ]
}

#[inline]
fn rot6d_xz(q: Q) -> [f64; 6] {
    let m = quat_to_matrix(q);
    [m[0][0], m[1][0], m[2][0], m[0][2], m[1][2], m[2][2]]
}

fn world_link_pose(
    fk: &LinkKinematics,
    dof: &[f64],
    root_pos: V,
    root_quat: Q,
) -> Result<[Pose; FLOW_NUM_LINKS]> {
    let local = fk.local_poses(dof)?;
    let mut out = [Pose::default(); FLOW_NUM_LINKS];
    for (i, p) in local.iter().enumerate() {
        let r = quat_rotate(root_quat, p.pos);
        out[i] = Pose {
            pos: [root_pos[0] + r[0], root_pos[1] + r[1], root_pos[2] + r[2]],
            quat: quat_mul(root_quat, p.quat),
        };
    }
    Ok(out)
}

/// Inputs for [`build_v21_flow_inputs`].
pub struct FlowObsInputs<'a> {
    /// 13 x 36 qpos rows `[root_pos(3), root_quat_wxyz(4), dof(29, robot order)]`
    pub qpos: &'a [f32],
    /// policy joint k -> robot joint index
    pub p2r: &'a [usize],
    /// nominal joint positions, policy order
    pub default_p: &'a [f32],
    /// measured pelvis IMU orientation wxyz
    pub robot_quat: [f32; 4],
    /// motion-entry yaw alignment quaternion wxyz
    pub yaw_alignment: Option<[f32; 4]>,
    /// measured pelvis angular velocity, body frame
    pub robot_gyro: [f32; 3],
    /// measured absolute joint positions, robot order
    pub dof_pos_abs: &'a [f64],
    /// measured joint velocities, robot order
    pub dof_vel_robot: &'a [f64],
    /// previous clipped policy action, policy order
    pub last_action: &'a [f32],
    /// 14-link binary visibility mask (`0.0` or `1.0`)
    pub link_mask: &'a [f32; FLOW_NUM_LINKS],
    /// whether `commands[..., 142]` carries masked `reference_height` (false = 0.0 for Prior6)
    pub include_reference_height: bool,
}

/// Build one 93-D proprioceptive frame and the `[5, 143]` future command block.
pub fn build_v21_flow_inputs(
    inp: &FlowObsInputs<'_>,
    fk: &LinkKinematics,
    proprio: &mut [f32; FLOW_PROPRIO_DIM],
    commands: &mut [f32],
) -> Result<()> {
    ensure!(
        commands.len() == COMMANDS_LEN,
        "commands buffer must hold {COMMANDS_LEN} values, got {}",
        commands.len()
    );
    ensure!(
        inp.qpos.len() == WINDOW_FRAMES * QPOS_DIM
            && inp.p2r.len() == NJ
            && inp.default_p.len() == NJ
            && inp.dof_pos_abs.len() == NJ
            && inp.dof_vel_robot.len() == NJ
            && inp.last_action.len() == NJ,
        "Flow observation input slice dimension mismatch"
    );
    ensure!(
        inp.robot_quat.iter().all(|v| v.is_finite())
            && inp.robot_gyro.iter().all(|v| v.is_finite())
            && inp.dof_pos_abs.iter().all(|v| v.is_finite())
            && inp.dof_vel_robot.iter().all(|v| v.is_finite())
            && inp.last_action.iter().all(|v| v.is_finite())
            && inp.qpos.iter().all(|v| v.is_finite()),
        "non-finite state or reference input in v2.1 Flow observation"
    );

    proprio[0..3].copy_from_slice(&projected_gravity(inp.robot_quat));
    proprio[3..6].copy_from_slice(&inp.robot_gyro);
    for k in 0..NJ {
        let r = inp.p2r[k];
        proprio[6 + k] = inp.dof_pos_abs[r] as f32 - inp.default_p[k];
        proprio[35 + k] = inp.dof_vel_robot[r] as f32;
    }
    proprio[64..93].copy_from_slice(inp.last_action);

    let row = |f: usize| &inp.qpos[f * QPOS_DIM..(f + 1) * QPOS_DIM];
    let rq_norm = quat_normalize(inp.robot_quat.map(f64::from));
    ensure!(
        rq_norm.iter().all(|v| v.is_finite()),
        "invalid robot_quat for v2.1 Flow observation"
    );
    let inv_root = quat_conj(rq_norm);
    let alignment = inp
        .yaw_alignment
        .unwrap_or([1.0, 0.0, 0.0, 0.0])
        .map(f64::from);
    let aligned_inverse = quat_mul(inv_root, alignment);

    let cur = row(CURRENT_INDEX);
    let ref_root_pos: V = [cur[0] as f64, cur[1] as f64, cur[2] as f64];
    let ref_height = if inp.include_reference_height && inp.link_mask[0] > 0.0 {
        cur[2]
    } else {
        0.0
    };

    commands.fill(0.0);
    let mut dof = [0.0f64; NJ];
    for f in 0..FLOW_COMMAND_FRAMES {
        let r = row(CURRENT_INDEX + 1 + f);
        for (dst, &src) in dof.iter_mut().zip(&r[ROOT_DIM..]) {
            *dst = src as f64;
        }
        let root_pos: V = [r[0] as f64, r[1] as f64, r[2] as f64];
        let root_quat = quat_normalize([r[3] as f64, r[4] as f64, r[5] as f64, r[6] as f64]);
        let links = world_link_pose(fk, &dof, root_pos, root_quat)?;
        let slot = &mut commands[f * FLOW_COMMAND_DIM..(f + 1) * FLOW_COMMAND_DIM];
        for l in 0..FLOW_NUM_LINKS {
            if inp.link_mask[l] > 0.0 {
                let d = [
                    links[l].pos[0] - ref_root_pos[0],
                    links[l].pos[1] - ref_root_pos[1],
                    links[l].pos[2] - ref_root_pos[2],
                ];
                let pos_local = quat_rotate(aligned_inverse, d);
                let quat_local = quat_normalize(quat_mul(aligned_inverse, links[l].quat));
                let rot6 = rot6d_xz(quat_local);
                let base = l * 9;
                slot[base..base + 3].copy_from_slice(&pos_local.map(|v| v as f32));
                slot[base + 3..base + 9].copy_from_slice(&rot6.map(|v| v as f32));
                slot[126 + l] = 1.0;
            }
        }
        slot[140] = (f + 1) as f32;
        slot[141] = 1.0;
        slot[142] = ref_height;
    }
    Ok(())
}

struct StandRamp {
    from: Option<Vec<f32>>,
    tick: u32,
}

/// `kind: holomotion_v21_flow` controller (HoloMotion v2.1 Prior6 + Flow5 / MoE-Flow5).
pub struct HoloMotionV21FlowController {
    name: String,
    robot: RobotSpec,
    model_path: PathBuf,
    sha: Option<String>,
    external_data_path: Option<PathBuf>,
    external_data_sha: Option<String>,
    require_pinned: bool,
    providers: Providers,
    intra_threads: usize,
    allow_cpu_fallback: bool,
    control_hz: f64,
    fps: f64,
    clip_actions: f32,
    command_mode: String,
    link_mask: [f32; FLOW_NUM_LINKS],
    include_reference_height: bool,
    noise_mode: FlowNoiseMode,
    noise_seed: u64,
    telemetry_obs: bool,
    compatible: Vec<String>,
    fk: LinkKinematics,
    model: Option<OnnxModel>,
    // policy-order joint parameters (resolved from YAML/defaults and checked against ONNX metadata if present)
    policy_joints: Vec<String>,
    p2r: Vec<usize>,
    default_p: Vec<f32>,
    scale_p: Vec<f32>,
    kp_p: Vec<f32>,
    kd_p: Vec<f32>,
    explicit_joint_cfg: bool,
    // robot-order command vectors
    default_r: Vec<f64>,
    kp_r: Vec<f64>,
    kd_r: Vec<f64>,
    // reference & state machine
    qpos: Vec<f32>,
    last_current: Vec<f32>,
    reference_identity: hd_core::ReferenceIdentity,
    have_current: bool,
    observed_valid: bool,
    frozen: bool,
    stand: Option<StandRamp>,
    walk: Option<StandWalk>,
    walk_state: WalkState,
    velocity_command: [f64; 3],
    stand_blend_rows: f32,
    stand_rows_per_tick: f32,
    stepped: bool,
    need_align: bool,
    align: Option<[f32; 4]>,
    stand_height: f32,
    // preallocated inference buffers
    proprio: [f32; FLOW_PROPRIO_DIM],
    history: Vec<f32>,
    history_initialized: bool,
    commands: Vec<f32>,
    noise: Vec<f32>,
    raw_action: Vec<f32>,
    last_action: Vec<f32>,
    q_target: Vec<f64>,
    last_q: Vec<f64>,
    step_count: u64,
    inference_s: f64,
    step_s: f64,
}

fn parse_joint_names(v: Option<&Value>, what: &str) -> Result<Option<Vec<String>>> {
    let Some(v) = v.filter(|x| !x.is_null()) else {
        return Ok(None);
    };
    let seq = v
        .as_sequence()
        .ok_or_else(|| anyhow!("{what}: joint_names must be a list of 29 strings"))?;
    let names: Vec<String> = seq
        .iter()
        .map(|x| {
            x.as_str()
                .map(String::from)
                .ok_or_else(|| anyhow!("{what}: joint_names entries must be strings"))
        })
        .collect::<Result<_>>()?;
    ensure!(
        names.len() == NJ,
        "{what}: joint_names must have {NJ} entries, got {}",
        names.len()
    );
    Ok(Some(names))
}

fn validate_unique_p2r(robot: &RobotSpec, names: &[String], owner: &str) -> Result<Vec<usize>> {
    let p2r = robot.indices(names)?;
    let mut seen = [false; NJ];
    for &i in &p2r {
        if seen[i] {
            bail!("{owner}: joint_names repeats joint '{}'", robot.joint_names[i]);
        }
        seen[i] = true;
    }
    Ok(p2r)
}

impl HoloMotionV21FlowController {
    pub fn new(robot: &RobotSpec, raw: &Value) -> Result<Self> {
        let name = common_init(robot, raw, "holomotion_v21_flow")?;
        let cfg = expand_env(raw);
        let model = cfg
            .at("model")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| anyhow!("{name}: `model` is required"))?;
        let providers = match cfg.at("providers") {
            Some(Value::String(s)) => Providers::parse(s)?,
            None | Some(Value::Null) => Providers::Cpu,
            Some(other) => bail!(
                "{name}: providers must be cpu | cuda | tensorrt, got {other:?}"
            ),
        };
        if robot.num_joints() != NJ {
            bail!(
                "{name}: HoloMotion v2.1 drives {NJ} joints, robot '{}' has {}",
                robot.name,
                robot.num_joints()
            );
        }
        let control_hz = cfg.f64_or("control_hz", 50.0);
        let fps = cfg.f64_or("reference_fps", 50.0);
        let stand_height = cfg.f64_or("stand_height", 0.79);
        let stand_blend_s = cfg.f64_or("stand_blend_s", 1.0);
        let clip_actions = cfg.f64_or("clip_actions", 100.0);
        ensure!(
            (control_hz - 50.0).abs() < 1e-6 && (fps - 50.0).abs() < 1e-6,
            "{name}: HoloMotion v2.1 contract requires 50 Hz control_hz and 50 Hz reference_fps"
        );
        ensure!(
            stand_height.is_finite()
                && stand_height > 0.0
                && stand_blend_s.is_finite()
                && stand_blend_s > 0.0
                && clip_actions.is_finite()
                && clip_actions > 0.0,
            "{name}: stand_height, stand_blend_s and clip_actions must be finite and > 0"
        );

        let command_mode = cfg.str_or("command_mode", "WholeBody-14").to_string();
        let link_mask = resolve_command_mask(&command_mode, cfg.at("active_links"))
            .map_err(|e| anyhow!("{name}: {e}"))?;
        let include_reference_height = cfg.bool_or("include_reference_height", false);
        let noise_mode = FlowNoiseMode::parse(cfg.str_or("noise_mode", "fixed"))
            .map_err(|e| anyhow!("{name}: {e}"))?;
        let noise_seed = match cfg.at("noise_seed") {
            None | Some(Value::Null) => 0u64,
            Some(v) => {
                let s = as_f64(v).ok_or_else(|| anyhow!("{name}: noise_seed must be a nonnegative integer"))?;
                ensure!(
                    s.is_finite() && s >= 0.0 && s.fract() == 0.0 && s <= (u64::MAX as f64),
                    "{name}: noise_seed must be a nonnegative integer"
                );
                s as u64
            }
        };

        let explicit_names = parse_joint_names(cfg.at("joint_names"), &name)?;
        let explicit_default = cfg
            .at("default_joint_pos")
            .filter(|v| !v.is_null())
            .map(|v| f32_vec(v, NJ, &format!("{name}.default_joint_pos")))
            .transpose()?;
        let explicit_scale = cfg
            .at("action_scale")
            .filter(|v| !v.is_null())
            .map(|v| f32_vec(v, NJ, &format!("{name}.action_scale")))
            .transpose()?;
        let explicit_kp = cfg
            .at("kp")
            .filter(|v| !v.is_null())
            .map(|v| f32_vec(v, NJ, &format!("{name}.kp")))
            .transpose()?;
        let explicit_kd = cfg
            .at("kd")
            .filter(|v| !v.is_null())
            .map(|v| f32_vec(v, NJ, &format!("{name}.kd")))
            .transpose()?;
        let explicit_joint_cfg = explicit_names.is_some()
            || explicit_default.is_some()
            || explicit_scale.is_some()
            || explicit_kp.is_some()
            || explicit_kd.is_some();

        let policy_joints = explicit_names
            .unwrap_or_else(|| DEFAULT_JOINT_NAMES.iter().map(|s| (*s).to_string()).collect());
        let p2r = validate_unique_p2r(robot, &policy_joints, &name)?;
        let default_p = explicit_default.unwrap_or_else(|| DEFAULT_JOINT_POS.to_vec());
        let scale_p = explicit_scale.unwrap_or_else(|| DEFAULT_ACTION_SCALE.to_vec());
        let kp_p = explicit_kp.unwrap_or_else(|| DEFAULT_JOINT_KP.to_vec());
        let kd_p = explicit_kd.unwrap_or_else(|| DEFAULT_JOINT_KD.to_vec());
        ensure!(
            default_p.iter().all(|v| v.is_finite())
                && scale_p.iter().all(|v| v.is_finite() && *v > 0.0)
                && kp_p.iter().all(|v| v.is_finite() && *v > 0.0)
                && kd_p.iter().all(|v| v.is_finite() && *v >= 0.0),
            "{name}: default_joint_pos must be finite, action_scale and kp > 0, kd >= 0"
        );

        let mut default_r = vec![0.0; NJ];
        let mut kp_r = vec![0.0; NJ];
        let mut kd_r = vec![0.0; NJ];
        for (k, &r) in p2r.iter().enumerate() {
            default_r[r] = default_p[k] as f64;
            kp_r[r] = kp_p[k] as f64;
            kd_r[r] = kd_p[k] as f64;
        }

        let external_data_path = cfg
            .at("external_data")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(resolve_path);
        let external_data_sha = cfg
            .at("external_data_sha256")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        if external_data_sha.is_some() && external_data_path.is_none() {
            bail!("{name}: external_data_sha256 is set without external_data path");
        }

        let fk = LinkKinematics::load()?;
        fk.validate_robot(robot)?;

        Ok(Self {
            name,
            model_path: resolve_path(model),
            sha: cfg
                .at("sha256")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from),
            external_data_path,
            external_data_sha,
            require_pinned: cfg.bool_or("require_pinned_sha256", false),
            providers,
            intra_threads: cfg.i64_or("intra_op_threads", 2).max(1) as usize,
            allow_cpu_fallback: cfg.bool_or("allow_cpu_fallback", false),
            control_hz,
            fps,
            clip_actions: clip_actions as f32,
            command_mode,
            link_mask,
            include_reference_height,
            noise_mode,
            noise_seed,
            telemetry_obs: cfg.bool_or("telemetry_obs", false),
            compatible: compatible_robots(&cfg),
            fk,
            model: None,
            policy_joints,
            p2r,
            default_p,
            scale_p,
            kp_p,
            kd_p,
            explicit_joint_cfg,
            default_r,
            kp_r,
            kd_r,
            qpos: vec![0.0; WINDOW_FRAMES * QPOS_DIM],
            last_current: vec![0.0; QPOS_DIM],
            reference_identity: hd_core::ReferenceIdentity::default(),
            have_current: false,
            observed_valid: false,
            frozen: false,
            stand: None,
            walk: crate::gait::from_config(cfg.at("stand_walk"), &robot.joint_names)?,
            walk_state: WalkState::default(),
            velocity_command: [0.0; 3],
            stand_blend_rows: (stand_blend_s * fps) as f32,
            stand_rows_per_tick: (fps / control_hz) as f32,
            stepped: false,
            need_align: true,
            align: None,
            stand_height: stand_height as f32,
            proprio: [0.0; FLOW_PROPRIO_DIM],
            history: vec![0.0; HISTORY_LEN],
            history_initialized: false,
            commands: vec![0.0; COMMANDS_LEN],
            noise: vec![0.0; NOISE_LEN],
            raw_action: vec![0.0; NJ],
            last_action: vec![0.0; NJ],
            q_target: vec![0.0; NJ],
            last_q: vec![0.0; NJ],
            step_count: 0,
            inference_s: 0.0,
            step_s: 0.0,
            robot: robot.clone(),
        })
    }

    pub fn last_history(&self) -> &[f32] {
        &self.history
    }

    pub fn last_commands(&self) -> &[f32] {
        &self.commands
    }

    pub fn last_noise(&self) -> &[f32] {
        &self.noise
    }

    pub fn last_raw_action(&self) -> &[f32] {
        &self.raw_action
    }

    pub fn last_action(&self) -> &[f32] {
        &self.last_action
    }

    pub fn reference_frozen(&self) -> bool {
        self.frozen
    }

    fn stale_flag(frame: &CommandFrame) -> bool {
        frame
            .extras
            .get(STALE_EXTRA)
            .and_then(|v| v.first())
            .is_some_and(|v| *v != 0.0)
    }

    fn check_dt(&self, dt: f64) -> Result<()> {
        if dt.is_nan() || dt <= 0.0 || ((1.0 / dt) - self.fps).abs() > 1e-5 * self.fps.max(1.0) {
            bail!(
                "{}: reference_dt {dt} does not match reference_fps {} (uniform 1/fps windows only)",
                self.name,
                self.fps
            );
        }
        Ok(())
    }

    fn update_reference(&mut self, frame: &CommandFrame) -> Result<()> {
        let win = window_of(frame, NJ).map_err(|e| anyhow!("{}: {e}", self.name))?;
        match win {
            Some((j, r)) if !Self::stale_flag(frame) => {
                self.check_dt(frame.reference_dt)?;
                for k in 0..WINDOW_FRAMES {
                    let row = &mut self.qpos[k * QPOS_DIM..(k + 1) * QPOS_DIM];
                    for (d, s) in row[..ROOT_DIM].iter_mut().zip(r.row(k)) {
                        *d = *s as f32;
                    }
                    for (d, s) in row[ROOT_DIM..].iter_mut().zip(j.row(k)) {
                        *d = *s as f32;
                    }
                }
                self.last_current.copy_from_slice(
                    &self.qpos[CURRENT_INDEX * QPOS_DIM..(CURRENT_INDEX + 1) * QPOS_DIM],
                );
                self.have_current = true;
                self.reference_identity = frame.reference_identity;
                self.frozen = false;
            }
            _ => {
                if !self.have_current {
                    bail!(
                        "{}: no reference window received (refusing to invent one)",
                        self.name
                    );
                }
                for k in 0..WINDOW_FRAMES {
                    self.qpos[k * QPOS_DIM..(k + 1) * QPOS_DIM]
                        .copy_from_slice(&self.last_current);
                }
                self.frozen = true;
            }
        }
        Ok(())
    }

    fn fill_stand_with_velocity(&mut self, robot_quat: [f32; 4], frame: &CommandFrame) {
        if let Some(walk) = &self.walk {
            let ramped = self.stand.as_ref().is_some_and(|ramp| {
                ramp.from.is_none()
                    || ramp.tick as f32 * self.stand_rows_per_tick >= self.stand_blend_rows
            });
            let target = match frame.velocity {
                Some(velocity) if ramped => walk.target(velocity),
                _ => [0.0; 3],
            };
            walk.advance(&mut self.walk_state, target, (1.0 / self.control_hz) as f32);
            StandWalk::recenter(&mut self.walk_state);
            if ramped && !self.need_align {
                if let Some(alignment) = self.align {
                    let measured = hd_core::math::yaw_from_quat(robot_quat.map(f64::from));
                    let offset = hd_core::math::yaw_from_quat(alignment.map(f64::from));
                    walk.leash(&mut self.walk_state, (measured - offset) as f32);
                }
            }
            let dt = (1.0 / self.fps) as f32;
            let mut predicted = self.walk_state;
            for index in (0..CURRENT_INDEX).rev() {
                walk.integrate(&mut predicted, -dt);
                walk.row(
                    &predicted,
                    &self.default_r,
                    self.stand_height,
                    &mut self.qpos[index * QPOS_DIM..(index + 1) * QPOS_DIM],
                );
            }
            let mut predicted = self.walk_state;
            for index in CURRENT_INDEX..WINDOW_FRAMES {
                if index > CURRENT_INDEX {
                    walk.advance(&mut predicted, target, dt);
                }
                walk.row(
                    &predicted,
                    &self.default_r,
                    self.stand_height,
                    &mut self.qpos[index * QPOS_DIM..(index + 1) * QPOS_DIM],
                );
            }
        } else {
            for k in 0..WINDOW_FRAMES {
                let row = &mut self.qpos[k * QPOS_DIM..(k + 1) * QPOS_DIM];
                row[..ROOT_DIM]
                    .copy_from_slice(&[0.0, 0.0, self.stand_height, 1.0, 0.0, 0.0, 0.0]);
                for d in 0..NJ {
                    row[ROOT_DIM + d] = self.default_r[d] as f32;
                }
            }
        }
        if let Some(ramp) = self.stand.as_mut() {
            if let Some(window) = ramp.from.as_deref() {
                for row_index in 0..WINDOW_FRAMES {
                    let from = &window[row_index * QPOS_DIM..(row_index + 1) * QPOS_DIM];
                    let row = &mut self.qpos[row_index * QPOS_DIM..(row_index + 1) * QPOS_DIM];
                    let elapsed_rows = ramp.tick as f32 * self.stand_rows_per_tick
                        + row_index as f32
                        - CURRENT_INDEX as f32;
                    let blend = smoothstep(elapsed_rows / self.stand_blend_rows);
                    for component in 0..3 {
                        row[component] = from[component] + (row[component] - from[component]) * blend;
                    }
                    let orientation = nlerp(
                        [from[3], from[4], from[5], from[6]],
                        [row[3], row[4], row[5], row[6]],
                        blend,
                    );
                    row[3..ROOT_DIM].copy_from_slice(&orientation);
                    for joint_index in ROOT_DIM..QPOS_DIM {
                        row[joint_index] =
                            from[joint_index] + (row[joint_index] - from[joint_index]) * blend;
                    }
                }
            }
            ramp.tick = ramp.tick.saturating_add(1);
        }
        self.frozen = false;
    }

    fn capture_alignment(&mut self, robot_quat: [f32; 4]) -> Result<()> {
        if self.need_align {
            let row = &self.qpos[CURRENT_INDEX * QPOS_DIM..];
            let alignment = yaw_alignment([row[3], row[4], row[5], row[6]], robot_quat)
                .filter(|rotation| rotation.iter().all(|value| value.is_finite()))
                .ok_or_else(|| {
                    anyhow!(
                        "{}: invalid orientation for motion-entry yaw alignment",
                        self.name
                    )
                })?;
            self.align = Some(alignment);
            self.need_align = false;
        }
        Ok(())
    }

    fn push_history(&mut self) {
        if !self.history_initialized {
            for slot in 0..FLOW_HISTORY_STEPS {
                self.history[slot * FLOW_PROPRIO_DIM..(slot + 1) * FLOW_PROPRIO_DIM]
                    .copy_from_slice(&self.proprio);
            }
            self.history_initialized = true;
        } else {
            self.history.copy_within(FLOW_PROPRIO_DIM.., 0);
            self.history[(FLOW_HISTORY_STEPS - 1) * FLOW_PROPRIO_DIM..]
                .copy_from_slice(&self.proprio);
        }
    }

    fn refresh_noise_on_reset(&mut self) {
        match self.noise_mode {
            FlowNoiseMode::Fixed => fill_standard_normal(self.noise_seed, &mut self.noise),
            FlowNoiseMode::PerStep | FlowNoiseMode::Zero => self.noise.fill(0.0),
        }
    }

    fn refresh_noise_for_step(&mut self) {
        if self.noise_mode == FlowNoiseMode::PerStep {
            let step_seed = self
                .noise_seed
                .wrapping_add(self.step_count.wrapping_mul(1009));
            fill_standard_normal(step_seed, &mut self.noise);
        }
    }

    fn apply_onnx_metadata(&mut self, meta_map: &BTreeMap<String, String>) -> Result<()> {
        if meta_map.is_empty() {
            return Ok(());
        }
        let has_any = crate::holomotion::REQUIRED_METADATA
            .iter()
            .any(|k| meta_map.contains_key(*k));
        if !has_any {
            return Ok(());
        }
        let meta = Metadata::parse(meta_map).map_err(|e| anyhow!("{}: {e}", self.name))?;
        if self.explicit_joint_cfg {
            ensure!(
                meta.joint_names == self.policy_joints,
                "{}: config joint_names differ from ONNX metadata joint_names",
                self.name
            );
            let close = |a: &[f32], b: &[f32]| {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-4)
            };
            ensure!(
                close(&meta.default_joint_pos, &self.default_p)
                    && close(&meta.action_scale, &self.scale_p)
                    && close(&meta.kp, &self.kp_p)
                    && close(&meta.kd, &self.kd_p),
                "{}: explicit joint PD/action metadata differs from ONNX metadata_props",
                self.name
            );
            return Ok(());
        }
        let p2r = validate_unique_p2r(&self.robot, &meta.joint_names, &self.name)?;
        self.policy_joints = meta.joint_names;
        self.p2r = p2r;
        self.default_p = meta.default_joint_pos;
        self.scale_p = meta.action_scale;
        self.kp_p = meta.kp;
        self.kd_p = meta.kd;
        for (k, &r) in self.p2r.iter().enumerate() {
            self.default_r[r] = self.default_p[k] as f64;
            self.kp_r[r] = self.kp_p[k] as f64;
            self.kd_r[r] = self.kd_p[k] as f64;
        }
        Ok(())
    }

    fn step_inner(&mut self, state: &RobotState, frame: &CommandFrame) -> Result<JointCommand> {
        let t0 = Instant::now();
        let n = self.robot.num_joints();
        if state.q.len() != n || state.dq.len() != n {
            bail!(
                "{}: expects {n} joints, state has q={} dq={}",
                self.name,
                state.q.len(),
                state.dq.len()
            );
        }
        if self.model.is_none() {
            bail!("{}: not loaded", self.name);
        }
        let robot_quat = state.base_quat.map(|v| v as f32);
        let robot_gyro = state.base_gyro.map(|v| v as f32);
        if self.stand.is_some() {
            self.fill_stand_with_velocity(robot_quat, frame);
        } else {
            self.update_reference(frame)?;
        }
        self.capture_alignment(robot_quat)?;

        let inp = FlowObsInputs {
            qpos: &self.qpos,
            p2r: &self.p2r,
            default_p: &self.default_p,
            robot_quat,
            yaw_alignment: self.align,
            robot_gyro,
            dof_pos_abs: &state.q,
            dof_vel_robot: &state.dq,
            last_action: &self.last_action,
            link_mask: &self.link_mask,
            include_reference_height: self.include_reference_height,
        };
        build_v21_flow_inputs(&inp, &self.fk, &mut self.proprio, &mut self.commands)?;
        self.push_history();
        self.refresh_noise_for_step();

        let history_shape = [1usize, FLOW_HISTORY_STEPS, FLOW_PROPRIO_DIM];
        let commands_shape = [1usize, FLOW_COMMAND_FRAMES, FLOW_COMMAND_DIM];
        let noise_shape = [1usize, FLOW_HORIZON, FLOW_TOKEN_DIM];

        let ti = Instant::now();
        self.model.as_mut().expect("loaded").run_into(
            [
                TensorIn::f32(&history_shape, &self.history),
                TensorIn::f32(&commands_shape, &self.commands),
                TensorIn::f32(&noise_shape, &self.noise),
            ],
            &mut [(0, &mut self.raw_action[..])],
        )?;
        self.inference_s = ti.elapsed().as_secs_f64();

        if !self.raw_action.iter().all(|v| v.is_finite()) {
            bail!("{}: non-finite Flow5 action output", self.name);
        }
        for k in 0..NJ {
            let clipped = self.raw_action[k].clamp(-self.clip_actions, self.clip_actions);
            self.last_action[k] = clipped;
            let r = self.p2r[k];
            self.q_target[r] = (self.default_p[k] + self.scale_p[k] * clipped) as f64;
        }

        self.step_count = self.step_count.saturating_add(1);
        self.stepped = true;
        self.last_q.copy_from_slice(&state.q);
        self.step_s = t0.elapsed().as_secs_f64();
        Ok(JointCommand::new(
            self.q_target.clone(),
            self.kp_r.clone(),
            self.kd_r.clone(),
        ))
    }
}

impl Controller for HoloMotionV21FlowController {
    fn info(&self) -> ControllerInfo {
        let mut model_files = BTreeMap::new();
        model_files.insert("policy".into(), self.model_path.display().to_string());
        if let Some(ext) = &self.external_data_path {
            model_files.insert("policy_data".into(), ext.display().to_string());
        }
        let mut model_sha256 = BTreeMap::new();
        if let Some(s) = &self.sha {
            model_sha256.insert("policy".into(), s.clone());
        }
        if let Some(s) = &self.external_data_sha {
            model_sha256.insert("policy_data".into(), s.clone());
        }
        ControllerInfo {
            name: self.name.clone(),
            capabilities: {
                let mut s = hd_core::ActionSpec::joint_reference(
                    &self.robot,
                    WINDOW_FRAMES,
                    (1e9 / self.control_hz).round() as i64,
                );
                s.reference_dt_ns = Some((1e9 / self.fps).round() as i64);
                s.channels.push("root".into());
                hd_core::ControllerCapabilities {
                    inputs: vec![s],
                    accepts_legacy: true,
                }
            },
            kind: "holomotion_v21_flow".into(),
            control_hz: self.control_hz,
            default_q: self.default_r.clone(),
            kp: self.kp_r.clone(),
            kd: self.kd_r.clone(),
            model_files,
            model_sha256,
            compatible_robots: self.compatible.clone(),
        }
    }

    fn load(&mut self) -> Result<()> {
        if self.require_pinned && self.sha.is_none() {
            bail!(
                "controller '{}': sha256 not pinned for the policy; run \
                 `holodeploy-rs model-check <controller.yaml> --print-sha` and pin it",
                self.name
            );
        }
        if let Some(ext) = &self.external_data_path {
            if !ext.is_file() {
                bail!(
                    "{}: external ONNX data file not found: {}",
                    self.name,
                    ext.display()
                );
            }
            if self.require_pinned && self.external_data_sha.is_none() {
                bail!(
                    "controller '{}': external_data_sha256 not pinned for {}",
                    self.name,
                    ext.display()
                );
            }
            if let Some(expected) = &self.external_data_sha {
                let actual = hd_core::sha256_file(ext)?;
                if &actual != expected {
                    bail!(
                        "{}: external_data sha256 mismatch for {} (expected {expected}, got {actual})",
                        self.name,
                        ext.display()
                    );
                }
            }
        }

        let opts = InferOptions {
            providers: self.providers,
            intra_threads: self.intra_threads,
            expected_sha256: self.sha.clone(),
            allow_cpu_fallback: self.allow_cpu_fallback,
            ..Default::default()
        };
        let mut model = OnnxModel::load(&self.model_path, &opts)?;

        let want_in: [(&str, &[i64]); 3] = [
            ("history", &[1, FLOW_HISTORY_STEPS as i64, FLOW_PROPRIO_DIM as i64]),
            ("commands", &[1, FLOW_COMMAND_FRAMES as i64, FLOW_COMMAND_DIM as i64]),
            ("noise", &[1, FLOW_HORIZON as i64, FLOW_TOKEN_DIM as i64]),
        ];
        let ins = model.inputs();
        if ins.len() != 3
            || ins
                .iter()
                .zip(want_in)
                .any(|(s, (n, shape))| s.name != n || s.dtype != "float32" || s.shape != shape)
        {
            bail!(
                "{}: expected inputs [history [1,10,93] f32, commands [1,5,143] f32, noise [1,5,228] f32], model has {:?}",
                self.name,
                ins.iter()
                    .map(|s| (s.name.as_str(), s.dtype.as_str(), s.shape.clone()))
                    .collect::<Vec<_>>()
            );
        }
        let outs = model.outputs();
        if outs.len() != 1
            || outs[0].name != "actions"
            || outs[0].dtype != "float32"
            || outs[0].shape != [1, NJ as i64]
        {
            bail!(
                "{}: expected output [actions [1,{NJ}] f32], model has {:?}",
                self.name,
                outs.iter()
                    .map(|s| (s.name.as_str(), s.dtype.as_str(), s.shape.clone()))
                    .collect::<Vec<_>>()
            );
        }

        let meta_map = model.metadata();
        self.apply_onnx_metadata(&meta_map)?;

        let zero_history = [0.0f32; HISTORY_LEN];
        let zero_commands = [0.0f32; COMMANDS_LEN];
        let zero_noise = [0.0f32; NOISE_LEN];
        let mut warm_action = [0.0f32; NJ];
        for _ in 0..2 {
            model.run_into(
                [
                    TensorIn::f32(&[1, FLOW_HISTORY_STEPS, FLOW_PROPRIO_DIM], &zero_history),
                    TensorIn::f32(&[1, FLOW_COMMAND_FRAMES, FLOW_COMMAND_DIM], &zero_commands),
                    TensorIn::f32(&[1, FLOW_HORIZON, FLOW_TOKEN_DIM], &zero_noise),
                ],
                &mut [(0, &mut warm_action[..])],
            )?;
        }
        if !warm_action.iter().all(|v| v.is_finite()) {
            bail!("{}: warm-up produced a non-finite action", self.name);
        }

        self.model = Some(model);
        self.history.fill(0.0);
        self.history_initialized = false;
        self.last_action.fill(0.0);
        self.raw_action.fill(0.0);
        self.refresh_noise_on_reset();
        Ok(())
    }

    fn observe_command(&mut self, frame: &CommandFrame) {
        self.velocity_command = frame.velocity.unwrap_or([0.0; 3]);
        let ok = matches!(window_of(frame, NJ), Ok(Some(_))) && !Self::stale_flag(frame);
        self.observed_valid = ok && self.check_dt(frame.reference_dt).is_ok();
        if self.observed_valid {
            if let Ok(Some((j, r))) = window_of(frame, NJ) {
                for (d, s) in self.last_current[..ROOT_DIM].iter_mut().zip(r.row(CURRENT_INDEX)) {
                    *d = *s as f32;
                }
                for (d, s) in self.last_current[ROOT_DIM..].iter_mut().zip(j.row(CURRENT_INDEX)) {
                    *d = *s as f32;
                }
                self.have_current = true;
                self.reference_identity = frame.reference_identity;
            }
        }
    }

    fn activation_ready(&mut self, _state: &RobotState) -> std::result::Result<(), String> {
        if self.model.is_none() {
            return Err("controller not loaded".into());
        }
        if let Some(ramp) = &self.stand {
            if self.walk.is_some() {
                let ramped = ramp.from.is_none()
                    || ramp.tick as f32 * self.stand_rows_per_tick >= self.stand_blend_rows;
                let stopped = [self.walk_state.vx, self.walk_state.vy, self.walk_state.wz]
                    .iter()
                    .all(|value| value.abs() < 1e-4);
                let neutral = self
                    .velocity_command
                    .iter()
                    .all(|value| value.is_finite() && value.abs() < 1e-4);
                if !ramped || !stopped || !neutral {
                    return Err(
                        "center the sticks and wait for stand/walk to settle before tracking".into(),
                    );
                }
            }
        }
        if !self.observed_valid {
            return Err(
                "no valid HoloMotion reference window (13-frame joint_reference + root_reference) \
                 in the current command stream"
                    .into(),
            );
        }
        Ok(())
    }

    fn reset(&mut self, _state: &RobotState) -> Result<()> {
        if self.model.is_none() {
            bail!("{}: controller not loaded", self.name);
        }
        self.history.fill(0.0);
        self.history_initialized = false;
        self.commands.fill(0.0);
        self.raw_action.fill(0.0);
        self.last_action.fill(0.0);
        self.refresh_noise_on_reset();
        self.frozen = false;
        self.step_count = 0;
        self.stand = None;
        self.walk_state = WalkState::default();
        self.velocity_command = [0.0; 3];
        self.stepped = false;
        self.need_align = true;
        self.align = None;
        Ok(())
    }

    fn stand_ready(&mut self, _state: &RobotState) -> std::result::Result<(), String> {
        self.model
            .as_ref()
            .map(|_| ())
            .ok_or_else(|| "controller not loaded".into())
    }

    fn set_stand(&mut self, on: bool) {
        if on && self.stand.is_none() {
            let from = self.stepped.then(|| {
                let current = &self.qpos[CURRENT_INDEX * QPOS_DIM..(CURRENT_INDEX + 1) * QPOS_DIM];
                let orientation = quat_normalize([
                    current[3] as f64,
                    current[4] as f64,
                    current[5] as f64,
                    current[6] as f64,
                ]);
                let tilt = tilt_only(orientation.map(|value| value as f32));
                let rotation = quat_mul(tilt.map(f64::from), quat_conj(orientation));
                let mut window = self.qpos.clone();
                for row in window.chunks_exact_mut(QPOS_DIM) {
                    let offset = quat_rotate(
                        rotation,
                        [
                            (row[0] - current[0]) as f64,
                            (row[1] - current[1]) as f64,
                            0.0,
                        ],
                    );
                    row[0] = offset[0] as f32;
                    row[1] = offset[1] as f32;
                    let orientation = quat_mul(
                        rotation,
                        quat_normalize([
                            row[3] as f64,
                            row[4] as f64,
                            row[5] as f64,
                            row[6] as f64,
                        ]),
                    )
                    .map(|value| value as f32);
                    row[3..ROOT_DIM].copy_from_slice(&orientation);
                }
                window
            });
            self.stand = Some(StandRamp { from, tick: 0 });
            self.walk_state = WalkState::default();
            self.need_align = true;
        } else if !on && self.stand.take().is_some() {
            self.last_current.copy_from_slice(
                &self.qpos[CURRENT_INDEX * QPOS_DIM..(CURRENT_INDEX + 1) * QPOS_DIM],
            );
            self.have_current = true;
            self.need_align = true;
        }
    }

    fn step(&mut self, state: &RobotState, frame: &CommandFrame) -> Result<JointCommand> {
        self.step_inner(state, frame)
    }

    fn telemetry(&self) -> BTreeMap<String, Telemetry> {
        let mut t = BTreeMap::new();
        t.insert(
            "action_raw".into(),
            Telemetry::Vec(self.raw_action.iter().map(|&x| x as f64).collect()),
        );
        t.insert(
            "action_clipped".into(),
            Telemetry::Vec(self.last_action.iter().map(|&x| x as f64).collect()),
        );
        t.insert("step_idx".into(), Telemetry::I64(self.step_count as i64));
        t.insert("reference_stale".into(), Telemetry::I64(self.frozen as i64));
        t.insert("stand".into(), Telemetry::I64(self.stand.is_some() as i64));
        t.insert(
            "command_mode".into(),
            Telemetry::Str(self.command_mode.clone()),
        );
        t.insert(
            "noise_mode".into(),
            Telemetry::Str(self.noise_mode.as_str().into()),
        );
        if self.stand.is_some() && self.walk.is_some() {
            t.insert(
                "stand_walk".into(),
                Telemetry::Vec(vec![
                    self.walk_state.vx as f64,
                    self.walk_state.vy as f64,
                    self.walk_state.wz as f64,
                ]),
            );
        }
        t.insert("inference_s".into(), Telemetry::F64(self.inference_s));
        t.insert(
            "gpu_provider_active".into(),
            Telemetry::I64(
                self.model
                    .as_ref()
                    .is_some_and(|m| m.providers().iter().any(|p| p != "CPUExecutionProvider"))
                    as i64,
            ),
        );
        t.insert("step_total_s".into(), Telemetry::F64(self.step_s));
        if self.telemetry_obs {
            t.insert(
                "history".into(),
                Telemetry::Vec(self.history.iter().map(|&x| x as f64).collect()),
            );
            t.insert(
                "commands".into(),
                Telemetry::Vec(self.commands.iter().map(|&x| x as f64).collect()),
            );
        }
        t
    }

    fn execution_trace(&self) -> hd_core::ControllerTrace<'_> {
        hd_core::ControllerTrace {
            version: 1,
            reference_stale: self.frozen,
            ..Default::default()
        }
    }

    fn reference_identity(&self) -> hd_core::ReferenceIdentity {
        self.reference_identity
    }

    fn reference_qpos(&self) -> Option<&[f32]> {
        self.have_current
            .then(|| &self.qpos[CURRENT_INDEX * QPOS_DIM..(CURRENT_INDEX + 1) * QPOS_DIM])
    }

    fn feedback(&self) -> BTreeMap<String, Vec<f64>> {
        BTreeMap::from([
            ("body_q_measured".to_string(), self.last_q.clone()),
            ("last_action".to_string(), self.q_target.clone()),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::holomotion_link::{
        build_link_observation, LinkObsInputs, LINK_CURRENT_DIM, LINK_FUTURE, LINK_N, LINK_OBS_DIM,
    };

    fn test_robot() -> RobotSpec {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
        RobotSpec::load(root.join("configs/robots/unitree_g1.yaml").to_str().unwrap()).unwrap()
    }

    fn test_controller_with_config(settings: &str) -> HoloMotionV21FlowController {
        let robot = test_robot();
        let config: Value = serde_yaml::from_str(&format!(
            "kind: holomotion_v21_flow\nname: test_v21\nmodel: unused.onnx\n{settings}"
        ))
        .unwrap();
        HoloMotionV21FlowController::new(&robot, &config).unwrap()
    }

    #[test]
    fn spatial_command_modes_match_training_contract() {
        assert_eq!(
            resolve_command_mask("WholeBody-14", None).unwrap(),
            [1.0; 14]
        );
        assert_eq!(
            resolve_command_mask("VR-5", None).unwrap(),
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            resolve_command_mask("VR-3", None).unwrap(),
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            resolve_command_mask("Pelvis-1", None).unwrap(),
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        let custom: Value = serde_yaml::from_str("[pelvis, right_wrist_yaw_link]").unwrap();
        let custom_mask = resolve_command_mask("custom", Some(&custom)).unwrap();
        assert_eq!(custom_mask[0], 1.0);
        assert_eq!(custom_mask[13], 1.0);
        assert_eq!(custom_mask.iter().sum::<f32>(), 2.0);

        assert!(resolve_command_mask("unknown", None).is_err());
        assert!(resolve_command_mask("custom", None).is_err());
        assert!(resolve_command_mask("VR-5", Some(&custom)).is_err());
        let dup: Value = serde_yaml::from_str("[pelvis, pelvis]").unwrap();
        assert!(resolve_command_mask("custom", Some(&dup)).is_err());
    }

    #[test]
    fn providers_and_rate_reject_invalid_configs() {
        let robot = test_robot();
        for value in [
            "[CUDAExecutionProvider, CPUExecutionProvider]",
            "[]",
            "{}",
            "true",
            "42",
            "rocm",
        ] {
            let config: Value = serde_yaml::from_str(&format!(
                "kind: holomotion_v21_flow\nmodel: unused.onnx\nproviders: {value}"
            ))
            .unwrap();
            assert!(
                HoloMotionV21FlowController::new(&robot, &config).is_err(),
                "{value}"
            );
        }
        for bad in [
            "control_hz: 25",
            "reference_fps: 30",
            "clip_actions: 0",
            "clip_actions: -1",
            "noise_mode: invalid",
            "noise_seed: -5",
            "external_data_sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ] {
            let config: Value = serde_yaml::from_str(&format!(
                "kind: holomotion_v21_flow\nmodel: unused.onnx\n{bad}"
            ))
            .unwrap();
            assert!(
                HoloMotionV21FlowController::new(&robot, &config).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn history_replicates_first_frame_and_slides_oldest_to_newest() {
        let mut c = test_controller_with_config("");
        for i in 0..FLOW_PROPRIO_DIM {
            c.proprio[i] = 100.0 + i as f32;
        }
        c.push_history();
        for slot in 0..FLOW_HISTORY_STEPS {
            assert_eq!(
                &c.history[slot * FLOW_PROPRIO_DIM..(slot + 1) * FLOW_PROPRIO_DIM],
                &c.proprio[..]
            );
        }
        for step in 1..=3 {
            c.proprio.fill(step as f32);
            c.push_history();
        }
        for slot in 0..7 {
            assert_eq!(c.history[slot * FLOW_PROPRIO_DIM], 100.0);
        }
        assert_eq!(c.history[7 * FLOW_PROPRIO_DIM], 1.0);
        assert_eq!(c.history[8 * FLOW_PROPRIO_DIM], 2.0);
        assert_eq!(c.history[9 * FLOW_PROPRIO_DIM], 3.0);
    }

    #[test]
    fn flow_noise_is_deterministic_finite_and_mode_consistent() {
        let mut a = vec![0.0f32; NOISE_LEN];
        let mut b = vec![0.0f32; NOISE_LEN];
        fill_standard_normal(42, &mut a);
        fill_standard_normal(42, &mut b);
        assert_eq!(a, b);
        assert!(a.iter().all(|v| v.is_finite()));
        let mean = a.iter().map(|&x| x as f64).sum::<f64>() / a.len() as f64;
        let var = a
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / a.len() as f64;
        assert!(mean.abs() < 0.1, "mean={mean}");
        assert!((var - 1.0).abs() < 0.15, "var={var}");

        let mut fixed = test_controller_with_config("noise_mode: fixed\nnoise_seed: 7");
        fixed.refresh_noise_on_reset();
        let n0 = fixed.noise.clone();
        fixed.step_count = 5;
        fixed.refresh_noise_for_step();
        assert_eq!(fixed.noise, n0);

        let mut per_step = test_controller_with_config("noise_mode: per_step\nnoise_seed: 7");
        per_step.refresh_noise_on_reset();
        per_step.step_count = 0;
        per_step.refresh_noise_for_step();
        assert_eq!(per_step.noise, n0);
        per_step.step_count = 1;
        per_step.refresh_noise_for_step();
        assert_ne!(per_step.noise, n0);

        let mut zero = test_controller_with_config("noise_mode: zero");
        zero.refresh_noise_on_reset();
        assert!(zero.noise.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn flow_inputs_match_golden_v2_link_observations_and_mask_hidden_links() {
        let fk = LinkKinematics::load().unwrap();
        let golden: serde_json::Value =
            serde_json::from_str(include_str!("holomotion_link_golden.json")).unwrap();
        for sc in golden["scenarios"].as_array().unwrap() {
            let name = sc["name"].as_str().unwrap();
            let default: Vec<f32> = sc["default_q"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let qpos: Vec<f32> = sc["qpos"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let actual: Vec<f64> = sc["actual_q"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let rq: [f32; 4] =
                std::array::from_fn(|i| sc["robot_quat"][i].as_f64().unwrap() as f32);
            let align: [f32; 4] =
                std::array::from_fn(|i| sc["yaw_alignment"][i].as_f64().unwrap() as f32);
            let gyro: [f32; 3] =
                std::array::from_fn(|i| sc["robot_gyro"][i].as_f64().unwrap() as f32);
            let vel: Vec<f64> = sc["dof_vel"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let last: Vec<f32> = sc["last_action"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let p2r: Vec<usize> = sc["p2r"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let want_link_obs: Vec<f32> = sc["obs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();

            // Cross-check against build_link_observation as well as golden JSON.
            let mut link_obs = vec![0.0f32; LINK_OBS_DIM];
            build_link_observation(
                &LinkObsInputs {
                    qpos: &qpos,
                    p2r: &p2r,
                    default: &default,
                    robot_quat: rq,
                    yaw_alignment: Some(align),
                    robot_gyro: gyro,
                    dof_pos_abs: &actual,
                    dof_vel_robot: &vel,
                    last_action: &last,
                },
                &fk,
                &mut link_obs,
            )
            .unwrap();

            for mode in ["WholeBody-14", "VR-5", "VR-3", "Pelvis-1"] {
                let mask = resolve_command_mask(mode, None).unwrap();
                let mut proprio = [0.0f32; FLOW_PROPRIO_DIM];
                let mut commands = vec![0.0f32; COMMANDS_LEN];
                build_v21_flow_inputs(
                    &FlowObsInputs {
                        qpos: &qpos,
                        p2r: &p2r,
                        default_p: &default,
                        robot_quat: rq,
                        yaw_alignment: Some(align),
                        robot_gyro: gyro,
                        dof_pos_abs: &actual,
                        dof_vel_robot: &vel,
                        last_action: &last,
                        link_mask: &mask,
                        include_reference_height: false,
                    },
                    &fk,
                    &mut proprio,
                    &mut commands,
                )
                .unwrap();

                for i in 0..FLOW_PROPRIO_DIM {
                    assert!(
                        (proprio[i] - want_link_obs[i]).abs() < 1e-5,
                        "{name} ({mode}): proprio[{i}] = {}, want {}",
                        proprio[i],
                        want_link_obs[i]
                    );
                }

                let tp_base = LINK_CURRENT_DIM;
                let tr_base = LINK_CURRENT_DIM + 2 * LINK_FUTURE * LINK_N * 3;
                for f in 0..FLOW_COMMAND_FRAMES {
                    let slot = &commands[f * FLOW_COMMAND_DIM..(f + 1) * FLOW_COMMAND_DIM];
                    assert_eq!(&slot[126..140], &mask[..]);
                    assert!((slot[140] - (f + 1) as f32).abs() < 1e-6);
                    assert!((slot[141] - 1.0).abs() < 1e-6);
                    assert_eq!(slot[142], 0.0);
                    for l in 0..FLOW_NUM_LINKS {
                        let pose = &slot[l * 9..l * 9 + 9];
                        if mask[l] > 0.0 {
                            let wp = &link_obs
                                [tp_base + f * LINK_N * 3 + l * 3..tp_base + f * LINK_N * 3 + l * 3 + 3];
                            let wr = &link_obs
                                [tr_base + f * LINK_N * 6 + l * 6..tr_base + f * LINK_N * 6 + l * 6 + 6];
                            for c in 0..3 {
                                assert!(
                                    (pose[c] - wp[c]).abs() < 1e-5,
                                    "{name} ({mode}) f{f} l{l} pos[{c}]: {} vs {}",
                                    pose[c],
                                    wp[c]
                                );
                            }
                            for c in 0..6 {
                                assert!(
                                    (pose[3 + c] - wr[c]).abs() < 1e-5,
                                    "{name} ({mode}) f{f} l{l} rot[{c}]: {} vs {}",
                                    pose[3 + c],
                                    wr[c]
                                );
                            }
                        } else {
                            assert!(
                                pose.iter().all(|&v| v == 0.0),
                                "{name} ({mode}) hidden link {l} leaked non-zero pose: {pose:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
