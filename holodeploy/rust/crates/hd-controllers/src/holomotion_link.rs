//! HoloMotion v2.0 link-policy motion tracking (`kind: holomotion_link`).
//!
//! Port of the v2.0 deployed motion path: the masked-link actor observation
//! (`holomotion/src/core/representation/link_observation/link_observation.py`,
//! `actor_packing.py`) and the KV-cache invocation shared with v1.4.1.
//!
//! Per 50 Hz tick:
//!
//! ```text
//! window  <- CommandFrame.joint_reference (13 x 29) + root_reference (13 x 7)
//!            [past, cur, fut1..10, tail]; only cur + fut1..5 are observed
//! ref_link_pos/quat[f] <- FK(root + dof of each observed row)   (14 links, world)
//! act_link_pos/quat     <- FK(state.q)                           (14 links, pelvis-local)
//! obs[1378] = 113 current terms + 5 x 253 future terms (term-major)   # float32
//! actions, present_kv = onnx(obs, past_kv, step_idx);  past_kv <- present_kv;  step_idx += 1
//! q_target[robot] = (actions * action_scale + default_joint_pos)[onnx -> robot]
//! ```
//!
//! Joint names / defaults / gains / action scale / RoPE length come from the ONNX
//! `metadata_props` (authoritative). `load()` validates the I/O layout and metadata.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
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

use crate::holomotion::{
    nlerp, smoothstep, tilt_only, yaw_alignment, KvState, Metadata, NJ, QPOS_DIM, STALE_EXTRA,
};
use crate::{common_init, compatible_robots};
use crate::gait::{StandWalk, WalkState};
use crate::rope_rollover::RopeRollover;

/// Command links of the v2.0 policy.
pub const LINK_N: usize = 14;
/// Future frames observed by the policy (`frame_offsets = [1, 2, 3, 4, 5]`).
pub const LINK_FUTURE: usize = 5;
/// Current-frame observation terms (93 proprio/action + 1 height + 14 mask + 5 time).
pub const LINK_CURRENT_DIM: usize = 113;
/// Per-future-frame observation terms (42 pos + 42 pos-err + 84 rot + 84 rot-err + 1 offset).
pub const LINK_FUTURE_DIM: usize = 253;
/// Total observation size (113 + 5 x 253).
pub const LINK_OBS_DIM: usize = LINK_CURRENT_DIM + LINK_FUTURE * LINK_FUTURE_DIM;

type Q = [f64; 4];
type V = [f64; 3];

#[inline]
fn rot6d_xz(q: Q) -> [f64; 6] {
    let m = quat_to_matrix(q);
    [m[0][0], m[1][0], m[2][0], m[0][2], m[1][2], m[2][2]]
}

/// 14-link pose of one reference row, expressed in the reference world frame.
fn world_link_pose(
    fk: &LinkKinematics,
    dof: &[f64],
    root_pos: V,
    root_quat: Q,
) -> Result<[Pose; LINK_N]> {
    let local = fk.local_poses(dof)?;
    let mut out = [Pose::default(); LINK_N];
    for (i, p) in local.iter().enumerate() {
        let r = quat_rotate(root_quat, p.pos);
        out[i] = Pose {
            pos: [root_pos[0] + r[0], root_pos[1] + r[1], root_pos[2] + r[2]],
            quat: quat_mul(root_quat, p.quat),
        };
    }
    Ok(out)
}

struct Loaded {
    model: OnnxModel,
    meta: Metadata,
    /// ONNX joint k -> robot joint index
    p2r: Vec<usize>,
    kv: KvState,
    kv_shape: [usize; 6],
    rollover: RopeRollover,
}

struct LinkStandRamp {
    from: Option<Vec<f32>>,
    tick: u32,
}

/// `kind: holomotion_link` controller (HoloMotion v2.0 link policy).
pub struct HoloMotionLinkController {
    name: String,
    robot: RobotSpec,
    model_path: PathBuf,
    sha: Option<String>,
    require_pinned: bool,
    providers: Providers,
    intra_threads: usize,
    allow_cpu_fallback: bool,
    control_hz: f64,
    fps: f64,
    rope_margin: i64,
    rope_theta: f64,
    rope_override: Option<i64>,
    telemetry_obs: bool,
    compatible: Vec<String>,
    fk: LinkKinematics,
    loaded: Option<Loaded>,
    // robot-order command configuration (placeholder = robot stand until loaded)
    default_r: Vec<f64>,
    kp_r: Vec<f64>,
    kd_r: Vec<f64>,
    // reference buffers
    qpos: Vec<f32>,
    last_current: Vec<f32>,
    reference_identity: hd_core::ReferenceIdentity,
    have_current: bool,
    observed_valid: bool,
    frozen: bool,
    stand: Option<LinkStandRamp>,
    walk: Option<StandWalk>,
    walk_state: WalkState,
    velocity_command: [f64; 3],
    stand_blend_rows: f32,
    stand_rows_per_tick: f32,
    stepped: bool,
    need_align: bool,
    align: Option<[f32; 4]>,
    stand_height: f32,
    // per-tick buffers
    obs: Vec<f32>,
    action: Vec<f32>,
    last_action: Vec<f32>,
    q_target: Vec<f64>,
    last_q: Vec<f64>,
    last_step_idx: i64,
    inference_s: f64,
    step_s: f64,
}


impl HoloMotionLinkController {
    pub fn new(robot: &RobotSpec, raw: &Value) -> Result<Self> {
        let name = common_init(robot, raw, "holomotion_link")?;
        let cfg = expand_env(raw);
        let model = cfg
            .at("model")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("{name}: `model` is required"))?;
        let providers = match cfg.at("providers") {
            Some(Value::String(s)) => Providers::parse(s)?,
            None | Some(Value::Null) => Providers::Cpu,
            Some(other) => bail!("{name}: providers must be cpu | cuda | tensorrt, got {other:?}"),
        };
        let fps = cfg.f64_or("reference_fps", 50.0);
        if !(fps.is_finite() && fps > 0.0) {
            bail!("{name}: reference_fps must be > 0");
        }
        if robot.num_joints() != NJ {
            bail!(
                "{name}: HoloMotion v2.0 drives {NJ} joints, robot '{}' has {}",
                robot.name,
                robot.num_joints()
            );
        }
        let control_hz = cfg.f64_or("control_hz", 50.0);
        let stand_height = cfg.f64_or("stand_height", 0.79);
        let stand_blend_s = cfg.f64_or("stand_blend_s", 1.0);
        if !(stand_height.is_finite() && stand_height > 0.0
            && control_hz.is_finite() && control_hz > 0.0
            && stand_blend_s.is_finite() && stand_blend_s > 0.0)
        {
            bail!("{name}: stand_height, control_hz and stand_blend_s must be finite and > 0");
        }
        let fk = LinkKinematics::load()?;
        fk.validate_robot(robot)?;
        let n = robot.num_joints();
        Ok(Self {
            name,
            model_path: resolve_path(model),
            sha: cfg
                .at("sha256")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(String::from),
            require_pinned: cfg.bool_or("require_pinned_sha256", false),
            providers,
            intra_threads: cfg.i64_or("intra_op_threads", 1).max(1) as usize,
            allow_cpu_fallback: cfg.bool_or("allow_cpu_fallback", false),
            control_hz,
            fps,
            rope_margin: cfg.i64_or("rope_reset_margin", 64),
            rope_theta: cfg.f64_or("rope_theta", 10000.0),
            rope_override: cfg
                .at("rope_max_seq_len")
                .and_then(as_f64)
                .map(|v| v as i64),
            telemetry_obs: cfg.bool_or("telemetry_obs", false),
            compatible: compatible_robots(&cfg),
            fk,
            loaded: None,
            default_r: robot.stand_q.clone(),
            kp_r: robot.stand_kp.clone(),
            kd_r: robot.stand_kd.clone(),
            qpos: vec![0.0; WINDOW_FRAMES * QPOS_DIM],
            last_current: vec![0.0; QPOS_DIM],
            reference_identity: hd_core::ReferenceIdentity::default(),
            have_current: false,
            observed_valid: false,
            frozen: false,
            stand: None,
            walk: crate::gait::from_config(cfg.at("stand_walk"), &robot.joint_names)?,
            walk_state: WalkState::default(),
            velocity_command: [0.; 3],
            stand_blend_rows: (stand_blend_s * fps) as f32,
            stand_rows_per_tick: (fps / control_hz) as f32,
            stepped: false,
            need_align: true,
            align: None,
            stand_height: stand_height as f32,
            obs: vec![0.0; LINK_OBS_DIM],
            action: vec![0.0; NJ],
            last_action: vec![0.0; NJ],
            q_target: vec![0.0; n],
            last_q: vec![0.0; n],
            last_step_idx: 0,
            inference_s: 0.0,
            step_s: 0.0,
            robot: robot.clone(),
        })
    }

    pub fn last_obs(&self) -> &[f32] {
        &self.obs
    }

    pub fn last_action(&self) -> &[f32] {
        &self.last_action
    }

    pub fn kv(&self) -> Option<&KvState> {
        self.loaded.as_ref().map(|l| &l.kv)
    }

    pub fn metadata(&self) -> Option<&Metadata> {
        self.loaded.as_ref().map(|l| &l.meta)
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


    /// Copy the frame's window into `qpos` or freeze (same as v1.4.1).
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
                    bail!("{}: no reference window received (refusing to invent one)", self.name);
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
            let ramped = self.stand.as_ref().is_some_and(|ramp| ramp.from.is_none()
                || ramp.tick as f32 * self.stand_rows_per_tick >= self.stand_blend_rows);
            let target = match frame.velocity {
                Some(velocity) if ramped => walk.target(velocity),
                _ => [0.; 3],
            };
            walk.advance(&mut self.walk_state, target, (1. / self.control_hz) as f32);
            StandWalk::recenter(&mut self.walk_state);
            if ramped && !self.need_align {
                if let Some(alignment) = self.align {
                    let measured = hd_core::math::yaw_from_quat(robot_quat.map(f64::from));
                    let offset = hd_core::math::yaw_from_quat(alignment.map(f64::from));
                    walk.leash(&mut self.walk_state, (measured - offset) as f32);
                }
            }
            let dt = (1. / self.fps) as f32;
            let mut predicted = self.walk_state;
            for index in (0..CURRENT_INDEX).rev() {
                walk.integrate(&mut predicted, -dt);
                walk.row(&predicted, &self.default_r, self.stand_height,
                    &mut self.qpos[index * QPOS_DIM..(index + 1) * QPOS_DIM]);
            }
            let mut predicted = self.walk_state;
            for index in CURRENT_INDEX..WINDOW_FRAMES {
                if index > CURRENT_INDEX { walk.advance(&mut predicted, target, dt); }
                walk.row(&predicted, &self.default_r, self.stand_height,
                    &mut self.qpos[index * QPOS_DIM..(index + 1) * QPOS_DIM]);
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
                        + row_index as f32 - CURRENT_INDEX as f32;
                    let blend = smoothstep(elapsed_rows / self.stand_blend_rows);
                    for component in 0..3 {
                        row[component] = from[component]
                            + (row[component] - from[component]) * blend;
                    }
                    let orientation = nlerp(
                        [from[3], from[4], from[5], from[6]],
                        [row[3], row[4], row[5], row[6]],
                        blend,
                    );
                    row[3..ROOT_DIM].copy_from_slice(&orientation);
                    for joint_index in ROOT_DIM..QPOS_DIM {
                        row[joint_index] = from[joint_index]
                            + (row[joint_index] - from[joint_index]) * blend;
                    }
                }
            }
            ramp.tick = ramp.tick.saturating_add(1);
        }
        self.frozen = false;
    }



    #[cfg(test)]
    fn fill_stand(&mut self) {
        self.fill_stand_with_velocity([1., 0., 0., 0.], &CommandFrame::default());
    }

    fn capture_alignment(&mut self, robot_quat: [f32; 4]) -> Result<()> {
        if self.need_align {
            let row = &self.qpos[CURRENT_INDEX * QPOS_DIM..];
            let alignment = yaw_alignment([row[3], row[4], row[5], row[6]], robot_quat)
                .filter(|rotation| rotation.iter().all(|value| value.is_finite()))
                .ok_or_else(|| {
                    anyhow!("{}: invalid orientation for motion-entry yaw alignment", self.name)
                })?;
            self.align = Some(alignment);
            self.need_align = false;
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
        if self.loaded.is_none() {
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
        let mut l = self.loaded.take().expect("loaded");
        let r = (|| -> Result<()> {
            let inp = LinkObsInputs {
                qpos: &self.qpos,
                p2r: &l.p2r,
                default: &l.meta.default_joint_pos,
                robot_quat,
                yaw_alignment: self.align,
                robot_gyro,
                dof_pos_abs: &state.q,
                dof_vel_robot: &state.dq,
                last_action: &self.last_action,
            };
            build_link_observation(&inp, &self.fk, &mut self.obs)?;
            l.rollover.before_step(&mut l.kv)?;
            let step = [l.kv.step_idx];
            let obs_shape = [1usize, LINK_OBS_DIM];
            let one = [1usize];
            let ti = Instant::now();
            {
                let KvState { past, present, .. } = &mut l.kv;
                l.model.run_into(
                    [
                        TensorIn::f32(&obs_shape, &self.obs),
                        TensorIn::f32(&l.kv_shape, past),
                        TensorIn::i64(&one, &step),
                    ],
                    &mut [(0, &mut self.action[..]), (1, &mut present[..])],
                )?;
            }
            self.inference_s = ti.elapsed().as_secs_f64();
            self.last_step_idx = l.kv.step_idx;
            l.kv.after_step();
            if !self.action.iter().all(|v| v.is_finite()) {
                bail!("{}: non-finite action", self.name);
            }
            self.last_action.copy_from_slice(&self.action);
            for (k, &i) in l.p2r.iter().enumerate() {
                let tq = self.action[k] * l.meta.action_scale[k] + l.meta.default_joint_pos[k];
                self.q_target[i] = tq as f64;
            }
            Ok(())
        })();
        self.loaded = Some(l);
        r?;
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


/// Inputs of [`build_link_observation`].
pub struct LinkObsInputs<'a> {
    /// 13 x 36 qpos rows `[root_pos, root_quat_wxyz, dof (robot order)]`
    pub qpos: &'a [f32],
    /// ONNX dof k -> robot joint index
    pub p2r: &'a [usize],
    /// `default_joint_pos` metadata, ONNX order
    pub default: &'a [f32],
    /// measured pelvis IMU orientation wxyz
    pub robot_quat: [f32; 4],
    pub yaw_alignment: Option<[f32; 4]>,
    /// pelvis angular velocity, body frame
    pub robot_gyro: [f32; 3],
    /// absolute joint positions, robot order
    pub dof_pos_abs: &'a [f64],
    /// joint velocities, robot order
    pub dof_vel_robot: &'a [f64],
    /// previous raw action, ONNX order
    pub last_action: &'a [f32],
}

#[inline]
fn projected_gravity(q: [f32; 4]) -> [f32; 3] {
    [
        2.0 * (-q[3] * q[1] + q[0] * q[2]),
        -2.0 * (q[3] * q[2] + q[0] * q[1]),
        1.0 - 2.0 * (q[0] * q[0] + q[3] * q[3]),
    ]
}

/// Canonical v2.0 link actor observation (1378 values). `out` must hold
/// [`LINK_OBS_DIM`] values.
pub fn build_link_observation(
    inp: &LinkObsInputs,
    fk: &LinkKinematics,
    out: &mut [f32],
) -> Result<()> {
    assert_eq!(out.len(), LINK_OBS_DIM);
    assert_eq!(inp.qpos.len(), WINDOW_FRAMES * QPOS_DIM);
    assert_eq!(inp.default.len(), NJ);
    assert_eq!(inp.dof_pos_abs.len(), NJ);
    assert_eq!(inp.dof_vel_robot.len(), NJ);

    let row = |f: usize| &inp.qpos[f * QPOS_DIM..(f + 1) * QPOS_DIM];
    let robot_quat: Q = [
        inp.robot_quat[0] as f64,
        inp.robot_quat[1] as f64,
        inp.robot_quat[2] as f64,
        inp.robot_quat[3] as f64,
    ];
    let inv_root = quat_conj(robot_quat);
    let alignment = inp
        .yaw_alignment
        .unwrap_or([1.0, 0.0, 0.0, 0.0])
        .map(f64::from);
    let aligned_inverse = quat_mul(inv_root, alignment);

    // current reference pelvis (row CURRENT_INDEX)
    let cur = row(CURRENT_INDEX);
    let ref_root_pos: V = [cur[0] as f64, cur[1] as f64, cur[2] as f64];

    // actual FK, pelvis-local (absolute q, robot order)
    let actual = fk.local_poses(inp.dof_pos_abs)?;

    // ---- current terms
    out[0..3].copy_from_slice(&projected_gravity(inp.robot_quat));
    out[3..6].copy_from_slice(&inp.robot_gyro);
    for k in 0..NJ {
        out[6 + k] = inp.dof_pos_abs[inp.p2r[k]] as f32 - inp.default[k];
        out[35 + k] = inp.dof_vel_robot[inp.p2r[k]] as f32;
    }
    out[64..93].copy_from_slice(inp.last_action);
    out[93] = cur[2];
    out[94..108].fill(1.0);
    out[108..113].fill(1.0);

    // ---- reference link targets (world -> measured pelvis axes)
    let mut target_pos = [[[0.0f64; 3]; LINK_N]; LINK_FUTURE];
    let mut target_quat = [[[1.0f64, 0.0, 0.0, 0.0]; LINK_N]; LINK_FUTURE];
    for f in 0..LINK_FUTURE {
        let r = row(CURRENT_INDEX + 1 + f);
        let dof: Vec<f64> = r[ROOT_DIM..].iter().map(|v| *v as f64).collect();
        let root_pos: V = [r[0] as f64, r[1] as f64, r[2] as f64];
        let root_quat: Q = [r[3] as f64, r[4] as f64, r[5] as f64, r[6] as f64];
        let links = world_link_pose(fk, &dof, root_pos, root_quat)?;
        for l in 0..LINK_N {
            let d = [
                links[l].pos[0] - ref_root_pos[0],
                links[l].pos[1] - ref_root_pos[1],
                links[l].pos[2] - ref_root_pos[2],
            ];
            target_pos[f][l] = quat_rotate(aligned_inverse, d);
            target_quat[f][l] = quat_mul(aligned_inverse, links[l].quat);
        }
    }

    // ---- future terms (term-major, frame-major inside each term)
    let mut o = LINK_CURRENT_DIM;
    for f in 0..LINK_FUTURE {
        for l in 0..LINK_N {
            out[o + f * (LINK_N * 3) + l * 3..o + f * (LINK_N * 3) + l * 3 + 3]
                .copy_from_slice(&target_pos[f][l].map(|v| v as f32));
        }
    }
    o += LINK_FUTURE * LINK_N * 3;
    for f in 0..LINK_FUTURE {
        for l in 0..LINK_N {
            let e = [
                target_pos[f][l][0] - actual[l].pos[0],
                target_pos[f][l][1] - actual[l].pos[1],
                target_pos[f][l][2] - actual[l].pos[2],
            ];
            out[o + f * (LINK_N * 3) + l * 3..o + f * (LINK_N * 3) + l * 3 + 3]
                .copy_from_slice(&e.map(|v| v as f32));
        }
    }
    o += LINK_FUTURE * LINK_N * 3;
    for f in 0..LINK_FUTURE {
        for l in 0..LINK_N {
            let r6 = rot6d_xz(target_quat[f][l]);
            out[o + f * (LINK_N * 6) + l * 6..o + f * (LINK_N * 6) + l * 6 + 6]
                .copy_from_slice(&r6.map(|v| v as f32));
        }
    }
    o += LINK_FUTURE * LINK_N * 6;
    for f in 0..LINK_FUTURE {
        for l in 0..LINK_N {
            let e = quat_mul(target_quat[f][l], quat_conj(actual[l].quat));
            let r6 = rot6d_xz(e);
            out[o + f * (LINK_N * 6) + l * 6..o + f * (LINK_N * 6) + l * 6 + 6]
                .copy_from_slice(&r6.map(|v| v as f32));
        }
    }
    o += LINK_FUTURE * LINK_N * 6;
    for f in 0..LINK_FUTURE {
        out[o + f] = (f + 1) as f32;
    }
    debug_assert_eq!(o + LINK_FUTURE, LINK_OBS_DIM);
    Ok(())
}


impl Controller for HoloMotionLinkController {
    fn info(&self) -> ControllerInfo {
        let mut model_files = BTreeMap::new();
        model_files.insert("policy".into(), self.model_path.display().to_string());
        let mut model_sha256 = BTreeMap::new();
        if let Some(s) = &self.sha {
            model_sha256.insert("policy".into(), s.clone());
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
            kind: "holomotion_link".into(),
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
        let opts = InferOptions {
            providers: self.providers,
            intra_threads: self.intra_threads,
            expected_sha256: self.sha.clone(),
            allow_cpu_fallback: self.allow_cpu_fallback,
            ..Default::default()
        };
        let mut model = OnnxModel::load(&self.model_path, &opts)?;
        let want_in: [(&str, &str); 3] = [
            ("obs", "float32"),
            ("past_key_values", "float32"),
            ("step_idx", "int64"),
        ];
        let ins = model.inputs();
        if ins.len() != 3
            || ins
                .iter()
                .zip(want_in)
                .any(|(s, (n, t))| s.name != n || s.dtype != t)
        {
            bail!(
                "{}: expected inputs [obs f32, past_key_values f32, step_idx i64], model has {:?}",
                self.name,
                ins.iter()
                    .map(|s| (s.name.as_str(), s.dtype.as_str(), s.shape.clone()))
                    .collect::<Vec<_>>()
            );
        }
        if ins[0].shape != [1, LINK_OBS_DIM as i64] {
            bail!(
                "{}: model obs shape {:?}, the v2.0 link layout produces [1, {LINK_OBS_DIM}]",
                self.name,
                ins[0].shape
            );
        }
        if ins[2].shape != [1] {
            bail!(
                "{}: step_idx shape {:?}, expected [1]",
                self.name,
                ins[2].shape
            );
        }
        let kv = &ins[1].shape;
        if kv.len() != 6 || kv.iter().any(|d| *d <= 0) {
            bail!(
                "{}: past_key_values must have a static 6-D shape, got {kv:?}",
                self.name
            );
        }
        let kv_shape: [usize; 6] = std::array::from_fn(|i| kv[i] as usize);
        let outs = model.outputs();
        if outs.len() < 2
            || outs[0].name != "actions"
            || outs[0].dtype != "float32"
            || outs[0].shape != [1, NJ as i64]
            || outs[1].name != "present_key_values"
            || outs[1].shape != *kv
        {
            bail!(
                "{}: expected outputs [actions [1,{NJ}], present_key_values {kv:?}, ...], model has {:?}",
                self.name,
                outs.iter()
                    .map(|s| (s.name.as_str(), s.shape.clone()))
                    .collect::<Vec<_>>()
            );
        }

        let meta = Metadata::parse(&model.metadata()).map_err(|e| anyhow!("{}: {e}", self.name))?;
        let p2r = self.robot.indices(&meta.joint_names)?;
        let mut seen = [false; NJ];
        for &i in &p2r {
            if seen[i] {
                bail!("{}: metadata joint_names repeats a joint", self.name);
            }
            seen[i] = true;
        }
        let rope = match (self.rope_override, meta.rope_max_seq_len) {
            (Some(o), Some(m)) if o != m => {
                bail!(
                    "{}: rope_max_seq_len {o} (config) differs from the model's {m}",
                    self.name
                )
            }
            (Some(o), _) => o,
            (None, Some(m)) => m,
            (None, None) => bail!(
                "{}: model has no rope_max_seq_len metadata; set `rope_max_seq_len` explicitly",
                self.name
            ),
        };
        if rope > 0 && self.rope_margin >= rope {
            bail!(
                "{}: rope_reset_margin must be smaller than rope_max_seq_len",
                self.name
            );
        }
        for (k, &i) in p2r.iter().enumerate() {
            self.default_r[i] = meta.default_joint_pos[k] as f64;
            self.kp_r[i] = meta.kp[k] as f64;
            self.kd_r[i] = meta.kd[k] as f64;
        }
        let kv_len: usize = kv_shape.iter().product();
        let mut kvs = KvState::new(kv_len, rope, self.rope_margin);
        if rope <= 0 || self.rope_margin < 0 {
            bail!("{}: rollover requires positive rope_max_seq_len and nonnegative margin", self.name);
        }
        let rollover = RopeRollover::new(kv_shape, kvs.reset_at(), self.rope_theta)?;
        let zero_obs = vec![0f32; LINK_OBS_DIM];
        let mut act = [0f32; NJ];
        for s in 0..2i64 {
            let step = [s];
            let KvState { past, present, .. } = &mut kvs;
            model.run_into(
                [
                    TensorIn::f32(&[1, LINK_OBS_DIM], &zero_obs),
                    TensorIn::f32(&kv_shape, past),
                    TensorIn::i64(&[1], &step),
                ],
                &mut [(0, &mut act[..]), (1, &mut present[..])],
            )?;
        }
        if !act.iter().all(|v| v.is_finite()) {
            bail!("{}: warm-up produced a non-finite action", self.name);
        }
        kvs.reset();
        kvs.present.fill(0.0);
        self.loaded = Some(Loaded {
            model,
            meta,
            p2r,
            kv: kvs,
            kv_shape,
            rollover,
        });
        self.last_action.fill(0.0);
        Ok(())
    }

    fn observe_command(&mut self, frame: &CommandFrame) {
        self.velocity_command = frame.velocity.unwrap_or([0.; 3]);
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
        if self.loaded.is_none() {
            return Err("controller not loaded".into());
        }
        if let Some(ramp) = &self.stand {
            if self.walk.is_some() {
                let ramped = ramp.from.is_none()
                    || ramp.tick as f32 * self.stand_rows_per_tick >= self.stand_blend_rows;
                let stopped = [self.walk_state.vx, self.walk_state.vy, self.walk_state.wz]
                    .iter().all(|value| value.abs() < 1e-4);
                let neutral = self.velocity_command.iter().all(|value| value.is_finite() && value.abs() < 1e-4);
                if !ramped || !stopped || !neutral {
                    return Err("center the sticks and wait for stand/walk to settle before tracking".into());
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
        let Some(l) = self.loaded.as_mut() else {
            bail!("{}: controller not loaded", self.name);
        };
        l.kv.reset();
        self.last_action.fill(0.0);
        self.action.fill(0.0);
        self.frozen = false;
        self.last_step_idx = 0;
        self.stand = None;
        self.walk_state = WalkState::default();
        self.velocity_command = [0.; 3];
        self.stepped = false;
        self.need_align = true;
        self.align = None;
        Ok(())
    }

    fn stand_ready(&mut self, _state: &RobotState) -> std::result::Result<(), String> {
        self.loaded
            .as_ref()
            .map(|_| ())
            .ok_or_else(|| "controller not loaded".into())
    }

    fn set_stand(&mut self, on: bool) {
        if on && self.stand.is_none() {
            let from = self.stepped.then(|| {
                let current = &self.qpos[CURRENT_INDEX * QPOS_DIM..(CURRENT_INDEX + 1) * QPOS_DIM];
                let orientation = quat_normalize([
                    current[3] as f64, current[4] as f64, current[5] as f64, current[6] as f64,
                ]);
                let tilt = tilt_only(orientation.map(|value| value as f32));
                let rotation = quat_mul(tilt.map(f64::from), quat_conj(orientation));
                let mut window = self.qpos.clone();
                for row in window.chunks_exact_mut(QPOS_DIM) {
                    let offset = quat_rotate(rotation, [
                        (row[0] - current[0]) as f64,
                        (row[1] - current[1]) as f64,
                        0.0,
                    ]);
                    row[0] = offset[0] as f32;
                    row[1] = offset[1] as f32;
                    let orientation = quat_mul(rotation, quat_normalize([
                        row[3] as f64, row[4] as f64, row[5] as f64, row[6] as f64,
                    ])).map(|value| value as f32);
                    row[3..ROOT_DIM].copy_from_slice(&orientation);
                }
                window
            });
            self.stand = Some(LinkStandRamp { from, tick: 0 });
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
            Telemetry::Vec(self.last_action.iter().map(|&x| x as f64).collect()),
        );
        t.insert("step_idx".into(), Telemetry::I64(self.last_step_idx));
        t.insert("reference_stale".into(), Telemetry::I64(self.frozen as i64));
        t.insert("stand".into(), Telemetry::I64(self.stand.is_some() as i64));
        if self.stand.is_some() && self.walk.is_some() {
            t.insert("stand_walk".into(), Telemetry::Vec(vec![self.walk_state.vx as f64, self.walk_state.vy as f64, self.walk_state.wz as f64]));
        }
        t.insert(
            "rope_resets".into(),
            Telemetry::I64(self.kv().map_or(0, |k| k.resets as i64)),
        );
        t.insert("inference_s".into(), Telemetry::F64(self.inference_s));
        t.insert("gpu_provider_active".into(), Telemetry::I64(self.loaded.as_ref().is_some_and(|l| l.model.providers().iter().any(|p| p != "CPUExecutionProvider")) as i64));
        t.insert("rope_rollovers".into(), Telemetry::I64(self.loaded.as_ref().map_or(0, |l| l.rollover.count as i64)));
        t.insert("rope_position_shift".into(), Telemetry::I64(self.loaded.as_ref().map_or(0, |l| l.rollover.last_shift)));
        t.insert("rope_rollover_s".into(), Telemetry::F64(self.loaded.as_ref().map_or(0.0, |l| l.rollover.last_seconds)));
        t.insert("step_total_s".into(), Telemetry::F64(self.step_s));
        if self.telemetry_obs {
            t.insert(
                "obs".into(),
                Telemetry::Vec(self.obs.iter().map(|&x| x as f64).collect()),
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

    fn fk_case(index: usize) -> (Vec<f64>, Vec<[f64; 3]>, Vec<[f64; 4]>) {
        let v: serde_json::Value =
            serde_json::from_str(include_str!("../../hd-adapters/src/holomotion_link_fk.json"))
                .unwrap();
        let case = &v["fk"][index];
        let q: Vec<f64> = case["q"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let expected = case["expected"].as_array().unwrap();
        let pos: Vec<[f64; 3]> = expected
            .iter()
            .map(|e| {
                let p = e["pos"].as_array().unwrap();
                [p[0].as_f64().unwrap(), p[1].as_f64().unwrap(), p[2].as_f64().unwrap()]
            })
            .collect();
        let quat: Vec<[f64; 4]> = expected
            .iter()
            .map(|e| {
                let p = e["quat"].as_array().unwrap();
                [
                    p[0].as_f64().unwrap(),
                    p[1].as_f64().unwrap(),
                    p[2].as_f64().unwrap(),
                    p[3].as_f64().unwrap(),
                ]
            })
            .collect();
        (q, pos, quat)
    }

    fn default_q() -> Vec<f64> {
        fk_case(1).0
    }

    fn near(a: f32, b: f64) -> bool {
        ((a as f64) - b).abs() < 1e-4
    }

    fn test_controller() -> HoloMotionLinkController {
        test_controller_with_config("")
    }

    fn test_controller_with_config(settings: &str) -> HoloMotionLinkController {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let robot = RobotSpec::load(root.join("configs/robots/unitree_g1.yaml").to_str().unwrap()).unwrap();
        let config: Value = serde_yaml::from_str(&format!(
            "kind: holomotion_link\nname: test\nmodel: unused.onnx\n{settings}"
        )).unwrap();
        HoloMotionLinkController::new(&robot, &config).unwrap()
    }

    #[test]
    fn direct_walk_uses_link_windows_and_stops_on_missing_velocity() {
        let mut controller = test_controller_with_config(
            "stand_walk: {library: assets/gaits/holomotion_stand_walk.yaml, max_vx: 0.25, max_vy: 0.15, max_wz: 0.3}"
        );
        controller.set_stand(true);
        let moving = CommandFrame { velocity: Some([0.2, 0.1, 0.2]), ..Default::default() };
        for _ in 0..150 {
            controller.fill_stand_with_velocity([1., 0., 0., 0.], &moving);
        }
        assert!(controller.walk_state.vx > 0.19);
        assert!(controller.walk_state.vy > 0.09);
        assert!(controller.qpos.iter().all(|value| value.is_finite()));
        let current = CURRENT_INDEX * QPOS_DIM;
        assert!(controller.qpos[current + ROOT_DIM..current + QPOS_DIM].iter()
            .zip(&controller.default_r).any(|(value, default)| (value - *default as f32).abs() > 0.02));
        for _ in 0..150 { controller.fill_stand(); }
        assert_eq!(controller.walk_state.vx, 0.);
        assert_eq!(controller.walk_state.vy, 0.);
        assert_eq!(controller.walk_state.wz, 0.);
        for row in controller.qpos.chunks_exact(QPOS_DIM) {
            assert!(row[ROOT_DIM..].iter().zip(&controller.default_r)
                .all(|(value, default)| (value - *default as f32).abs() < 1e-6));
        }
    }

    #[test]
    fn direct_walk_waits_for_transition_and_limits_heading_lead() {
        let mut controller = test_controller_with_config(
            "stand_blend_s: 0.2\nstand_walk: {library: assets/gaits/holomotion_stand_walk.yaml, yaw_lead: 0.3}"
        );
        controller.qpos = static_window(&controller.default_r);
        controller.stepped = true;
        controller.set_stand(true);
        let moving = CommandFrame { velocity: Some([0.2, 0., 1.]), ..Default::default() };
        for _ in 0..10 {
            controller.fill_stand_with_velocity([1., 0., 0., 0.], &moving);
            assert_eq!(controller.walk_state, WalkState::default());
        }
        controller.capture_alignment([1., 0., 0., 0.]).unwrap();
        for _ in 0..200 { controller.fill_stand_with_velocity([1., 0., 0., 0.], &moving); }
        assert!(controller.walk_state.vx > 0.);
        assert!((controller.walk_state.psi - 0.3).abs() < 1e-4);
        controller.set_stand(false);
        controller.set_stand(true);
        assert_eq!(controller.walk_state, WalkState::default());
    }

    #[test]
    fn providers_never_silently_default_for_invalid_config_types() {
        let robot = test_controller().robot;
        for value in ["[CUDAExecutionProvider, CPUExecutionProvider]", "[]", "{}", "true", "42"] {
            let config: Value = serde_yaml::from_str(&format!(
                "kind: holomotion_link\nmodel: unused.onnx\nproviders: {value}"
            )).unwrap();
            assert!(HoloMotionLinkController::new(&robot, &config).is_err(), "{value}");
        }
        for (alias, expected) in [("cpu", Providers::Cpu), ("cuda", Providers::Cuda), ("tensorrt", Providers::TensorRt)] {
            let controller = test_controller_with_config(&format!("providers: {alias}"));
            assert_eq!(controller.providers, expected);
        }
    }

    #[test]
    fn stand_from_hold_uses_default_reference_without_a_live_step() {
        let mut controller = test_controller();
        controller.qpos.fill(0.4);
        controller.have_current = true;
        controller.set_stand(true);
        controller.fill_stand();
        assert!(controller.stand.as_ref().unwrap().from.is_none());
        assert_eq!(controller.qpos, static_window(&controller.default_r));
        assert!(!controller.frozen);
    }

    #[test]
    fn stand_from_active_blends_height_tilt_and_joints_in_reference_time() {
        let mut controller = test_controller_with_config(
            "stand_blend_s: 0.4\ncontrol_hz: 25\nreference_fps: 50"
        );
        controller.qpos = static_window(&controller.default_r);
        let current = CURRENT_INDEX * QPOS_DIM;
        let yaw_half = 0.4_f64;
        let pitch_half = 0.1_f64;
        let orientation = quat_mul(
            [yaw_half.cos(), 0.0, 0.0, yaw_half.sin()],
            [pitch_half.cos(), 0.0, pitch_half.sin(), 0.0],
        );
        for row in controller.qpos.chunks_exact_mut(QPOS_DIM) {
            row[2] = 0.7;
            row[3..ROOT_DIM].copy_from_slice(&orientation.map(|value| -value as f32));
            for joint_index in 0..NJ {
                row[ROOT_DIM + joint_index] += 0.3;
            }
        }
        controller.stepped = true;
        controller.set_stand(true);
        controller.fill_stand();
        assert!((controller.qpos[current + 2] - 0.7).abs() < 1e-6);
        assert!((controller.qpos[current + 3] - pitch_half.cos() as f32).abs() < 1e-6);
        assert!((controller.qpos[current + 5] - pitch_half.sin() as f32).abs() < 1e-6);
        assert!(controller.qpos[current + 6].abs() < 1e-6);
        for joint_index in 0..NJ {
            assert!((controller.qpos[current + ROOT_DIM + joint_index]
                - controller.default_r[joint_index] as f32 - 0.3).abs() < 1e-6);
        }
        let future_height = controller.qpos[(CURRENT_INDEX + 2) * QPOS_DIM + 2];
        assert!(future_height > 0.7 && future_height < controller.stand_height);
        controller.capture_alignment([1.0, 0.0, 0.0, 0.0]).unwrap();
        controller.set_stand(true);
        assert_eq!(controller.stand.as_ref().unwrap().tick, 1);
        assert!(!controller.need_align);
        let mut previous_height = controller.qpos[current + 2];
        let mut previous_pitch = controller.qpos[current + 5];
        let mut previous_joint = controller.qpos[current + ROOT_DIM];
        for tick in 1..=10 {
            controller.fill_stand();
            let height = controller.qpos[current + 2];
            let pitch = controller.qpos[current + 5];
            let joint = controller.qpos[current + ROOT_DIM];
            assert!(height >= previous_height && height <= controller.stand_height);
            assert!(pitch <= previous_pitch && pitch >= 0.0);
            assert!(joint <= previous_joint && joint >= controller.default_r[0] as f32);
            let quaternion = &controller.qpos[current + 3..current + ROOT_DIM];
            assert!((quaternion.iter().map(|value| value * value).sum::<f32>() - 1.0).abs() < 1e-6);
            if tick == 1 {
                assert!((height - future_height).abs() < 1e-6);
            }
            previous_height = height;
            previous_pitch = pitch;
            previous_joint = joint;
        }
        assert!((previous_height - controller.stand_height).abs() < 1e-6);
        assert!(previous_pitch.abs() < 1e-6);
        assert!((previous_joint - controller.default_r[0] as f32).abs() < 1e-6);
    }

    #[test]
    fn stand_entry_preserves_future_motion_and_rotates_about_current_root() {
        let mut controller = test_controller_with_config("stand_blend_s: 1000");
        controller.qpos = static_window(&controller.default_r);
        for (row_index, row) in controller.qpos.chunks_exact_mut(QPOS_DIM).enumerate() {
            let offset = row_index as f64 - CURRENT_INDEX as f64;
            row[0] = (2.0 + 0.03 * offset) as f32;
            row[1] = (-1.0 + 0.02 * offset) as f32;
            row[2] = (0.7 + 0.002 * offset) as f32;
            let half_yaw = 0.4 + 0.01 * offset;
            row[3..ROOT_DIM].copy_from_slice(&[
                half_yaw.cos() as f32, 0.0, 0.0, half_yaw.sin() as f32,
            ]);
            row[ROOT_DIM + 15] += (0.3 + 0.04 * offset) as f32;
        }
        let current = &controller.qpos[CURRENT_INDEX * QPOS_DIM..];
        let alignment = yaw_alignment(
            [current[3], current[4], current[5], current[6]],
            [1.0, 0.0, 0.0, 0.0],
        );
        let default = controller.default_r.clone();
        let default_f32: Vec<f32> = default.iter().map(|value| *value as f32).collect();
        let policy_to_robot: Vec<usize> = (0..NJ).collect();
        let mut inputs = static_inputs(&controller.qpos, &default, &default_f32, &policy_to_robot);
        inputs.yaw_alignment = alignment;
        let mut before = vec![0.0; LINK_OBS_DIM];
        build_link_observation(&inputs, &controller.fk, &mut before).unwrap();
        controller.stepped = true;
        controller.set_stand(true);
        controller.fill_stand();
        controller.capture_alignment([1.0, 0.0, 0.0, 0.0]).unwrap();
        let mut inputs = static_inputs(&controller.qpos, &default, &default_f32, &policy_to_robot);
        inputs.yaw_alignment = controller.align;
        let mut after = vec![0.0; LINK_OBS_DIM];
        build_link_observation(&inputs, &controller.fk, &mut after).unwrap();
        let max_difference = before.iter().zip(after.iter())
            .map(|(previous, next)| (previous - next).abs()).fold(0.0_f32, f32::max);
        assert!(max_difference < 2e-6, "entry changed future targets by {max_difference}");
    }

    #[test]
    fn interrupted_stand_freezes_at_the_last_blended_pose() {
        let mut controller = test_controller();
        controller.qpos = static_window(&controller.default_r);
        controller.qpos[CURRENT_INDEX * QPOS_DIM + 2] = 0.7;
        controller.qpos[CURRENT_INDEX * QPOS_DIM + ROOT_DIM] += 0.3;
        controller.stepped = true;
        controller.set_stand(true);
        for _ in 0..10 {
            controller.fill_stand();
        }
        let last_pose = controller.qpos[CURRENT_INDEX * QPOS_DIM..(CURRENT_INDEX + 1) * QPOS_DIM].to_vec();
        assert!(last_pose[2] > 0.7 && last_pose[2] < controller.stand_height);
        controller.set_stand(false);
        assert!(controller.stand.is_none() && controller.need_align);
        controller.update_reference(&CommandFrame::default()).unwrap();
        assert!(controller.frozen && controller.have_current);
        for row in controller.qpos.chunks_exact(QPOS_DIM) {
            assert_eq!(row, last_pose);
        }
    }

    #[test]
    fn invalid_stand_blend_duration_is_rejected() {
        let robot = test_controller().robot;
        for duration in ["-1", "0", ".nan", ".inf", "-.inf"] {
            let config: Value = serde_yaml::from_str(&format!(
                "kind: holomotion_link\nmodel: unused.onnx\nstand_blend_s: {duration}"
            )).unwrap();
            assert!(HoloMotionLinkController::new(&robot, &config).is_err(), "{duration}");
        }
    }

    #[test]
    fn alignment_is_latched_until_stand_transition() {
        let mut controller = test_controller();
        controller.fill_stand();
        let first = [0.9238795, 0.0, 0.0, 0.3826834];
        controller.capture_alignment(first).unwrap();
        let captured = controller.align.unwrap();
        controller.capture_alignment([1.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(controller.align, Some(captured));
        controller.set_stand(true);
        assert!(controller.need_align);
        controller.fill_stand();
        controller.capture_alignment([1.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(controller.align, Some([1.0, 0.0, 0.0, 0.0]));
        controller.set_stand(true);
        assert!(!controller.need_align);
        controller.set_stand(false);
        assert!(controller.need_align && controller.have_current);
        controller.update_reference(&CommandFrame::default()).unwrap();
        assert!(controller.frozen);
        assert_eq!(controller.qpos[2], controller.stand_height);
    }

    #[test]
    fn invalid_motion_entry_orientation_is_rejected() {
        let mut controller = test_controller();
        controller.fill_stand();
        assert!(controller.capture_alignment([0.0; 4]).is_err());
        assert!(controller.need_align);
        assert!(controller.capture_alignment([f32::NAN; 4]).is_err());
        assert!(controller.need_align);
    }

    fn static_inputs<'a>(
        qpos: &'a [f32],
        default: &'a [f64],
        default_f32: &'a [f32],
        p2r: &'a [usize],
    ) -> LinkObsInputs<'a> {
        LinkObsInputs {
            qpos,
            p2r,
            default: default_f32,
            robot_quat: [1.0, 0.0, 0.0, 0.0],
            yaw_alignment: None,
            robot_gyro: [0.0; 3],
            dof_pos_abs: default,
            dof_vel_robot: &[0.0; NJ],
            last_action: &[0.0; NJ],
        }
    }

    fn static_window(default: &[f64]) -> Vec<f32> {
        let mut qpos = vec![0.0f32; WINDOW_FRAMES * QPOS_DIM];
        for k in 0..WINDOW_FRAMES {
            let row = &mut qpos[k * QPOS_DIM..(k + 1) * QPOS_DIM];
            row[..ROOT_DIM].copy_from_slice(&[0.0, 0.0, 0.79, 1.0, 0.0, 0.0, 0.0]);
            for d in 0..NJ {
                row[ROOT_DIM + d] = default[d] as f32;
            }
        }
        qpos
    }

    #[test]
    fn static_default_pose_observation() {
        let fk = LinkKinematics::load().unwrap();
        let default = default_q();
        assert_eq!(default.len(), NJ);
        let qpos = static_window(&default);
        let default_f32: Vec<f32> = default.iter().map(|v| *v as f32).collect();
        let p2r: Vec<usize> = (0..NJ).collect();
        let inp = static_inputs(&qpos, &default, &default_f32, &p2r);
        let mut obs = vec![0.0f32; LINK_OBS_DIM];
        build_link_observation(&inp, &fk, &mut obs).unwrap();
        assert_eq!(obs.len(), LINK_OBS_DIM);
        let pe = LINK_CURRENT_DIM + LINK_FUTURE * LINK_N * 3;
        let re = pe + LINK_FUTURE * LINK_N * 3 + LINK_FUTURE * LINK_N * 6;
        let to = re + LINK_FUTURE * LINK_N * 6;
        // projected_gravity(identity) = [0,0,-1]
        assert!(obs[0].abs() < 1e-6, "pg[0]={}", obs[0]);
        assert!(obs[1].abs() < 1e-6, "pg[1]={}", obs[1]);
        assert!((obs[2] + 1.0).abs() < 1e-6, "pg[2]={}", obs[2]);
        for k in 0..NJ {
            assert!(obs[6 + k].abs() < 1e-5, "dof_pos[{k}]={}", obs[6 + k]);
            assert!(obs[35 + k].abs() < 1e-6, "dof_vel[{k}]={}", obs[35 + k]);
        }
        assert!((obs[93] - 0.79).abs() < 1e-6, "height={}", obs[93]);
        assert!(obs[94..108].iter().all(|v| (v - 1.0).abs() < 1e-6));
        assert!(obs[108..113].iter().all(|v| (v - 1.0).abs() < 1e-6));
        for f in 0..LINK_FUTURE {
            assert!((obs[to + f] - (f + 1) as f32).abs() < 1e-6);
        }
        for idx in pe..pe + LINK_FUTURE * LINK_N * 3 {
            assert!(obs[idx].abs() < 1e-4, "pos_err[{idx}]={}", obs[idx]);
        }
        for f in 0..LINK_FUTURE {
            for l in 0..LINK_N {
                let base = re + f * (LINK_N * 6) + l * 6;
                let e = &obs[base..base + 6];
                let want = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0];
                for (i, (a, b)) in e.iter().zip(want).enumerate() {
                    assert!((a - b).abs() < 1e-4, "rot_err f{f} l{l}[{i}]={a}");
                }
            }
        }
    }

    #[test]
    fn target_matches_fk_default_pose() {
        let fk = LinkKinematics::load().unwrap();
        let (default, pos, quat) = fk_case(1);
        let qpos = static_window(&default);
        let default_f32: Vec<f32> = default.iter().map(|v| *v as f32).collect();
        let p2r: Vec<usize> = (0..NJ).collect();
        let inp = static_inputs(&qpos, &default, &default_f32, &p2r);
        let mut obs = vec![0.0f32; LINK_OBS_DIM];
        build_link_observation(&inp, &fk, &mut obs).unwrap();
        let tp = LINK_CURRENT_DIM;
        let tr = tp + LINK_FUTURE * LINK_N * 3 + LINK_FUTURE * LINK_N * 3;
        // target_pos[f=0][l] == expected[l].pos (root offset cancels)
        for l in 0..LINK_N {
            for c in 0..3 {
                assert!(near(obs[tp + l * 3 + c], pos[l][c]), "target_pos l{l} c{c}");
            }
        }
        // target_rot6d[f=0][l] == rot6d_xz(expected[l].quat)
        for l in 0..LINK_N {
            let r6 = rot6d_xz(quat[l]);
            for c in 0..6 {
                assert!(near(obs[tr + l * 6 + c], r6[c]), "target_rot6d l{l} c{c}");
            }
        }
    }

    #[test]
    fn golden_observation_parity() {
        let fk = LinkKinematics::load().unwrap();
        let golden: serde_json::Value =
            serde_json::from_str(include_str!("holomotion_link_golden.json")).unwrap();
        for sc in golden["scenarios"].as_array().unwrap() {
            let name = sc["name"].as_str().unwrap();
            let default: Vec<f64> = sc["default_q"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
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
            let rq: Vec<f32> = sc["robot_quat"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let gyro: Vec<f32> = sc["robot_gyro"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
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
            let want: Vec<f32> = sc["obs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(want.len(), LINK_OBS_DIM);

            let default_f32: Vec<f32> = default.iter().map(|v| *v as f32).collect();
            let p2r: Vec<usize> = sc["p2r"].as_array().unwrap().iter()
                .map(|v| v.as_u64().unwrap() as usize).collect();
            let align: [f32; 4] = std::array::from_fn(|index| sc["yaw_alignment"][index].as_f64().unwrap() as f32);
            let inp = LinkObsInputs {
                qpos: &qpos,
                p2r: &p2r,
                default: &default_f32,
                robot_quat: [rq[0], rq[1], rq[2], rq[3]],
                yaw_alignment: Some(align),
                robot_gyro: [gyro[0], gyro[1], gyro[2]],
                dof_pos_abs: &actual,
                dof_vel_robot: &vel,
                last_action: &last,
            };
            let mut obs = vec![0.0f32; LINK_OBS_DIM];
            build_link_observation(&inp, &fk, &mut obs).unwrap();
            for (i, (a, b)) in obs.iter().zip(&want).enumerate() {
                assert!((a - b).abs() < 1e-5, "{name}: obs[{i}] = {a}, want {b}");
            }
        }
    }
}

