//! HoloMotion v1.4.1 motion-tracking policy (`kind: holomotion_motion`).
//!
//! Port of the v1.4.1 deployed motion path: the canonical actor observation kernel
//! (`holomotion/src/motion_tracking/actor_observation.py`,
//! `_motion_actor_observation_kernel` + `reference_observation.py`
//! `derive_reference_kinematics_*`) and the KV-cache invocation of
//! `deployment/unitree_g1_ros2_29dof/.../policy_runtime.py`. See
//! `docs/controller/holomotion_v141.md` for the contract and the differences to HoloMotion.
//!
//! Per 50 Hz tick:
//!
//! ```text
//! window  <- CommandFrame.joint_reference (13 x N) + root_reference (13 x 7)  [past, cur, fut1..10, tail]
//!            (missing / flagged stale: all 13 rows = last current qpos -> "freeze")
//! obs[604] = 134 current terms + 10 x 47 future terms (term-major)            # float32, like the kernel
//! RoPE: step_idx >= rope_max_seq_len - margin -> KV = 0, step_idx = 0
//! actions, present_kv = onnx(obs, past_kv, step_idx);  past_kv <- present_kv;  step_idx += 1
//! q_target[robot] = (actions * action_scale + default_joint_pos)[onnx -> robot]
//! ```
//!
//! Joint names / defaults / gains / action scale / RoPE length come from the ONNX
//! `metadata_props` (authoritative, as in HoloMotion). `load()` validates the model's
//! I/O layout and metadata and refuses anything unexpected.
//!
//! # Activation
//!
//! `observe_command` sees every arbitrated frame (also before ACTIVE).
//! `activation_ready` is `Err` unless the model is loaded and the latest observed
//! frame carried a valid reference window. `reset()` clears the KV cache, step index
//! and last action and schedules the yaw alignment, captured at the first step
//! (`align = yaw_quat(yaw(robot) - yaw(ref current))`).
//!
//! # Telemetry (`controller/<key>`)
//!
//! | key | type | meaning |
//! | --- | --- | --- |
//! | `action_raw` | f32[29] | raw ONNX action (ONNX joint order) |
//! | `step_idx` | i64 | step index fed to the model on the last tick |
//! | `reference_stale` | i64 | 1 while the reference is frozen (missing / stale window) |
//! | `rope_resets` | i64 | RoPE window resets since load |
//! | `inference_s` / `step_total_s` | f64 | ONNX Runtime call / whole `step()` |
//! | `obs` | f32[604] | observation (only with `telemetry_obs: true`) |
//!
//! The steady-state tick does not allocate apart from the returned `JointCommand`
//! (required by the trait) and ONNX Runtime's own output tensors.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use hd_adapters::holomotion::{window_of, CURRENT_INDEX, NUM_FUTURE, ROOT_DIM, WINDOW_FRAMES};
use hd_core::config::{as_f64, expand_env, resolve_path, ValueExt};
use hd_core::{
    Array2, CommandFrame, Controller, ControllerInfo, JointCommand, RobotSpec, RobotState,
    Telemetry,
};
use hd_infer::{InferOptions, OnnxModel, Providers, TensorIn};
use serde_yaml::Value;

use crate::gait::{self, StandWalk, WalkState};
use crate::{common_init, compatible_robots};

/// Joints of the v1.4.1 policy.
pub const NJ: usize = 29;
/// qpos width: root pos (3) + root quat wxyz (4) + 29 dof.
pub const QPOS_DIM: usize = ROOT_DIM + NJ;
/// Current-frame observation terms.
pub const CURRENT_DIM: usize = 134;
/// Per-future-frame observation terms.
pub const FUTURE_DIM: usize = 47;
/// Total observation size (134 + 10 x 47).
pub const OBS_DIM: usize = CURRENT_DIM + NUM_FUTURE * FUTURE_DIM;
/// `extras` key a source may set (`[1.0]`) to mark its window stale -> freeze.
pub const STALE_EXTRA: &str = "reference_stale";

/// Metadata keys every v1.4.1 motion export must carry.
pub const REQUIRED_METADATA: [&str; 5] = [
    "joint_names",
    "default_joint_pos",
    "action_scale",
    "joint_stiffness",
    "joint_damping",
];

// ---------------------------------------------------------------- f32 kernel helpers
type Q = [f32; 4];
type V = [f32; 3];

#[inline]
fn normalize_quat(q: Q) -> Q {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let d = norm.max(1.0e-9);
    let mut o = [q[0] / d, q[1] / d, q[2] / d, q[3] / d];
    if o[0] < 0.0 {
        o = [-o[0], -o[1], -o[2], -o[3]];
    }
    o
}

#[inline]
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn quat_mul(q0: Q, q1: Q) -> Q {
    let (w0, x0) = (q0[0], [q0[1], q0[2], q0[3]]);
    let (w1, x1) = (q1[0], [q1[1], q1[2], q1[3]]);
    let c = cross(x0, x1);
    let xyz = [
        w0 * x1[0] + w1 * x0[0] + c[0],
        w0 * x1[1] + w1 * x0[1] + c[1],
        w0 * x1[2] + w1 * x0[2] + c[2],
    ];
    let dot = x0[0] * x1[0] + x0[1] * x1[1] + x0[2] * x1[2];
    [w0 * w1 - dot, xyz[0], xyz[1], xyz[2]]
}

#[inline]
fn quat_inv(q: Q) -> Q {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
fn yaw(q: Q) -> f32 {
    (2.0 * (q[0] * q[3] + q[1] * q[2])).atan2(1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
}

/// Roll / pitch only: `q` with its heading removed.
pub(super) fn tilt_only(q: Q) -> Q {
    let h = -0.5 * yaw(q);
    normalize_quat(quat_mul([h.cos(), 0.0, 0.0, h.sin()], q))
}

/// Normalised linear quaternion interpolation (shortest arc).
pub(super) fn nlerp(a: Q, b: Q, t: f32) -> Q {
    let s = if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0.0 { -1.0 } else { 1.0 };
    normalize_quat(std::array::from_fn(|i| a[i] + (s * b[i] - a[i]) * t))
}

pub(super) fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Stand sub-mode: ramp from `from` (reference qpos row, heading removed) to the
/// default pose; `None` = start on the default pose (entered from HOLD).
struct StandRamp {
    from: Option<Vec<f32>>,
    tick: u32,
}

/// `_quat_rotate_inverse_wxyz` (no normalisation, as in the kernel).
#[inline]
fn rotate_inverse(q: Q, v: V) -> V {
    let qv = [-q[1], -q[2], -q[3]];
    let c = cross(qv, v);
    let t = [2.0 * c[0], 2.0 * c[1], 2.0 * c[2]];
    let ct = cross(qv, t);
    [
        v[0] + q[0] * t[0] + ct[0],
        v[1] + q[0] * t[1] + ct[1],
        v[2] + q[0] * t[2] + ct[2],
    ]
}

/// `_angular_velocity_wxyz(q0, q1, dt)`: axis-angle of `q1 * q0^-1` / dt.
#[inline]
fn angular_velocity(q0: Q, q1: Q, dt: f32) -> V {
    let mut rw = q1[0] * q0[0] + q1[1] * q0[1] + q1[2] * q0[2] + q1[3] * q0[3];
    let mut rx = -q1[0] * q0[1] + q1[1] * q0[0] - q1[2] * q0[3] + q1[3] * q0[2];
    let mut ry = -q1[0] * q0[2] + q1[1] * q0[3] + q1[2] * q0[0] - q1[3] * q0[1];
    let mut rz = -q1[0] * q0[3] - q1[1] * q0[2] + q1[2] * q0[1] + q1[3] * q0[0];
    if rw < 0.0 {
        rw = -rw;
        rx = -rx;
        ry = -ry;
        rz = -rz;
    }
    let norm = (rw * rw + rx * rx + ry * ry + rz * rz).sqrt();
    let inv = 1.0 / norm.max(1.0e-9);
    rw *= inv;
    rx *= inv;
    ry *= inv;
    rz *= inv;
    let mag = (rx * rx + ry * ry + rz * rz).sqrt();
    let mut scale = 2.0f32;
    if mag > 1.0e-7 {
        scale = 2.0 * mag.atan2(rw) / mag;
    }
    [rx * scale / dt, ry * scale / dt, rz * scale / dt]
}

#[inline]
fn projected_gravity(q: Q) -> V {
    [
        2.0 * (-q[3] * q[1] + q[0] * q[2]),
        -2.0 * (q[3] * q[2] + q[0] * q[1]),
        1.0 - 2.0 * (q[0] * q[0] + q[3] * q[3]),
    ]
}

#[inline]
fn rot6d(q: Q) -> [f32; 6] {
    let [w, x, y, z] = q;
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
    ]
}

/// HoloMotion `_yaw_quat_wxyz(robot_yaw - ref_yaw)` computed like
/// `ObservationEvaluator.begin_motion_yaw_alignment` (float32 yaw, float64 difference).
/// `None` when either quaternion is degenerate (HoloMotion then skips the alignment).
pub fn yaw_alignment(ref_quat: [f32; 4], robot_quat: [f32; 4]) -> Option<[f32; 4]> {
    let std = |q: Q| {
        if q[0] < 0.0 {
            [-q[0], -q[1], -q[2], -q[3]]
        } else {
            q
        }
    };
    let (qr, qb) = (std(ref_quat), std(robot_quat));
    let n = |q: Q| (q.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()).sqrt();
    if n(qr) < 1e-6 || n(qb) < 1e-6 {
        return None;
    }
    let offset = yaw(qb) as f64 - yaw(qr) as f64;
    let half = 0.5f32 * offset as f32;
    Some([half.cos(), 0.0, 0.0, half.sin()])
}

/// Inputs of [`build_observation`] (all float32, like the Warp kernel).
pub struct ObsInputs<'a> {
    /// 13 x 36 qpos rows `[root_pos, root_quat_wxyz, dof (reference order)]`
    pub qpos: &'a [f32],
    /// sample time of each row (s)
    pub times: &'a [f32; WINDOW_FRAMES],
    /// ONNX dof k -> dof column of the qpos rows (`reference_dof_indices`)
    pub ref_dof_indices: &'a [usize],
    /// IMU quaternion wxyz
    pub robot_quat: [f32; 4],
    /// IMU gyro (body frame)
    pub robot_gyro: [f32; 3],
    /// absolute joint positions, ONNX order
    pub dof_pos: &'a [f32],
    /// joint velocities, ONNX order
    pub dof_vel: &'a [f32],
    /// previous raw action, ONNX order
    pub last_action: &'a [f32],
    /// `default_joint_pos` metadata, ONNX order
    pub default_dof_pos: &'a [f32],
    /// yaw alignment quaternion (`None` = not captured, identity & unused)
    pub yaw_alignment: Option<[f32; 4]>,
}

/// Canonical v1.4.1 actor observation (`build_motion_actor_observation_torch`,
/// `current_index = 1`, 10 future frames). `out` must hold [`OBS_DIM`] values.
pub fn build_observation(inp: &ObsInputs, out: &mut [f32]) {
    assert_eq!(out.len(), OBS_DIM);
    assert_eq!(inp.qpos.len(), WINDOW_FRAMES * QPOS_DIM);
    let t = WINDOW_FRAMES;
    let row = |f: usize| &inp.qpos[f * QPOS_DIM..(f + 1) * QPOS_DIM];
    let quat_of = |f: usize| -> Q {
        let r = row(f);
        [r[3], r[4], r[5], r[6]]
    };
    // reference kinematics (only rows current..current+10 are observed)
    let mut lin = [[0f32; 3]; WINDOW_FRAMES];
    let mut ang = [[0f32; 3]; WINDOW_FRAMES];
    let mut grav = [[0f32; 3]; WINDOW_FRAMES];
    for f in 0..t {
        let lo = if f == 0 { 0 } else { f - 1 };
        let hi = if f == t - 1 { t - 1 } else { f + 1 };
        let dt = (inp.times[hi] - inp.times[lo]).max(1.0e-6);
        let (ph, pl) = (row(hi), row(lo));
        let lw = [
            (ph[0] - pl[0]) / dt,
            (ph[1] - pl[1]) / dt,
            (ph[2] - pl[2]) / dt,
        ];
        let q = quat_of(f);
        let aw = angular_velocity(quat_of(lo), quat_of(hi), dt);
        lin[f] = rotate_inverse(q, lw);
        ang[f] = rotate_inverse(q, aw);
        grav[f] = rotate_inverse(q, [0.0, 0.0, -1.0]);
    }
    let cur = CURRENT_INDEX;
    let robot = normalize_quat(inp.robot_quat);
    let align = inp.yaw_alignment.map(normalize_quat);
    let aligned = |q: Q| match align {
        Some(a) => normalize_quat(quat_mul(a, q)),
        None => q,
    };
    let idx = inp.ref_dof_indices;
    // ---- current terms
    out[0..3].copy_from_slice(&grav[cur]);
    out[3..6].copy_from_slice(&lin[cur]);
    out[6..9].copy_from_slice(&ang[cur]);
    for d in 0..NJ {
        out[9 + d] = row(cur)[7 + idx[d]];
    }
    out[38] = row(cur)[2];
    let ref_cur = normalize_quat(quat_of(cur));
    let yaw_err = yaw(aligned(ref_cur)) - yaw(robot);
    out[39] = yaw_err.sin();
    out[40] = yaw_err.cos();
    out[41..44].copy_from_slice(&projected_gravity(robot));
    out[44..47].copy_from_slice(&inp.robot_gyro);
    for d in 0..NJ {
        out[47 + d] = inp.dof_pos[d] - inp.default_dof_pos[d];
        out[76 + d] = inp.dof_vel[d];
        out[105 + d] = inp.last_action[d];
    }
    // ---- future terms: term-major, frame-major inside each term
    let nf = NUM_FUTURE;
    let mut o = CURRENT_DIM;
    for k in 0..nf {
        let r = row(cur + 1 + k);
        for d in 0..NJ {
            out[o + k * NJ + d] = r[7 + idx[d]];
        }
    }
    o += nf * NJ;
    for k in 0..nf {
        out[o + k] = row(cur + 1 + k)[2];
    }
    o += nf;
    for (terms, off) in [(&grav, 0), (&lin, 1), (&ang, 2)] {
        for k in 0..nf {
            out[o + off * nf * 3 + k * 3..o + off * nf * 3 + k * 3 + 3]
                .copy_from_slice(&terms[cur + 1 + k]);
        }
    }
    o += 3 * nf * 3;
    let yaw_cur = yaw(ref_cur);
    for k in 0..nf {
        let dy = yaw(normalize_quat(quat_of(cur + 1 + k))) - yaw_cur;
        out[o + 2 * k] = dy.sin();
        out[o + 2 * k + 1] = dy.cos();
    }
    o += 2 * nf;
    let robot_inv = quat_inv(robot);
    for k in 0..nf {
        let q = aligned(normalize_quat(quat_of(cur + 1 + k)));
        let rel = normalize_quat(quat_mul(robot_inv, q));
        out[o + 6 * k..o + 6 * k + 6].copy_from_slice(&rot6d(rel));
    }
    debug_assert_eq!(o + 6 * nf, OBS_DIM);
}

/// Sample times `k / fps` in float32 (HoloMotion `arange(13, f32) / fps`).
pub fn sample_times(fps: f32) -> [f32; WINDOW_FRAMES] {
    let mut t = [0f32; WINDOW_FRAMES];
    for (k, v) in t.iter_mut().enumerate() {
        *v = k as f32 / fps;
    }
    t
}

/// A standing reference frame: every window row at pose `q` (robot order), root at
/// `(0, 0, height)` with identity orientation (model-check / tests).
pub fn static_window_frame(q: &[f64], height: f64, dt: f64) -> CommandFrame {
    let n = q.len();
    let mut j = Array2::zeros(WINDOW_FRAMES, n);
    let mut r = Array2::zeros(WINDOW_FRAMES, ROOT_DIM);
    for k in 0..WINDOW_FRAMES {
        j.row_mut(k).copy_from_slice(q);
        r.row_mut(k)
            .copy_from_slice(&[0.0, 0.0, height, 1.0, 0.0, 0.0, 0.0]);
    }
    CommandFrame {
        source: "static".into(),
        joint_reference: Some(j),
        root_reference: Some(r),
        reference_dt: dt,
        ..Default::default()
    }
}

// ---------------------------------------------------------------- KV / RoPE state
/// KV cache + step index with HoloMotion's RoPE window reset.
#[derive(Clone, Debug)]
pub struct KvState {
    pub past: Vec<f32>,
    pub present: Vec<f32>,
    pub step_idx: i64,
    /// `rope_max_seq_len` (0 = never reset)
    pub rope_max: i64,
    /// `motion_rope_reset_margin` (64)
    pub margin: i64,
    pub resets: u64,
}

impl KvState {
    pub fn new(len: usize, rope_max: i64, margin: i64) -> Self {
        Self {
            past: vec![0.0; len],
            present: vec![0.0; len],
            step_idx: 0,
            rope_max,
            margin,
            resets: 0,
        }
    }

    /// Mode switch / activation: zero cache, step 0.
    pub fn reset(&mut self) {
        self.past.fill(0.0);
        self.step_idx = 0;
    }

    /// Step index at which the window is reset (`max - margin`, or `max` if that is <= 0).
    pub fn reset_at(&self) -> i64 {
        let r = self.rope_max - self.margin;
        if r <= 0 {
            self.rope_max
        } else {
            r
        }
    }

    /// Before an inference (`_maybe_reset_motion_rope_window`). Returns true on reset.
    pub fn before_step(&mut self) -> bool {
        if self.rope_max <= 0 || self.step_idx < self.reset_at() {
            return false;
        }
        self.reset();
        self.resets += 1;
        true
    }

    /// After an inference: present -> past, step_idx + 1.
    pub fn after_step(&mut self) {
        std::mem::swap(&mut self.past, &mut self.present);
        self.step_idx += 1;
    }
}

// ---------------------------------------------------------------- controller
fn csv(s: &str, key: &str) -> Result<Vec<f32>> {
    s.split(',')
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| {
            v.parse::<f32>()
                .map_err(|_| anyhow!("metadata '{key}': bad value '{v}'"))
        })
        .collect()
}

/// Joint configuration parsed from the ONNX metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct Metadata {
    pub joint_names: Vec<String>,
    pub default_joint_pos: Vec<f32>,
    pub action_scale: Vec<f32>,
    pub kp: Vec<f32>,
    pub kd: Vec<f32>,
    pub rope_max_seq_len: Option<i64>,
}

impl Metadata {
    /// Parse + validate (all keys present, 29 values each, known joints).
    pub fn parse(meta: &BTreeMap<String, String>) -> Result<Self> {
        let missing: Vec<&str> = REQUIRED_METADATA
            .iter()
            .copied()
            .filter(|k| !meta.contains_key(*k))
            .collect();
        if !missing.is_empty() {
            bail!(
                "ONNX metadata_props missing {missing:?} (not a HoloMotion v1.4.1 motion export?)"
            );
        }
        let joint_names: Vec<String> = meta["joint_names"]
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let get = |k: &str| -> Result<Vec<f32>> {
            let v = csv(&meta[k], k)?;
            if v.len() != joint_names.len() {
                bail!(
                    "metadata '{k}': {} values for {} joints",
                    v.len(),
                    joint_names.len()
                );
            }
            Ok(v)
        };
        if joint_names.len() != NJ {
            bail!(
                "metadata joint_names lists {} joints, v1.4.1 motion policy has {NJ}",
                joint_names.len()
            );
        }
        let rope = match meta.get("rope_max_seq_len") {
            None => None,
            Some(s) => Some(
                s.trim()
                    .parse::<i64>()
                    .map_err(|_| anyhow!("metadata rope_max_seq_len: bad '{s}'"))?,
            ),
        };
        Ok(Self {
            default_joint_pos: get("default_joint_pos")?,
            action_scale: get("action_scale")?,
            kp: get("joint_stiffness")?,
            kd: get("joint_damping")?,
            joint_names,
            rope_max_seq_len: rope,
        })
    }
}

struct Loaded {
    model: OnnxModel,
    meta: Metadata,
    /// ONNX joint k -> robot joint index
    p2r: Vec<usize>,
    kv: KvState,
    kv_shape: [usize; 6],
}

/// `kind: holomotion_motion` controller.
pub struct HoloMotionController {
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
    rope_override: Option<i64>,
    telemetry_obs: bool,
    compatible: Vec<String>,
    loaded: Option<Loaded>,
    // robot-order command configuration (placeholder = robot stand until loaded)
    default_r: Vec<f64>,
    kp_r: Vec<f64>,
    kd_r: Vec<f64>,
    // buffers
    times: [f32; WINDOW_FRAMES],
    qpos: Vec<f32>,
    last_current: Vec<f32>,
    reference_identity: hd_core::ReferenceIdentity,
    have_current: bool,
    observed_valid: bool,
    frozen: bool,
    need_align: bool,
    align: Option<[f32; 4]>,
    /// stand sub-mode (built-in standing reference instead of the command stream)
    stand: Option<StandRamp>,
    stand_height: f32,
    stand_blend_rows: f32,
    /// window rows (1 / reference_fps) advanced per control tick (1 / control_hz)
    stand_rows_per_tick: f32,
    /// stepped since the last `reset` (a stand entered now ramps from the reference in use)
    stepped: bool,
    /// stand sub-mode walking (`stand_walk`): gait library + limits, root / gait state
    walk: Option<StandWalk>,
    walk_state: WalkState,
    dof_pos: Vec<f32>,
    dof_vel: Vec<f32>,
    obs: Vec<f32>,
    action: Vec<f32>,
    last_action: Vec<f32>,
    q_target: Vec<f64>,
    last_q: Vec<f64>,
    last_step_idx: i64,
    inference_s: f64,
    step_s: f64,
}

impl HoloMotionController {
    pub fn new(robot: &RobotSpec, raw: &Value) -> Result<Self> {
        let name = common_init(robot, raw, "holomotion_motion")?;
        let cfg = expand_env(raw);
        let model = cfg
            .at("model")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("{name}: `model` is required"))?;
        let providers = match cfg.at("providers") {
            Some(Value::String(s)) => Providers::parse(s)?,
            _ => Providers::Cpu,
        };
        let fps = cfg.f64_or("reference_fps", 50.0);
        if !(fps.is_finite() && fps > 0.0) {
            bail!("{name}: reference_fps must be > 0");
        }
        if robot.num_joints() != NJ {
            bail!(
                "{name}: HoloMotion v1.4.1 drives {NJ} joints, robot '{}' has {}",
                robot.name,
                robot.num_joints()
            );
        }
        let n = robot.num_joints();
        let control_hz = cfg.f64_or("control_hz", 50.0);
        let stand_height = cfg.f64_or("stand_height", 0.79);
        let stand_blend_s = cfg.f64_or("stand_blend_s", 1.0);
        if !(stand_height.is_finite() && stand_height > 0.0 && stand_blend_s.is_finite() && stand_blend_s >= 0.0
            && control_hz.is_finite() && control_hz > 0.0)
        {
            bail!("{name}: stand_height and control_hz must be > 0 and stand_blend_s >= 0");
        }
        let walk = gait::from_config(cfg.at("stand_walk"), &robot.joint_names)
            .map_err(|e| anyhow!("{name}: stand_walk: {e:#}"))?;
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
            rope_override: cfg
                .at("rope_max_seq_len")
                .and_then(as_f64)
                .map(|v| v as i64),
            telemetry_obs: cfg.bool_or("telemetry_obs", false),
            compatible: compatible_robots(&cfg),
            loaded: None,
            default_r: robot.stand_q.clone(),
            kp_r: robot.stand_kp.clone(),
            kd_r: robot.stand_kd.clone(),
            times: sample_times(fps as f32),
            qpos: vec![0.0; WINDOW_FRAMES * QPOS_DIM],
            last_current: vec![0.0; QPOS_DIM],
            reference_identity: hd_core::ReferenceIdentity::default(),
            have_current: false,
            observed_valid: false,
            frozen: false,
            need_align: true,
            align: None,
            stand: None,
            stand_height: stand_height as f32,
            stand_blend_rows: (stand_blend_s * fps) as f32,
            stand_rows_per_tick: (fps / control_hz) as f32,
            stepped: false,
            walk,
            walk_state: WalkState::default(),
            dof_pos: vec![0.0; NJ],
            dof_vel: vec![0.0; NJ],
            obs: vec![0.0; OBS_DIM],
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

    /// Observation of the last step (ONNX input).
    pub fn last_obs(&self) -> &[f32] {
        &self.obs
    }

    /// Raw action of the last step (ONNX order).
    pub fn last_action(&self) -> &[f32] {
        &self.last_action
    }

    /// KV / RoPE state (after load).
    pub fn kv(&self) -> Option<&KvState> {
        self.loaded.as_ref().map(|l| &l.kv)
    }

    /// Tests: force the step index (e.g. right before the RoPE reset).
    pub fn set_step_idx(&mut self, idx: i64) {
        if let Some(l) = self.loaded.as_mut() {
            l.kv.step_idx = idx;
        }
    }

    /// Tests / tools: set the previous raw action (ONNX order).
    pub fn set_last_action(&mut self, a: &[f32]) {
        self.last_action.copy_from_slice(a);
    }

    /// Tests / tools: set the yaw alignment instead of capturing it at the next step.
    pub fn set_yaw_alignment(&mut self, a: Option<[f32; 4]>) {
        self.align = a;
        self.need_align = false;
    }

    pub fn metadata(&self) -> Option<&Metadata> {
        self.loaded.as_ref().map(|l| &l.meta)
    }

    /// Whether the last step ran on a frozen (repeated current) reference.
    pub fn reference_frozen(&self) -> bool {
        self.frozen
    }

    pub fn yaw_alignment(&self) -> Option<[f32; 4]> {
        self.align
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
            bail!("{}: reference_dt {dt} does not match reference_fps {} (uniform 1/fps windows only)", self.name, self.fps);
        }
        Ok(())
    }

    /// Copy the frame's window into `qpos` or freeze. Errors on layout mismatch or
    /// when no reference has ever been seen.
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
                // policy freeze: stationary copy of the last current pose
                for k in 0..WINDOW_FRAMES {
                    self.qpos[k * QPOS_DIM..(k + 1) * QPOS_DIM].copy_from_slice(&self.last_current);
                }
                self.frozen = true;
            }
        }
        Ok(())
    }

    /// Standing reference window: root at `(0, 0, stand_height)`, upright, default pose;
    /// with `stand_walk` the root and gait follow `frame.velocity` (gait.rs). Ramped
    /// (smoothstep per row time) from the reference in use when entered from ACTIVE;
    /// the velocity command is ignored until the current row has ramped in.
    fn fill_stand(&mut self, robot_quat: [f32; 4], frame: &CommandFrame) {
        let Some(ramp) = self.stand.as_mut() else { return };
        if let Some(w) = &self.walk {
            let ramped = ramp.from.is_none()
                || ramp.tick as f32 * self.stand_rows_per_tick >= self.stand_blend_rows;
            let target = match frame.velocity {
                Some(v) if ramped => w.target(v),
                _ => [0.0; 3],
            };
            w.advance(&mut self.walk_state, target, (1.0 / self.control_hz) as f32);
            StandWalk::recenter(&mut self.walk_state);
            // robot heading in the reference frame (aligned = align * reference); the
            // alignment is only valid once re-captured for the stand window
            if let (true, false, Some(al)) = (ramped, self.need_align, self.align) {
                w.leash(&mut self.walk_state, yaw(normalize_quat(robot_quat)) - yaw(al));
            }
            let dt_row = (1.0 / self.fps) as f32;
            let mut st = self.walk_state;
            for k in (0..CURRENT_INDEX).rev() {
                w.integrate(&mut st, -dt_row);
                w.row(&st, &self.default_r, self.stand_height, &mut self.qpos[k * QPOS_DIM..(k + 1) * QPOS_DIM]);
            }
            let mut st = self.walk_state;
            for k in CURRENT_INDEX..WINDOW_FRAMES {
                if k > CURRENT_INDEX {
                    w.advance(&mut st, target, dt_row);
                }
                w.row(&st, &self.default_r, self.stand_height, &mut self.qpos[k * QPOS_DIM..(k + 1) * QPOS_DIM]);
            }
        } else {
            for k in 0..WINDOW_FRAMES {
                let row = &mut self.qpos[k * QPOS_DIM..(k + 1) * QPOS_DIM];
                row[..ROOT_DIM].copy_from_slice(&[0.0, 0.0, self.stand_height, 1.0, 0.0, 0.0, 0.0]);
                for d in 0..NJ {
                    row[ROOT_DIM + d] = self.default_r[d] as f32;
                }
            }
        }
        if let Some(from) = ramp.from.as_deref().filter(|_| self.stand_blend_rows > 0.0) {
            for k in 0..WINDOW_FRAMES {
                let row = &mut self.qpos[k * QPOS_DIM..(k + 1) * QPOS_DIM];
                // ramp position in window rows: rows are 1 / reference_fps apart, ticks 1 / control_hz
                let x = ramp.tick as f32 * self.stand_rows_per_tick + k as f32 - CURRENT_INDEX as f32;
                let a = smoothstep(x / self.stand_blend_rows);
                row[2] = from[2] + (row[2] - from[2]) * a;
                let q = nlerp([from[3], from[4], from[5], from[6]], [row[3], row[4], row[5], row[6]], a);
                row[3..ROOT_DIM].copy_from_slice(&q);
                for i in ROOT_DIM..QPOS_DIM {
                    row[i] = from[i] + (row[i] - from[i]) * a;
                }
            }
        }
        ramp.tick = ramp.tick.saturating_add(1);
        self.frozen = false;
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
        if self.stand.is_some() {
            self.fill_stand(robot_quat, frame);
        } else {
            self.update_reference(frame)?;
        }
        self.stepped = true;
        if self.need_align {
            let r = &self.qpos[CURRENT_INDEX * QPOS_DIM..];
            self.align = yaw_alignment([r[3], r[4], r[5], r[6]], robot_quat);
            self.need_align = false;
        }
        let mut l = self.loaded.take().expect("loaded");
        let r = (|| -> Result<()> {
            for (k, &i) in l.p2r.iter().enumerate() {
                self.dof_pos[k] = state.q[i] as f32;
                self.dof_vel[k] = state.dq[i] as f32;
            }
            let inp = ObsInputs {
                qpos: &self.qpos,
                times: &self.times,
                ref_dof_indices: &l.p2r,
                robot_quat,
                robot_gyro: state.base_gyro.map(|v| v as f32),
                dof_pos: &self.dof_pos,
                dof_vel: &self.dof_vel,
                last_action: &self.last_action,
                default_dof_pos: &l.meta.default_joint_pos,
                yaw_alignment: self.align,
            };
            build_observation(&inp, &mut self.obs);
            l.kv.before_step();
            let step = [l.kv.step_idx];
            let obs_shape = [1usize, OBS_DIM];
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
        self.last_q.copy_from_slice(&state.q);
        self.step_s = t0.elapsed().as_secs_f64();
        Ok(JointCommand::new(
            self.q_target.clone(),
            self.kp_r.clone(),
            self.kd_r.clone(),
        ))
    }
}

impl Controller for HoloMotionController {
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
                    13,
                    (1e9 / self.control_hz).round() as i64,
                );
                s.reference_dt_ns = Some((1e9 / self.fps).round() as i64);
                s.channels.push("root".into());
                hd_core::ControllerCapabilities {
                    inputs: vec![s],
                    accepts_legacy: true,
                }
            },
            kind: "holomotion_motion".into(),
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
                "controller '{}': sha256 not pinned for the policy; run `holodeploy-rs model-check <controller.yaml> --print-sha` and pin it",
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
        // ---- I/O layout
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
        if ins[0].shape != [1, OBS_DIM as i64] {
            bail!(
                "{}: model obs shape {:?}, the v1.4.1 layout produces [1, {OBS_DIM}]",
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
                outs.iter().map(|s| (s.name.as_str(), s.shape.clone())).collect::<Vec<_>>()
            );
        }
        // ---- metadata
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
        // warm-up (first ORT runs allocate / initialise GPU contexts)
        let mut kvs = KvState::new(kv_len, rope, self.rope_margin);
        let zero_obs = vec![0f32; OBS_DIM];
        let mut act = [0f32; NJ];
        for s in 0..2i64 {
            let step = [s];
            let KvState { past, present, .. } = &mut kvs;
            model.run_into(
                [
                    TensorIn::f32(&[1, OBS_DIM], &zero_obs),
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
        });
        self.last_action.fill(0.0);
        Ok(())
    }

    fn observe_command(&mut self, frame: &CommandFrame) {
        let ok = matches!(window_of(frame, NJ), Ok(Some(_))) && !Self::stale_flag(frame);
        self.observed_valid = ok && self.check_dt(frame.reference_dt).is_ok();
        if self.observed_valid {
            if let Ok(Some((j, r))) = window_of(frame, NJ) {
                for (d, s) in self.last_current[..ROOT_DIM]
                    .iter_mut()
                    .zip(r.row(CURRENT_INDEX))
                {
                    *d = *s as f32;
                }
                for (d, s) in self.last_current[ROOT_DIM..]
                    .iter_mut()
                    .zip(j.row(CURRENT_INDEX))
                {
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
            // loading a 1.6 GB model here would stall the control thread
            bail!("{}: controller not loaded", self.name);
        };
        l.kv.reset();
        self.last_action.fill(0.0);
        self.action.fill(0.0);
        self.need_align = true;
        self.align = None;
        self.frozen = false;
        self.last_step_idx = 0;
        self.stand = None;
        self.stepped = false;
        Ok(())
    }

    fn stand_ready(&mut self, _state: &RobotState) -> std::result::Result<(), String> {
        self.loaded.as_ref().map(|_| ()).ok_or_else(|| "controller not loaded".into())
    }

    /// Stand <-> live reference. Both directions re-capture the yaw alignment against the
    /// robot's current heading, as at activation; the KV cache is kept.
    fn set_stand(&mut self, on: bool) {
        let cur = self.qpos[CURRENT_INDEX * QPOS_DIM..(CURRENT_INDEX + 1) * QPOS_DIM].to_vec();
        if on && self.stand.is_none() {
            let from = self.stepped.then(|| {
                let mut r = cur;
                let q = tilt_only([r[3], r[4], r[5], r[6]]);
                r[3..ROOT_DIM].copy_from_slice(&q);
                r
            });
            self.stand = Some(StandRamp { from, tick: 0 });
            self.walk_state = WalkState::default();
            self.need_align = true;
        } else if !on && self.stand.take().is_some() {
            // a stale live window right after the switch freezes at the stand pose
            self.last_current.copy_from_slice(&cur);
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
        if self.walk.is_some() {
            let w = &self.walk_state;
            t.insert("stand_walk".into(), Telemetry::Vec(vec![w.vx as f64, w.vy as f64, w.wz as f64]));
        }
        t.insert(
            "rope_resets".into(),
            Telemetry::I64(self.kv().map_or(0, |k| k.resets as i64)),
        );
        t.insert("inference_s".into(), Telemetry::F64(self.inference_s));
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
        // the window the last step ran on (fresh or frozen copy of the last current)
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

    fn robot() -> RobotSpec {
        RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap()
    }

    #[test]
    fn config_and_activation_gate() {
        let cfg: Value =
            serde_yaml::from_str("kind: holomotion_motion\nmodel: /nonexistent.onnx").unwrap();
        let mut c = HoloMotionController::new(&robot(), &cfg).unwrap();
        assert_eq!(c.info().kind, "holomotion_motion");
        let st = RobotState::at_pose(&robot().stand_q);
        assert_eq!(c.activation_ready(&st), Err("controller not loaded".into()));
        assert!(c.reset(&st).is_err());
        assert!(c.load().is_err());
        let bad: Value = serde_yaml::from_str("kind: holomotion_motion").unwrap();
        assert!(HoloMotionController::new(&robot(), &bad).is_err());
    }

    const UPRIGHT: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

    fn stand_rows(c: &HoloMotionController) -> Vec<Vec<f32>> {
        c.qpos.chunks(QPOS_DIM).map(|r| r.to_vec()).collect()
    }

    #[test]
    fn stand_reference_from_hold_is_the_default_pose_and_needs_a_loaded_model() {
        let cfg: Value = serde_yaml::from_str("kind: holomotion_motion\nmodel: /nonexistent.onnx").unwrap();
        let mut c = HoloMotionController::new(&robot(), &cfg).unwrap();
        let st = RobotState::at_pose(&robot().stand_q);
        assert_eq!(c.stand_ready(&st), Err("controller not loaded".into()));
        c.set_stand(true);
        c.fill_stand(UPRIGHT, &CommandFrame::default());
        for row in stand_rows(&c) {
            assert_eq!(&row[..ROOT_DIM], &[0.0, 0.0, 0.79, 1.0, 0.0, 0.0, 0.0]);
            for (d, q) in row[ROOT_DIM..].iter().zip(&c.default_r) {
                assert!((d - *q as f32).abs() < 1e-6);
            }
        }
        assert!(c.need_align && !c.frozen);
        let bad: Value = serde_yaml::from_str("kind: holomotion_motion\nmodel: x.onnx\nstand_blend_s: -1").unwrap();
        assert!(HoloMotionController::new(&robot(), &bad).is_err());
    }

    #[test]
    fn stand_from_teleop_ramps_smoothly_and_teleop_realigns() {
        let cfg: Value = serde_yaml::from_str("kind: holomotion_motion\nmodel: /x.onnx\nstand_blend_s: 0.2").unwrap();
        let mut c = HoloMotionController::new(&robot(), &cfg).unwrap(); // 10 ticks
        // a teleop reference in use: heading 90 deg + 0.2 rad pitch, crouched, arms off-default
        let (h, p) = (std::f32::consts::FRAC_PI_4, 0.1f32);
        let q = normalize_quat(quat_mul([h.cos(), 0.0, 0.0, h.sin()], [p.cos(), 0.0, p.sin(), 0.0]));
        let mut row = vec![1.5, -2.0, 0.70, q[0], q[1], q[2], q[3]];
        row.extend(c.default_r.iter().map(|v| *v as f32 + 0.3));
        for k in 0..WINDOW_FRAMES {
            c.qpos[k * QPOS_DIM..(k + 1) * QPOS_DIM].copy_from_slice(&row);
        }
        c.stepped = true;
        c.need_align = false;
        c.set_stand(true);
        assert!(c.need_align, "stand re-aligns to the robot heading");
        c.fill_stand(UPRIGHT, &CommandFrame::default());
        let first = stand_rows(&c);
        let cur = &first[CURRENT_INDEX];
        assert!((cur[2] - 0.70).abs() < 1e-5 && (cur[ROOT_DIM] - row[ROOT_DIM]).abs() < 1e-5, "starts at the pose in use");
        assert!(yaw([cur[3], cur[4], cur[5], cur[6]]).abs() < 1e-5, "heading removed");
        assert!(cur[5].abs() > 0.05, "tilt kept at the start");
        assert!(first[WINDOW_FRAMES - 1][2] > cur[2], "future rows lead the ramp");
        let mut prev = cur[ROOT_DIM];
        for _ in 0..30 {
            c.fill_stand(UPRIGHT, &CommandFrame::default());
            let now = c.qpos[CURRENT_INDEX * QPOS_DIM + ROOT_DIM];
            assert!(now <= prev + 1e-6, "monotonic ramp to default");
            prev = now;
        }
        for r in stand_rows(&c) {
            assert!((r[2] - 0.79).abs() < 1e-5 && (r[3] - 1.0).abs() < 1e-5);
            assert!((r[ROOT_DIM] - c.default_r[0] as f32).abs() < 1e-5);
        }
        c.need_align = false;
        c.set_stand(false);
        assert!(c.stand.is_none() && c.need_align && c.have_current);
        assert_eq!(c.last_current, stand_rows(&c)[CURRENT_INDEX], "a stale window right after teleop freezes at the stand pose");
    }

    fn walking(extra: &str) -> HoloMotionController {
        let cfg: Value = serde_yaml::from_str(&format!(
            "kind: holomotion_motion\nmodel: /x.onnx\nstand_walk: {{library: assets/gaits/holomotion_stand_walk.yaml{extra}}}"
        ))
        .unwrap();
        HoloMotionController::new(&robot(), &cfg).unwrap()
    }

    fn vel(v: [f64; 3]) -> CommandFrame {
        CommandFrame { velocity: Some(v), ..Default::default() }
    }

    #[test]
    fn stand_walk_follows_the_velocity_command() {
        let mut c = walking("");
        c.set_stand(true);
        // no command: the static stand window, as without stand_walk
        c.fill_stand(UPRIGHT, &CommandFrame::default());
        for row in stand_rows(&c) {
            assert_eq!(&row[..ROOT_DIM], &[0.0, 0.0, 0.79, 1.0, 0.0, 0.0, 0.0]);
            assert!(row[ROOT_DIM..].iter().zip(&c.default_r).all(|(a, b)| (a - *b as f32).abs() < 1e-6));
        }
        // 3 s forward at 0.5 m/s: accelerates (1 m/s^2), then the root advances 0.01 m per row
        for _ in 0..150 {
            c.fill_stand(UPRIGHT, &vel([0.5, 0.0, 0.0]));
        }
        assert!((c.walk_state.vx - 0.5).abs() < 1e-5);
        let rows = stand_rows(&c);
        for k in 1..WINDOW_FRAMES {
            let dx = rows[k][0] - rows[k - 1][0];
            assert!((dx - 0.01).abs() < 0.004, "row {k}: dx {dx}");
            assert!(rows[k][ROOT_DIM..].iter().all(|q| q.is_finite()));
        }
        let cur = &rows[CURRENT_INDEX];
        assert!(cur[0] > 1.0, "walked forward: x {}", cur[0]);
        assert!(cur[ROOT_DIM..].iter().zip(&c.default_r).any(|(a, b)| (a - *b as f32).abs() > 0.1), "legs swing");
        // over the limits: clamped to max_vx / max_wz
        for _ in 0..100 {
            c.fill_stand(UPRIGHT, &vel([5.0, 0.0, -5.0]));
        }
        assert!((c.walk_state.vx - 0.6).abs() < 1e-3 && (c.walk_state.wz + 1.0).abs() < 1e-5);
        // release: back to the stand pose (phase reset)
        for _ in 0..150 {
            c.fill_stand(UPRIGHT, &vel([0.0; 3]));
        }
        let cur = &stand_rows(&c)[CURRENT_INDEX];
        assert!((cur[2] - 0.79).abs() < 1e-6 && c.walk_state.phase == 0.0);
        // recentering far from the origin shifts the whole window (no jump between rows)
        // future rows cross 1 km (+0.13 m) ticks before the live state does
        (c.walk_state.x, c.walk_state.y, c.walk_state.psi, c.walk_state.vx) = (999.9, 0.0, 0.0, 0.6);
        for _ in 0..10 {
            c.fill_stand(UPRIGHT, &vel([0.6, 0.0, 0.0]));
            let rows = stand_rows(&c);
            assert!(rows.windows(2).all(|r| (r[1][0] - r[0][0]).abs() < 0.05), "smooth window");
        }
        assert!(c.walk_state.x < 1.0, "recentered");
        assert!(cur[ROOT_DIM..].iter().zip(&c.default_r).all(|(a, b)| (a - *b as f32).abs() < 1e-6));
        // re-entering stand restarts at the origin
        c.set_stand(false);
        c.set_stand(true);
        assert_eq!(c.walk_state, WalkState::default());
    }

    #[test]
    fn stand_walk_heading_is_leashed_to_the_robot() {
        let mut c = walking(", yaw_lead: 0.3");
        c.set_stand(true);
        c.set_yaw_alignment(Some(UPRIGHT));
        for _ in 0..200 {
            c.fill_stand(UPRIGHT, &vel([0.0, 0.0, 1.0])); // the robot does not turn
        }
        let cur = &stand_rows(&c)[CURRENT_INDEX];
        assert!((yaw([cur[3], cur[4], cur[5], cur[6]]) - 0.3).abs() < 1e-4, "lead bounded");
        let last = &stand_rows(&c)[WINDOW_FRAMES - 1];
        assert!(yaw([last[3], last[4], last[5], last[6]]) > 0.4, "future rows still turn");
    }

    #[test]
    fn stand_walk_waits_for_the_ramp_from_teleop() {
        let mut c = walking("");
        c.stand_blend_rows = 10.0;
        c.stepped = true;
        c.set_stand(true);
        for _ in 0..10 {
            c.fill_stand(UPRIGHT, &vel([0.5, 0.0, 0.0]));
            assert_eq!(c.walk_state, WalkState::default());
        }
        c.fill_stand(UPRIGHT, &vel([0.5, 0.0, 0.0]));
        assert!(c.walk_state.vx > 0.0);
        // a stale teleop alignment (robot 1 rad off) must not leash the ramp or the first tick
        let mut c = walking("");
        c.stand_blend_rows = 10.0;
        c.stepped = true;
        c.set_yaw_alignment(Some([0.5f32.cos(), 0.0, 0.0, -0.5f32.sin()])); // yaw -1 rad
        c.set_stand(true);
        for _ in 0..12 {
            c.fill_stand(UPRIGHT, &CommandFrame::default());
            assert_eq!(c.walk_state.psi, 0.0, "zero command keeps the stand heading");
        }
        // alignment re-captured (need_align cleared): the leash still waits for the ramp
        let stale = [0.5f32.cos(), 0.0, 0.0, -0.5f32.sin()];
        let mut c = walking("");
        c.stand_blend_rows = 10.0;
        c.stepped = true;
        c.set_stand(true);
        c.set_yaw_alignment(Some(stale));
        for _ in 0..(c.stand_blend_rows / c.stand_rows_per_tick).ceil() as usize {
            c.fill_stand(UPRIGHT, &CommandFrame::default());
            assert_eq!(c.walk_state.psi, 0.0, "no leash while ramping in");
        }
        c.fill_stand(UPRIGHT, &CommandFrame::default());
        assert!((c.walk_state.psi - 0.5).abs() < 1e-5, "leash after the ramp: {}", c.walk_state.psi);
        let bad: Value =
            serde_yaml::from_str("kind: holomotion_motion\nmodel: /x.onnx\nstand_walk: {library: /nonexistent.yaml}").unwrap();
        assert!(HoloMotionController::new(&robot(), &bad).is_err());
    }

    #[test]
    fn metadata_validation() {
        let mut m = BTreeMap::new();
        assert!(Metadata::parse(&m).is_err());
        let r = robot();
        m.insert("joint_names".to_string(), r.joint_names.join(","));
        for k in [
            "default_joint_pos",
            "action_scale",
            "joint_stiffness",
            "joint_damping",
        ] {
            m.insert(k.to_string(), vec!["0.5"; NJ].join(","));
        }
        let p = Metadata::parse(&m).unwrap();
        assert_eq!(p.rope_max_seq_len, None);
        m.insert("action_scale".into(), "0.1,0.2".into());
        assert!(Metadata::parse(&m).is_err());
    }

    #[test]
    fn freeze_and_missing_reference() {
        let r = robot();
        let cfg: Value =
            serde_yaml::from_str("kind: holomotion_motion\nmodel: /nonexistent.onnx").unwrap();
        let mut c = HoloMotionController::new(&r, &cfg).unwrap();
        // never received a window: refuse (never pad)
        assert!(c.update_reference(&CommandFrame::default()).is_err());
        assert!(c.reference_qpos().is_none());
        let mut f = static_window_frame(&r.stand_q, 0.79, 0.02);
        // wrong spacing / shape -> error
        f.reference_dt = 0.01;
        assert!(c.update_reference(&f).is_err());
        f.reference_dt = 0.02;
        f.reference_identity = hd_core::ReferenceIdentity {
            gap_filled: true,
            frame_index: Some(17),
            source_frame_seq: Some(91),
        };
        let jr = f.joint_reference.as_mut().unwrap();
        for k in 0..WINDOW_FRAMES {
            jr.row_mut(k)[3] = k as f64 * 0.1; // left knee moves
        }
        let mut bad = f.clone();
        bad.root_reference = None;
        assert!(c.update_reference(&bad).is_err());
        c.update_reference(&f).unwrap();
        assert!(!c.reference_frozen());
        assert_eq!(c.qpos[5 * QPOS_DIM + 7 + 3], 0.5);
        // robot stream: the current row (root pos 3 + quat 4 + 29 dof, robot order)
        let cur = c.reference_qpos().expect("reference");
        assert_eq!(
            (cur.len(), cur[2], cur[3], cur[7 + 3]),
            (QPOS_DIM, 0.79, 1.0, 0.1)
        );
        // missing window -> all rows = last current (row 1)
        c.update_reference(&CommandFrame::default()).unwrap();
        assert!(c.reference_frozen());
        assert_eq!(c.reference_identity(), f.reference_identity);
        assert_eq!(c.reference_qpos().unwrap()[7 + 3], 0.1);
        for k in 0..WINDOW_FRAMES {
            assert_eq!(c.qpos[k * QPOS_DIM + 7 + 3], 0.1f32);
            assert_eq!(c.qpos[k * QPOS_DIM + 2], 0.79f32);
        }
        // explicit stale flag -> freeze too; fresh window -> resumes
        let mut stale = f.clone();
        stale.extras.insert(STALE_EXTRA.into(), vec![1.0]);
        stale.reference_identity.frame_index = Some(99);
        c.update_reference(&stale).unwrap();
        assert!(c.reference_frozen());
        assert_eq!(c.reference_identity(), f.reference_identity);
        c.update_reference(&f).unwrap();
        assert!(!c.reference_frozen());
        // activation gate follows the latest observed frame
        c.observe_command(&f);
        assert!(c.observed_valid);
        c.observe_command(&CommandFrame::default());
        assert!(!c.observed_valid);
    }

    #[test]
    fn rope_reset_rule() {
        let mut kv = KvState::new(4, 8192, 64);
        kv.past.fill(1.0);
        kv.step_idx = 8127;
        assert!(!kv.before_step());
        kv.after_step();
        assert_eq!(kv.step_idx, 8128);
        kv.past.fill(1.0);
        assert!(kv.before_step());
        assert_eq!((kv.step_idx, kv.resets), (0, 1));
        assert!(kv.past.iter().all(|v| *v == 0.0));
        let mut never = KvState::new(4, 0, 64);
        never.step_idx = 1 << 40;
        assert!(!never.before_step());
    }

    #[test]
    fn static_window_observation() {
        // standing reference at identity, robot aligned: zero velocities, gravity -z,
        // yaw error 0, 6d identity columns
        let r = robot();
        let f = static_window_frame(&r.stand_q, 0.79, 0.02);
        let (j, rr) = window_of(&f, NJ).unwrap().unwrap();
        let mut qpos = vec![0f32; WINDOW_FRAMES * QPOS_DIM];
        for k in 0..WINDOW_FRAMES {
            for c in 0..7 {
                qpos[k * QPOS_DIM + c] = rr.row(k)[c] as f32;
            }
            for c in 0..NJ {
                qpos[k * QPOS_DIM + 7 + c] = j.row(k)[c] as f32;
            }
        }
        let idx: Vec<usize> = (0..NJ).collect();
        let z = vec![0f32; NJ];
        let q: Vec<f32> = r.stand_q.iter().map(|v| *v as f32).collect();
        let times = sample_times(50.0);
        let inp = ObsInputs {
            qpos: &qpos,
            times: &times,
            ref_dof_indices: &idx,
            robot_quat: [1.0, 0.0, 0.0, 0.0],
            robot_gyro: [0.0; 3],
            dof_pos: &q,
            dof_vel: &z,
            last_action: &z,
            default_dof_pos: &q,
            yaw_alignment: Some([1.0, 0.0, 0.0, 0.0]),
        };
        let mut out = vec![0f32; OBS_DIM];
        build_observation(&inp, &mut out);
        assert_eq!(&out[0..9], &[0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((out[38] - 0.79).abs() < 1e-6);
        assert_eq!(&out[39..44], &[0.0, 1.0, 0.0, 0.0, -1.0]);
        assert!(out[47..134].iter().all(|v| *v == 0.0));
        let six = &out[OBS_DIM - 6..];
        assert_eq!(six, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        // alignment rule
        let a = yaw_alignment([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]).unwrap(); // robot yaw = pi
        assert!((a[0]).abs() < 1e-6 && (a[3] - 1.0).abs() < 1e-6);
        assert!(yaw_alignment([0.0; 4], [1.0, 0.0, 0.0, 0.0]).is_none());
    }
}
