//! Transport-independent data types shared by every crate.
//!
//! Conventions (identical to the Python reference implementation `holodeploy`):
//! * joint vectors are in *robot joint order* (`RobotSpec::joint_names`; for the
//!   Unitree G1 this is the hardware motor order and the MuJoCo actuator order);
//! * quaternions are `[w, x, y, z]`, Hamilton, unit length;
//! * metres, radians, integer nanoseconds (`stamp_ns`) in the runtime clock.
//!
//! All numeric payloads are `f64`; conversion to `f32` happens only at the
//! inference boundary and when writing recordings.

use std::collections::BTreeMap;

pub type Quat = [f64; 4];
pub type Vec3 = [f64; 3];

pub const QUAT_IDENTITY: Quat = [1.0, 0.0, 0.0, 0.0];

/// Decoded handheld remote / gamepad state (Unitree wireless remote layout).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RemoteState {
    /// Pressed button names: R1 L1 start select R2 L2 F1 F2 A B X Y up right down left.
    pub buttons: Vec<String>,
    pub lx: f64,
    pub ly: f64,
    pub rx: f64,
    pub ry: f64,
}

impl RemoteState {
    pub fn pressed(&self, name: &str) -> bool {
        self.buttons.iter().any(|b| b == name)
    }
}

/// One proprioceptive sample.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RobotState {
    pub stamp_ns: i64,
    pub q: Vec<f64>,
    pub dq: Vec<f64>,
    pub tau: Vec<f64>,
    /// Pelvis IMU orientation (wxyz).
    pub base_quat: Quat,
    /// Pelvis angular velocity, body frame.
    pub base_gyro: Vec3,
    /// Pelvis linear acceleration, body frame.
    pub base_acc: Vec3,
    pub remote: RemoteState,
    pub tick: u64,
    /// Simulation / mocap only; never required by controllers.
    pub base_pos: Option<Vec3>,
    pub base_lin_vel: Option<Vec3>,
    pub motor_temperature: Option<Vec<f64>>,
    /// Real robots only (robot order): motor enable state reported by the motion board
    /// (Unitree `motor_state[i].mode`, 0 = disabled / free). `None` = not reported.
    pub motor_mode: Option<Vec<u8>>,
    /// Real robots only (robot order): motor error flags (Unitree `motorstate`,
    /// 0 = no error). `None` = not reported.
    pub motor_error: Option<Vec<u32>>,
    /// Real robots only (robot order): motor supply voltage [V].
    pub motor_voltage: Option<Vec<f64>>,
    /// Real robots with a BMS topic only: latest battery report. `None` = no BMS sample
    /// received (yet); check `BatteryState::stamp_ns` for staleness.
    pub battery: Option<BatteryState>,
}

/// Battery report (Unitree hg `BmsState_`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BatteryState {
    /// state of charge [%]
    pub soc_pct: f64,
    /// pack voltage [V]: sum of the reported cell voltages (cells in mV)
    pub voltage_v: f64,
    /// CLOCK_MONOTONIC arrival time of the BMS sample
    pub stamp_ns: i64,
}

impl RobotState {
    pub fn num_joints(&self) -> usize {
        self.q.len()
    }

    /// Standing-still state at pose `q` (tests, null HAL).
    pub fn at_pose(q: &[f64]) -> Self {
        let n = q.len();
        Self {
            q: q.to_vec(),
            dq: vec![0.0; n],
            tau: vec![0.0; n],
            base_quat: QUAT_IDENTITY,
            base_acc: [0.0, 0.0, 9.81],
            ..Default::default()
        }
    }
}

/// Low-level PD command in robot joint order:
/// `tau = kp * (q - q_meas) + kd * (dq - dq_meas) + tau_ff`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JointCommand {
    pub q: Vec<f64>,
    pub dq: Vec<f64>,
    pub kp: Vec<f64>,
    pub kd: Vec<f64>,
    pub tau_ff: Vec<f64>,
    pub stamp_ns: i64,
}

impl JointCommand {
    pub fn new(q: Vec<f64>, kp: Vec<f64>, kd: Vec<f64>) -> Self {
        let n = q.len();
        assert!(kp.len() == n && kd.len() == n, "JointCommand size mismatch");
        Self { q, dq: vec![0.0; n], kp, kd, tau_ff: vec![0.0; n], stamp_ns: 0 }
    }

    pub fn zero_torque(n: usize) -> Self {
        Self::new(vec![0.0; n], vec![0.0; n], vec![0.0; n])
    }

    /// kp = 0, kd = `kd`, targets at `q` (or zero).
    pub fn damping(kd: &[f64], q: Option<&[f64]>) -> Self {
        let n = kd.len();
        let q = q.map(|v| v.to_vec()).unwrap_or_else(|| vec![0.0; n]);
        Self::new(q, vec![0.0; n], kd.to_vec())
    }

    pub fn num_joints(&self) -> usize {
        self.q.len()
    }

    pub fn is_finite(&self) -> bool {
        [&self.q, &self.dq, &self.kp, &self.kd, &self.tau_ff]
            .iter()
            .all(|v| v.iter().all(|x| x.is_finite()))
    }
}

/// Rigid pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub pos: Vec3,
    pub quat: Quat,
}

impl Default for Pose {
    fn default() -> Self {
        Self { pos: [0.0; 3], quat: QUAT_IDENTITY }
    }
}

/// VR 3-point targets in the robot root frame. Order everywhere: left wrist,
/// right wrist, head (SONIC convention).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vr3Point {
    pub left_wrist: Pose,
    pub right_wrist: Pose,
    pub head: Pose,
}

impl Vr3Point {
    /// `[lw.pos, rw.pos, head.pos, lw.quat, rw.quat, head.quat]` (9 + 12).
    pub fn to_array(&self) -> [f64; 21] {
        let mut a = [0.0; 21];
        for (i, p) in [self.left_wrist, self.right_wrist, self.head].iter().enumerate() {
            a[3 * i..3 * i + 3].copy_from_slice(&p.pos);
            a[9 + 4 * i..13 + 4 * i].copy_from_slice(&p.quat);
        }
        a
    }

    pub fn from_array(a: &[f64]) -> Self {
        assert!(a.len() >= 21, "vr_3point needs 21 values");
        let pose = |i: usize| Pose {
            pos: [a[3 * i], a[3 * i + 1], a[3 * i + 2]],
            quat: [a[9 + 4 * i], a[10 + 4 * i], a[11 + 4 * i], a[12 + 4 * i]],
        };
        Self { left_wrist: pose(0), right_wrist: pose(1), head: pose(2) }
    }
}

/// Normalised hand command.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HandCommand {
    /// 0 open .. 1 closed
    pub closure: Option<f64>,
    pub joints: Option<Vec<f64>>,
}

/// Planner-style locomotion request (SONIC semantics). Directions are unit
/// vectors in the controller's reference world; `speed`/`height` < 0 mean
/// "mode default".
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocomotionCommand {
    pub mode: i32,
    pub movement: Vec3,
    pub facing: Vec3,
    pub speed: f64,
    pub height: f64,
}

impl Default for LocomotionCommand {
    fn default() -> Self {
        Self { mode: 0, movement: [0.0; 3], facing: [1.0, 0.0, 0.0], speed: -1.0, height: -1.0 }
    }
}

impl LocomotionCommand {
    /// `[mode, movement(3), facing(3), speed, height]`
    pub fn to_array(&self) -> [f64; 9] {
        let m = self.movement;
        let f = self.facing;
        [self.mode as f64, m[0], m[1], m[2], f[0], f[1], f[2], self.speed, self.height]
    }

    pub fn from_array(a: &[f64]) -> Self {
        Self {
            mode: a[0].round() as i32,
            movement: [a[1], a[2], a[3]],
            facing: [a[4], a[5], a[6]],
            speed: a[7],
            height: a[8],
        }
    }
}

/// Encoder-mode hint carried by a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FrameMode {
    /// full-body joint reference (planner or external window)
    #[default]
    G1,
    /// lower body from planner + VR 3-point upper body
    Teleop,
    /// SMPL full-body stream
    Smpl,
    /// no preference / idle
    Idle,
}

impl FrameMode {
    /// Recording / protocol code: g1 0, teleop 1, smpl 2, idle -1.
    pub fn code(self) -> i8 {
        match self {
            FrameMode::G1 => 0,
            FrameMode::Teleop => 1,
            FrameMode::Smpl => 2,
            FrameMode::Idle => -1,
        }
    }
    pub fn from_code(c: i64) -> Self {
        match c {
            0 => FrameMode::G1,
            1 => FrameMode::Teleop,
            2 => FrameMode::Smpl,
            _ => FrameMode::Idle,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            FrameMode::G1 => "g1",
            FrameMode::Teleop => "teleop",
            FrameMode::Smpl => "smpl",
            FrameMode::Idle => "idle",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "g1" => FrameMode::G1,
            "teleop" => FrameMode::Teleop,
            "smpl" => FrameMode::Smpl,
            "idle" => FrameMode::Idle,
            _ => return None,
        })
    }
}

/// Per-frame operator events interpreted by controllers (not FSM events).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameEvents {
    /// Explicit ownership handback from a model-specific external action path.
    pub release_external_action: bool,
    pub reinit_heading: bool,
    pub delta_heading: Option<f64>,
}

/// Row-major 2-D array (T x D) used for reference windows.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Array2 {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Array2 {
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * cols, data.len(), "Array2 shape mismatch");
        Self { rows, cols, data }
    }
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }
    pub fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }
}

/// Exact source IDs of the current reference row; absent for clips / legacy streams.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReferenceIdentity {
    /// True only for a locally synthesized missing slot, never a received packet.
    pub gap_filled: bool,
    pub frame_index: Option<i64>,
    pub source_frame_seq: Option<i64>,
}

/// High-level whole-body command consumed by controllers (`contracts/command_frame.md`).
#[derive(Clone, Debug, PartialEq)]
pub struct CommandFrame {
    /// Versioned brain action. None retains the legacy channel contract.
    pub action: Option<crate::actions::ActionEnvelope>,
    pub action_context: Option<crate::ActionContext>,
    pub stamp_ns: i64,
    pub source: String,
    pub mode: FrameMode,
    /// `[vx, vy, yaw_rate]`, heading frame
    pub velocity: Option<Vec3>,
    pub locomotion: Option<LocomotionCommand>,
    pub base_height: Option<f64>,
    pub vr_3point: Option<Vr3Point>,
    /// T x N future joint positions (robot order), spacing `reference_dt`
    pub joint_reference: Option<Array2>,
    pub joint_velocity_reference: Option<Array2>,
    /// T x 7 future root pose (xyz + wxyz) in a reference world
    pub root_reference: Option<Array2>,
    pub reference_dt: f64,
    pub reference_identity: ReferenceIdentity,
    /// T x 72 (24 joints x xyz), root-local, 50 Hz window
    pub smpl_joints: Option<Array2>,
    /// T x 4
    pub smpl_root_quat: Option<Array2>,
    /// T x 35 (5 points x [xyz, wxyz]) HoloBrain 5-point interface
    pub points5: Option<Array2>,
    pub left_hand: Option<HandCommand>,
    pub right_hand: Option<HandCommand>,
    /// SONIC planner-message extras: 17 frozen upper-body joints (message order)
    pub upper_body_position: Option<Vec<f64>>,
    pub upper_body_velocity: Option<Vec<f64>>,
    /// SMPL mode: 10 x 6 wrist joints (IsaacLab wrist order)
    pub wrist_joints: Option<Array2>,
    pub events: FrameEvents,
    /// Free-form numeric extras (not interpreted by core controllers).
    pub extras: BTreeMap<String, Vec<f64>>,
}

impl Default for CommandFrame {
    fn default() -> Self {
        Self {
            stamp_ns: 0,
            source: "none".into(),
            action: None,
            action_context: None,
            mode: FrameMode::G1,
            velocity: None,
            locomotion: None,
            base_height: None,
            vr_3point: None,
            joint_reference: None,
            joint_velocity_reference: None,
            root_reference: None,
            reference_dt: 0.02,
            reference_identity: ReferenceIdentity::default(),
            smpl_joints: None,
            smpl_root_quat: None,
            points5: None,
            left_hand: None,
            right_hand: None,
            upper_body_position: None,
            upper_body_velocity: None,
            wrist_joints: None,
            events: FrameEvents::default(),
            extras: BTreeMap::new(),
        }
    }
}

impl CommandFrame {
    /// Stand still: planner IDLE, no upper-body target.
    pub fn idle(source: &str) -> Self {
        Self {
            source: source.into(),
            locomotion: Some(LocomotionCommand::default()),
            ..Default::default()
        }
    }

    pub fn has(&self, channel: &str) -> bool {
        match channel {
            "velocity" => self.velocity.is_some(),
            "locomotion" => self.locomotion.is_some(),
            "base_height" => self.base_height.is_some(),
            "vr_3point" => self.vr_3point.is_some(),
            "joint_reference" => self.joint_reference.is_some(),
            "root_reference" => self.root_reference.is_some(),
            "smpl_joints" => self.smpl_joints.is_some(),
            "points5" => self.points5.is_some(),
            "left_hand" => self.left_hand.is_some(),
            "right_hand" => self.right_hand.is_some(),
            _ => false,
        }
    }
}
