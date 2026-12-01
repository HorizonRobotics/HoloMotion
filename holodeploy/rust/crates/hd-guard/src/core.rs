//! [`GuardCore`]: the model-independent half of the control loop. It owns the HAL,
//! the robot FSM and the safety supervisor, computes every non-ACTIVE command
//! (PASSIVE silence, DAMPING / ESTOP damping, STANDUP interpolation, HOLD) itself and
//! passes ACTIVE commands from the policy through the safety filter.
//!
//! The same core runs
//! * embedded in the policy's `ControlLoop` (simulation, lockstep tests, hd-py), driven
//!   synchronously once per tick in the order of the original loop, and
//! * in the `holodeploy-guard` process ([`crate::server::GuardServer`]), driven by its own
//!   clock, with the policy connected over IPC.
//!
//! Latch ([`GuardCore::latch`]): set by a HAL safety latch (command watchdog, remote
//! e-stop), a lost / silent policy, or a policy command timeout. While latched,
//! activation is refused.
//! * HAL latch, or any policy problem while ACTIVE / DAMPING: fault -> ESTOP (damping).
//! * Policy problem while STANDUP / HOLD ([`GuardCore::latch_keep_standing`]): no fault;
//!   the guard finishes the stand-up and keeps holding the stand pose (a robot
//!   standing on the ground would otherwise collapse).
//!
//! Clearing the latch needs an explicit operator action, never a reconnect:
//! * STANDUP from PASSIVE / DAMPING (also re-arms the HAL), or
//! * STANDUP pressed again while in HOLD ("re-arm"), which only works with a healthy
//!   policy session ([`GuardCore::set_policy_healthy`]).
//!
//! The guard reads the remote's `start` (standup) and `L1` (damp) itself from
//! lowstate (rising edges, `guard.remote_buttons`, default on), so a standing robot can
//! be re-stood / damped without a policy process. `A` (activate) always needs a policy.
//!
//! STANDUP / HOLD gains ([`GuardCore::set_controller_gains`], `guard.hold_gains`):
//! STANDUP starts with the stiff `robot.stand_kp / stand_kd` (the robot may be lying
//! damped) and smoothstep-blends them to the controller's own gains (as it commands
//! them, incl. motor gain scales) from `guard.stand_gain_blend_start` of the ramp to its
//! end; HOLD uses the controller gains. HOLD -> ACTIVE therefore switches neither gains
//! nor target (upstream SONIC ramps and waits with the policy gains too). Controller
//! gains that arrive while standing (policy connects after a guard-only standup) are
//! blended in over `guard.gain_blend_s`. Without controller gains (no policy ever said
//! Hello, or `hold_gains: stand`) the stand gains are kept; a lost policy leaves the
//! last known controller gains in place (no jump).

use anyhow::{bail, Result};
use hd_core::config::{as_f64, ValueExt};
use hd_core::{events, JointCommand, RobotInterface, RobotSpec, RobotState};
use serde_yaml::Value;

use crate::fsm::{Mode, RobotFsm, Transition};
use crate::pico_estop::{PicoEstop, PicoEstopConfig, PicoStats, PicoStatus};
use crate::safety::SafetySupervisor;

/// Guard settings: `runtime:` keys shared with the single-process loop plus the
/// `guard:` section.
#[derive(Clone, Debug, PartialEq)]
pub struct GuardConfig {
    /// `runtime.control_hz` (default: the policy's `Hello::control_hz` / controller rate)
    pub control_hz: Option<f64>,
    /// `runtime.activate_max_error_rad` (0.5): max leg joint error vs default pose to activate
    pub activate_max_error_rad: f64,
    /// `runtime.shutdown_damp_s` (0.5): damping time before closing a real transport
    pub shutdown_damp_s: f64,
    /// `runtime.safety`: overrides of `robot.safety`
    pub safety: Option<Value>,
    /// `guard.command_timeout_s` (3 control periods): max age of the latest policy
    /// command while ACTIVE (process mode) before the guard damps and latches
    pub command_timeout_s: Option<f64>,
    /// `guard.heartbeat_timeout_s` (0.1): max silence of a connected policy
    pub heartbeat_timeout_s: f64,
    /// `guard.max_default_q_dev_rad` (0.6): max |default_q - robot.stand_q| accepted
    /// from a policy's Hello (the STANDUP / HOLD target)
    pub max_default_q_dev_rad: f64,
    /// `guard.max_command_lag` (1): a command may answer a State at most this many
    /// ticks old
    pub max_command_lag: u64,
    /// `guard.remote_buttons` (true): the guard itself handles rising edges of the
    /// remote's `start` (standup / re-arm) and `L1` (damp) from lowstate
    pub remote_buttons: bool,
    /// `guard.motor_check` (true): motor health from lowstate (only HALs that report
    /// it, i.e. real robots): refuse STANDUP / ACTIVATE on motor errors, refuse ACTIVATE
    /// with disabled motors, and damp + latch while commanding torque when a motor
    /// stays disabled or in error. See [`GuardCore::motor_health`].
    pub motor_check: bool,
    /// `guard.motor_mode_check` (true): also supervise the enable state
    /// (`motor_state.mode`). Off for SONIC's MuJoCo DDS simulator, which leaves the
    /// field 0 for every motor (error flags are still checked).
    pub motor_mode_check: bool,
    /// `guard.motor_disabled_timeout_s` (0.2): a motor may report disabled (mode 0)
    /// this long while STANDUP / HOLD / ACTIVE command torque (the board enables the
    /// motors a few ms after the first command)
    pub motor_disabled_timeout_s: f64,
    /// `guard.motor_error_timeout_s` (0.1): a motor error flag must persist this long
    /// while commanding torque before the guard damps (ignores single-sample glitches)
    pub motor_error_timeout_s: f64,
    /// `guard.motor_error_mask` (0xFFFFFFFF): bits of Unitree `motorstate` treated as
    /// errors
    pub motor_error_mask: u32,
    /// `guard.hold_gains` (`controller`): PD gains of HOLD and the end of STANDUP:
    /// `controller` = the controller's own gains once known (see the module docs),
    /// `stand` = always `robot.stand_kp / stand_kd`
    pub hold_gains: String,
    pub hold_torque_continuity: bool,
    /// `guard.stand_gain_blend_start` (0.6): fraction of `stand_duration_s` after which
    /// STANDUP blends from the stand gains to the controller gains (in [0, 1))
    pub stand_gain_blend_start: f64,
    /// `guard.gain_blend_s` (1.0): blend time when the HOLD / STANDUP gains change while
    /// standing (controller gains arrive or change with a new policy session)
    pub gain_blend_s: f64,
    /// `guard.foreign_lowcmd_check` (true): a lowcmd sample on the bus that the HAL did
    /// not publish ([`RobotInterface::foreign_command_samples`]) while the guard
    /// commands the robot (STANDUP / HOLD / ACTIVE / DAMPING) -> fault + latch; in
    /// PASSIVE it blocks STANDUP for 1 s after the last such sample.
    pub foreign_lowcmd_check: bool,
    /// `guard.battery_min_soc` (20 %): STANDUP and ACTIVATE are refused while a fresh
    /// battery report is below this. Never damps a running robot.
    pub battery_min_soc: f64,
    /// `guard.battery_warn_soc` (30 %): operator warning (once per crossing).
    pub battery_warn_soc: f64,
    /// `guard.battery_required` (false): refuse STANDUP / ACTIVATE without a fresh
    /// battery report (enable once the robot's BMS topic is confirmed).
    pub battery_required: bool,
    /// `guard.battery_max_age_s` (5): older battery reports count as missing.
    pub battery_max_age_s: f64,
    /// `guard.activate_max_tilt_rad` (0.15): ACTIVATE is refused while the pelvis is
    /// tilted more than this (<= 0 = off). On the gantry (2026-10-09) a robot hanging
    /// 0.19-0.35 rad askew made HoloMotion swing its legs at 9-15 rad/s to level the
    /// body right after activation; upright activations (<= 0.06 rad) stayed < 1.1 rad/s.
    pub activate_max_tilt_rad: f64,
    /// `guard.pico_estop` (disabled by default): HoloMotion Operator's PICO e-stop (R3)
    /// read from its shared memory; a press = ESTOP + latch in any mode but PASSIVE.
    /// See [`crate::pico_estop`].
    pub pico_estop: PicoEstopConfig,
}

impl Default for GuardConfig {
    fn default() -> Self {
        Self {
            control_hz: None,
            activate_max_error_rad: 0.5,
            shutdown_damp_s: 0.5,
            safety: None,
            command_timeout_s: None,
            heartbeat_timeout_s: 0.1,
            max_default_q_dev_rad: 0.6,
            max_command_lag: 1,
            remote_buttons: true,
            motor_check: true,
            motor_mode_check: true,
            motor_disabled_timeout_s: 0.2,
            motor_error_timeout_s: 0.1,
            motor_error_mask: u32::MAX,
            hold_gains: "controller".into(),
            hold_torque_continuity: false,
            stand_gain_blend_start: 0.6,
            gain_blend_s: 1.0,
            foreign_lowcmd_check: true,
            battery_min_soc: 20.0,
            battery_warn_soc: 30.0,
            battery_required: false,
            battery_max_age_s: 5.0,
            activate_max_tilt_rad: 0.15,
            pico_estop: PicoEstopConfig::default(),
        }
    }
}

impl GuardConfig {
    /// From the profile's `runtime:` and `guard:` mappings (Null = defaults).
    pub fn from_values(runtime: &Value, guard: &Value) -> Self {
        let d = Self::default();
        Self {
            control_hz: runtime.at("control_hz").and_then(as_f64),
            activate_max_error_rad: runtime.f64_or("activate_max_error_rad", d.activate_max_error_rad),
            shutdown_damp_s: runtime.f64_or("shutdown_damp_s", d.shutdown_damp_s),
            safety: runtime.at("safety").filter(|v| v.is_mapping()).cloned(),
            command_timeout_s: guard.at("command_timeout_s").and_then(as_f64),
            heartbeat_timeout_s: guard.f64_or("heartbeat_timeout_s", d.heartbeat_timeout_s),
            max_default_q_dev_rad: guard.f64_or("max_default_q_dev_rad", d.max_default_q_dev_rad),
            max_command_lag: guard.i64_or("max_command_lag", d.max_command_lag as i64).max(0) as u64,
            remote_buttons: guard.bool_or("remote_buttons", d.remote_buttons),
            motor_check: guard.bool_or("motor_check", d.motor_check),
            motor_mode_check: guard.bool_or("motor_mode_check", d.motor_mode_check),
            motor_disabled_timeout_s: guard.f64_or("motor_disabled_timeout_s", d.motor_disabled_timeout_s),
            motor_error_timeout_s: guard.f64_or("motor_error_timeout_s", d.motor_error_timeout_s),
            motor_error_mask: guard
                .i64_or("motor_error_mask", d.motor_error_mask as i64)
                .clamp(0, u32::MAX as i64) as u32,
            hold_gains: guard.str_or("hold_gains", &d.hold_gains).to_string(),
            hold_torque_continuity: guard.bool_or("hold_torque_continuity", d.hold_torque_continuity),
            stand_gain_blend_start: guard.f64_or("stand_gain_blend_start", d.stand_gain_blend_start),
            gain_blend_s: guard.f64_or("gain_blend_s", d.gain_blend_s),
            foreign_lowcmd_check: guard.bool_or("foreign_lowcmd_check", d.foreign_lowcmd_check),
            battery_min_soc: guard.f64_or("battery_min_soc", d.battery_min_soc),
            battery_warn_soc: guard.f64_or("battery_warn_soc", d.battery_warn_soc),
            battery_required: guard.bool_or("battery_required", d.battery_required),
            battery_max_age_s: guard.f64_or("battery_max_age_s", d.battery_max_age_s),
            activate_max_tilt_rad: guard.f64_or("activate_max_tilt_rad", d.activate_max_tilt_rad),
            pico_estop: PicoEstopConfig::from_value(guard.at("pico_estop").unwrap_or(&Value::Null)),
        }
    }

    /// Effective policy command timeout at `control_hz`.
    pub fn command_timeout(&self, control_hz: f64) -> f64 {
        self.command_timeout_s.unwrap_or(3.0 / control_hz)
    }
}

/// Result of [`GuardCore::handle_event`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EventOutcome {
    pub transition: Option<Transition>,
    /// `Some(reason)` when the event was refused (activation gate, latch, ...)
    pub refused: Option<String>,
}

/// Motor health from the latest state ([`GuardCore::motor_health`]). Empty when the
/// HAL reports no motor health (simulation, null HAL).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MotorHealth {
    /// whether the state carried motor health at all
    pub reported: bool,
    /// joints whose motor reports disabled (mode 0)
    pub disabled: Vec<usize>,
    /// joints with (masked) error flags: (joint, flags)
    pub errors: Vec<(usize, u32)>,
    /// lowest motor supply voltage [V] (NaN = not reported)
    pub min_voltage: f64,
}

impl MotorHealth {
    pub fn ok(&self) -> bool {
        self.disabled.is_empty() && self.errors.is_empty()
    }

    /// `"waist_pitch_joint=0x200, ..."` (at most 4 joints)
    pub fn describe_errors(&self, names: &[String]) -> String {
        let items = self.errors.iter().map(|&(j, e)| format!("{}=0x{e:x}", joint_name(names, j)));
        describe(items, self.errors.len())
    }

    /// `"left_hip_pitch_joint, ..."` (at most 4 joints)
    pub fn describe_disabled(&self, names: &[String]) -> String {
        describe(self.disabled.iter().map(|&j| joint_name(names, j).to_string()), self.disabled.len())
    }
}

fn joint_name(names: &[String], j: usize) -> &str {
    names.get(j).map(String::as_str).unwrap_or("?")
}

fn describe(items: impl Iterator<Item = String>, n: usize) -> String {
    let mut s: Vec<String> = items.take(4).collect();
    if n > 4 {
        s.push(format!("... ({n} joints)"));
    }
    s.join(", ")
}

/// Gain blend started while standing ([`GuardCore::set_controller_gains`]).
#[derive(Clone, Debug)]
struct GainBlend {
    kp0: Vec<f64>,
    kd0: Vec<f64>,
    /// guard clock at the first command of the blend
    t0: Option<f64>,
}

fn smoothstep(a: f64) -> f64 {
    let a = a.clamp(0.0, 1.0);
    a * a * (3.0 - 2.0 * a)
}

/// `a + t (b - a)`: exactly `a` for `t = 0` or `a == b`.
fn lerp(a: &[f64], b: &[f64], t: f64) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + t * (y - x)).collect()
}

/// The guard core. See the module docs.
pub struct GuardCore {
    robot: RobotSpec,
    hal: Box<dyn RobotInterface>,
    cfg: GuardConfig,
    fsm: RobotFsm,
    safety: SafetySupervisor,
    target_q: Vec<f64>,
    stand_from: Option<Vec<f64>>,
    /// `guard.hold_gains: controller`
    use_ctrl_gains: bool,
    /// controller PD gains (kp, kd) as commanded, robot order; None = unknown
    ctrl_gains: Option<(Vec<f64>, Vec<f64>)>,
    /// gains of the last STANDUP / HOLD command before the torque limit (None after
    /// any other mode)
    last_gains: Option<(Vec<f64>, Vec<f64>)>,
    /// running blend from these gains to the current HOLD / STANDUP gains
    gain_blend: Option<GainBlend>,
    state: Option<RobotState>,
    last_cmd: Option<JointCommand>,
    clamped: u32,
    torque_limited: u32,
    latch: Option<String>,
    latch_count: u64,
    last_fault: Option<String>,
    active_epoch: u64,
    pending: Vec<Transition>,
    /// operator-facing messages (refusals, latch set / cleared), drained by the owner
    messages: Vec<String>,
    policy_healthy: bool,
    /// remote buttons held in the previous tick (bit 0 start, bit 1 L1)
    prev_buttons: u8,
    /// first time (guard clock) a motor was seen disabled / in error while torque was
    /// commanded; cleared when healthy or not commanding torque
    motor_disabled_since: Option<f64>,
    motor_error_since: Option<f64>,
    motor_faults: u64,
    /// foreign lowcmd samples seen so far, last time one arrived, faults raised
    foreign_seen: u64,
    foreign_last: f64,
    foreign_faults: u64,
    battery_warned: bool,
    /// `guard.pico_estop` reader (None = disabled)
    pico: Option<PicoEstop>,
    verbose: bool,
    started: bool,
    shut_down: bool,
}

impl GuardCore {
    /// `target_q`: STANDUP / HOLD target (controller default pose); validated.
    pub fn new(robot: RobotSpec, hal: Box<dyn RobotInterface>, target_q: Vec<f64>, cfg: GuardConfig) -> Result<Self> {
        let fsm = RobotFsm::new(robot.safety_f64("stand_duration_s", 3.0), robot.safety_f64("estop_damping_s", 2.0));
        let safety = SafetySupervisor::new(&robot, cfg.safety.as_ref());
        let use_ctrl_gains = match cfg.hold_gains.as_str() {
            "controller" => true,
            "stand" => false,
            other => bail!("guard.hold_gains must be 'controller' or 'stand' (got '{other}')"),
        };
        let b = cfg.stand_gain_blend_start;
        if !(0.0..1.0).contains(&b) {
            bail!("guard.stand_gain_blend_start must be in [0, 1) (got {b})");
        }
        if !(cfg.gain_blend_s >= 0.0 && cfg.gain_blend_s.is_finite()) {
            bail!("guard.gain_blend_s must be >= 0 (got {})", cfg.gain_blend_s);
        }
        let pico = if cfg.pico_estop.enabled { Some(PicoEstop::new(cfg.pico_estop.clone())?) } else { None };
        let mut g = Self {
            target_q: robot.stand_q.clone(),
            robot,
            hal,
            cfg,
            fsm,
            safety,
            stand_from: None,
            use_ctrl_gains,
            ctrl_gains: None,
            last_gains: None,
            gain_blend: None,
            state: None,
            last_cmd: None,
            clamped: 0,
            torque_limited: 0,
            latch: None,
            latch_count: 0,
            last_fault: None,
            active_epoch: 0,
            pending: vec![],
            messages: vec![],
            policy_healthy: true,
            prev_buttons: 0,
            motor_disabled_since: None,
            motor_error_since: None,
            motor_faults: 0,
            foreign_seen: 0,
            foreign_last: f64::NEG_INFINITY,
            foreign_faults: 0,
            battery_warned: false,
            pico,
            verbose: true,
            started: false,
            shut_down: false,
        };
        g.set_target_q(&target_q, f64::INFINITY)?;
        Ok(g)
    }

    pub fn set_verbose(&mut self, on: bool) {
        self.verbose = on;
    }

    /// Replace the STANDUP / HOLD target (policy Hello). Must have the robot's joint
    /// count, lie within the joint limits and within `max_dev` of `robot.stand_q`.
    pub fn set_target_q(&mut self, q: &[f64], max_dev: f64) -> Result<()> {
        let n = self.robot.num_joints();
        if q.len() != n {
            bail!("default pose has {} joints, robot {} has {n}", q.len(), self.robot.name);
        }
        for (i, &x) in q.iter().enumerate() {
            let name = &self.robot.joint_names[i];
            if !x.is_finite() || x < self.robot.q_min[i] || x > self.robot.q_max[i] {
                bail!("default pose {name}={x:.3} outside joint limits");
            }
            let dev = (x - self.robot.stand_q[i]).abs();
            if dev > max_dev {
                bail!("default pose {name} deviates {dev:.2} rad from the robot stand pose (max {max_dev:.2})");
            }
        }
        self.target_q = q.to_vec();
        Ok(())
    }

    /// Validate controller gains for [`set_controller_gains`](Self::set_controller_gains):
    /// the robot's joint count, finite, kp in (0, `max_kp`], kd in [0, `max_kd`].
    pub fn check_controller_gains(&self, kp: &[f64], kd: &[f64]) -> Result<()> {
        let n = self.robot.num_joints();
        if kp.len() != n || kd.len() != n {
            let (np, nd, name) = (kp.len(), kd.len(), &self.robot.name);
            bail!("controller gains have {np}/{nd} joints (kp/kd), robot {name} has {n}");
        }
        let (max_kp, max_kd) = (self.safety.cfg.max_kp, self.safety.cfg.max_kd);
        for i in 0..n {
            let name = &self.robot.joint_names[i];
            if !(kp[i] > 0.0 && kp[i] <= max_kp) {
                bail!("controller kp {name}={} outside (0, {max_kp}]", kp[i]);
            }
            if !(kd[i] >= 0.0 && kd[i] <= max_kd) {
                bail!("controller kd {name}={} outside [0, {max_kd}]", kd[i]);
            }
        }
        Ok(())
    }

    /// The controller's PD gains as it commands them (policy Hello /
    /// `ControllerInfo`, incl. motor gain scales), validated
    /// ([`check_controller_gains`](Self::check_controller_gains)). Used for HOLD and
    /// the end of STANDUP (module docs). New gains while STANDUP / HOLD command
    /// different ones are blended in over `guard.gain_blend_s`.
    pub fn set_controller_gains(&mut self, kp: &[f64], kd: &[f64]) -> Result<()> {
        self.check_controller_gains(kp, kd)?;
        if self.ctrl_gains.as_ref().is_some_and(|(p, d)| p == kp && d == kd) {
            return Ok(());
        }
        self.ctrl_gains = Some((kp.to_vec(), kd.to_vec()));
        if !self.use_ctrl_gains {
            return Ok(());
        }
        if let Some((kp0, kd0)) = self.last_gains.clone() {
            if matches!(self.fsm.mode, Mode::Standup | Mode::Hold) && (kp0 != kp || kd0 != kd) {
                let s = self.cfg.gain_blend_s;
                let m = self.fsm.mode.name();
                self.log(&format!("{m}: blending to the controller gains over {s:.1} s"));
                self.gain_blend = Some(GainBlend { kp0, kd0, t0: None });
            }
        }
        Ok(())
    }

    /// Controller gains (kp, kd) in use for HOLD, if known.
    pub fn controller_gains(&self) -> Option<(&[f64], &[f64])> {
        self.ctrl_gains.as_ref().map(|(p, d)| (p.as_slice(), d.as_slice()))
    }

    /// STANDUP / HOLD gains before the torque limit. `ramp`: STANDUP progress in
    /// [0, 1] (None = HOLD).
    fn stand_hold_gains(&mut self, ramp: Option<f64>, now: f64) -> (Vec<f64>, Vec<f64>) {
        let (sp, sd) = (&self.robot.stand_kp, &self.robot.stand_kd);
        let (mut kp, mut kd) = match (self.ctrl_gains.as_ref().filter(|_| self.use_ctrl_gains), ramp) {
            (None, _) => (sp.clone(), sd.clone()),
            (Some((cp, cd)), Some(x)) if x < 1.0 => {
                let b = self.cfg.stand_gain_blend_start;
                let a = smoothstep((x - b) / (1.0 - b));
                (lerp(sp, cp, a), lerp(sd, cd, a))
            }
            (Some((cp, cd)), _) => (cp.clone(), cd.clone()),
        };
        if let Some(bl) = &mut self.gain_blend {
            let t0 = *bl.t0.get_or_insert(now);
            let s = self.cfg.gain_blend_s;
            let a = if s > 0.0 { (now - t0) / s } else { 1.0 };
            if a >= 1.0 - 1e-6 {
                // done (tolerates the float clock): exactly the target gains from here
                self.gain_blend = None;
            } else {
                let a = smoothstep(a);
                kp = lerp(&bl.kp0, &kp, a);
                kd = lerp(&bl.kd0, &kd, a);
            }
        }
        self.last_gains = Some((kp.clone(), kd.clone()));
        (kp, kd)
    }

    // ------------------------------------------------------------------ accessors
    pub fn robot(&self) -> &RobotSpec {
        &self.robot
    }
    pub fn config(&self) -> &GuardConfig {
        &self.cfg
    }
    pub fn fsm(&self) -> &RobotFsm {
        &self.fsm
    }
    pub fn mode(&self) -> Mode {
        self.fsm.mode
    }
    pub fn safety(&self) -> &SafetySupervisor {
        &self.safety
    }
    pub fn target_q(&self) -> &[f64] {
        &self.target_q
    }
    pub fn state(&self) -> Option<&RobotState> {
        self.state.as_ref()
    }
    /// Last post-filter command written to the HAL (None when nothing was commanded).
    pub fn last_cmd(&self) -> Option<&JointCommand> {
        self.last_cmd.as_ref()
    }
    pub fn clamped_joints(&self) -> u32 {
        self.clamped
    }
    /// Joints whose STANDUP / HOLD gains were torque-limited in the last command.
    pub fn torque_limited_joints(&self) -> u32 {
        self.torque_limited
    }
    pub fn latch(&self) -> Option<&str> {
        self.latch.as_deref()
    }
    pub fn latch_count(&self) -> u64 {
        self.latch_count
    }
    pub fn last_fault(&self) -> Option<&str> {
        self.last_fault.as_deref()
    }
    pub fn active_epoch(&self) -> u64 {
        self.active_epoch
    }
    /// Motor faults detected while commanding torque (damp + latch), total.
    pub fn motor_faults(&self) -> u64 {
        self.motor_faults
    }
    /// Foreign lowcmd samples seen (cumulative) and faults they caused.
    pub fn foreign_lowcmd(&self) -> (u64, u64) {
        (self.foreign_seen, self.foreign_faults)
    }

    /// PICO e-stop reader (`guard.pico_estop.enabled`), if enabled.
    pub fn pico_estop(&self) -> Option<&PicoEstop> {
        self.pico.as_ref()
    }

    /// PICO e-stop reader status and counters, if enabled.
    pub fn pico_estop_stats(&self) -> Option<(Option<PicoStatus>, PicoStats)> {
        self.pico.as_ref().map(|p| (p.status(), p.stats()))
    }

    /// Latest battery report if not older than `battery_max_age_s` at `now` (s,
    /// CLOCK_MONOTONIC).
    pub fn battery(&self, now: f64) -> Option<hd_core::BatteryState> {
        let b = self.state.as_ref()?.battery?;
        (now - b.stamp_ns as f64 * 1e-9 <= self.cfg.battery_max_age_s).then_some(b)
    }

    /// `Err(reason)` when the battery forbids standing up / activating.
    fn battery_check(&self, now: f64) -> Result<(), String> {
        match self.battery(now) {
            Some(b) if b.soc_pct < self.cfg.battery_min_soc => Err(format!(
                "battery {:.0} % < {:.0} % (guard.battery_min_soc): swap the battery",
                b.soc_pct, self.cfg.battery_min_soc
            )),
            None if self.cfg.battery_required => Err("no battery report (guard.battery_required)".into()),
            _ => Ok(()),
        }
    }

    /// Motor health of the latest state (robot joints only, error flags masked by
    /// `guard.motor_error_mask`).
    pub fn motor_health(&self) -> MotorHealth {
        let mut h = MotorHealth { min_voltage: f64::NAN, ..Default::default() };
        let Some(st) = &self.state else { return h };
        let n = self.robot.num_joints();
        if let Some(m) = &st.motor_mode {
            h.reported = true;
            if self.cfg.motor_mode_check {
                h.disabled = m.iter().take(n).enumerate().filter(|(_, &x)| x == 0).map(|(i, _)| i).collect();
            }
        }
        if let Some(e) = &st.motor_error {
            h.reported = true;
            let mask = self.cfg.motor_error_mask;
            h.errors =
                e.iter().take(n).enumerate().filter(|(_, &x)| x & mask != 0).map(|(i, &x)| (i, x & mask)).collect();
        }
        if let Some(v) = &st.motor_voltage {
            h.min_voltage = v.iter().take(n).copied().fold(f64::NAN, f64::min);
        }
        h
    }
    pub fn hal(&self) -> &dyn RobotInterface {
        self.hal.as_ref()
    }
    pub fn hal_mut(&mut self) -> &mut dyn RobotInterface {
        self.hal.as_mut()
    }
    pub fn lockstep(&self) -> bool {
        self.hal.lockstep()
    }

    /// Transitions since the last call (in order).
    pub fn take_transitions(&mut self) -> Vec<Transition> {
        std::mem::take(&mut self.pending)
    }

    /// Operator messages since the last call.
    pub fn take_messages(&mut self) -> Vec<String> {
        std::mem::take(&mut self.messages)
    }

    /// Whether a policy session is connected and its heartbeat fresh (process mode);
    /// embedded guards are always healthy. Needed to re-arm in HOLD.
    pub fn set_policy_healthy(&mut self, on: bool) {
        self.policy_healthy = on;
    }

    pub fn policy_healthy(&self) -> bool {
        self.policy_healthy
    }

    fn log(&mut self, msg: &str) {
        // never prints from here (real-time thread): the owner drains `take_messages`
        if self.verbose {
            self.messages.push(msg.to_string());
        }
    }

    // ------------------------------------------------------------------ lifecycle
    pub fn start(&mut self) -> Result<()> {
        if !self.started {
            self.hal.start()?;
            self.started = true;
        }
        Ok(())
    }

    /// Latest state from the HAL (cached for this tick).
    pub fn read_state(&mut self) -> Option<&RobotState> {
        self.state = self.hal.read_state();
        self.state.as_ref()
    }

    /// Lockstep HALs: advance simulated time.
    pub fn step(&mut self, dt: f64) {
        self.hal.step(dt);
    }

    fn on_transition(&mut self, tr: Option<Transition>) -> Option<Transition> {
        let tr = tr?;
        self.hal.notify_mode(tr.dst.name());
        match tr.dst {
            Mode::Standup => {
                if let Some(st) = &self.state {
                    let mut start = st.q.clone();
                    if tr.src == Mode::Active && self.cfg.hold_torque_continuity {
                        if let Some(command) = self.last_cmd.as_ref().filter(|command| {
                            command.dq.len() == start.len()
                                && command.tau_ff.len() == start.len()
                                && command.is_finite()
                        }) {
                            for (joint, position) in start.iter_mut().enumerate() {
                                let proportional = self.robot.stand_kp[joint];
                                if proportional > 0.0 {
                                    let torque = command.kp[joint] * (command.q[joint] - st.q[joint])
                                        + command.kd[joint] * (command.dq[joint] - st.dq[joint])
                                        + command.tau_ff[joint];
                                    let effort = self.robot.effort_limit[joint];
                                    let torque = torque.clamp(-effort, effort);
                                    *position +=
                                        (torque + self.robot.stand_kd[joint] * st.dq[joint]) / proportional;
                                }
                            }
                        }
                    }
                    self.stand_from = Some(start);
                }
                // the ramp starts from the stand gains (module docs)
                self.gain_blend = None;
                self.last_gains = None;
            }
            Mode::Active => {
                self.active_epoch += 1;
                self.safety.reset();
            }
            _ => {}
        }
        self.pending.push(tr.clone());
        Some(tr)
    }

    /// Activation gate: leg joints (first 12) within `activate_max_error_rad`.
    pub fn can_activate(&self, st: &RobotState) -> (bool, String) {
        let n = st.q.len().min(self.target_q.len()).min(12);
        let mut j = 0;
        let mut worst = f64::NEG_INFINITY;
        for i in 0..n {
            let e = (st.q[i] - self.target_q[i]).abs();
            if e > worst || e.is_nan() {
                worst = e;
                j = i;
            }
        }
        // NaN errors refuse activation
        let within = worst <= self.cfg.activate_max_error_rad;
        if n > 0 && !within {
            let name = self.robot.joint_names.get(j).map(String::as_str).unwrap_or("?");
            return (false, format!("{name} off default by {worst:.2} rad"));
        }
        let max_tilt = self.cfg.activate_max_tilt_rad;
        if max_tilt > 0.0 {
            let g = hd_core::math::gravity_in_body(st.base_quat);
            let tilt = (-g[2]).clamp(-1.0, 1.0).acos();
            // NaN refuses too
            if tilt.is_nan() || tilt > max_tilt {
                return (
                    false,
                    format!("body tilted {tilt:.2} rad > {max_tilt:.2} (guard.activate_max_tilt_rad): level the robot first"),
                );
            }
        }
        (true, String::new())
    }

    /// Operator FSM event. `policy_ready` is the policy's activation readiness
    /// (`Controller::activation_ready`), only consulted for `activate`.
    pub fn handle_event(&mut self, ev: &str, now: f64, policy_ready: Result<(), String>) -> EventOutcome {
        let mut out = EventOutcome::default();
        if !events::FSM.contains(&ev) {
            return out;
        }
        let mode = self.fsm.mode;
        if ev == events::STANDUP && mode == Mode::Hold && self.latch.is_some() {
            // explicit re-arm while standing: the latch was set without a fault
            if !self.policy_healthy {
                let r = "re-arm refused: no healthy policy session".to_string();
                self.log(&r);
                out.refused = Some(r);
                return out;
            }
            let l = self.latch.take().unwrap_or_default();
            self.log(&format!("latch cleared by standup in HOLD (re-arm; was: {l})"));
            return out;
        }
        if ev == events::STANDUP && matches!(mode, Mode::Passive | Mode::Damping) {
            let pre = if self.cfg.foreign_lowcmd_check && now - self.foreign_last < 1.0 {
                Err("another process is publishing lowcmd".to_string())
            } else {
                self.battery_check(now)
            };
            if let Err(why) = pre {
                let r = format!("standup refused: {why}");
                self.log(&r);
                out.refused = Some(r);
                return out;
            }
            // a motor in error would not follow the stand-up (disabled motors are fine
            // here: the board enables them on the first command; check_motors watches)
            let h = if self.cfg.motor_check { self.motor_health() } else { MotorHealth::default() };
            if !h.errors.is_empty() {
                let errs = h.describe_errors(&self.robot.joint_names);
                let r = format!("standup refused: motor error: {errs} (power-cycle the robot)");
                self.log(&r);
                out.refused = Some(r);
                return out;
            }
            // re-arm transport + guard latches; refuse while the e-stop is still held
            if let Err(why) = self.hal.rearm() {
                let r = format!("standup refused: {why}");
                self.log(&r);
                out.refused = Some(r);
                return out;
            }
            if let Some(l) = self.latch.take() {
                self.log(&format!("latch cleared by standup (was: {l})"));
            }
        }
        let (ok, why) = if ev == events::ACTIVATE {
            match (&policy_ready, &self.state) {
                (Err(why), _) => (false, why.clone()),
                (Ok(()), Some(s)) => self.can_activate(s),
                (Ok(()), None) => (false, "no robot state".to_string()),
            }
        } else {
            (true, String::new())
        };
        let (ok, why) = if ev == events::ACTIVATE && ok && self.latch.is_some() {
            (false, format!("latched: {} (re-arm: press start in HOLD)", self.latch.as_deref().unwrap_or("")))
        } else if ev == events::ACTIVATE && ok && !self.policy_healthy {
            (false, "no healthy policy session".to_string())
        } else if let (true, true, Err(why)) = (ev == events::ACTIVATE, ok, self.battery_check(now)) {
            (false, why)
        } else if ev == events::ACTIVATE && ok && self.cfg.motor_check && !self.motor_health().ok() {
            let h = self.motor_health();
            let names = &self.robot.joint_names;
            let why = if !h.errors.is_empty() {
                format!("motor error: {}", h.describe_errors(names))
            } else {
                format!("motors disabled: {}", h.describe_disabled(names))
            };
            (false, why)
        } else {
            (ok, why)
        };
        let tr = self.fsm.handle(ev, now, ok, &why);
        if ev == events::ACTIVATE && !ok && mode == Mode::Hold {
            let r = format!("activate refused: {why}");
            self.log(&r);
            out.refused = Some(r);
        } else if ev == events::ACTIVATE && mode != Mode::Hold && mode != Mode::Active {
            // the FSM only activates from HOLD; say so instead of dropping it silently
            let r = format!("activate ignored in {}: stand up first (remote start)", mode.name());
            self.log(&r);
            out.refused = Some(r);
        }
        out.transition = self.on_transition(tr);
        out
    }

    /// Safety fault -> ESTOP (no-op in ESTOP / PASSIVE).
    pub fn fault(&mut self, now: f64, reason: &str) -> Option<Transition> {
        if !matches!(self.fsm.mode, Mode::Estop | Mode::Passive) {
            self.last_fault = Some(reason.to_string());
        }
        let tr = self.fsm.fault(now, reason);
        self.on_transition(tr)
    }

    /// Fault + latch (cleared only by an operator STANDUP). A latch while PASSIVE is
    /// still recorded so that the reason is visible and standup re-arms the HAL.
    pub fn latch_fault(&mut self, now: f64, reason: &str) -> Option<Transition> {
        if self.latch.is_none() {
            self.latch_count += 1;
            self.log(&format!("LATCH: {reason}"));
            self.latch = Some(reason.to_string());
        }
        self.last_fault = Some(reason.to_string());
        let tr = self.fsm.fault(now, reason);
        self.on_transition(tr)
    }

    /// Latch WITHOUT a fault: the guard keeps doing what it does (STANDUP completes,
    /// HOLD keeps holding). Used for policy problems while standing.
    pub fn latch_keep_standing(&mut self, reason: &str) {
        if self.latch.is_none() {
            self.latch_count += 1;
            self.log(&format!("LATCH (keep standing, activation blocked): {reason}"));
            self.latch = Some(reason.to_string());
        }
        self.last_fault = Some(reason.to_string());
    }

    /// Policy lost / silent / command timeout: ACTIVE and DAMPING damp (fault -> ESTOP)
    /// and latch; STANDUP / HOLD keep standing and latch; PASSIVE / ESTOP only latch.
    pub fn policy_problem(&mut self, now: f64, reason: &str) -> Option<Transition> {
        match self.fsm.mode {
            Mode::Standup | Mode::Hold => {
                self.latch_keep_standing(reason);
                None
            }
            _ => self.latch_fault(now, reason),
        }
    }

    /// Per-tick motor supervision while STANDUP / HOLD / ACTIVE command torque: a motor
    /// that stays disabled (`motor_disabled_timeout_s`) or in error
    /// (`motor_error_timeout_s`) -> fault + latch (damping, kp = 0). Otherwise the guard
    /// would keep sending stand gains to a board that ignores them, and a motor that
    /// re-enables later would snap to a target far from the measured pose.
    fn check_motors(&mut self, now: f64) -> Option<Transition> {
        let torque = matches!(self.fsm.mode, Mode::Standup | Mode::Hold | Mode::Active);
        let h = if self.cfg.motor_check && torque { self.motor_health() } else { MotorHealth::default() };
        let since = |slot: &mut Option<f64>, bad: bool| -> f64 {
            if !bad {
                *slot = None;
                return 0.0;
            }
            now - *slot.get_or_insert(now)
        };
        let t_err = since(&mut self.motor_error_since, !h.errors.is_empty());
        let t_dis = since(&mut self.motor_disabled_since, !h.disabled.is_empty());
        let names = &self.robot.joint_names;
        let reason = if !h.errors.is_empty() && t_err >= self.cfg.motor_error_timeout_s {
            format!("motor error: {}", h.describe_errors(names))
        } else if !h.disabled.is_empty() && t_dis >= self.cfg.motor_disabled_timeout_s {
            let mode = self.fsm.mode.name();
            format!("motors disabled by the motion board: {} (commanded {mode})", h.describe_disabled(names))
        } else {
            return None;
        };
        self.motor_faults += 1;
        self.motor_error_since = None;
        self.motor_disabled_since = None;
        self.latch_fault(now, &reason)
    }

    /// Rising edges of the remote's `start` / `L1` in the latest state (guard-side
    /// operator buttons, independent of the policy process).
    fn remote_buttons(&mut self, now: f64) -> Vec<Transition> {
        let mut out = vec![];
        if !self.cfg.remote_buttons {
            return out;
        }
        let Some(st) = &self.state else { return out };
        let cur = (st.remote.pressed("start") as u8) | ((st.remote.pressed("L1") as u8) << 1);
        let rising = cur & !self.prev_buttons;
        self.prev_buttons = cur;
        if rising & 0b10 != 0 {
            self.log("remote L1 (guard): damp");
            out.extend(self.handle_event(events::DAMP, now, Ok(())).transition);
        } else if rising & 0b01 != 0 {
            self.log("remote start (guard): standup");
            out.extend(self.handle_event(events::STANDUP, now, Ok(())).transition);
        }
        out
    }

    /// PICO e-stop (`guard.pico_estop`): a rising edge of the e-stop combo in a fresh
    /// Operator snapshot -> fault + latch (ESTOP), like the remote's `select` (HAL
    /// latch), in every mode but PASSIVE. Reader problems (missing file, stale
    /// heartbeat, CRC) only produce one notice per status change: the PICO is an extra
    /// e-stop, the Unitree remote stays the primary one.
    fn check_pico_estop(&mut self, now: f64) -> Option<Transition> {
        let poll = self.pico.as_mut()?.poll(crate::rt::monotonic_ns());
        if let Some(n) = poll.notice {
            self.log(&n);
        }
        if !poll.pressed {
            return None;
        }
        let combo = self.cfg.pico_estop.buttons.join("+");
        if self.fsm.mode == Mode::Passive {
            self.pico.as_mut()?.note_ignored();
            self.log(&format!("PICO e-stop ({combo}) pressed in PASSIVE: ignored"));
            return None;
        }
        self.pico.as_mut()?.note_estop();
        self.latch_fault(now, &format!("PICO e-stop ({combo}, Operator)"))
    }

    /// Another process writing lowcmd while the guard commands the robot: two
    /// controllers fight over the motors. Damp + latch and tell the operator.
    fn check_foreign_lowcmd(&mut self, now: f64) -> Option<Transition> {
        if !self.cfg.foreign_lowcmd_check {
            return None;
        }
        let n = self.hal.foreign_command_samples();
        if n <= self.foreign_seen {
            return None;
        }
        let new = n - self.foreign_seen;
        self.foreign_seen = n;
        self.foreign_last = now;
        let commanding = matches!(self.fsm.mode, Mode::Standup | Mode::Hold | Mode::Active | Mode::Damping);
        if !commanding || (self.latch.is_some() && self.fsm.mode == Mode::Damping) {
            return None;
        }
        self.foreign_faults += 1;
        self.latch_fault(
            now,
            &format!("another process is publishing lowcmd ({new} foreign samples): stop it, e-stop with the remote"),
        )
    }

    /// Operator warning when the battery runs low (never changes the mode).
    fn check_battery(&mut self, now: f64) {
        let Some(b) = self.battery(now) else { return };
        if b.soc_pct < self.cfg.battery_warn_soc && !self.battery_warned {
            self.battery_warned = true;
            self.log(&format!("WARNING battery {:.0} % ({:.1} V): finish the test and swap the battery", b.soc_pct, b.voltage_v));
        } else if b.soc_pct >= self.cfg.battery_warn_soc + 5.0 {
            self.battery_warned = false;
        }
    }

    /// Per-tick checks: guard remote buttons, PICO e-stop, HAL safety latch, proprioception (stale,
    /// NaN, tilt, joint velocity) and FSM timers. Returns the transitions it caused.
    pub fn check(&mut self, now_ns: i64, now: f64) -> Vec<Transition> {
        let mut out = self.remote_buttons(now);
        out.extend(self.check_pico_estop(now));
        if let Some(reason) = self.hal.safety_latch() {
            let tr = if self.latch.is_none() || !matches!(self.fsm.mode, Mode::Estop | Mode::Passive) {
                self.latch_fault(now, &format!("hal: {reason}"))
            } else {
                None
            };
            out.extend(tr);
        }
        out.extend(self.check_motors(now));
        out.extend(self.check_foreign_lowcmd(now));
        self.check_battery(now);
        let rep = self.safety.check_state(self.state.as_ref(), now_ns, self.fsm.mode == Mode::Active);
        if let Some(f) = &rep.fault {
            if self.fsm.mode != Mode::Passive {
                out.extend(self.fault(now, f));
            }
        }
        let tr = self.fsm.tick(now);
        out.extend(self.on_transition(tr));
        out
    }

    /// Compute the command for the current mode, filter it and write it to the HAL.
    /// `policy` is the controller's command; only used while ACTIVE (`None` while
    /// ACTIVE = nothing new to write, the HAL keeps re-sending the last target).
    /// Returns the command written this call.
    pub fn command(&mut self, policy: Option<&JointCommand>, now: f64, now_ns: i64) -> Option<&JointCommand> {
        let Some(st) = self.state.as_ref() else {
            if self.hal.lockstep() {
                self.hal.write_command(&JointCommand::zero_torque(self.robot.num_joints()));
            }
            self.last_cmd = None;
            return None;
        };
        let kd = &self.robot.damping_kd;
        let cmd = match self.fsm.mode {
            Mode::Passive => None,
            Mode::Damping | Mode::Estop => Some(JointCommand::damping(kd, Some(&st.q))),
            Mode::Standup => {
                let q0 = self.stand_from.as_deref().unwrap_or(&st.q);
                let x = (self.fsm.elapsed(now) / self.fsm.stand_duration_s.max(1e-3)).min(1.0);
                let a = x * x * (3.0 - 2.0 * x); // smoothstep
                let q = q0.iter().zip(&self.target_q).map(|(x, y)| (1.0 - a) * x + a * y).collect();
                let (kp, kd) = self.stand_hold_gains(Some(x), now);
                Some(JointCommand::new(q, kp, kd))
            }
            Mode::Hold => {
                let (kp, kd) = self.stand_hold_gains(None, now);
                Some(JointCommand::new(self.target_q.clone(), kp, kd))
            }
            Mode::Active => match policy {
                Some(c) => Some(c.clone()),
                None if self.hal.lockstep() => {
                    // lockstep callers always pass the controller output while ACTIVE;
                    // never leave a simulated robot without a command
                    Some(JointCommand::damping(kd, Some(&st.q)))
                }
                None => return None,
            },
        };
        let cmd = match (cmd, self.fsm.mode) {
            (Some(mut c), Mode::Standup | Mode::Hold) => {
                let st = self.state.as_ref().expect("state");
                self.torque_limited = self.safety.limit_stand_torque(&mut c, st);
                Some(c)
            }
            (c, _) => {
                self.torque_limited = 0;
                self.last_gains = None;
                self.gain_blend = None;
                c
            }
        };
        match cmd {
            Some(cmd) => {
                let st = self.state.as_ref().expect("state");
                let (mut c, frep) = self.safety.filter_command(&cmd, st);
                if let Some(f) = frep.fault {
                    self.fault(now, &f);
                }
                self.clamped = frep.clamped_joints;
                c.stamp_ns = now_ns;
                self.hal.write_command(&c);
                self.last_cmd = Some(c);
            }
            None => {
                if self.hal.lockstep() {
                    self.hal.write_command(&JointCommand::zero_torque(self.robot.num_joints()));
                }
                self.clamped = 0;
                self.last_cmd = None;
            }
        }
        self.last_cmd.as_ref()
    }

    /// First half of shutdown: leave the robot damped for `shutdown_damp_s` (real
    /// transports) unless PASSIVE.
    pub fn shutdown_damp(&mut self) {
        if self.shut_down {
            return;
        }
        let st = self.hal.read_state();
        if self.fsm.mode != Mode::Passive {
            let cmd = JointCommand::damping(&self.robot.damping_kd, st.as_ref().map(|s| s.q.as_slice()));
            self.hal.write_command(&cmd);
            if !self.hal.lockstep() {
                std::thread::sleep(std::time::Duration::from_secs_f64(self.cfg.shutdown_damp_s.max(0.0)));
            }
        }
    }

    /// Second half of shutdown: close the transport. Idempotent.
    pub fn close(&mut self) {
        if self.shut_down {
            return;
        }
        self.shut_down = true;
        if let Err(e) = self.hal.stop() {
            self.log(&format!("hal stop failed: {e}"));
        }
    }
}
