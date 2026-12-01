//! State-less HAL for dry runs of the full stack without a robot or simulator
//! (port of `hal/null.py`): reports the robot standing still at the stand pose
//! (or at the last commanded target when any kp > 0) and swallows commands.
//!
//! Additions over Python, for tests: an optional lockstep mode with a simulated
//! clock, and a [`NullHalProbe`] to inject faults (tilt, joint velocity, measured
//! pose, stale stamps) and observe written commands / mode notifications.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::Result;
use hd_core::{JointCommand, Quat, RobotInterface, RobotSpec, RobotState, QUAT_IDENTITY};
use parking_lot::Mutex;

use crate::rt::monotonic_ns;

/// Shared injection / observation state of a [`NullHal`].
#[derive(Clone, Debug)]
pub struct NullHalProbeState {
    /// reported base orientation
    pub base_quat: Quat,
    /// reported joint velocities (None = zeros)
    pub dq: Option<Vec<f64>>,
    /// reported joint positions (None = NullHAL semantics)
    pub q: Option<Vec<f64>>,
    /// subtracted from the stamp (simulate stale proprioception)
    pub stamp_lag_ns: i64,
    /// `read_state` returns None while set
    pub no_state: bool,
    pub writes: u64,
    pub last_cmd: Option<JointCommand>,
    pub modes: Vec<String>,
    pub started: bool,
    pub stopped: bool,
    /// reported by `safety_latch()` (simulates a HAL watchdog / remote e-stop trip)
    pub latch: Option<String>,
    /// `rearm()` fails with this reason while set (e-stop still held)
    pub rearm_block: Option<String>,
    pub rearms: u64,
    /// remote buttons reported in the state (e.g. `["start"]`)
    pub buttons: Vec<String>,
    /// reported motor enable state / error flags / voltage (None = not reported, like
    /// simulation; set to simulate a real motion board)
    pub motor_mode: Option<Vec<u8>>,
    pub motor_error: Option<Vec<u32>>,
    pub motor_voltage: Option<Vec<f64>>,
    /// reported by `foreign_command_samples()` (another lowcmd writer on the bus)
    pub foreign: u64,
    /// battery report; `stamp_ns == 0` = always fresh (stamped like the state)
    pub battery: Option<hd_core::BatteryState>,
}

impl Default for NullHalProbeState {
    fn default() -> Self {
        Self {
            base_quat: QUAT_IDENTITY,
            dq: None,
            q: None,
            stamp_lag_ns: 0,
            no_state: false,
            writes: 0,
            last_cmd: None,
            modes: vec![],
            started: false,
            stopped: false,
            latch: None,
            rearm_block: None,
            rearms: 0,
            buttons: vec![],
            motor_mode: None,
            motor_error: None,
            motor_voltage: None,
            foreign: 0,
            battery: None,
        }
    }
}

/// Cloneable handle to a [`NullHal`]'s probe state (usable from any thread).
#[derive(Clone, Debug, Default)]
pub struct NullHalProbe(pub Arc<Mutex<NullHalProbeState>>);

impl NullHalProbe {
    pub fn lock(&self) -> parking_lot::MutexGuard<'_, NullHalProbeState> {
        self.0.lock()
    }
}

/// Null HAL. Real-time by default (stamps with [`monotonic_ns`]), like Python.
pub struct NullHal {
    stand_q: Vec<f64>,
    last: Option<JointCommand>,
    lockstep: bool,
    sim_ns: i64,
    probe: NullHalProbe,
}

impl NullHal {
    pub fn new(spec: &RobotSpec) -> Self {
        Self::with_pose(spec.stand_q.clone())
    }

    /// Null HAL standing at an explicit pose (tests without a robot yaml).
    pub fn with_pose(stand_q: Vec<f64>) -> Self {
        Self { stand_q, last: None, lockstep: false, sim_ns: 0, probe: NullHalProbe::default() }
    }

    /// Lockstep mode: time only advances in `step(dt)` (deterministic tests).
    pub fn lockstep(mut self, on: bool) -> Self {
        self.lockstep = on;
        self
    }

    pub fn probe(&self) -> NullHalProbe {
        self.probe.clone()
    }
}

impl RobotInterface for NullHal {
    fn feedback_origin(&self) -> hd_core::FeedbackOrigin {
        hd_core::FeedbackOrigin::Simulation
    }
    fn start(&mut self) -> Result<()> {
        self.probe.lock().started = true;
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        self.probe.lock().stopped = true;
        Ok(())
    }

    fn read_state(&mut self) -> Option<RobotState> {
        let p = self.probe.lock();
        if p.no_state {
            return None;
        }
        let q = match (&p.q, &self.last) {
            (Some(q), _) => q.clone(),
            (None, Some(c)) if c.kp.iter().any(|&k| k != 0.0) => c.q.clone(),
            _ => self.stand_q.clone(),
        };
        let mut st = RobotState::at_pose(&q);
        st.stamp_ns = if self.lockstep { self.sim_ns } else { monotonic_ns() } - p.stamp_lag_ns;
        st.base_quat = p.base_quat;
        st.remote.buttons.clone_from(&p.buttons);
        if let Some(dq) = &p.dq {
            st.dq = dq.clone();
        }
        st.motor_mode.clone_from(&p.motor_mode);
        st.motor_error.clone_from(&p.motor_error);
        st.motor_voltage.clone_from(&p.motor_voltage);
        st.battery = p.battery.map(|mut b| {
            if b.stamp_ns == 0 {
                b.stamp_ns = st.stamp_ns;
            }
            b
        });
        Some(st)
    }

    fn write_command(&mut self, cmd: &JointCommand) {
        self.last = Some(cmd.clone());
        let mut p = self.probe.lock();
        p.writes += 1;
        p.last_cmd = Some(cmd.clone());
    }

    fn lockstep(&self) -> bool {
        self.lockstep
    }

    fn step(&mut self, dt: f64) {
        self.sim_ns += (dt * 1e9).round() as i64;
    }

    fn notify_mode(&mut self, mode: &str) {
        self.probe.lock().modes.push(mode.to_string());
    }

    fn stats(&self) -> BTreeMap<String, f64> {
        BTreeMap::from([("writes".to_string(), self.probe.lock().writes as f64)])
    }

    fn safety_latch(&self) -> Option<String> {
        self.probe.lock().latch.clone()
    }

    fn foreign_command_samples(&self) -> u64 {
        self.probe.lock().foreign
    }

    fn rearm(&mut self) -> std::result::Result<(), String> {
        let mut p = self.probe.lock();
        if let Some(b) = &p.rearm_block {
            return Err(b.clone());
        }
        p.latch = None;
        p.rearms += 1;
        Ok(())
    }
}
