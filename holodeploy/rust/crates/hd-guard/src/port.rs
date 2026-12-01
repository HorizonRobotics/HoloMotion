//! [`GuardPort`]: how the policy-side control loop talks to the guard. Two
//! implementations with the same interface:
//!
//! * [`EmbeddedGuard`] -- the [`GuardCore`] lives in the policy process and is driven
//!   synchronously (simulation, lockstep tests, hd-py MuJoCo). Tick order is exactly the
//!   single-process loop's: read -> events -> checks -> command.
//! * [`crate::client::IpcGuard`] -- the guard is the separate `holodeploy-guard` process;
//!   `read` blocks until the guard's next State, events / commands are sent back in one
//!   reply per State.

use std::collections::BTreeMap;

use anyhow::Result;
use hd_core::{JointCommand, RobotState};

use crate::core::GuardCore;
use crate::fsm::{Mode, RobotFsm, Transition};
use crate::proto::Hello;

/// Policy-side view of the guard.
pub trait GuardPort: Send {
    fn feedback_origin(&self) -> hd_core::FeedbackOrigin {
        hd_core::FeedbackOrigin::Unknown
    }
    /// "embedded" | "process"
    fn kind(&self) -> &'static str;
    /// Start the transport (embedded: HAL start; process: connect + Hello). Must not
    /// actuate the robot.
    fn start(&mut self, hello: &Hello) -> Result<()>;
    /// True when `step()` advances simulated time.
    fn lockstep(&self) -> bool;
    /// True when [`read`](Self::read) blocks on the guard's clock (the loop must not
    /// pace itself).
    fn externally_paced(&self) -> bool {
        false
    }
    /// Begin a tick: fetch the latest robot state + guard status. Process mode blocks
    /// until the next State (error on timeout / guard gone).
    fn read(&mut self) -> Result<Option<RobotState>>;
    /// Current FSM mode as seen by the policy.
    fn mode(&self) -> Mode;
    /// FSM (process mode: a mirror updated from the guard's reports).
    fn fsm(&self) -> &RobotFsm;
    /// Request an FSM event. Embedded: applied immediately; process: sent with the
    /// reply of this tick. Returns `Some(reason)` when refused immediately.
    fn event(&mut self, ev: &str, now: f64, policy_ready: std::result::Result<(), String>) -> Option<String>;
    /// Guard checks for this tick (embedded: HAL latch, proprioception, FSM timers;
    /// process: nothing, the guard already did them).
    fn check(&mut self, now_ns: i64, now: f64);
    /// Policy-side fault (controller exception) -> ESTOP.
    fn fault(&mut self, now: f64, reason: &str);
    /// Command for this tick. `policy` = controller output while ACTIVE. Returns the
    /// command that was written (embedded) / sent (process).
    fn command(&mut self, policy: Option<JointCommand>, now: f64, now_ns: i64) -> Option<JointCommand>;
    /// Finish the tick (process: send the reply).
    fn end_tick(&mut self) -> Result<()> {
        Ok(())
    }
    /// Transitions since the last call (both guard-initiated and event results).
    fn take_transitions(&mut self) -> Vec<Transition>;
    /// Refused events reported since the last call.
    fn take_refused(&mut self) -> Vec<String> {
        vec![]
    }
    /// Lockstep HALs: advance simulated time.
    fn step(&mut self, _dt: f64) {}
    /// Guard latch reason, if latched.
    fn latch(&self) -> Option<String>;
    fn last_fault(&self) -> Option<String>;
    fn clamped_joints(&self) -> u32;
    /// Guard + HAL counters for status.
    fn stats(&self) -> BTreeMap<String, f64>;
    /// First half of shutdown (embedded: damping for `shutdown_damp_s`; process: Bye).
    fn shutdown_damp(&mut self);
    /// Second half of shutdown (embedded: HAL stop; process: close the socket).
    fn close(&mut self);
}

/// Guard core running inside the policy process.
pub struct EmbeddedGuard {
    core: GuardCore,
    max_default_q_dev: f64,
}

impl EmbeddedGuard {
    pub fn new(core: GuardCore) -> Self {
        Self { core, max_default_q_dev: f64::INFINITY }
    }

    pub fn core(&self) -> &GuardCore {
        &self.core
    }

    pub fn core_mut(&mut self) -> &mut GuardCore {
        &mut self.core
    }
}

impl GuardPort for EmbeddedGuard {
    fn feedback_origin(&self) -> hd_core::FeedbackOrigin {
        self.core.hal().feedback_origin()
    }
    fn kind(&self) -> &'static str {
        "embedded"
    }

    fn start(&mut self, hello: &Hello) -> Result<()> {
        if !hello.default_q.is_empty() {
            self.core.set_target_q(&hello.default_q, self.max_default_q_dev)?;
        }
        if !hello.kp.is_empty() || !hello.kd.is_empty() {
            self.core.set_controller_gains(&hello.kp, &hello.kd)?;
        }
        self.core.start()
    }

    fn lockstep(&self) -> bool {
        self.core.lockstep()
    }

    fn read(&mut self) -> Result<Option<RobotState>> {
        Ok(self.core.read_state().cloned())
    }

    fn mode(&self) -> Mode {
        self.core.mode()
    }

    fn fsm(&self) -> &RobotFsm {
        self.core.fsm()
    }

    fn event(&mut self, ev: &str, now: f64, policy_ready: std::result::Result<(), String>) -> Option<String> {
        self.core.handle_event(ev, now, policy_ready).refused
    }

    fn check(&mut self, now_ns: i64, now: f64) {
        self.core.check(now_ns, now);
    }

    fn fault(&mut self, now: f64, reason: &str) {
        self.core.fault(now, reason);
    }

    fn command(&mut self, policy: Option<JointCommand>, now: f64, now_ns: i64) -> Option<JointCommand> {
        self.core.command(policy.as_ref(), now, now_ns).cloned()
    }

    fn take_transitions(&mut self) -> Vec<Transition> {
        self.core.take_transitions()
    }

    fn step(&mut self, dt: f64) {
        self.core.step(dt);
    }

    fn latch(&self) -> Option<String> {
        self.core.latch().map(String::from)
    }

    fn last_fault(&self) -> Option<String> {
        self.core.last_fault().map(String::from)
    }

    fn clamped_joints(&self) -> u32 {
        self.core.clamped_joints()
    }

    fn stats(&self) -> BTreeMap<String, f64> {
        let mut m = self.core.hal().stats();
        m.insert("guard_latches".into(), self.core.latch_count() as f64);
        m.insert("active_epoch".into(), self.core.active_epoch() as f64);
        m
    }

    fn shutdown_damp(&mut self) {
        self.core.shutdown_damp();
    }

    fn close(&mut self) {
        self.core.close();
    }
}
