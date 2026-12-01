//! Robot-level state machine, independent of the controller model
//! (port of `python/holodeploy/runtime/fsm.py`).
//!
//! ```text
//! PASSIVE --standup--> STANDUP --(done)--> HOLD --activate--> ACTIVE
//!    ^                    |                  ^                   |
//!    |                  damp                 +-- hold (restand) -+
//!    |                    v                                      |
//!    +--(after estop_damping_s)-- ESTOP <--estop / safety fault--+
//!                                 DAMPING <--damp (from any state)
//! ```
//!
//! * `PASSIVE`: nothing is commanded (real robot: no LowCmd is published at all).
//! * `DAMPING`: kp = 0, kd = damping_kd. Safe to catch/hang the robot.
//! * `STANDUP`: interpolate from the measured pose to the controller's default
//!   pose with the robot's stand gains over `stand_duration_s`.
//! * `HOLD`: PD on the controller default pose, waiting for `activate`.
//! * `ACTIVE`: the controller drives. Entry requires the pose to be close to the
//!   controller default (`activate_max_error_rad`, checked by the loop).
//! * `ESTOP`: damping for `estop_damping_s`, then PASSIVE. Latched: `damp` is
//!   ignored until the damping timer expired.

use std::fmt;

use hd_core::events;

/// FSM mode. The discriminant is the recording code (`TickRecord::fsm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(i8)]
pub enum Mode {
    Passive = 0,
    Damping = 1,
    Standup = 2,
    Hold = 3,
    Active = 4,
    Estop = 5,
}

impl Mode {
    /// All modes in code order.
    pub const ALL: [Mode; 6] =
        [Mode::Passive, Mode::Damping, Mode::Standup, Mode::Hold, Mode::Active, Mode::Estop];

    /// Recording / protocol code (0..=5).
    pub fn code(self) -> i8 {
        self as i8
    }

    /// Inverse of [`Mode::code`].
    pub fn from_code(c: i64) -> Option<Mode> {
        Mode::ALL.iter().copied().find(|m| m.code() as i64 == c)
    }

    /// Upper-case name as used by Python (`Mode.name`), HAL `notify_mode` and sources.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Passive => "PASSIVE",
            Mode::Damping => "DAMPING",
            Mode::Standup => "STANDUP",
            Mode::Hold => "HOLD",
            Mode::Active => "ACTIVE",
            Mode::Estop => "ESTOP",
        }
    }

    /// Inverse of [`Mode::name`].
    pub fn from_name(s: &str) -> Option<Mode> {
        Mode::ALL.iter().copied().find(|m| m.name() == s)
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One FSM transition (or a refused activation, recorded with `src == dst`).
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    pub src: Mode,
    pub dst: Mode,
    pub reason: String,
}

impl fmt::Display for Transition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} -> {} ({})", self.src, self.dst, self.reason)
    }
}

/// The robot state machine. Times are seconds in the runtime clock.
#[derive(Clone, Debug)]
pub struct RobotFsm {
    pub mode: Mode,
    /// time the current mode was entered
    pub t_enter: f64,
    pub stand_duration_s: f64,
    pub estop_damping_s: f64,
    /// every transition, plus refused activations (`src == dst`)
    pub history: Vec<Transition>,
}

impl RobotFsm {
    pub fn new(stand_duration_s: f64, estop_damping_s: f64) -> Self {
        Self { mode: Mode::Passive, t_enter: 0.0, stand_duration_s, estop_damping_s, history: vec![] }
    }

    fn go(&mut self, dst: Mode, now: f64, reason: impl Into<String>) -> Option<Transition> {
        if dst == self.mode {
            return None;
        }
        let tr = Transition { src: self.mode, dst, reason: reason.into() };
        self.mode = dst;
        self.t_enter = now;
        self.history.push(tr.clone());
        Some(tr)
    }

    /// Seconds spent in the current mode.
    pub fn elapsed(&self, now: f64) -> f64 {
        now - self.t_enter
    }

    /// Safety fault: go to ESTOP unless already in ESTOP/PASSIVE.
    pub fn fault(&mut self, now: f64, reason: &str) -> Option<Transition> {
        if matches!(self.mode, Mode::Estop | Mode::Passive) {
            return None;
        }
        self.go(Mode::Estop, now, format!("fault: {reason}"))
    }

    /// Handle an operator event with an always-allowed activation gate.
    pub fn handle_simple(&mut self, event: &str, now: f64) -> Option<Transition> {
        self.handle(event, now, true, "")
    }

    /// Handle an operator event (`hd_core::events::FSM`). `can_activate=false`
    /// refuses `activate` from HOLD and records the refusal in `history`.
    pub fn handle(
        &mut self,
        event: &str,
        now: f64,
        can_activate: bool,
        activate_block_reason: &str,
    ) -> Option<Transition> {
        let m = self.mode;
        match event {
            events::ESTOP => {
                if m != Mode::Passive {
                    self.go(Mode::Estop, now, "estop")
                } else {
                    None
                }
            }
            events::DAMP => {
                if m == Mode::Estop && self.elapsed(now) < self.estop_damping_s {
                    return None;
                }
                self.go(Mode::Damping, now, "damp")
            }
            events::ZERO_TORQUE => self.go(Mode::Passive, now, "zero_torque"),
            events::STANDUP if matches!(m, Mode::Passive | Mode::Damping) => {
                self.go(Mode::Standup, now, "standup")
            }
            events::ACTIVATE if m == Mode::Hold => {
                if !can_activate {
                    self.history.push(Transition {
                        src: m,
                        dst: m,
                        reason: format!("activate refused: {activate_block_reason}"),
                    });
                    return None;
                }
                self.go(Mode::Active, now, "activate")
            }
            // re-stand: interpolate back to the default pose instead of a PD jump
            events::HOLD if m == Mode::Active => self.go(Mode::Standup, now, "hold"),
            _ => None,
        }
    }

    /// Timer-driven transitions (STANDUP -> HOLD, ESTOP -> PASSIVE).
    pub fn tick(&mut self, now: f64) -> Option<Transition> {
        if self.mode == Mode::Standup && self.elapsed(now) >= self.stand_duration_s {
            return self.go(Mode::Hold, now, "standup complete");
        }
        if self.mode == Mode::Estop && self.elapsed(now) >= self.estop_damping_s {
            return self.go(Mode::Passive, now, "estop damping complete");
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port of `python/tests/test_fsm_safety.py::test_fsm_happy_path_and_estop_latch`.
    #[test]
    fn fsm_happy_path_and_estop_latch() {
        let mut f = RobotFsm::new(1.0, 2.0);
        assert!(f.handle_simple("activate", 0.0).is_none()); // cannot activate from PASSIVE
        f.handle_simple("standup", 0.0);
        assert_eq!(f.mode, Mode::Standup);
        f.tick(1.1);
        assert_eq!(f.mode, Mode::Hold);
        assert!(f.handle("activate", 1.2, false, "x").is_none());
        assert_eq!(f.history.last().unwrap().reason, "activate refused: x");
        f.handle_simple("activate", 1.3);
        assert_eq!(f.mode, Mode::Active);
        f.fault(1.4, "tilt");
        assert_eq!(f.mode, Mode::Estop);
        assert!(f.handle_simple("damp", 1.5).is_none()); // latched during damping window
        f.tick(3.5);
        assert_eq!(f.mode, Mode::Passive);
    }

    #[test]
    fn hold_restands_and_codes() {
        let mut f = RobotFsm::new(1.0, 2.0);
        f.handle_simple("standup", 0.0);
        f.tick(1.0);
        f.handle_simple("activate", 1.0);
        let tr = f.handle_simple("hold", 2.0).unwrap();
        assert_eq!((tr.src, tr.dst, tr.reason.as_str()), (Mode::Active, Mode::Standup, "hold"));
        assert!(f.fault(2.1, "x").is_some());
        assert!(f.fault(2.2, "y").is_none());
        assert!(f.handle_simple("damp", 4.2).is_some());
        assert!(f.handle_simple("estop", 5.0).is_some());
        assert!(f.handle_simple("zero_torque", 5.0).is_some());
        assert!(f.handle_simple("estop", 5.0).is_none()); // no estop from PASSIVE
        for m in Mode::ALL {
            assert_eq!(Mode::from_code(m.code() as i64), Some(m));
            assert_eq!(Mode::from_name(m.name()), Some(m));
        }
    }
}
