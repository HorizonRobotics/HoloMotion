//! Transport-level command watchdog + independent remote e-stop (pure logic, no DDS).
//!
//! [`WriterCore`] is evaluated once per iteration of the lowcmd writer thread
//! (`command_hz`, 500 Hz by default) and decides what goes on the wire:
//!
//! * [`Output::Silent`]: never commanded (generation 0) -> publish nothing;
//! * [`Output::Command`]: re-send the latest command the runtime wrote;
//! * [`Output::Damping`]: send [`WriterCore::damping_pod`] (kp = 0, kd = `damping_kd`,
//!   q = measured q at the trip, dq = tau = 0, mode = 1 on mapped motors).
//!
//! It trips (and LATCHES) when
//!
//! * **watchdog**: the latest command is older than `command_timeout_s` and is not
//!   pure damping (any kp, tau or dq target != 0 on any motor). A stale pure-damping
//!   command never trips: re-sending damping is already the safe state;
//! * **remote e-stop**: every button of one configured combo is held in the latest
//!   lowstate's `wireless_remote`. This also latches before the first command
//!   (output stays silent), so a later first command is rejected until `rearm`.
//!
//! While latched, [`WriterCore::accept_command`] refuses new commands (counted as
//! dropped). [`WriterCore::rearm`] clears the latch (refused while an e-stop combo is
//! held) and restarts the watchdog clock; the damping command keeps being sent until
//! the next accepted command arrives, so a stale pre-trip target is never re-sent.
//!
//! `step` is allocation-free; only [`WriterCore::describe`] / `rearm` errors format
//! strings (once per trip / call).

use crate::{LowCmdPod, HG_MOTORS};

/// Why the writer took over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatchReason {
    /// No fresh command for `age_ns` (> `timeout_ns`) while an active command was latched.
    Watchdog { age_ns: i64, timeout_ns: i64 },
    /// E-stop combo `combo` (index into `estop_buttons`) was fully pressed.
    EStop { combo: usize },
}

/// What the writer publishes this iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Silent,
    Command,
    Damping,
}

/// Result of one [`WriterCore::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriterAction {
    pub output: Output,
    /// `Some` exactly on the step that tripped the latch (log it once).
    pub tripped: Option<LatchReason>,
}

/// The latest command in the shared slot, as seen by the writer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CmdInfo {
    /// 0 = never commanded; +1 per accepted `write_command`.
    pub generation: u64,
    /// CLOCK_MONOTONIC arrival of the latest accepted command (ns).
    pub stamp_ns: i64,
    /// kp == 0, tau == 0 and dq == 0 on every motor.
    pub pure_damping: bool,
}

/// Watchdog / e-stop settings (subset of `HgConfig`).
#[derive(Clone, Debug, PartialEq)]
pub struct WatchdogConfig {
    pub command_timeout_s: f64,
    pub watchdog: bool,
    pub remote_estop: bool,
    /// Button-name combos (names from [`crate::remote::BUTTONS`]).
    pub estop_buttons: Vec<Vec<String>>,
}

impl Default for WatchdogConfig {
    fn default() -> Self {
        Self {
            command_timeout_s: 0.06,
            watchdog: true,
            remote_estop: true,
            estop_buttons: vec![vec!["select".into()], vec!["L2".into(), "R2".into()]],
        }
    }
}

/// Bitmask of a button combo (bit order of [`crate::remote::BUTTONS`]).
pub fn combo_mask(names: &[String]) -> Result<u16, String> {
    if names.is_empty() {
        return Err("empty e-stop combo".into());
    }
    let mut mask = 0u16;
    for n in names {
        let Some(i) = crate::remote::BUTTONS.iter().position(|b| b == n) else {
            return Err(format!("unknown remote button '{n}' (valid: {})", crate::remote::BUTTONS.join(", ")));
        };
        mask |= 1 << i;
    }
    Ok(mask)
}

/// True if `pod` commands nothing but damping (kp = tau = dq = 0 on every motor).
pub fn is_pure_damping(pod: &LowCmdPod) -> bool {
    pod.kp.iter().all(|&k| k == 0.0) && pod.tau.iter().all(|&t| t == 0.0) && pod.dq.iter().all(|&d| d == 0.0)
}

/// Per-iteration decision logic of the lowcmd writer (see module docs).
#[derive(Clone, Debug)]
pub struct WriterCore {
    timeout_ns: i64,
    watchdog: bool,
    remote_estop: bool,
    estop_masks: Vec<u16>,
    estop_names: Vec<String>,
    motor_index: Vec<usize>,
    damping_kd: Vec<f32>,
    mode_pr: u8,
    // ---- state
    latch: Option<LatchReason>,
    /// generation that was current when the damping pod was built; damping keeps
    /// being sent (also after rearm) until a newer generation arrives.
    damp_gen: Option<u64>,
    /// watchdog clock floor (rearm time)
    rearm_ns: i64,
    damping: LowCmdPod,
    watchdog_trips: u64,
    estop_trips: u64,
    dropped: u64,
}

impl WriterCore {
    /// `damping_kd` in robot order (same length as `motor_index`).
    pub fn new(cfg: &WatchdogConfig, motor_index: &[usize], damping_kd: &[f64], mode_pr: u8) -> Result<Self, String> {
        if damping_kd.len() != motor_index.len() {
            return Err(format!("damping_kd has {} entries for {} joints", damping_kd.len(), motor_index.len()));
        }
        if let Some(&m) = motor_index.iter().find(|&&m| m >= HG_MOTORS) {
            return Err(format!("motor index {m} >= {HG_MOTORS}"));
        }
        let estop_masks = cfg.estop_buttons.iter().map(|c| combo_mask(c)).collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            timeout_ns: (cfg.command_timeout_s * 1e9).round() as i64,
            watchdog: cfg.watchdog,
            remote_estop: cfg.remote_estop,
            estop_masks,
            estop_names: cfg.estop_buttons.iter().map(|c| c.join("+")).collect(),
            motor_index: motor_index.to_vec(),
            damping_kd: damping_kd.iter().map(|&k| k as f32).collect(),
            mode_pr,
            latch: None,
            damp_gen: None,
            rearm_ns: i64::MIN,
            damping: LowCmdPod::default(),
            watchdog_trips: 0,
            estop_trips: 0,
            dropped: 0,
        })
    }

    /// Index of the first fully pressed e-stop combo (None if disabled / none held).
    pub fn pressed_combo(&self, keys: u16) -> Option<usize> {
        if !self.remote_estop {
            return None;
        }
        self.estop_masks.iter().position(|&m| m != 0 && keys & m == m)
    }

    fn build_damping(&mut self, measured_q_motor: Option<&[f32; HG_MOTORS]>) {
        // kp = 0: q is irrelevant for the torque, measured q only keeps logs sane
        self.damping = LowCmdPod { mode_pr: self.mode_pr, ..LowCmdPod::default() };
        for (i, &m) in self.motor_index.iter().enumerate() {
            self.damping.mode[m] = 1;
            self.damping.kd[m] = self.damping_kd[i];
            self.damping.q[m] = measured_q_motor.map_or(0.0, |q| q[m]);
        }
    }

    fn trip(&mut self, reason: LatchReason, generation: u64, q: Option<&[f32; HG_MOTORS]>) {
        self.build_damping(q);
        self.latch = Some(reason);
        self.damp_gen = Some(generation);
        match reason {
            LatchReason::Watchdog { .. } => self.watchdog_trips += 1,
            LatchReason::EStop { .. } => self.estop_trips += 1,
        }
    }

    /// One writer iteration. `remote_keys` / `measured_q_motor` come from the latest
    /// lowstate (None before the first one). Allocation-free.
    pub fn step(
        &mut self,
        now_ns: i64,
        cmd: CmdInfo,
        remote_keys: Option<u16>,
        measured_q_motor: Option<&[f32; HG_MOTORS]>,
    ) -> WriterAction {
        let mut tripped = None;
        // a newer command than the one damping replaced (only possible when not latched)
        if self.latch.is_none() && self.damp_gen.is_some_and(|g| cmd.generation != g) {
            self.damp_gen = None;
        }
        if self.latch.is_none() {
            if let Some(combo) = remote_keys.and_then(|k| self.pressed_combo(k)) {
                let r = LatchReason::EStop { combo };
                self.trip(r, cmd.generation, measured_q_motor);
                tripped = Some(r);
            } else if self.watchdog && cmd.generation != 0 && self.damp_gen.is_none() && !cmd.pure_damping {
                let age = now_ns - cmd.stamp_ns.max(self.rearm_ns);
                if age > self.timeout_ns {
                    let r = LatchReason::Watchdog { age_ns: now_ns - cmd.stamp_ns, timeout_ns: self.timeout_ns };
                    self.trip(r, cmd.generation, measured_q_motor);
                    tripped = Some(r);
                }
            }
        }
        let output = if cmd.generation == 0 {
            Output::Silent
        } else if self.latch.is_some() || self.damp_gen.is_some() {
            Output::Damping
        } else {
            Output::Command
        };
        WriterAction { output, tripped }
    }

    /// Control thread, before storing a new command: false (and counted) while latched.
    pub fn accept_command(&mut self) -> bool {
        if self.latch.is_some() {
            self.dropped += 1;
            return false;
        }
        true
    }

    /// Clear the latch and restart the watchdog clock at `now_ns`. Refused while an
    /// e-stop combo is held in `remote_keys` (latest lowstate; None = unknown -> allowed).
    pub fn rearm(&mut self, now_ns: i64, remote_keys: Option<u16>) -> Result<(), String> {
        if let Some(keys) = remote_keys {
            if self.pressed_combo(keys).is_some() {
                let held: Vec<&str> = self
                    .estop_masks
                    .iter()
                    .zip(&self.estop_names)
                    .filter(|(&m, _)| m != 0 && keys & m == m)
                    .map(|(_, n)| n.as_str())
                    .collect();
                return Err(format!("remote e-stop buttons still pressed: {}", held.join(", ")));
            }
        }
        self.latch = None;
        self.rearm_ns = now_ns;
        Ok(())
    }

    pub fn latch(&self) -> Option<LatchReason> {
        self.latch
    }

    pub fn is_latched(&self) -> bool {
        self.latch.is_some()
    }

    /// Human-readable latch reason, e.g. `watchdog: no command for 63 ms (timeout 60 ms)`
    /// or `remote e-stop: L2+R2`.
    pub fn describe(&self, r: LatchReason) -> String {
        match r {
            LatchReason::Watchdog { age_ns, timeout_ns } => format!(
                "watchdog: no command for {:.0} ms (timeout {:.0} ms)",
                age_ns as f64 * 1e-6,
                timeout_ns as f64 * 1e-6
            ),
            LatchReason::EStop { combo } => format!("remote e-stop: {}", self.estop_names[combo]),
        }
    }

    /// The damping command built at the latest trip (motor order, `mode_machine` 0).
    pub fn damping_pod(&self) -> &LowCmdPod {
        &self.damping
    }

    pub fn watchdog_trips(&self) -> u64 {
        self.watchdog_trips
    }

    pub fn estop_trips(&self) -> u64 {
        self.estop_trips
    }

    /// Total trips; changes whenever a new damping pod was built.
    pub fn trips(&self) -> u64 {
        self.watchdog_trips + self.estop_trips
    }

    pub fn dropped_commands(&self) -> u64 {
        self.dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = 1_000_000;
    const SELECT: u16 = 1 << 3;
    const R2: u16 = 1 << 4;
    const L2: u16 = 1 << 5;

    fn core() -> WriterCore {
        // 3 joints on motors 4, 0, 7
        WriterCore::new(&WatchdogConfig::default(), &[4, 0, 7], &[1.0, 2.0, 3.0], 0).unwrap()
    }

    fn active(generation: u64, stamp_ns: i64) -> CmdInfo {
        CmdInfo { generation, stamp_ns, pure_damping: false }
    }

    fn measured() -> [f32; HG_MOTORS] {
        std::array::from_fn(|m| 0.1 * m as f32)
    }

    #[test]
    fn flowing_commands_never_trip() {
        let mut c = core();
        let q = measured();
        for k in 1..500i64 {
            let now = k * 2 * MS;
            // a new command every 20 ms (50 Hz), writer at 500 Hz
            let generation = (k / 10 + 1) as u64;
            let stamp = (k / 10) * 20 * MS;
            let a = c.step(now, active(generation, stamp), Some(0), Some(&q));
            assert_eq!(a, WriterAction { output: Output::Command, tripped: None }, "k={k}");
        }
        assert_eq!(c.trips(), 0);
        assert!(c.accept_command());
    }

    #[test]
    fn silent_before_first_command() {
        let mut c = core();
        for k in 0..100 {
            let a = c.step(k * 10 * MS, CmdInfo::default(), Some(0), None);
            assert_eq!(a.output, Output::Silent);
        }
        assert!(!c.is_latched());
    }

    #[test]
    fn watchdog_trips_damps_latches_and_rearms() {
        let mut c = core();
        let q = measured();
        let cmd = active(7, 100 * MS);
        // exactly at the timeout: not yet
        assert_eq!(c.step(160 * MS, cmd, Some(0), Some(&q)).output, Output::Command);
        let a = c.step(163 * MS, cmd, Some(0), Some(&q));
        assert_eq!(a.output, Output::Damping);
        let r = a.tripped.expect("trip");
        assert_eq!(r, LatchReason::Watchdog { age_ns: 63 * MS, timeout_ns: 60 * MS });
        assert_eq!(c.describe(r), "watchdog: no command for 63 ms (timeout 60 ms)");
        assert_eq!(c.latch(), Some(r));
        assert_eq!(c.watchdog_trips(), 1);
        // damping pod: kp 0, kd = damping_kd, q = measured, mode 1 on mapped motors only
        let d = *c.damping_pod();
        for (i, &m) in [4usize, 0, 7].iter().enumerate() {
            assert_eq!(
                (d.mode[m], d.kp[m], d.kd[m], d.q[m], d.dq[m], d.tau[m]),
                (1, 0.0, (i + 1) as f32, q[m], 0.0, 0.0)
            );
        }
        for m in [1usize, 2, 3, 5, 6, 8, 34] {
            assert_eq!((d.mode[m], d.kd[m], d.q[m]), (0, 0.0, 0.0), "unmapped motor {m}");
        }
        assert!(is_pure_damping(&d));
        // latched: further steps keep damping, no second trip, commands dropped
        for k in 0..50 {
            let a = c.step((170 + k) * MS, cmd, Some(0), Some(&q));
            assert_eq!(a, WriterAction { output: Output::Damping, tripped: None });
        }
        assert!(!c.accept_command());
        assert!(!c.accept_command());
        assert_eq!(c.dropped_commands(), 2);
        // rearm: latch cleared, still damping until a NEW command arrives (never re-send
        // the stale pre-trip target), and the watchdog clock restarts
        c.rearm(1000 * MS, Some(0)).unwrap();
        assert!(!c.is_latched());
        assert_eq!(c.step(1001 * MS, cmd, Some(0), Some(&q)).output, Output::Damping);
        assert!(c.accept_command());
        let fresh = active(8, 1002 * MS);
        assert_eq!(
            c.step(1003 * MS, fresh, Some(0), Some(&q)),
            WriterAction { output: Output::Command, tripped: None }
        );
        assert_eq!(c.step(1062 * MS, fresh, Some(0), Some(&q)).output, Output::Command);
        // and it trips again when that one goes stale
        let a = c.step(1063 * MS, fresh, Some(0), Some(&q));
        assert!(matches!(a.tripped, Some(LatchReason::Watchdog { .. })));
        assert_eq!(c.watchdog_trips(), 2);
    }

    #[test]
    fn rearm_restarts_watchdog_clock() {
        let mut c = core();
        let cmd = active(1, 0);
        assert!(c.step(61 * MS, cmd, None, None).tripped.is_some());
        c.rearm(100 * MS, None).unwrap();
        // new command stamped before the rearm (e.g. written right before rearm on a
        // slow path) is measured from the rearm time
        let cmd2 = active(2, 90 * MS);
        assert_eq!(c.step(155 * MS, cmd2, None, None).output, Output::Command);
        assert!(c.step(161 * MS, cmd2, None, None).tripped.is_some());
    }

    #[test]
    fn stale_damping_does_not_trip() {
        let mut c = core();
        let damp = CmdInfo { generation: 3, stamp_ns: 0, pure_damping: true };
        for k in 0..1000 {
            let a = c.step(k * 10 * MS, damp, Some(0), None);
            assert_eq!(a, WriterAction { output: Output::Command, tripped: None });
        }
        assert_eq!(c.trips(), 0);
        // disabled watchdog: stale active command does not trip either
        let cfg = WatchdogConfig { watchdog: false, ..Default::default() };
        let mut c = WriterCore::new(&cfg, &[0], &[1.0], 0).unwrap();
        assert_eq!(c.step(10_000 * MS, active(1, 0), Some(0), None).output, Output::Command);
    }

    #[test]
    fn estop_trips_while_frozen() {
        let mut c = core();
        let q = measured();
        let cmd = active(5, 0); // frozen: stamp never advances
        assert_eq!(c.step(10 * MS, cmd, Some(0), Some(&q)).output, Output::Command);
        // partial combo (L2 only) does nothing
        assert_eq!(c.step(12 * MS, cmd, Some(L2), Some(&q)).output, Output::Command);
        let a = c.step(14 * MS, cmd, Some(L2 | R2 | 1), Some(&q));
        assert_eq!(a.output, Output::Damping);
        assert_eq!(a.tripped, Some(LatchReason::EStop { combo: 1 }));
        assert_eq!(c.describe(a.tripped.unwrap()), "remote e-stop: L2+R2");
        assert_eq!(c.estop_trips(), 1);
        assert_eq!(c.damping_pod().q[7], q[7]);
        // held -> rearm refused
        let e = c.rearm(20 * MS, Some(L2 | R2)).unwrap_err();
        assert_eq!(e, "remote e-stop buttons still pressed: L2+R2");
        let e = c.rearm(20 * MS, Some(L2 | R2 | SELECT)).unwrap_err();
        assert_eq!(e, "remote e-stop buttons still pressed: select, L2+R2");
        assert!(c.is_latched());
        assert!(!c.accept_command());
        // released -> accepted
        c.rearm(30 * MS, Some(R2)).unwrap();
        assert!(c.accept_command());
    }

    #[test]
    fn estop_before_first_command_latches_silently() {
        let mut c = core();
        let a = c.step(5 * MS, CmdInfo::default(), Some(SELECT), None);
        assert_eq!(a, WriterAction { output: Output::Silent, tripped: Some(LatchReason::EStop { combo: 0 }) });
        assert_eq!(c.describe(a.tripped.unwrap()), "remote e-stop: select");
        // still silent while latched (nothing was ever commanded)
        assert_eq!(c.step(7 * MS, CmdInfo::default(), Some(0), None).output, Output::Silent);
        assert!(!c.accept_command());
        assert!(c.rearm(8 * MS, Some(SELECT)).is_err());
        c.rearm(9 * MS, Some(0)).unwrap();
        assert!(c.accept_command());
        assert_eq!(c.step(10 * MS, active(1, 10 * MS), Some(0), None).output, Output::Command);
    }

    #[test]
    fn estop_disabled_is_ignored() {
        let cfg = WatchdogConfig { remote_estop: false, ..Default::default() };
        let mut c = WriterCore::new(&cfg, &[0], &[1.0], 0).unwrap();
        assert_eq!(c.step(MS, active(1, MS), Some(0xFFFF), None).output, Output::Command);
        c.rearm(2 * MS, Some(0xFFFF)).unwrap();
    }

    #[test]
    fn combo_masks_and_validation() {
        assert_eq!(combo_mask(&["select".into()]), Ok(SELECT));
        assert_eq!(combo_mask(&["L2".into(), "R2".into()]), Ok(L2 | R2));
        assert!(combo_mask(&[]).is_err());
        assert!(combo_mask(&["Z".into()]).unwrap_err().contains("unknown remote button 'Z'"));
        assert!(WriterCore::new(&WatchdogConfig::default(), &[0, 1], &[1.0], 0).is_err());
        let mut p = LowCmdPod::default();
        assert!(is_pure_damping(&p));
        p.kd[3] = 2.0;
        assert!(is_pure_damping(&p));
        p.tau[1] = 0.1;
        assert!(!is_pure_damping(&p));
        p.tau[1] = 0.0;
        p.dq[2] = 0.1;
        assert!(!is_pure_damping(&p));
        p.dq[2] = 0.0;
        p.kp[0] = 1.0;
        assert!(!is_pure_damping(&p));
    }
}
