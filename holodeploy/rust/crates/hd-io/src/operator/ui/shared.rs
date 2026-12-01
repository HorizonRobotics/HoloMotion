//! Control-thread -> Blueprint-UI hand-off. The control thread only does relaxed
//! atomic stores and, for the rare refusal alert, a `try_lock` that drops the
//! update instead of waiting. The UI thread reads.
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use parking_lot::Mutex;

/// FSM mode names in robot_stream / TickRecord code order, plus the runtime's
/// virtual `STAND` (ACTIVE on the controller's standing reference) and `KEEP` (teleop
/// interrupted: the policy holds the last pose); UI only.
pub const FSM_NAMES: [&str; 8] = ["PASSIVE", "DAMPING", "STANDUP", "HOLD", "ACTIVE", "ESTOP", "STAND", "KEEP"];
pub const FSM_UNKNOWN: u8 = u8::MAX;

/// SONIC VR three-point mode (else planner)
pub const FLAG_VR: u8 = 1;
/// the source would accept a HOLD activation click (tracking valid)
pub const FLAG_READY: u8 = 2;
/// HoloMotion reference frozen in ACTIVE
pub const FLAG_FROZEN: u8 = 4;
/// headset session connected
pub const FLAG_CONNECTED: u8 = 8;

/// Longest alert text kept (characters).
pub const ALERT_MAX_CHARS: usize = 120;

pub fn fsm_code(name: &str) -> u8 {
    FSM_NAMES.iter().position(|n| *n == name).map_or(FSM_UNKNOWN, |i| i as u8)
}

pub struct ControlShared {
    fsm: AtomicU8,
    flags: AtomicU8,
    /// `util::monotonic_s` of the last control tick, f64 bits (0.0 = never)
    last_tick: AtomicU64,
    /// policy step rate, f64 bits: negative = not running, NaN = unknown
    rate: AtomicU64,
    /// bumped on every discrete change (fsm / flags / alert)
    version: AtomicU64,
    alert: Mutex<(u64, String)>,
    alerts_dropped: AtomicU64,
    /// UI thread -> source notices (collection recording edges), drained by `poll`
    ui_notices: Mutex<Vec<&'static str>>,
}

impl Default for ControlShared {
    fn default() -> Self {
        Self {
            fsm: AtomicU8::new(FSM_UNKNOWN), flags: AtomicU8::new(0),
            last_tick: AtomicU64::new(0f64.to_bits()), rate: AtomicU64::new(f64::NAN.to_bits()),
            version: AtomicU64::new(0), alert: Mutex::new((0, String::new())),
            alerts_dropped: AtomicU64::new(0), ui_notices: Mutex::new(Vec::new()),
        }
    }
}

/// What the UI thread sees.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlSnapshot {
    pub fsm: Option<&'static str>,
    pub flags: u8,
    pub last_tick: f64,
    pub rate: f64,
    pub version: u64,
    pub alert_seq: u64,
    pub alert: String,
}

impl ControlSnapshot {
    pub fn has(&self, flag: u8) -> bool { self.flags & flag != 0 }
}

impl ControlShared {
    /// Control thread, every tick. Lock-free, allocation-free.
    pub fn publish_tick(&self, fsm: u8, flags: u8, rate: f64, now: f64) {
        let changed = (self.fsm.swap(fsm, Ordering::Relaxed) != fsm)
            | (self.flags.swap(flags, Ordering::Relaxed) != flags);
        self.rate.store(rate.to_bits(), Ordering::Relaxed);
        self.last_tick.store(now.to_bits(), Ordering::Release);
        if changed { self.version.fetch_add(1, Ordering::Release); }
    }

    /// Control thread (refusal notice). Never waits: a contended slot drops the alert.
    pub fn post_alert(&self, text: &str) -> bool {
        let Some(mut slot) = self.alert.try_lock() else {
            self.alerts_dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        slot.0 += 1;
        slot.1.clear();
        for (i, c) in text.chars().enumerate() {
            if i >= ALERT_MAX_CHARS { slot.1.push('…'); break; }
            slot.1.push(c);
        }
        drop(slot);
        self.version.fetch_add(1, Ordering::Release);
        true
    }

    pub fn alerts_dropped(&self) -> u64 { self.alerts_dropped.load(Ordering::Relaxed) }

    /// UI thread: queue a source notice (bounded; the oldest are kept).
    pub fn post_notice(&self, notice: &'static str) {
        let mut q = self.ui_notices.lock();
        if q.len() < 8 { q.push(notice); }
    }

    /// Control thread: move queued notices into `out`. Never waits (contended: next tick).
    pub fn take_notices(&self, out: &mut Vec<String>) {
        if let Some(mut q) = self.ui_notices.try_lock() {
            out.extend(q.drain(..).map(String::from));
        }
    }

    /// UI thread.
    pub fn snapshot(&self) -> ControlSnapshot {
        let version = self.version.load(Ordering::Acquire);
        let (alert_seq, alert) = self.alert.lock().clone();
        let fsm = self.fsm.load(Ordering::Relaxed);
        ControlSnapshot {
            fsm: FSM_NAMES.get(fsm as usize).copied(),
            flags: self.flags.load(Ordering::Relaxed),
            last_tick: f64::from_bits(self.last_tick.load(Ordering::Acquire)),
            rate: f64::from_bits(self.rate.load(Ordering::Relaxed)),
            version, alert_seq, alert,
        }
    }

    /// Test hook: hold the alert slot as a slow UI reader would.
    #[cfg(test)]
    pub(crate) fn lock_alert_for_test(&self) -> parking_lot::MutexGuard<'_, (u64, String)> {
        self.alert.lock()
    }
}

/// Measured policy step rate (control thread). Counts control ticks while the policy
/// steps (FSM ACTIVE) over `window_s` windows of wall-clock time.
pub struct RateMeter {
    window_s: f64,
    start: f64,
    ticks: u32,
    rate: f64,
}

impl RateMeter {
    pub fn new(window_s: f64) -> Self { Self { window_s, start: f64::NAN, ticks: 0, rate: f64::NAN } }

    /// -1 = not running, NaN = first window not complete yet, else Hz.
    pub fn tick(&mut self, now: f64, running: bool) -> f64 {
        if !running {
            self.start = f64::NAN;
            self.ticks = 0;
            self.rate = f64::NAN;
            return -1.0;
        }
        if self.start.is_nan() {
            self.start = now;
            return self.rate;
        }
        self.ticks += 1;
        let dt = now - self.start;
        if dt >= self.window_s {
            self.rate = self.ticks as f64 / dt;
            self.start = now;
            self.ticks = 0;
        }
        self.rate
    }
}
