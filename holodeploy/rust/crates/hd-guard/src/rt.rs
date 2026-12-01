//! Real-time helpers: monotonic clock, absolute-deadline sleeping, SCHED_FIFO,
//! CPU pinning and a fixed-size latency histogram (no allocation in the loop).

use std::time::Duration;

/// `CLOCK_MONOTONIC` in integer nanoseconds (same clock as Python
/// `time.monotonic_ns()` on Linux). Real HALs must stamp `RobotState::stamp_ns`
/// with this clock so the staleness check is meaningful.
pub fn monotonic_ns() -> i64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: valid pointer to a timespec; CLOCK_MONOTONIC always exists on Linux.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    #[allow(clippy::unnecessary_cast)] // time_t / c_long are not i64 on every target
    let ns = ts.tv_sec as i64 * 1_000_000_000 + ts.tv_nsec as i64;
    ns
}

/// Wall clock (unix epoch) in nanoseconds.
pub fn wall_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

/// Sleep until the absolute `CLOCK_MONOTONIC` deadline `deadline_ns`:
/// `clock_nanosleep(TIMER_ABSTIME)` up to `spin_ns` before the deadline, then
/// busy-spin the remainder (hybrid: low CPU, sub-10 us wake-up error).
pub fn sleep_until_ns(deadline_ns: i64, spin_ns: i64) {
    let coarse = deadline_ns - spin_ns.max(0);
    if coarse > monotonic_ns() {
        let ts = libc::timespec {
            tv_sec: (coarse / 1_000_000_000) as libc::time_t,
            tv_nsec: (coarse % 1_000_000_000) as libc::c_long,
        };
        loop {
            // SAFETY: valid timespec; remaining-time pointer unused with TIMER_ABSTIME.
            let rc = unsafe {
                libc::clock_nanosleep(libc::CLOCK_MONOTONIC, libc::TIMER_ABSTIME, &ts, std::ptr::null_mut())
            };
            if rc != libc::EINTR {
                break;
            }
        }
    }
    while monotonic_ns() < deadline_ns {
        std::hint::spin_loop();
    }
}

/// Sleep for a relative duration (not time critical).
pub fn sleep(d: Duration) {
    std::thread::sleep(d);
}

/// Outcome of the best-effort real-time setup, for logs/status.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RtSetup {
    /// SCHED_FIFO priority actually applied
    pub priority: Option<i32>,
    /// CPUs the thread was pinned to
    pub cpus: Vec<usize>,
    /// human-readable problems (e.g. EPERM without CAP_SYS_NICE / rtprio limit)
    pub warnings: Vec<String>,
}

/// Configure the *calling* thread: minimal timer slack, optional CPU pinning and
/// optional SCHED_FIFO priority (`priority > 0`). Never fails; problems are
/// returned as warnings.
pub fn setup_current_thread(priority: i32, cpus: &[usize]) -> RtSetup {
    let mut out = RtSetup::default();
    // SAFETY: prctl with PR_SET_TIMERSLACK takes an unsigned long value.
    unsafe {
        libc::prctl(libc::PR_SET_TIMERSLACK, 1 as libc::c_ulong, 0, 0, 0);
    }
    if !cpus.is_empty() {
        // SAFETY: cpu_set_t is plain data; CPU_SET bounds are checked below.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            let max = 8 * std::mem::size_of::<libc::cpu_set_t>();
            for &c in cpus.iter().filter(|&&c| c < max) {
                libc::CPU_SET(c, &mut set);
            }
            // pid 0 = calling thread
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0 {
                out.cpus = cpus.to_vec();
            } else {
                out.warnings.push(format!(
                    "cpu_affinity {cpus:?} not applied: {}",
                    std::io::Error::last_os_error()
                ));
            }
        }
    }
    if priority > 0 {
        // SAFETY: plain FFI calls with a valid sched_param.
        unsafe {
            let lo = libc::sched_get_priority_min(libc::SCHED_FIFO);
            let hi = libc::sched_get_priority_max(libc::SCHED_FIFO);
            let p = priority.clamp(lo, hi);
            let param = libc::sched_param { sched_priority: p };
            let rc = libc::pthread_setschedparam(libc::pthread_self(), libc::SCHED_FIFO, &param);
            if rc == 0 {
                out.priority = Some(p);
            } else {
                out.warnings.push(format!(
                    "SCHED_FIFO priority {p} not permitted ({}); running with normal scheduling \
                     (grant CAP_SYS_NICE or raise `ulimit -r`)",
                    std::io::Error::from_raw_os_error(rc)
                ));
            }
        }
    }
    out
}

/// Latency histogram with 1 us bins up to `MAX_US`, plus an overflow bucket and
/// exact max. Recording is O(1) and allocation-free.
#[derive(Clone)]
pub struct LatencyHistogram {
    bins: Box<[u32]>,
    overflow: u64,
    count: u64,
    sum_ns: i128,
    max_ns: i64,
    min_ns: i64,
}

/// Summary of a [`LatencyHistogram`] (microseconds).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LatencySummary {
    pub count: u64,
    pub mean_us: f64,
    pub p50_us: f64,
    pub p99_us: f64,
    pub p999_us: f64,
    pub max_us: f64,
    pub min_us: f64,
}

impl LatencyHistogram {
    /// Upper bound of the fine-grained range (values above land in `overflow`).
    pub const MAX_US: usize = 20_000;

    pub fn new() -> Self {
        Self {
            bins: vec![0u32; Self::MAX_US].into_boxed_slice(),
            overflow: 0,
            count: 0,
            sum_ns: 0,
            max_ns: i64::MIN,
            min_ns: i64::MAX,
        }
    }

    /// Record one sample (negative values are clamped to 0).
    pub fn record_ns(&mut self, ns: i64) {
        let ns = ns.max(0);
        let us = (ns / 1000) as usize;
        if us < Self::MAX_US {
            self.bins[us] = self.bins[us].saturating_add(1);
        } else {
            self.overflow += 1;
        }
        self.count += 1;
        self.sum_ns += ns as i128;
        self.max_ns = self.max_ns.max(ns);
        self.min_ns = self.min_ns.min(ns);
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn clear(&mut self) {
        self.bins.fill(0);
        self.overflow = 0;
        self.count = 0;
        self.sum_ns = 0;
        self.max_ns = i64::MIN;
        self.min_ns = i64::MAX;
    }

    /// Quantile `q` in [0, 1] (bin upper edge, us); overflow reports the max.
    pub fn quantile_us(&self, q: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let target = ((q * self.count as f64).ceil() as u64).clamp(1, self.count);
        let mut acc = 0u64;
        for (i, &b) in self.bins.iter().enumerate() {
            acc += b as u64;
            if acc >= target {
                return ((i + 1) as f64).min(self.max_ns as f64 / 1e3);
            }
        }
        self.max_ns as f64 / 1e3
    }

    pub fn summary(&self) -> LatencySummary {
        if self.count == 0 {
            return LatencySummary::default();
        }
        LatencySummary {
            count: self.count,
            mean_us: self.sum_ns as f64 / self.count as f64 / 1e3,
            p50_us: self.quantile_us(0.5),
            p99_us: self.quantile_us(0.99),
            p999_us: self.quantile_us(0.999),
            max_us: self.max_ns as f64 / 1e3,
            min_us: self.min_ns as f64 / 1e3,
        }
    }
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for LatencyHistogram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LatencyHistogram").field("summary", &self.summary()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_quantiles() {
        let mut h = LatencyHistogram::new();
        for i in 0..100 {
            h.record_ns(i * 1000 + 500);
        }
        let s = h.summary();
        assert_eq!(s.count, 100);
        assert_eq!(s.p50_us, 50.0);
        assert_eq!(s.p99_us, 99.0);
        assert!((s.max_us - 99.5).abs() < 1e-9);
        h.record_ns(1_000_000_000);
        assert_eq!(h.summary().max_us, 1e6);
        h.clear();
        assert_eq!(h.count(), 0);
        assert_eq!(h.bins.len(), LatencyHistogram::MAX_US);
    }

    #[test]
    fn sleep_until_is_accurate() {
        let t0 = monotonic_ns();
        let dl = t0 + 2_000_000;
        sleep_until_ns(dl, 100_000);
        let late = monotonic_ns() - dl;
        assert!((0..1_000_000).contains(&late), "late by {late} ns");
    }
}
