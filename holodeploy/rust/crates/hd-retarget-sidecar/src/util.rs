//! Clocks and logging.

/// CLOCK_MONOTONIC in ns (the clock holodeploy-rs stamps `mono_ns` with).
pub fn mono_ns() -> i64 {
    clock_ns(libc::CLOCK_MONOTONIC)
}

/// Process CPU time in seconds.
pub fn process_cpu_s() -> f64 {
    clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID) as f64 * 1e-9
}

/// Wall-clock time in seconds since the epoch.
pub fn realtime_s() -> f64 {
    clock_ns(libc::CLOCK_REALTIME) as f64 * 1e-9
}

#[allow(clippy::unnecessary_cast)] // time_t / c_long are not i64 everywhere
fn clock_ns(clock: libc::clockid_t) -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime only writes the timespec we pass.
    unsafe { libc::clock_gettime(clock, &mut ts) };
    ts.tv_sec as i64 * 1_000_000_000 + ts.tv_nsec as i64
}

/// `HH:MM:SS msg` on stdout (the Python sidecar's log format), flushed.
pub fn log(msg: &str) {
    use std::io::Write;
    let t = clock_ns(libc::CLOCK_REALTIME) / 1_000_000_000;
    // SAFETY: localtime_r writes only the tm we pass.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&(t as libc::time_t), &mut tm) };
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "{:02}:{:02}:{:02} {msg}",
        tm.tm_hour, tm.tm_min, tm.tm_sec
    );
    let _ = out.flush();
}

/// Logger handed to the core (tests pass a silent one).
pub type Log = Box<dyn Fn(&str) + Send>;

pub fn stdout_log() -> Log {
    Box::new(log)
}

/// Percentile (linear interpolation, numpy's default) of `v` (unsorted).
pub fn percentile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let x = (s.len() - 1) as f64 * p / 100.0;
    let (lo, hi) = (x.floor() as usize, x.ceil() as usize);
    s[lo] + (s[hi] - s[lo]) * (x - lo as f64)
}

#[cfg(test)]
mod tests {
    #[test]
    fn percentile_like_numpy() {
        let v = [3.0, 1.0, 2.0, 4.0];
        assert_eq!(super::percentile(&v, 50.0), 2.5);
        assert_eq!(super::percentile(&v, 100.0), 4.0);
        assert!((super::percentile(&v, 99.0) - 3.97).abs() < 1e-12);
    }
}
