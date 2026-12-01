//! Linux resume detection: CLOCK_MONOTONIC excludes suspend, CLOCK_BOOTTIME includes it.
//! Offset intervals bracket clock reads so preemption is not mistaken for suspend.
use anyhow::{ensure, Result};

#[derive(Default)]
pub(super) struct ResumeClock { bounds: Option<(f64, f64)> }
impl ResumeClock {
    pub fn observe(&mut self) -> Result<()> {
        let before = seconds(libc::CLOCK_MONOTONIC)?;
        let boot = seconds(libc::CLOCK_BOOTTIME)?;
        let after = seconds(libc::CLOCK_MONOTONIC)?;
        self.check(boot - after, boot - before)
    }
    fn check(&mut self, min: f64, max: f64) -> Result<()> {
        ensure!(min.is_finite() && max.is_finite() && min <= max, "invalid host clock bounds");
        let changed = self.bounds.is_some_and(|(old_min, old_max)|
            min > old_max + 0.001 || max < old_min - 0.001);
        self.bounds = Some(match self.bounds {
            Some((a, b)) if !changed && min.max(a) <= max.min(b) => (min.max(a), max.min(b)),
            _ => (min, max),
        });
        ensure!(!changed, "host resumed or monotonic clock discontinuity; re-calibrate");
        Ok(())
    }
}
fn seconds(clock: libc::clockid_t) -> Result<f64> {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: valid clock identifiers and a writable timespec.
    let rc = unsafe { libc::clock_gettime(clock, &mut ts) };
    ensure!(rc == 0, "host clock unavailable: {}", std::io::Error::last_os_error());
    Ok(ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resume_invalidates_once_without_preemption_false_positive() {
        let mut c = ResumeClock::default();
        c.check(10.0, 10.001).unwrap();
        c.check(9.0, 11.0).unwrap(); // a long preemption between reads
        assert!(c.check(12.0, 12.001).is_err()); // suspend offset changed
        c.check(12.0, 12.001).unwrap();
        let mut c = ResumeClock::default();
        c.observe().unwrap();
        c.observe().unwrap();
    }
}
