//! Checked, bounded handover from Unitree's built-in motion controller.
use anyhow::{bail, Context, Result};

const MAX_RELEASE_ATTEMPTS: usize = 10;

trait Client {
    fn check(&mut self) -> Result<String>;
    fn release(&mut self) -> Result<i32>;
}

fn ensure_released(client: &mut impl Client, mut wait: impl FnMut()) -> Result<()> {
    for attempt in 0..=MAX_RELEASE_ATTEMPTS {
        let name = client.check().context("MotionSwitcher CheckMode")?;
        if name.is_empty() {
            eprintln!("[unitree_hg] built-in motion mode released (CheckMode name is empty)");
            return Ok(());
        }
        if attempt == MAX_RELEASE_ATTEMPTS {
            bail!("built-in motion mode is still {name:?} after {attempt} release attempts; refusing low-level control");
        }
        eprintln!(
            "[unitree_hg] releasing built-in motion mode {name:?} ({}/{MAX_RELEASE_ATTEMPTS})",
            attempt + 1
        );
        let rc = client.release().context("MotionSwitcher ReleaseMode")?;
        if rc != 0 {
            bail!("MotionSwitcher ReleaseMode failed, code {rc}; refusing low-level control");
        }
        wait();
    }
    unreachable!()
}

pub(crate) fn release(hal: &crate::ffi::bridge::Hal, timeout: f64) -> Result<()> {
    struct SdkClient<'a> {
        hal: &'a crate::ffi::bridge::Hal,
        timeout: f32,
    }
    impl Client for SdkClient<'_> {
        fn check(&mut self) -> Result<String> {
            self.hal
                .check_mode(self.timeout)
                .map_err(anyhow::Error::from)
        }
        fn release(&mut self) -> Result<i32> {
            self.hal.release_mode().map_err(anyhow::Error::from)
        }
    }
    ensure_released(
        &mut SdkClient {
            hal,
            timeout: timeout as f32,
        },
        || {
            std::thread::sleep(std::time::Duration::from_secs(1));
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    struct Fake {
        modes: VecDeque<Result<String>>,
        release_code: i32,
        release_error: bool,
        checks: usize,
        releases: usize,
    }
    impl Fake {
        fn new(modes: &[&str]) -> Self {
            Self {
                modes: modes.iter().map(|s| Ok(s.to_string())).collect(),
                release_code: 0,
                release_error: false,
                checks: 0,
                releases: 0,
            }
        }
    }
    impl Client for Fake {
        fn check(&mut self) -> Result<String> {
            self.checks += 1;
            self.modes.pop_front().unwrap_or_else(|| Ok("ai".into()))
        }
        fn release(&mut self) -> Result<i32> {
            self.releases += 1;
            if self.release_error {
                bail!("RPC timeout");
            }
            Ok(self.release_code)
        }
    }

    #[test]
    fn already_released_does_not_release_again() {
        let mut c = Fake::new(&[""]);
        ensure_released(&mut c, || panic!("must not wait")).unwrap();
        assert_eq!((c.checks, c.releases), (1, 0));
    }

    #[test]
    fn ai_handover_requires_successful_followup_check() {
        let mut c = Fake::new(&["ai", "ai", ""]);
        let mut waits = 0;
        ensure_released(&mut c, || waits += 1).unwrap();
        assert_eq!((c.checks, c.releases, waits), (3, 2, 2));
    }

    #[test]
    fn check_rpc_error_is_not_treated_as_empty_mode() {
        let mut c = Fake::new(&[]);
        c.modes.push_back(Err(anyhow::anyhow!("RPC timeout")));
        assert!(ensure_released(&mut c, || panic!("must not wait")).is_err());
        assert_eq!(c.releases, 0);
    }

    #[test]
    fn release_failure_aborts_before_any_success_check() {
        for transport_error in [false, true] {
            let mut c = Fake::new(&["ai", ""]);
            c.release_error = transport_error;
            c.release_code = 3102;
            assert!(ensure_released(&mut c, || panic!("must not wait")).is_err());
            assert_eq!((c.checks, c.releases), (1, 1));
        }
    }

    #[test]
    fn persistent_ai_fails_after_bounded_retries() {
        let mut c = Fake::new(&[]);
        assert!(ensure_released(&mut c, || {}).is_err());
        assert_eq!(
            (c.checks, c.releases),
            (MAX_RELEASE_ATTEMPTS + 1, MAX_RELEASE_ATTEMPTS)
        );
    }

    #[test]
    fn checks_result_of_last_allowed_release() {
        let mut modes = vec!["ai"; MAX_RELEASE_ATTEMPTS];
        modes.push("");
        let mut c = Fake::new(&modes);
        ensure_released(&mut c, || {}).unwrap();
        assert_eq!(c.releases, MAX_RELEASE_ATTEMPTS);
    }
}
