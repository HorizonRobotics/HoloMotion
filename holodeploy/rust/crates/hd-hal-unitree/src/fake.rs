//! TEST ONLY: a fake hg robot that publishes `LowState_` on the loopback interface.
//!
//! Lets DDS integration tests exercise [`crate::UnitreeHg`] end-to-end without a
//! simulator. Both types refuse to exist unless the network interface -- and the
//! process-wide ChannelFactory -- is `lo`: publishing a fake lowstate on a robot's
//! network would feed garbage to whatever runs there.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};

use crate::{ffi, LowStatePod};

fn require_loopback(nic: &str) -> Result<()> {
    if nic != "lo" {
        bail!("fake robot: refusing network interface '{nic}' (loopback 'lo' only)");
    }
    if let Some((_, f)) = crate::channel_factory() {
        if f != "lo" {
            bail!("fake robot: the process-wide ChannelFactory is on '{f}', not 'lo'; refusing");
        }
    }
    Ok(())
}

/// Raw `LowState_` publisher on `lo` (encodes the pod and fills the CRC).
pub struct LowStatePublisher {
    hal: cxx::UniquePtr<ffi::bridge::Hal>,
}

impl LowStatePublisher {
    pub fn new(domain_id: i32, nic: &str, topic: &str) -> Result<Self> {
        require_loopback(nic)?;
        let hal = crate::open_hal(domain_id, nic).context("ChannelFactory init")?;
        // the factory may have been initialised by this very call: check again
        require_loopback(nic)?;
        hal.start_lowstate_publisher(topic).map_err(|e| anyhow!("lowstate publisher: {e}"))?;
        Ok(Self { hal })
    }

    /// Publish one sample (`crc`, `crc_ok`, `stamp_ns`, `seq` are ignored; the CRC is
    /// computed). Single publishing thread only.
    pub fn publish(&self, st: &LowStatePod) -> bool {
        self.hal.publish_lowstate(st)
    }
}

/// Fake robot: publishes a shared `LowStatePod` at `hz` from its own thread on `lo`
/// (tick incremented per sample). Modify the state with [`FakeRobot::with_state`].
pub struct FakeRobot {
    state: Arc<Mutex<LowStatePod>>,
    running: Arc<AtomicBool>,
    sent: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl FakeRobot {
    pub fn start(domain_id: i32, nic: &str, topic: &str, hz: f64, initial: LowStatePod) -> Result<Self> {
        let publisher = LowStatePublisher::new(domain_id, nic, topic)?;
        let state = Arc::new(Mutex::new(initial));
        let running = Arc::new(AtomicBool::new(true));
        let sent = Arc::new(AtomicU64::new(0));
        let (s, r, n) = (state.clone(), running.clone(), sent.clone());
        let period = Duration::from_secs_f64(1.0 / hz);
        let thread = std::thread::Builder::new()
            .name("fake-robot".into())
            .spawn(move || {
                let mut next = Instant::now();
                while r.load(Ordering::Acquire) {
                    let st = {
                        let mut g = s.lock().unwrap_or_else(|e| e.into_inner());
                        g.tick = g.tick.wrapping_add(1);
                        *g
                    };
                    if publisher.publish(&st) {
                        n.fetch_add(1, Ordering::Relaxed);
                    }
                    next += period;
                    let now = Instant::now();
                    if next > now {
                        std::thread::sleep(next - now);
                    } else {
                        next = now;
                    }
                }
            })
            .context("spawning fake robot")?;
        Ok(Self { state, running, sent, thread: Some(thread) })
    }

    /// Mutate the published state (applies from the next sample on).
    pub fn with_state<R>(&self, f: impl FnOnce(&mut LowStatePod) -> R) -> R {
        f(&mut self.state.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Set the `wireless_remote` key bitmask (bit order of [`crate::BUTTONS`]).
    pub fn set_remote_keys(&self, keys: u16) {
        self.with_state(|s| s.wireless_remote[2..4].copy_from_slice(&keys.to_le_bytes()));
    }

    /// Samples published so far.
    pub fn sent(&self) -> u64 {
        self.sent.load(Ordering::Relaxed)
    }
}

impl Drop for FakeRobot {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
