//! SIGINT / SIGTERM -> graceful stop of a running loop (used by the CLI).
//!
//! The signal handler only increments an atomic counter (async-signal-safe); a
//! watcher thread turns the first signal into `RuntimeHandle::request_stop`, which
//! makes the control thread leave its loop and run `ControlLoop::shutdown`
//! (damping command, `shutdown_damp_s`, recorder flush, HAL stop). A third signal
//! exits immediately (the HAL is then no longer streaming; the Unitree firmware
//! falls back to its own low-level behaviour) -- only as a last resort.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use hd_core::RuntimeHandle;

static SIGNALS: AtomicUsize = AtomicUsize::new(0);

extern "C" fn on_signal(_sig: libc::c_int) {
    SIGNALS.fetch_add(1, Ordering::SeqCst);
}

/// Install the SIGINT/SIGTERM handlers (idempotent).
pub fn install() {
    // SAFETY: `on_signal` only touches an atomic; sigaction struct is zero-initialized.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_signal as *const () as libc::sighandler_t;
        sa.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
    }
}

/// Number of SIGINT/SIGTERM received since start.
pub fn count() -> usize {
    SIGNALS.load(Ordering::SeqCst)
}

/// Watches the signal counter and stops `handle` on the first signal.
pub struct SignalWatcher {
    done: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl SignalWatcher {
    pub fn spawn(handle: Arc<dyn RuntimeHandle>) -> Self {
        install();
        let done = Arc::new(AtomicBool::new(false));
        let d = done.clone();
        let thread = std::thread::Builder::new()
            .name("hd-signals".into())
            .spawn(move || {
                let mut seen = count();
                while !d.load(Ordering::Relaxed) {
                    let n = count();
                    if n > seen {
                        if seen == 0 || n == 1 {
                            eprintln!("\n[holodeploy] interrupt: stopping (damping, flushing recorder)...");
                            handle.request_stop();
                        } else if n >= 3 {
                            eprintln!("[holodeploy] third interrupt: exiting immediately");
                            std::process::exit(130);
                        } else {
                            eprintln!("[holodeploy] already stopping; interrupt once more to force exit");
                        }
                        seen = n;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            })
            .expect("spawn signal watcher");
        Self { done, thread: Some(thread) }
    }

    /// True when at least one interrupt was received.
    pub fn interrupted(&self) -> bool {
        count() > 0
    }
}

impl Drop for SignalWatcher {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
