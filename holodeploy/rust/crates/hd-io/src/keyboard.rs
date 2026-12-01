//! Terminal keyboard source (port of `teleop/keyboard.py`, sim / bench use).
//! Terminals give no key-up events, so motion keys are *latched* increments; space
//! clears them.
//!
//! ```text
//! 1 standup   2 activate   h hold   0 damp   x estop
//! w/s fwd/back   a/d left/right   q/e turn   space stop   m cycle loco mode
//! r episode toggle   g success   f failure   k discard
//! t takeover toggle (DAgger)   i reinit heading
//! ```
//!
//! stdin is put in cbreak mode (no echo, no line buffering) via termios while running.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::Result;
use hd_core::{events, CommandFrame, CommandSource, FrameMode, RobotState, SourceOutput, SourceRole};
use parking_lot::Mutex;
use serde_yaml::Value;

use crate::joystick::LocomotionMapper;
use crate::util::cfg_f64;

/// Key -> operator event.
pub fn event_for_key(ch: char) -> Option<&'static str> {
    Some(match ch {
        '1' => events::STANDUP,
        '2' => events::ACTIVATE,
        'h' => events::HOLD,
        '0' => events::DAMP,
        'x' => events::ESTOP,
        'r' => events::EPISODE_TOGGLE,
        'g' => events::EPISODE_SUCCESS,
        'f' => events::EPISODE_FAILURE,
        'k' => events::EPISODE_DISCARD,
        't' => events::TAKEOVER_TOGGLE,
        'i' => events::REINIT_HEADING,
        _ => return None,
    })
}

const MODES: [Option<i32>; 5] = [None, Some(0), Some(1), Some(2), Some(3)];

#[derive(Debug)]
struct KeyState {
    step: f64,
    fwd: f64,
    lat: f64,
    turn: f64,
    mode_i: usize,
    events: Vec<String>,
}

impl KeyState {
    fn press(&mut self, ch: char) {
        let clip = |v: f64| v.clamp(-1.0, 1.0);
        if let Some(ev) = event_for_key(ch) {
            self.events.push(ev.into());
            return;
        }
        match ch {
            'w' => self.fwd = clip(self.fwd + self.step),
            's' => self.fwd = clip(self.fwd - self.step),
            'd' => self.lat = clip(self.lat + self.step),
            'a' => self.lat = clip(self.lat - self.step),
            'e' => self.turn = clip(self.turn + self.step),
            'q' => self.turn = clip(self.turn - self.step),
            ' ' => (self.fwd, self.lat, self.turn) = (0.0, 0.0, 0.0),
            'm' => self.mode_i = (self.mode_i + 1) % MODES.len(),
            _ => {}
        }
    }
}

/// Saved terminal attributes, restored on stop / drop.
struct RawMode {
    old: libc::termios,
}

impl RawMode {
    fn enable() -> Option<Self> {
        // SAFETY: isatty/tcgetattr/tcsetattr on fd 0 with valid termios pointers.
        unsafe {
            if libc::isatty(0) != 1 {
                return None;
            }
            let mut old: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(0, &mut old) != 0 {
                return None;
            }
            let mut t = old;
            t.c_lflag &= !(libc::ECHO | libc::ICANON); // tty.setcbreak
            t.c_cc[libc::VMIN] = 1;
            t.c_cc[libc::VTIME] = 0;
            if libc::tcsetattr(0, libc::TCSAFLUSH, &t) != 0 {
                return None;
            }
            Some(Self { old })
        }
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        // SAFETY: restoring attributes previously read from fd 0.
        unsafe {
            libc::tcsetattr(0, libc::TCSADRAIN, &self.old);
        }
    }
}

/// `kind: keyboard` command source (keys `step`, `mapper`).
pub struct KeyboardSource {
    name: String,
    mapper: LocomotionMapper,
    keys: Arc<Mutex<KeyState>>,
    running: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    raw: Option<RawMode>,
}

impl KeyboardSource {
    pub fn new(name: &str, step: f64, mapper: LocomotionMapper) -> Self {
        Self {
            name: name.into(),
            mapper,
            keys: Arc::new(Mutex::new(KeyState { step, fwd: 0.0, lat: 0.0, turn: 0.0, mode_i: 0, events: vec![] })),
            running: Arc::new(AtomicBool::new(false)),
            thread: None,
            raw: None,
        }
    }

    pub fn from_value(name: &str, cfg: &Value) -> Result<Self> {
        let base = LocomotionMapper { deadzone: 0.0, ..LocomotionMapper::default() };
        let mut mapper = LocomotionMapper::from_value(cfg.get("mapper"), base);
        mapper.deadzone = 0.0;
        Ok(Self::new(name, cfg_f64(cfg, "step", 0.25), mapper))
    }

    /// Inject a key press (tests, other front-ends).
    pub fn press(&self, ch: char) {
        self.keys.lock().press(ch);
    }
}

impl CommandSource for KeyboardSource {
    fn name(&self) -> &str {
        &self.name
    }

    fn role(&self) -> SourceRole {
        SourceRole::Human
    }

    fn start(&mut self) -> Result<()> {
        if self.thread.is_some() {
            return Ok(());
        }
        let Some(raw) = RawMode::enable() else { return Ok(()) }; // not a tty: no-op
        self.raw = Some(raw);
        self.running.store(true, Ordering::SeqCst);
        let (running, keys) = (self.running.clone(), self.keys.clone());
        self.thread = Some(std::thread::Builder::new().name("keyboard".into()).spawn(move || {
            while running.load(Ordering::Relaxed) {
                let mut pfd = libc::pollfd { fd: 0, events: libc::POLLIN, revents: 0 };
                // SAFETY: one valid pollfd; read into a 1-byte stack buffer.
                let n = unsafe { libc::poll(&mut pfd, 1, 100) };
                if n > 0 && pfd.revents & libc::POLLIN != 0 {
                    let mut b = [0u8; 1];
                    let r = unsafe { libc::read(0, b.as_mut_ptr() as *mut libc::c_void, 1) };
                    if r == 1 {
                        keys.lock().press(b[0] as char);
                    } else if r == 0 {
                        break; // EOF
                    }
                }
            }
        })?);
        Ok(())
    }

    fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        self.raw = None;
    }

    fn poll(&mut self, _state: Option<&RobotState>, now_ns: i64) -> SourceOutput {
        let (events, fwd, lat, turn, mode_i) = {
            let mut k = self.keys.lock();
            (std::mem::take(&mut k.events), k.fwd, k.lat, k.turn, k.mode_i)
        };
        self.mapper.mode_override = MODES[mode_i];
        if events.iter().any(|e| e == events::ACTIVATE) {
            self.mapper.reset();
        }
        let frame = CommandFrame {
            stamp_ns: now_ns,
            source: self.name.clone(),
            mode: FrameMode::G1,
            locomotion: Some(self.mapper.update(fwd, lat, turn)),
            velocity: Some(self.mapper.velocity(fwd, lat, turn)),
            ..Default::default()
        };
        let active = fwd != 0.0 || lat != 0.0 || turn != 0.0;
        SourceOutput { frame: Some(frame), events, active, ..Default::default() }
    }
}

impl Drop for KeyboardSource {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys() {
        let mut k = KeyboardSource::from_value("kb", &Value::Null).unwrap();
        for c in ['2', 'w', 'w', 'e', 'm', 'm'] {
            k.press(c);
        }
        let o = k.poll(None, 3);
        assert_eq!(o.events, vec!["activate"]);
        assert!(o.active);
        let lo = o.frame.unwrap().locomotion.unwrap();
        assert_eq!(lo.mode, 1); // mode override cycled to Some(1)
        assert!((lo.speed - 0.75).abs() < 1e-9);
        k.press(' ');
        assert!(!k.poll(None, 4).active);
    }
}
