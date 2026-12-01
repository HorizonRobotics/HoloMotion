//! Non-blocking logging for real-time threads.
//!
//! The real-time thread only formats a line and `try_send`s it into a bounded queue;
//! a background thread prints it (stderr) and, for JSON events, appends it to a file.
//! When the queue is full the line is dropped and counted (`dropped()`), never
//! blocking the caller. [`AsyncLog::close`] drains the queue before returning, so a
//! clean shutdown loses nothing.

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::JoinHandle;

enum Line {
    /// print only
    Print(String),
    /// print `text`, append `json` (one line, newline included) to the file
    Event { text: String, json: String },
}

/// See the module docs.
pub struct AsyncLog {
    tx: Option<SyncSender<Line>>,
    dropped: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
    has_file: bool,
}

impl AsyncLog {
    /// `file`: JSON-lines target for [`event`](Self::event) (append); `capacity`: queue length.
    pub fn new(name: &str, file: Option<std::fs::File>, capacity: usize) -> Self {
        let (tx, rx) = sync_channel::<Line>(capacity.max(1));
        let has_file = file.is_some();
        let thread = std::thread::Builder::new()
            .name(format!("{name}-log"))
            .spawn(move || {
                let mut file = file;
                let mut err = std::io::stderr();
                while let Ok(l) = rx.recv() {
                    match l {
                        Line::Print(t) => {
                            let _ = writeln!(err, "{t}");
                        }
                        Line::Event { text, json } => {
                            if !text.is_empty() {
                                let _ = writeln!(err, "{text}");
                            }
                            if let Some(f) = file.as_mut() {
                                let _ = f.write_all(json.as_bytes());
                                let _ = f.flush();
                            }
                        }
                    }
                }
            })
            .ok();
        Self { tx: Some(tx), dropped: Arc::new(AtomicU64::new(0)), thread, has_file }
    }

    /// Open (create / append) `path` and start the logger.
    pub fn with_file(name: &str, path: Option<&PathBuf>, capacity: usize) -> std::io::Result<Self> {
        let f = match path {
            Some(p) => {
                if let Some(d) = p.parent() {
                    std::fs::create_dir_all(d).ok();
                }
                Some(std::fs::OpenOptions::new().create(true).append(true).open(p)?)
            }
            None => None,
        };
        Ok(Self::new(name, f, capacity))
    }

    pub fn has_file(&self) -> bool {
        self.has_file
    }

    fn send(&self, l: Line) {
        let Some(tx) = &self.tx else { return };
        match tx.try_send(l) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Print a line (stderr) from the background thread.
    pub fn print(&self, text: String) {
        self.send(Line::Print(text));
    }

    /// Print `text` (skipped if empty) and append `json` + newline to the file.
    pub fn event(&self, text: String, mut json: String) {
        json.push('\n');
        self.send(Line::Event { text, json });
    }

    /// Lines dropped because the queue was full.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Write everything queued, then stop the background thread. Idempotent.
    pub fn close(&mut self) {
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for AsyncLog {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drains_on_close_and_counts_drops() {
        let dir = std::env::temp_dir().join(format!("hd_evlog_{}", std::process::id()));
        let p = dir.join("ev.jsonl");
        let _ = std::fs::remove_file(&p);
        let mut l = AsyncLog::with_file("t", Some(&p), 4096).unwrap();
        for i in 0..1000 {
            l.event(String::new(), format!("{{\"i\":{i}}}"));
        }
        l.close();
        let text = std::fs::read_to_string(&p).unwrap();
        assert_eq!(text.lines().count() as u64 + l.dropped(), 1000);
        assert_eq!(l.dropped(), 0);
        // tiny queue + a blocked consumer: sends never block, drops are counted
        let (tx, _rx) = sync_channel::<Line>(1);
        let tiny = AsyncLog { tx: Some(tx), dropped: Arc::new(AtomicU64::new(0)), thread: None, has_file: false };
        let t0 = std::time::Instant::now();
        for _ in 0..100 {
            tiny.print("x".into());
        }
        assert!(t0.elapsed() < std::time::Duration::from_millis(50));
        assert_eq!(tiny.dropped(), 99);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
