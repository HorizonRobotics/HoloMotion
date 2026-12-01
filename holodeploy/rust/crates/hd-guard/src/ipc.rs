//! Non-blocking framed connection over a unix-domain stream socket.
//!
//! Why a unix socket (and not shared memory): the kernel closes the socket the moment
//! the peer process dies (`kill -9`, segfault in onnxruntime / TensorRT), so the guard
//! learns about a crashed policy immediately instead of waiting for a heartbeat
//! timeout; a crashing policy cannot scribble over guard memory; blocking reads give
//! event-driven wake-ups (the guard forwards a policy command as soon as it arrives,
//! no polling period); access is controlled by file permissions. The cost is two
//! syscalls per message (a few microseconds at 50 Hz), measured in
//! `tests/ipc_latency.rs` / `claw/architecture/details.md`.

use std::io::{ErrorKind, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};

use crate::proto::{FrameBuf, Msg, Writer};

/// Unsent bytes above which the peer is considered dead (it stopped reading).
pub const MAX_PENDING: usize = 256 * 1024;

/// The peer closed the connection (EOF / reset).
#[derive(Debug)]
pub struct Closed(pub String);

impl std::fmt::Display for Closed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "connection closed: {}", self.0)
    }
}

impl std::error::Error for Closed {}

/// True when `e` is a [`Closed`].
pub fn is_closed(e: &anyhow::Error) -> bool {
    e.downcast_ref::<Closed>().is_some()
}

/// Default socket path: `$HOLODEPLOY_GUARD_SOCKET`, else `$XDG_RUNTIME_DIR/holodeploy-guard.sock`,
/// else `/tmp/holodeploy-guard-$USER.sock`.
pub fn default_socket_path() -> PathBuf {
    if let Ok(p) = std::env::var("HOLODEPLOY_GUARD_SOCKET") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(d) = std::env::var("XDG_RUNTIME_DIR") {
        if !d.is_empty() && Path::new(&d).is_dir() {
            return Path::new(&d).join("holodeploy-guard.sock");
        }
    }
    let user = std::env::var("USER").unwrap_or_else(|_| "user".into());
    PathBuf::from(format!("/tmp/holodeploy-guard-{user}.sock"))
}

/// `poll()` a set of fds for readability; returns the readable flags (POLLIN, or
/// POLLHUP/POLLERR which also make the next read return EOF / error).
pub fn poll_readable(fds: &[i32], timeout: Duration) -> Vec<bool> {
    let mut p: Vec<libc::pollfd> =
        fds.iter().map(|&fd| libc::pollfd { fd, events: libc::POLLIN, revents: 0 }).collect();
    let ts = libc::timespec {
        tv_sec: timeout.as_secs().min(i32::MAX as u64) as libc::time_t,
        tv_nsec: timeout.subsec_nanos() as libc::c_long,
    };
    // SAFETY: valid pollfd array of the given length and a valid timespec (ppoll: ns
    // resolution, unlike poll()'s milliseconds).
    let rc = unsafe { libc::ppoll(p.as_mut_ptr(), p.len() as libc::nfds_t, &ts, std::ptr::null()) };
    if rc <= 0 {
        return vec![false; fds.len()];
    }
    p.iter().map(|x| x.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0).collect()
}

/// One framed, non-blocking connection.
pub struct Conn {
    stream: UnixStream,
    rx: FrameBuf,
    tx: Vec<u8>,
    w: Writer,
    scratch: Box<[u8; 16384]>,
    pub sent: u64,
    pub received: u64,
}

impl Conn {
    pub fn new(stream: UnixStream) -> Result<Self> {
        stream.set_nonblocking(true).context("set_nonblocking")?;
        Ok(Self {
            stream,
            rx: FrameBuf::default(),
            tx: Vec::with_capacity(8192),
            w: Writer::default(),
            scratch: Box::new([0u8; 16384]),
            sent: 0,
            received: 0,
        })
    }

    /// Connect to a guard socket.
    pub fn connect(path: &Path) -> Result<Self> {
        let s = UnixStream::connect(path).with_context(|| format!("connecting to guard socket {}", path.display()))?;
        Self::new(s)
    }

    pub fn fd(&self) -> i32 {
        self.stream.as_raw_fd()
    }

    /// Pid of the peer process (SO_PEERCRED).
    pub fn peer_pid(&self) -> Option<i32> {
        let mut cred = libc::ucred { pid: 0, uid: 0, gid: 0 };
        let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        // SAFETY: valid out-pointers for SO_PEERCRED on a unix socket.
        let rc = unsafe {
            libc::getsockopt(
                self.fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                &mut cred as *mut _ as *mut libc::c_void,
                &mut len,
            )
        };
        (rc == 0).then_some(cred.pid)
    }

    /// Queue a message and write as much as the socket accepts without blocking.
    pub fn send(&mut self, m: &Msg) -> Result<()> {
        let bytes = self.w.encode(m);
        self.tx.extend_from_slice(bytes);
        self.sent += 1;
        self.flush()
    }

    /// Unsent bytes.
    pub fn pending(&self) -> usize {
        self.tx.len()
    }

    /// Write queued bytes without blocking. Errors when the peer is gone or has not
    /// read for [`MAX_PENDING`] bytes.
    pub fn flush(&mut self) -> Result<()> {
        while !self.tx.is_empty() {
            match self.stream.write(&self.tx) {
                Ok(0) => bail!(Closed("write returned 0".into())),
                Ok(n) => {
                    self.tx.drain(..n);
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if matches!(e.kind(), ErrorKind::BrokenPipe | ErrorKind::ConnectionReset) => {
                    bail!(Closed(e.to_string()))
                }
                Err(e) => return Err(anyhow!(e).context("socket write")),
            }
        }
        if self.tx.len() > MAX_PENDING {
            bail!(Closed(format!("peer stopped reading ({} bytes unsent)", self.tx.len())));
        }
        Ok(())
    }

    /// Read everything available without blocking and return the next complete
    /// message, if any. EOF -> [`Closed`].
    pub fn try_recv(&mut self) -> Result<Option<Msg>> {
        if let Some(m) = self.rx.next_msg()? {
            self.received += 1;
            return Ok(Some(m));
        }
        loop {
            match self.stream.read(&mut self.scratch[..]) {
                Ok(0) => bail!(Closed("EOF".into())),
                Ok(n) => {
                    self.rx.extend(&self.scratch[..n]);
                    if n < self.scratch.len() {
                        break;
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::ConnectionReset => bail!(Closed(e.to_string())),
                Err(e) => return Err(anyhow!(e).context("socket read")),
            }
        }
        let m = self.rx.next_msg()?;
        if m.is_some() {
            self.received += 1;
        }
        Ok(m)
    }

    /// Block up to `timeout` for the next message (None on timeout).
    pub fn recv_timeout(&mut self, timeout: Duration) -> Result<Option<Msg>> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if let Some(m) = self.try_recv()? {
                return Ok(Some(m));
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            if !self.tx.is_empty() {
                self.flush()?;
            }
            poll_readable(&[self.fd()], (deadline - now).min(Duration::from_millis(50)));
        }
    }
}
