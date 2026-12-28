//! `announce:` for the control loop: each key goes to the `holodeploy-voice` process as one
//! non-blocking local UDP datagram `{"key": ..}` (docs/rust.md "Voice announcements").
//! No SDK and no DDS here; acks are drained and ignored, send errors (voice process not
//! running) drop the key. Never blocks the control thread.

use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};

use anyhow::{anyhow, bail, Result};
use hd_core::config::ValueExt;
use hd_core::Announcer;
use serde_yaml::Value;

/// `announce.endpoint` default; `holodeploy-voice` listens here.
pub const DEFAULT_ENDPOINT: &str = "127.0.0.1:18090";

pub struct UdpAnnouncer {
    socket: UdpSocket,
    target: SocketAddr,
    sent: u64,
    dropped: u64,
}

impl UdpAnnouncer {
    /// `endpoint`: `host:port`, loopback only.
    pub fn new(endpoint: &str) -> Result<Self> {
        let target = endpoint
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| anyhow!("announce.endpoint {endpoint}: no address"))?;
        if !target.ip().is_loopback() {
            bail!("announce.endpoint {endpoint}: holodeploy-voice is local (loopback only)");
        }
        let socket = UdpSocket::bind(if target.is_ipv4() { "127.0.0.1:0" } else { "[::1]:0" })?;
        socket.set_nonblocking(true)?;
        Ok(Self { socket, target, sent: 0, dropped: 0 })
    }

    /// `announce:` section: None when disabled.
    pub fn from_value(cfg: &Value) -> Result<Option<Self>> {
        if !cfg.bool_or("enabled", false) {
            return Ok(None);
        }
        Self::new(cfg.str_or("endpoint", DEFAULT_ENDPOINT)).map(Some)
    }

    /// (sent, dropped) datagrams.
    pub fn counts(&self) -> (u64, u64) {
        (self.sent, self.dropped)
    }
}

impl Announcer for UdpAnnouncer {
    fn announce(&mut self, key: &str) {
        let mut ack = [0u8; 256];
        while self.socket.recv(&mut ack).is_ok() {}
        let msg = serde_json::json!({ "key": key }).to_string();
        match self.socket.send_to(msg.as_bytes(), self.target) {
            Ok(_) => self.sent += 1,
            Err(_) => self.dropped += 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn sends_one_datagram_per_key_and_never_blocks_without_a_listener() {
        let listener = UdpSocket::bind("127.0.0.1:0").unwrap();
        listener.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let ep = listener.local_addr().unwrap().to_string();
        let mut a = UdpAnnouncer::new(&ep).unwrap();
        a.announce("HOLD");
        let mut buf = [0u8; 256];
        let (n, peer) = listener.recv_from(&mut buf).unwrap();
        assert_eq!(&buf[..n], br#"{"key":"HOLD"}"#);
        listener.send_to(br#"{"ok":true,"queued":true}"#, peer).unwrap();
        drop(listener); // the voice process is gone
        let t = Instant::now();
        for _ in 0..100 {
            a.announce("ACTIVE");
        }
        assert!(t.elapsed() < Duration::from_millis(50), "announce blocked: {:?}", t.elapsed());
        assert_eq!(a.counts().0 + a.counts().1, 101);
    }

    #[test]
    fn config_disabled_by_default_and_loopback_only() {
        assert!(UdpAnnouncer::from_value(&serde_yaml::from_str("{}").unwrap()).unwrap().is_none());
        assert!(UdpAnnouncer::from_value(&serde_yaml::from_str("{enabled: true}").unwrap()).unwrap().is_some());
        assert!(UdpAnnouncer::new("192.0.2.1:18090").is_err());
    }
}
