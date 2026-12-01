//! Minimal blocking HTTP/1.1 client for the local holodeploy-collect API (envelope
//! `{"ok": true, "data": ...}` / `{"ok": false, "error": ...}`). Runs on the
//! Blueprint UI thread only, with short connect / read timeouts.
use std::fmt;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use serde_json::{json, Value as Json};

#[derive(Clone, Debug, PartialEq)]
pub enum CollectorError {
    /// no connection / timeout
    Unreachable(String),
    /// HTTP status + the server's `error`
    Http(u16, String),
    Invalid(String),
}

impl fmt::Display for CollectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreachable(e) => write!(f, "unreachable: {e}"),
            Self::Http(code, e) => write!(f, "HTTP {code}: {e}"),
            Self::Invalid(e) => write!(f, "invalid response: {e}"),
        }
    }
}

/// The three collector calls the UI makes.
pub trait CollectorApi: Send {
    /// `GET /status/summary` data
    fn status(&mut self) -> Result<Json, CollectorError>;
    /// `GET /tasks` data
    fn tasks(&mut self) -> Result<Json, CollectorError>;
    /// `POST /tasks/select {"id", "require_idle": true}` data (pending metadata)
    fn select_task(&mut self, id: &str) -> Result<Json, CollectorError>;
}

pub struct HttpCollector {
    host: String,
    port: u16,
    timeout: Duration,
}

impl HttpCollector {
    /// `http://host:port` (no path, no TLS).
    pub fn new(url: &str, timeout_s: f64) -> Result<Self, String> {
        let rest = url.strip_prefix("http://").ok_or_else(|| format!("collect_url must be http://host:port, got {url:?}"))?;
        let rest = rest.trim_end_matches('/');
        let (host, port) = rest.rsplit_once(':').ok_or_else(|| format!("collect_url needs a port: {url:?}"))?;
        let port: u16 = port.parse().map_err(|_| format!("collect_url port: {url:?}"))?;
        if host.is_empty() || host.contains('/') {
            return Err(format!("collect_url host: {url:?}"));
        }
        Ok(Self { host: host.to_string(), port, timeout: Duration::from_secs_f64(timeout_s) })
    }

    fn request(&self, method: &str, path: &str, body: Option<&Json>) -> Result<Json, CollectorError> {
        let addr = (self.host.as_str(), self.port).to_socket_addrs()
            .map_err(|e| CollectorError::Unreachable(e.to_string()))?
            .next().ok_or_else(|| CollectorError::Unreachable("no address".into()))?;
        let mut s = TcpStream::connect_timeout(&addr, self.timeout).map_err(|e| CollectorError::Unreachable(e.to_string()))?;
        s.set_read_timeout(Some(self.timeout)).and_then(|_| s.set_write_timeout(Some(self.timeout)))
            .map_err(|e| CollectorError::Unreachable(e.to_string()))?;
        let payload = body.map(Json::to_string).unwrap_or_default();
        let req = format!("{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
                          self.host, self.port, payload.len());
        s.write_all(req.as_bytes()).map_err(|e| CollectorError::Unreachable(e.to_string()))?;
        let mut raw = Vec::new();
        s.take(4 << 20).read_to_end(&mut raw).map_err(|e| CollectorError::Unreachable(e.to_string()))?;
        parse_response(&raw)
    }
}

/// Status line + headers + (content-length or chunked) body -> envelope data.
pub fn parse_response(raw: &[u8]) -> Result<Json, CollectorError> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or_else(|| CollectorError::Invalid("no header end".into()))?;
    let head = String::from_utf8_lossy(&raw[..split]);
    let mut body = raw[split + 4..].to_vec();
    let mut lines = head.lines();
    let code: u16 = lines.next().and_then(|l| l.split_whitespace().nth(1)).and_then(|c| c.parse().ok())
        .ok_or_else(|| CollectorError::Invalid("status line".into()))?;
    if lines.any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked")) {
        body = dechunk(&body).ok_or_else(|| CollectorError::Invalid("chunked body".into()))?;
    }
    let v: Json = serde_json::from_slice(&body).map_err(|e| CollectorError::Invalid(format!("HTTP {code}: {e}")))?;
    if (200..300).contains(&code) && v.get("ok") == Some(&Json::Bool(true)) {
        return Ok(v.get("data").cloned().unwrap_or(Json::Null));
    }
    let err = v.get("error").and_then(Json::as_str).map(String::from).unwrap_or_else(|| format!("HTTP {code}"));
    Err(CollectorError::Http(code, err))
}

fn dechunk(mut b: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let eol = b.windows(2).position(|w| w == b"\r\n")?;
        let size = usize::from_str_radix(std::str::from_utf8(&b[..eol]).ok()?.split(';').next()?.trim(), 16).ok()?;
        b = &b[eol + 2..];
        if size == 0 { return Some(out); }
        out.extend_from_slice(b.get(..size)?);
        b = b.get(size + 2..)?;
    }
}

impl CollectorApi for HttpCollector {
    fn status(&mut self) -> Result<Json, CollectorError> { self.request("GET", "/status/summary", None) }
    fn tasks(&mut self) -> Result<Json, CollectorError> { self.request("GET", "/tasks", None) }
    fn select_task(&mut self, id: &str) -> Result<Json, CollectorError> {
        self.request("POST", "/tasks/select", Some(&json!({"id": id, "require_idle": true})))
    }
}
