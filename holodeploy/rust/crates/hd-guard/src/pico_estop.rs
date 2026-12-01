//! PICO e-stop read by the guard directly from HoloMotion Operator's shared memory
//! (`guard.pico_estop`, default off). claw/architecture/history/holomotion_orin_thor_design.md W5 /
//! docs/rust.md "PICO e-stop".
//!
//! HoloMotion's `xr_service` (Operator headset link) publishes what the vendor button
//! getters return -- already remapped -- into a fixed-size tmpfs file
//! (`holomotion_operator_ros2/xr_ipc.py`, state channel, layout version 1). The robot
//! code gives the vendor bit `R3` (right stick click, `BUTTON_RIGHT_AXIS_CLICK`) the
//! meaning "main_node EMERGENCY_STOP"; with the controller remap on (the default) the
//! service synthesises a 1.0 s R3 pulse when both stick clicks are pressed and never
//! forwards a raw R3, with the remap off a raw right click is R3. HoloMotion routes it
//! through its policy loop, so a slow policy delays the stop; here the guard reads the
//! same bit itself.
//!
//! File layout (little-endian, `STATE_SIZE` = 2224 bytes):
//!
//! | offset | type | field |
//! |---|---|---|
//! | 0 | u32 | magic `0x53524D48` ("HMRS") |
//! | 4 | u32 | version (1) |
//! | 8 | u64 | seqlock sequence (odd while writing, 0 = never written) |
//! | 16 | u64 | heartbeat, CLOCK_MONOTONIC ns, refreshed every 5 ms; 0 = writer stopped |
//! | 24 | u32 | writer pid |
//! | 28 | u32 | writer status (0 running / crashed, 1 stopped cleanly) |
//! | 32 | 2188 B | payload: `i64 stamp_ns, u64 body_seq, u32 flags, u32 buttons, f32[8] analog, ...` |
//! | 2220 | u32 | zlib CRC32 of the payload |
//!
//! The payload is only rewritten when something changed; the heartbeat is written
//! every publisher step regardless, so staleness is judged on the heartbeat.
//!
//! Reading: `pread` of a small tmpfs file into a preallocated buffer (one 2.2 KB read
//! per tick; the seqlock re-check and CRC only when the sequence moved). No mmap on purpose: a
//! file truncated under a mapping raises SIGBUS in the guard; a short read is just an
//! error here. Never blocks, no allocation per tick (only on status changes / re-opens).
//!
//! Semantics (see [`PicoEstop::poll`]): an e-stop counts on the **rising edge** of the
//! configured button combo in a fresh, clean snapshot. Reading problems never actuate:
//! they only change [`PicoStatus`] (one notice per change) and counters.

use std::fs::File;
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::PathBuf;

use anyhow::{bail, Result};
use hd_core::config::{as_bool, as_f64, expand_str, ValueExt};
use serde_yaml::Value;

/// `xr_ipc.DEFAULT_STATE_PATH` (the service honours `OPERATOR_XR_STATE_PATH`).
pub const DEFAULT_STATE_PATH: &str = "/dev/shm/holomotion_operator_xr_state";
/// `xr_ipc.MAGIC_STATE` ("HMRS")
pub const MAGIC_STATE: u32 = 0x5352_4D48;
/// `xr_ipc.VERSION`
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 32;
/// `xr_ipc._STATE_PAYLOAD.size`: `<qQII 8f 168f BB2x 182f 182f`
pub const PAYLOAD_SIZE: usize = 2188;
pub const STATE_SIZE: usize = HEADER_SIZE + PAYLOAD_SIZE + 4;
const SEQ_OFF: usize = 8;
const HB_OFF: usize = 16;
const PID_OFF: usize = 24;
const STATUS_OFF: usize = 28;
const CRC_OFF: usize = HEADER_SIZE + PAYLOAD_SIZE;
/// `xr_ipc.WRITER_STOPPED_CLEANLY`
pub const WRITER_STOPPED_CLEANLY: u32 = 1;
/// Seqlock attempts per read (`xr_ipc._seqlock_read` uses 3).
pub const READ_ATTEMPTS: usize = 3;

/// `xr_ipc.FLAG_*`
pub const FLAG_HAS_FRAME: u32 = 1 << 0;
pub const FLAG_STALLED: u32 = 1 << 1;
pub const FLAG_TELEOP_EXIT: u32 = 1 << 2;
pub const FLAG_LINK_DOWN: u32 = 1 << 3;

/// Vendor button bits (`xr_ipc.BUTTON_*`, `v141_pico_control` order) by config name.
pub const BUTTONS: [(&str, u32); 8] = [
    ("L3", 1 << 0),
    ("X", 1 << 1),
    ("A", 1 << 2),
    ("R3", 1 << 3),
    ("B", 1 << 4),
    ("Y", 1 << 5),
    ("left_menu", 1 << 6),
    ("right_menu", 1 << 7),
];
/// `R3` = `BUTTON_RIGHT_AXIS_CLICK`: main_node EMERGENCY_STOP.
pub const BUTTON_R3: u32 = 1 << 3;

const fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}
static CRC_TABLE: [u32; 256] = crc_table();

/// zlib / IEEE CRC32 (`zlib.crc32`).
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c = CRC_TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

/// The state file header (outside the seqlock).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Header {
    pub magic: u32,
    pub version: u32,
    pub seq: u64,
    pub heartbeat_ns: u64,
    pub pid: u32,
    pub writer_status: u32,
}

impl Header {
    /// `b`: at least [`HEADER_SIZE`] bytes.
    pub fn parse(b: &[u8]) -> Self {
        Self {
            magic: u32_at(b, 0),
            version: u32_at(b, 4),
            seq: u64_at(b, SEQ_OFF),
            heartbeat_ns: u64_at(b, HB_OFF),
            pid: u32_at(b, PID_OFF),
            writer_status: u32_at(b, STATUS_OFF),
        }
    }

    pub fn valid(&self) -> bool {
        self.magic == MAGIC_STATE && self.version == VERSION
    }
}

/// The payload fields the guard uses, from one clean seqlock copy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub seq: u64,
    /// headset frame stamp (0 = no frame yet)
    pub stamp_ns: i64,
    pub body_seq: u64,
    /// `FLAG_*`
    pub flags: u32,
    /// vendor button bits (already remapped by the service)
    pub buttons: u32,
}

impl Snapshot {
    /// `payload`: [`PAYLOAD_SIZE`] bytes.
    pub fn parse(seq: u64, payload: &[u8]) -> Self {
        Self {
            seq,
            stamp_ns: u64_at(payload, 0) as i64,
            body_seq: u64_at(payload, 8),
            flags: u32_at(payload, 16),
            buttons: u32_at(payload, 20),
        }
    }
}

/// Why a read produced nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    /// file shorter than [`STATE_SIZE`] (or an IO error)
    Short,
    /// wrong magic / version
    BadHeader,
    /// sequence 0: the writer has not published a snapshot yet
    NoData,
    /// writer mid-write on every attempt (odd / moving sequence)
    Torn,
    /// payload CRC mismatch on the last attempt
    Crc,
}

/// Positional reads (`pread`); a trait so tests can simulate a concurrent writer.
pub trait ReadAt {
    fn read_at(&self, buf: &mut [u8], off: u64) -> io::Result<usize>;
}

impl ReadAt for File {
    fn read_at(&self, buf: &mut [u8], off: u64) -> io::Result<usize> {
        FileExt::read_at(self, buf, off)
    }
}

impl ReadAt for [u8] {
    fn read_at(&self, buf: &mut [u8], off: u64) -> io::Result<usize> {
        let off = (off as usize).min(self.len());
        let n = buf.len().min(self.len() - off);
        buf[..n].copy_from_slice(&self[off..off + n]);
        Ok(n)
    }
}

fn read_exact_at<R: ReadAt + ?Sized>(src: &R, buf: &mut [u8], off: usize) -> Result<(), ReadError> {
    let mut done = 0;
    while done < buf.len() {
        match src.read_at(&mut buf[done..], (off + done) as u64) {
            Ok(0) | Err(_) => return Err(ReadError::Short),
            Ok(n) => done += n,
        }
    }
    Ok(())
}

/// Read and validate the header (magic / version).
pub fn read_header<R: ReadAt + ?Sized>(src: &R, hdr: &mut [u8; HEADER_SIZE]) -> Result<Header, ReadError> {
    read_exact_at(src, hdr, 0)?;
    let h = Header::parse(hdr);
    if !h.valid() {
        return Err(ReadError::BadHeader);
    }
    Ok(h)
}

/// One clean snapshot: even sequence, unchanged after the copy, payload CRC32 matches
/// (the CRC is what rejects a torn copy: no memory-ordering guarantee across
/// processes). Up to [`READ_ATTEMPTS`] tries. `buf`: scratch of [`STATE_SIZE`] bytes.
pub fn read_snapshot<R: ReadAt + ?Sized>(src: &R, buf: &mut [u8; STATE_SIZE]) -> Result<Snapshot, ReadError> {
    let mut why = ReadError::Torn;
    for _ in 0..READ_ATTEMPTS {
        read_exact_at(src, buf, 0)?;
        let h = Header::parse(&buf[..HEADER_SIZE]);
        if !h.valid() {
            return Err(ReadError::BadHeader);
        }
        if h.seq == 0 {
            return Err(ReadError::NoData);
        }
        if h.seq % 2 == 1 {
            why = ReadError::Torn;
            continue;
        }
        let mut after = [0u8; 8];
        read_exact_at(src, &mut after, SEQ_OFF)?;
        if u64::from_le_bytes(after) != h.seq {
            why = ReadError::Torn;
            continue;
        }
        let payload = &buf[HEADER_SIZE..CRC_OFF];
        if crc32(payload) != u32_at(&buf[..], CRC_OFF) {
            why = ReadError::Crc;
            continue;
        }
        return Ok(Snapshot::parse(h.seq, payload));
    }
    Err(why)
}

/// Test / bench helper: a complete state file as `xr_ipc.StateWriter` leaves it after
/// writing a snapshot with these fields (analog, poses and hands zero; seq is used as
/// given, even = consistent).
pub fn encode_state(seq: u64, heartbeat_ns: u64, buttons: u32, flags: u32, stamp_ns: i64) -> Vec<u8> {
    let mut b = vec![0u8; STATE_SIZE];
    b[0..4].copy_from_slice(&MAGIC_STATE.to_le_bytes());
    b[4..8].copy_from_slice(&VERSION.to_le_bytes());
    b[SEQ_OFF..SEQ_OFF + 8].copy_from_slice(&seq.to_le_bytes());
    b[HB_OFF..HB_OFF + 8].copy_from_slice(&heartbeat_ns.to_le_bytes());
    b[PID_OFF..PID_OFF + 4].copy_from_slice(&std::process::id().to_le_bytes());
    let p = HEADER_SIZE;
    b[p..p + 8].copy_from_slice(&stamp_ns.to_le_bytes());
    b[p + 16..p + 20].copy_from_slice(&flags.to_le_bytes());
    b[p + 20..p + 24].copy_from_slice(&buttons.to_le_bytes());
    let crc = crc32(&b[HEADER_SIZE..CRC_OFF]);
    b[CRC_OFF..CRC_OFF + 4].copy_from_slice(&crc.to_le_bytes());
    b
}

/// `guard.pico_estop`.
#[derive(Clone, Debug, PartialEq)]
pub struct PicoEstopConfig {
    /// `enabled` (false)
    pub enabled: bool,
    /// `path` (`/dev/shm/holomotion_operator_xr_state`, `${VAR:-default}` expanded)
    pub path: PathBuf,
    /// `buttons` (`[R3]`): vendor bits that must ALL be pressed (names of [`BUTTONS`])
    pub buttons: Vec<String>,
    /// `max_age_s` (0.5): a heartbeat older than this = stale (snapshots not evaluated)
    pub max_age_s: f64,
    /// `reopen_s` (1.0): retry period of a missing / replaced file
    pub reopen_s: f64,
}

impl Default for PicoEstopConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            path: PathBuf::from(DEFAULT_STATE_PATH),
            buttons: vec!["R3".into()],
            max_age_s: 0.5,
            reopen_s: 1.0,
        }
    }
}

impl PicoEstopConfig {
    /// From `guard.pico_estop` (Null / missing = defaults, i.e. disabled).
    pub fn from_value(v: &Value) -> Self {
        let d = Self::default();
        let buttons = match v.at("buttons") {
            Some(Value::Sequence(s)) => s.iter().filter_map(Value::as_str).map(String::from).collect(),
            Some(Value::String(s)) => s.split(['+', ',']).map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect(),
            _ => d.buttons.clone(),
        };
        Self {
            enabled: v.at("enabled").and_then(as_bool).unwrap_or(d.enabled),
            path: v
                .at("path")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(|s| PathBuf::from(expand_str(s)))
                .unwrap_or(d.path),
            buttons,
            max_age_s: v.at("max_age_s").and_then(as_f64).unwrap_or(d.max_age_s),
            reopen_s: v.at("reopen_s").and_then(as_f64).unwrap_or(d.reopen_s),
        }
    }

    /// Bit mask of `buttons`; errors on unknown names or an empty list.
    pub fn mask(&self) -> Result<u32> {
        if self.buttons.is_empty() {
            bail!("guard.pico_estop.buttons must name at least one button");
        }
        let mut m = 0;
        for b in &self.buttons {
            match BUTTONS.iter().find(|(n, _)| n == b) {
                Some((_, bit)) => m |= bit,
                None => {
                    let known: Vec<&str> = BUTTONS.iter().map(|(n, _)| *n).collect();
                    bail!("guard.pico_estop.buttons: unknown button {b:?} (known: {})", known.join(", "))
                }
            }
        }
        Ok(m)
    }
}

/// Reader status. Only [`PicoStatus::Ok`] snapshots are evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PicoStatus {
    /// file absent / unreadable
    Missing,
    /// short file or wrong magic / version
    Invalid,
    /// heartbeat 0: the writer stopped (cleanly or not)
    Stopped,
    /// heartbeat older than `max_age_s`
    Stale,
    /// writer alive, no snapshot yet (sequence 0 / no clean copy yet)
    NoData,
    /// no clean copy (torn / CRC) for longer than `max_age_s`
    Corrupt,
    Ok,
}

impl PicoStatus {
    pub fn name(self) -> &'static str {
        match self {
            PicoStatus::Missing => "missing",
            PicoStatus::Invalid => "invalid",
            PicoStatus::Stopped => "stopped",
            PicoStatus::Stale => "stale",
            PicoStatus::NoData => "no_data",
            PicoStatus::Corrupt => "corrupt",
            PicoStatus::Ok => "ok",
        }
    }
}

/// Reader counters (cumulative).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PicoStats {
    /// clean snapshots accepted (new sequence numbers)
    pub frames: u64,
    pub torn_reads: u64,
    pub crc_errors: u64,
    /// ticks with a short / invalid header
    pub invalid_reads: u64,
    pub open_failures: u64,
    /// successful opens (first open included)
    pub opens: u64,
    /// rising edges of the e-stop combo in fresh snapshots
    pub presses: u64,
    /// presses that put the guard into ESTOP + latch
    pub estops: u64,
    /// presses ignored (guard in PASSIVE)
    pub ignored: u64,
}

/// Result of one [`PicoEstop::poll`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PicoPoll {
    /// rising edge of the e-stop combo this tick
    pub pressed: bool,
    /// operator notice: the status changed (once per change)
    pub notice: Option<String>,
}

/// The reader + edge detector. See the module docs.
pub struct PicoEstop {
    cfg: PicoEstopConfig,
    mask: u32,
    max_age_ns: i64,
    reopen_ns: i64,
    file: Option<File>,
    next_open_ns: i64,
    buf: Box<[u8; STATE_SIZE]>,
    header: Header,
    snapshot: Option<Snapshot>,
    /// time of the last clean read (or of the open)
    last_good_ns: i64,
    /// combo held in the last evaluated snapshot (starts released)
    prev_pressed: bool,
    status: Option<PicoStatus>,
    stats: PicoStats,
}

impl PicoEstop {
    pub fn new(cfg: PicoEstopConfig) -> Result<Self> {
        let mask = cfg.mask()?;
        if !(cfg.max_age_s > 0.0 && cfg.max_age_s.is_finite()) {
            bail!("guard.pico_estop.max_age_s must be > 0 (got {})", cfg.max_age_s);
        }
        if !(cfg.reopen_s >= 0.0 && cfg.reopen_s.is_finite()) {
            bail!("guard.pico_estop.reopen_s must be >= 0 (got {})", cfg.reopen_s);
        }
        Ok(Self {
            mask,
            max_age_ns: (cfg.max_age_s * 1e9) as i64,
            reopen_ns: (cfg.reopen_s * 1e9) as i64,
            cfg,
            file: None,
            next_open_ns: i64::MIN,
            buf: Box::new([0; STATE_SIZE]),
            header: Header::default(),
            snapshot: None,
            last_good_ns: 0,
            prev_pressed: false,
            status: None,
            stats: PicoStats::default(),
        })
    }

    pub fn config(&self) -> &PicoEstopConfig {
        &self.cfg
    }
    /// Status of the last poll (None before the first).
    pub fn status(&self) -> Option<PicoStatus> {
        self.status
    }
    pub fn stats(&self) -> PicoStats {
        self.stats
    }
    /// Header of the last successful header read.
    pub fn header(&self) -> Header {
        self.header
    }
    /// Last clean snapshot.
    pub fn snapshot(&self) -> Option<Snapshot> {
        self.snapshot
    }
    /// The e-stop combo is held in the last evaluated snapshot.
    pub fn held(&self) -> bool {
        self.prev_pressed
    }
    pub fn note_estop(&mut self) {
        self.stats.estops += 1;
    }
    pub fn note_ignored(&mut self) {
        self.stats.ignored += 1;
    }

    /// One tick. `now_ns`: CLOCK_MONOTONIC (the writer's heartbeat clock).
    ///
    /// * Only an [`PicoStatus::Ok`] snapshot (writer heartbeat within `max_age_s`,
    ///   clean seqlock + CRC copy) is evaluated; every other status just reports.
    /// * `pressed` = rising edge of the combo between evaluated snapshots. The
    ///   previous state starts "released" (a combo already held when the stream first
    ///   appears counts once: an e-stop is never swallowed) and is kept across stale /
    ///   missing periods and re-opens (a bit stuck through a reconnect does not fire
    ///   again; it must be released in a fresh snapshot and pressed again).
    pub fn poll(&mut self, now_ns: i64) -> PicoPoll {
        let status = self.read(now_ns);
        let mut pressed = false;
        if status == PicoStatus::Ok {
            if let Some(s) = self.snapshot {
                let held = s.buttons & self.mask == self.mask;
                pressed = held && !self.prev_pressed;
                self.prev_pressed = held;
                if pressed {
                    self.stats.presses += 1;
                }
            }
        }
        let notice = (self.status != Some(status)).then(|| self.describe(status, now_ns));
        self.status = Some(status);
        PicoPoll { pressed, notice }
    }

    fn describe(&self, status: PicoStatus, now_ns: i64) -> String {
        let path = self.cfg.path.display();
        let h = &self.header;
        let off = "PICO e-stop unavailable (the Unitree remote e-stop is unaffected)";
        match status {
            PicoStatus::Ok => format!(
                "PICO e-stop: Operator stream up ({path}, writer pid {}): {} = ESTOP + latch",
                h.pid,
                self.cfg.buttons.join("+")
            ),
            PicoStatus::Missing => format!("PICO e-stop: {path} not found or unreadable: {off}"),
            PicoStatus::Invalid => format!(
                "PICO e-stop: {path} is not an Operator XR state v{VERSION} file (magic 0x{:08x} version {}, or short): {off}",
                h.magic, h.version
            ),
            PicoStatus::Stopped => {
                let how = if h.writer_status == WRITER_STOPPED_CLEANLY { "stopped cleanly" } else { "not running" };
                format!("PICO e-stop: Operator xr_service {how} (heartbeat 0): {off}")
            }
            PicoStatus::Stale => format!(
                "PICO e-stop: Operator heartbeat stale ({:.2} s > {:.2} s): {off}",
                (now_ns - h.heartbeat_ns as i64) as f64 * 1e-9,
                self.cfg.max_age_s
            ),
            PicoStatus::NoData => format!("PICO e-stop: Operator xr_service running, no snapshot yet: {off}"),
            PicoStatus::Corrupt => format!(
                "PICO e-stop: no clean snapshot for {:.2} s (torn {} crc {}): {off}",
                self.cfg.max_age_s, self.stats.torn_reads, self.stats.crc_errors
            ),
        }
    }

    /// Open the file if needed; when not healthy, re-check (every `reopen_s`) that the
    /// open file is still the one at `path` (a re-created file has a new inode).
    fn ensure_open(&mut self, now_ns: i64) -> bool {
        let healthy = self.status == Some(PicoStatus::Ok);
        if self.file.is_some() && (healthy || now_ns < self.next_open_ns) {
            return true;
        }
        if self.file.is_none() && now_ns < self.next_open_ns {
            return false;
        }
        self.next_open_ns = now_ns.saturating_add(self.reopen_ns);
        if let Some(f) = &self.file {
            let same = match (f.metadata(), std::fs::metadata(&self.cfg.path)) {
                (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
                _ => false,
            };
            if same {
                return true;
            }
            self.file = None;
        }
        match File::open(&self.cfg.path) {
            Ok(f) => {
                self.file = Some(f);
                self.snapshot = None;
                self.last_good_ns = now_ns;
                self.stats.opens += 1;
                true
            }
            Err(_) => {
                self.stats.open_failures += 1;
                false
            }
        }
    }

    fn read(&mut self, now_ns: i64) -> PicoStatus {
        if !self.ensure_open(now_ns) {
            return PicoStatus::Missing;
        }
        let Some(f) = self.file.as_ref() else { return PicoStatus::Missing };
        // the whole file, not just the header: a truncated file is caught at once
        let h = match read_exact_at(f, &mut self.buf[..], 0) {
            Ok(()) => Header::parse(&self.buf[..HEADER_SIZE]),
            Err(_) => Header::default(),
        };
        if !h.valid() {
            self.header = h;
            self.stats.invalid_reads += 1;
            return PicoStatus::Invalid;
        }
        self.header = h;
        if h.heartbeat_ns == 0 {
            return PicoStatus::Stopped;
        }
        let age = now_ns.saturating_sub(h.heartbeat_ns as i64);
        if age.unsigned_abs() > self.max_age_ns as u64 {
            // xr_ipc.heartbeat_ns: two different reads prove the writer is beating
            let mut hb = [0u8; 8];
            let moved = read_exact_at(f, &mut hb, HB_OFF).is_ok() && u64::from_le_bytes(hb) != h.heartbeat_ns;
            if !moved {
                return PicoStatus::Stale;
            }
        }
        if h.seq == 0 {
            return PicoStatus::NoData;
        }
        if self.snapshot.is_some_and(|s| s.seq == h.seq) {
            self.last_good_ns = now_ns;
            return PicoStatus::Ok;
        }
        match read_snapshot(f, &mut self.buf) {
            Ok(s) => {
                self.snapshot = Some(s);
                self.last_good_ns = now_ns;
                self.stats.frames += 1;
                return PicoStatus::Ok;
            }
            Err(ReadError::Torn) => self.stats.torn_reads += 1,
            Err(ReadError::Crc) => self.stats.crc_errors += 1,
            Err(ReadError::NoData) => return PicoStatus::NoData,
            Err(ReadError::Short | ReadError::BadHeader) => {
                self.stats.invalid_reads += 1;
                return PicoStatus::Invalid;
            }
        }
        // no clean copy this tick: keep the last good snapshot for a while (like the
        // Python reader), but never re-evaluate it as new information
        if now_ns - self.last_good_ns > self.max_age_ns {
            PicoStatus::Corrupt
        } else if self.snapshot.is_some() {
            // same snapshot as last evaluated: held state unchanged, no new edge
            PicoStatus::Ok
        } else {
            PicoStatus::NoData
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_zlib() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b"The quick brown fox jumps over the lazy dog"), 0x414F_A339);
    }

    #[test]
    fn layout_sizes() {
        // xr_ipc: _HEADER "<IIQQII" = 32, _STATE_PAYLOAD = 2188, STATE_SIZE = 2224
        assert_eq!(HEADER_SIZE, 32);
        assert_eq!(PAYLOAD_SIZE, 8 + 8 + 4 + 4 + 8 * 4 + 24 * 7 * 4 + 4 + 2 * 26 * 7 * 4);
        assert_eq!(STATE_SIZE, 2224);
    }

    #[test]
    fn config_parsing() {
        let v: Value = serde_yaml::from_str("{enabled: true, buttons: [R3, A], max_age_s: 0.3}").unwrap();
        let c = PicoEstopConfig::from_value(&v);
        assert!(c.enabled);
        assert_eq!(c.mask().unwrap(), BUTTON_R3 | 4);
        assert_eq!(c.path, PathBuf::from(DEFAULT_STATE_PATH));
        assert_eq!(c.max_age_s, 0.3);
        let d = PicoEstopConfig::from_value(&Value::Null);
        assert!(!d.enabled);
        assert_eq!(d.mask().unwrap(), BUTTON_R3);
        let bad = PicoEstopConfig { buttons: vec!["select".into()], ..Default::default() };
        assert!(bad.mask().is_err());
        assert!(PicoEstop::new(PicoEstopConfig { buttons: vec![], ..Default::default() }).is_err());
        assert!(PicoEstop::new(PicoEstopConfig { max_age_s: 0.0, ..Default::default() }).is_err());
    }
}
