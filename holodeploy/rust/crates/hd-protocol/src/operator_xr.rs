//! HoloMotion Operator XR state channel (shared memory): full layout reader / writer.
//!
//! HoloMotion's `xr_service` (Operator headset link, Orin) publishes what the PICO
//! vendor getters return into a fixed-size tmpfs file
//! (`holomotion_operator_ros2/xr_ipc.py`, *state channel*, layout version 1). This
//! module knows the whole payload (the guard's `hd_guard::pico_estop` only reads the
//! button word) so it can be shared by the collector (`/teleop/xr`) and the hand
//! service (E4, grip mode: triggers / grips).
//!
//! File layout (little-endian, naturally aligned, [`STATE_SIZE`] = 2224 bytes):
//!
//! | offset | type | field |
//! |---|---|---|
//! | 0 | u32 | magic `0x53524D48` ("HMRS") |
//! | 4 | u32 | version (1) |
//! | 8 | u64 | seqlock sequence (odd while writing, 0 = never written) |
//! | 16 | u64 | heartbeat, writer CLOCK_MONOTONIC ns (0 = writer stopped) |
//! | 24 | u32 | writer pid |
//! | 28 | u32 | writer status (0 running / crashed, 1 stopped cleanly) |
//! | 32 | payload, 2188 B | see below |
//! | 2220 | u32 | zlib CRC32 of the payload |
//!
//! Payload (`<qQII 8f 168f BB2x 182f 182f`, offsets relative to the payload):
//!
//! | off | type | field |
//! |---|---|---|
//! | 0 | i64 | `stamp_ns`: headset frame stamp (0 = no frame yet) |
//! | 8 | u64 | `body_seq`: bumped when a new body skeleton arrived |
//! | 16 | u32 | `flags` ([`FLAG_HAS_FRAME`] ...) |
//! | 20 | u32 | `buttons` (vendor bits, already remapped by the service, [`BUTTONS`]) |
//! | 24 | f32[8] | analog: left stick x/y, right stick x/y, left/right trigger, left/right grip |
//! | 56 | f32[24*7] | body skeleton, PICO `pico_bd_24` (SMPL order), per joint `x y z qx qy qz qw` |
//! | 728 | u8, u8, 2 pad | left / right hand tracking active |
//! | 732 | f32[26*7] | left hand joints (OpenXR `XR_HAND_JOINT_COUNT_EXT` = 26), `x y z qx qy qz qw` |
//! | 1460 | f32[26*7] | right hand joints |
//!
//! Layout v1 carries **no explicit head / controller poses**: the 3-point poses are
//! the body skeleton's head (joint 15) and wrists (20 / 21) when body tracking is on.
//!
//! Reading uses `pread` into a preallocated buffer (no mmap: a truncated file would
//! SIGBUS the reader); a snapshot is accepted only with an even, unchanged sequence
//! and a matching CRC32 (the CRC is what rejects a torn copy).

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

/// `xr_ipc.DEFAULT_STATE_PATH` (the service honours `OPERATOR_XR_STATE_PATH`).
pub const DEFAULT_STATE_PATH: &str = "/dev/shm/holomotion_operator_xr_state";
pub const MAGIC_STATE: u32 = 0x5352_4D48;
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 32;
pub const BODY_JOINTS: usize = 24;
pub const HAND_JOINTS: usize = 26;
pub const POSE_WIDTH: usize = 7;
pub const ANALOG: usize = 8;
const OFF_ANALOG: usize = 24;
const OFF_BODY: usize = OFF_ANALOG + 4 * ANALOG;
const OFF_HAND_FLAGS: usize = OFF_BODY + 4 * BODY_JOINTS * POSE_WIDTH;
const OFF_LEFT_HAND: usize = OFF_HAND_FLAGS + 4;
const OFF_RIGHT_HAND: usize = OFF_LEFT_HAND + 4 * HAND_JOINTS * POSE_WIDTH;
pub const PAYLOAD_SIZE: usize = OFF_RIGHT_HAND + 4 * HAND_JOINTS * POSE_WIDTH;
pub const STATE_SIZE: usize = HEADER_SIZE + PAYLOAD_SIZE + 4;
const SEQ_OFF: usize = 8;
const HB_OFF: usize = 16;
const PID_OFF: usize = 24;
const STATUS_OFF: usize = 28;
const CRC_OFF: usize = HEADER_SIZE + PAYLOAD_SIZE;
pub const WRITER_STOPPED_CLEANLY: u32 = 1;
pub const READ_ATTEMPTS: usize = 3;

pub const FLAG_HAS_FRAME: u32 = 1 << 0;
pub const FLAG_STALLED: u32 = 1 << 1;
pub const FLAG_TELEOP_EXIT: u32 = 1 << 2;
pub const FLAG_LINK_DOWN: u32 = 1 << 3;

/// Vendor button bits (`xr_ipc.BUTTON_*`) by name.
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
/// Analog channel names in payload order.
pub const ANALOG_NAMES: [&str; ANALOG] = [
    "left_x",
    "left_y",
    "right_x",
    "right_y",
    "left_trigger",
    "right_trigger",
    "left_grip",
    "right_grip",
];
/// `pico_bd_24` joint indices of the 3-point poses (SMPL order).
pub const BODY_HEAD: usize = 15;
pub const BODY_LEFT_WRIST: usize = 20;
pub const BODY_RIGHT_WRIST: usize = 21;

pub type Pose = [f32; POSE_WIDTH];
pub const IDENTITY_POSE: Pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

const fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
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
fn f32_at(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

/// Header outside the seqlock.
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

/// One full payload snapshot (`xr_ipc.XrState`).
#[derive(Clone, Debug, PartialEq)]
pub struct XrState {
    pub stamp_ns: i64,
    pub body_seq: u64,
    pub flags: u32,
    pub buttons: u32,
    pub analog: [f32; ANALOG],
    pub body: Vec<Pose>,
    pub left_hand_active: bool,
    pub right_hand_active: bool,
    pub left_hand: Vec<Pose>,
    pub right_hand: Vec<Pose>,
}

impl Default for XrState {
    fn default() -> Self {
        Self {
            stamp_ns: 0,
            body_seq: 0,
            flags: 0,
            buttons: 0,
            analog: [0.0; ANALOG],
            body: vec![IDENTITY_POSE; BODY_JOINTS],
            left_hand_active: false,
            right_hand_active: false,
            left_hand: vec![IDENTITY_POSE; HAND_JOINTS],
            right_hand: vec![IDENTITY_POSE; HAND_JOINTS],
        }
    }
}

fn poses_at(p: &[u8], off: usize, n: usize) -> Vec<Pose> {
    (0..n)
        .map(|j| {
            let mut pose = [0f32; POSE_WIDTH];
            for (k, v) in pose.iter_mut().enumerate() {
                *v = f32_at(p, off + 4 * (j * POSE_WIDTH + k));
            }
            pose
        })
        .collect()
}

fn put_poses(p: &mut [u8], off: usize, poses: &[Pose], n: usize) {
    for j in 0..n {
        let pose = poses.get(j).copied().unwrap_or(IDENTITY_POSE);
        for (k, v) in pose.iter().enumerate() {
            let o = off + 4 * (j * POSE_WIDTH + k);
            p[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

impl XrState {
    /// `payload`: [`PAYLOAD_SIZE`] bytes.
    pub fn parse(payload: &[u8]) -> Self {
        let p = payload;
        let mut analog = [0f32; ANALOG];
        for (i, a) in analog.iter_mut().enumerate() {
            *a = f32_at(p, OFF_ANALOG + 4 * i);
        }
        Self {
            stamp_ns: u64_at(p, 0) as i64,
            body_seq: u64_at(p, 8),
            flags: u32_at(p, 16),
            buttons: u32_at(p, 20),
            analog,
            body: poses_at(p, OFF_BODY, BODY_JOINTS),
            left_hand_active: p[OFF_HAND_FLAGS] != 0,
            right_hand_active: p[OFF_HAND_FLAGS + 1] != 0,
            left_hand: poses_at(p, OFF_LEFT_HAND, HAND_JOINTS),
            right_hand: poses_at(p, OFF_RIGHT_HAND, HAND_JOINTS),
        }
    }

    /// Payload bytes (`xr_ipc.XrState.pack`).
    pub fn pack(&self) -> Vec<u8> {
        let mut p = vec![0u8; PAYLOAD_SIZE];
        p[0..8].copy_from_slice(&self.stamp_ns.to_le_bytes());
        p[8..16].copy_from_slice(&self.body_seq.to_le_bytes());
        p[16..20].copy_from_slice(&self.flags.to_le_bytes());
        p[20..24].copy_from_slice(&self.buttons.to_le_bytes());
        for (i, a) in self.analog.iter().enumerate() {
            p[OFF_ANALOG + 4 * i..OFF_ANALOG + 4 * i + 4].copy_from_slice(&a.to_le_bytes());
        }
        put_poses(&mut p, OFF_BODY, &self.body, BODY_JOINTS);
        p[OFF_HAND_FLAGS] = self.left_hand_active as u8;
        p[OFF_HAND_FLAGS + 1] = self.right_hand_active as u8;
        put_poses(&mut p, OFF_LEFT_HAND, &self.left_hand, HAND_JOINTS);
        put_poses(&mut p, OFF_RIGHT_HAND, &self.right_hand, HAND_JOINTS);
        p
    }

    pub fn pressed(&self, name: &str) -> bool {
        BUTTONS
            .iter()
            .any(|(n, bit)| *n == name && self.buttons & bit != 0)
    }

    /// Names of the pressed buttons.
    pub fn pressed_names(&self) -> Vec<&'static str> {
        BUTTONS
            .iter()
            .filter(|(_, bit)| self.buttons & bit != 0)
            .map(|(n, _)| *n)
            .collect()
    }
}

/// Why a read produced nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    /// file missing / shorter than [`STATE_SIZE`]
    Short,
    BadHeader,
    /// sequence 0: nothing published yet
    NoData,
    Torn,
    Crc,
}

fn read_exact_at(f: &File, buf: &mut [u8], off: usize) -> Result<(), ReadError> {
    let mut done = 0;
    while done < buf.len() {
        match f.read_at(&mut buf[done..], (off + done) as u64) {
            Ok(0) | Err(_) => return Err(ReadError::Short),
            Ok(n) => done += n,
        }
    }
    Ok(())
}

/// Polling reader of the state file (re-opens lazily: the service may start later or
/// replace the file).
pub struct StateReader {
    path: PathBuf,
    file: Option<File>,
    /// (dev, ino) of the open file: a deleted + recreated state file is re-opened
    ident: (u64, u64),
    buf: Vec<u8>,
    last_seq: u64,
    pub torn_reads: u64,
    pub crc_errors: u64,
}

/// A clean snapshot plus its header.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub header: Header,
    pub state: XrState,
}

impl StateReader {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            file: None,
            ident: (0, 0),
            buf: vec![0u8; STATE_SIZE],
            last_seq: 0,
            torn_reads: 0,
            crc_errors: 0,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn file(&mut self) -> Result<&File, ReadError> {
        if self.file.is_none() {
            self.file = Some(File::open(&self.path).map_err(|_| ReadError::Short)?);
        }
        Ok(self.file.as_ref().unwrap())
    }

    /// Header only (heartbeat check). A missing / short file is re-opened next time,
    /// a recreated one (xr_service restarted: new inode) right away.
    pub fn header(&mut self) -> Result<Header, ReadError> {
        match std::fs::metadata(&self.path) {
            Ok(m) => {
                let id = (m.dev(), m.ino());
                if id != self.ident {
                    self.file = None;
                    self.ident = id;
                    self.last_seq = 0;
                }
            }
            Err(_) => {
                self.file = None;
                return Err(ReadError::Short);
            }
        }
        let mut hdr = [0u8; HEADER_SIZE];
        let r = self.file().and_then(|f| read_exact_at(f, &mut hdr, 0));
        if let Err(e) = r {
            self.file = None;
            return Err(e);
        }
        let h = Header::parse(&hdr);
        if !h.valid() {
            return Err(ReadError::BadHeader);
        }
        Ok(h)
    }

    /// The next clean snapshot if the sequence moved since the last one (`Ok(None)`
    /// when unchanged).
    pub fn poll(&mut self) -> Result<Option<Snapshot>, ReadError> {
        let h = self.header()?;
        if h.seq == 0 {
            return Err(ReadError::NoData);
        }
        if h.seq == self.last_seq {
            return Ok(None);
        }
        let mut why = ReadError::Torn;
        for _ in 0..READ_ATTEMPTS {
            let mut buf = std::mem::take(&mut self.buf);
            let r = self.file().and_then(|f| read_exact_at(f, &mut buf, 0));
            self.buf = buf;
            r?;
            let h = Header::parse(&self.buf[..HEADER_SIZE]);
            if !h.valid() {
                return Err(ReadError::BadHeader);
            }
            if h.seq % 2 == 1 {
                why = ReadError::Torn;
                continue;
            }
            let mut after = [0u8; 8];
            read_exact_at(self.file()?, &mut after, SEQ_OFF)?;
            if u64::from_le_bytes(after) != h.seq {
                why = ReadError::Torn;
                continue;
            }
            let payload = &self.buf[HEADER_SIZE..CRC_OFF];
            if crc32(payload) != u32_at(&self.buf, CRC_OFF) {
                why = ReadError::Crc;
                continue;
            }
            self.last_seq = h.seq;
            return Ok(Some(Snapshot {
                header: h,
                state: XrState::parse(payload),
            }));
        }
        match why {
            ReadError::Crc => self.crc_errors += 1,
            _ => self.torn_reads += 1,
        }
        Err(why)
    }
}

/// Writer side (`xr_ipc.StateWriter`) -- for tests, fakes and benches. Uses `pwrite`.
pub struct StateWriter {
    file: File,
    seq: u64,
}

impl StateWriter {
    /// Create / re-lay out the file at `path`.
    pub fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        file.set_len(STATE_SIZE as u64)?;
        let mut hdr = [0u8; HEADER_SIZE];
        file.read_exact_at(&mut hdr, 0)?;
        let h = Header::parse(&hdr);
        if !h.valid() {
            file.write_all_at(&vec![0u8; STATE_SIZE], 0)?;
            file.write_all_at(&MAGIC_STATE.to_le_bytes(), 0)?;
            file.write_all_at(&VERSION.to_le_bytes(), 4)?;
        }
        file.write_all_at(&std::process::id().to_le_bytes(), PID_OFF as u64)?;
        file.write_all_at(&0u32.to_le_bytes(), STATUS_OFF as u64)?;
        let seq = if h.valid() { h.seq + (h.seq % 2) } else { 0 };
        Ok(Self { file, seq })
    }

    pub fn write(&mut self, state: &XrState) -> io::Result<()> {
        let payload = state.pack();
        self.seq += 1;
        self.file
            .write_all_at(&self.seq.to_le_bytes(), SEQ_OFF as u64)?;
        self.file.write_all_at(&payload, HEADER_SIZE as u64)?;
        self.file
            .write_all_at(&crc32(&payload).to_le_bytes(), CRC_OFF as u64)?;
        self.seq += 1;
        self.file
            .write_all_at(&self.seq.to_le_bytes(), SEQ_OFF as u64)
    }

    pub fn heartbeat(&mut self, mono_ns: u64) -> io::Result<()> {
        self.file
            .write_all_at(&mono_ns.to_le_bytes(), HB_OFF as u64)
    }

    pub fn seq(&self) -> u64 {
        self.seq
    }
}

/// `CLOCK_MONOTONIC` in ns (the heartbeat clock of `xr_service`).
pub fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid out-pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_xr_ipc() {
        assert_eq!(PAYLOAD_SIZE, 2188);
        assert_eq!(STATE_SIZE, 2224);
        assert_eq!(OFF_HAND_FLAGS, 728);
        assert_eq!(OFF_LEFT_HAND, 732);
    }

    #[test]
    fn crc_matches_zlib() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn roundtrip_through_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("xr");
        let mut w = StateWriter::create(&path).unwrap();
        let mut r = StateReader::new(&path);
        assert_eq!(r.poll(), Err(ReadError::NoData));
        let mut s = XrState {
            stamp_ns: 123,
            body_seq: 4,
            flags: FLAG_HAS_FRAME,
            buttons: 1 << 2,
            ..Default::default()
        };
        s.analog[4] = 0.75;
        s.body[BODY_HEAD] = [0.1, 0.2, 1.6, 0.0, 0.0, 0.0, 1.0];
        s.left_hand_active = true;
        s.right_hand[25] = [1.0, 2.0, 3.0, 0.5, 0.5, 0.5, 0.5];
        w.write(&s).unwrap();
        w.heartbeat(77).unwrap();
        let snap = r.poll().unwrap().unwrap();
        assert_eq!(snap.state, s);
        assert_eq!(snap.header.heartbeat_ns, 77);
        assert!(snap.state.pressed("A"));
        assert_eq!(snap.state.pressed_names(), vec!["A"]);
        assert_eq!(r.poll().unwrap(), None);
        // corrupt the payload -> CRC rejected
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        w.write(&s).unwrap();
        f.write_all_at(&[0xFF], (HEADER_SIZE + 100) as u64).unwrap();
        assert_eq!(r.poll(), Err(ReadError::Crc));
    }

    #[test]
    fn recreated_file_is_reopened() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("xr");
        let mut w = StateWriter::create(&path).unwrap();
        let mut r = StateReader::new(&path);
        w.write(&XrState {
            stamp_ns: 1,
            ..Default::default()
        })
        .unwrap();
        w.heartbeat(10).unwrap();
        assert_eq!(r.poll().unwrap().unwrap().state.stamp_ns, 1);
        // the service restarts: unlink + create a new file (new inode, seq from 0)
        drop(w);
        std::fs::remove_file(&path).unwrap();
        let mut w2 = StateWriter::create(&path).unwrap();
        w2.write(&XrState {
            stamp_ns: 2,
            ..Default::default()
        })
        .unwrap();
        w2.heartbeat(20).unwrap();
        assert_eq!(r.header().unwrap().heartbeat_ns, 20);
        assert_eq!(r.poll().unwrap().unwrap().state.stamp_ns, 2);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(r.header(), Err(ReadError::Short));
    }
}
