//! PICO e-stop read directly from HoloMotion Operator's shared memory
//! (`guard.pico_estop`, docs/rust.md "PICO e-stop"):
//! * the parser against golden state files written by HoloMotion's own `xr_ipc.py`
//!   (tests/fixtures/operator_xr, see gen_fixtures.py there), CRC mismatch, torn
//!   seqlock, stale / stopped heartbeat, missing / invalid / re-created file;
//! * the guard core on a lockstep NullHal: a press = ESTOP + latch in every mode but
//!   PASSIVE, edge-triggered (a stuck bit does not re-latch after re-arm), and reader
//!   problems never fault or latch.

use std::cell::Cell;
use std::io;
use std::path::{Path, PathBuf};

use hd_core::{events, RobotSpec};
use hd_guard::pico_estop::{
    encode_state, read_snapshot, ReadAt, ReadError, BUTTON_R3, FLAG_HAS_FRAME, FLAG_LINK_DOWN, FLAG_STALLED,
    STATE_SIZE,
};
use hd_guard::{monotonic_ns, GuardConfig, GuardCore, Mode, NullHal, PicoEstop, PicoEstopConfig, PicoStatus};

const DT: f64 = 0.02;
const S: i64 = 1_000_000_000;

fn fixture(name: &str) -> Vec<u8> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/operator_xr").join(format!("{name}.bin"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("{p:?}: {e}"))
}

fn buf() -> Box<[u8; STATE_SIZE]> {
    Box::new([0; STATE_SIZE])
}

fn reader(path: &Path) -> PicoEstop {
    PicoEstop::new(PicoEstopConfig { enabled: true, path: path.to_path_buf(), ..Default::default() }).unwrap()
}

// ---------------------------------------------------------------- parser (golden)

#[test]
fn golden_files_from_xr_ipc_parse() {
    let idle = read_snapshot(fixture("xr_state_idle").as_slice(), &mut buf()).unwrap();
    assert_eq!((idle.seq, idle.buttons, idle.flags), (2, 0, FLAG_HAS_FRAME));
    assert_eq!((idle.stamp_ns, idle.body_seq), (1_000_000_123, 7));

    let r3 = read_snapshot(fixture("xr_state_r3").as_slice(), &mut buf()).unwrap();
    assert_eq!((r3.seq, r3.buttons, r3.stamp_ns, r3.body_seq), (4, BUTTON_R3, 1_000_000_456, 8));

    let f = read_snapshot(fixture("xr_state_r3_flags").as_slice(), &mut buf()).unwrap();
    assert_eq!(f.seq, 6);
    assert_eq!(f.buttons, BUTTON_R3 | (1 << 2) | (1 << 6), "R3 | A | left_menu");
    assert_eq!(f.flags, FLAG_HAS_FRAME | FLAG_STALLED | FLAG_LINK_DOWN);

    // header fields outside the seqlock
    let h = hd_guard::pico_estop::Header::parse(&fixture("xr_state_r3_flags"));
    assert!(h.valid());
    assert_eq!((h.heartbeat_ns, h.pid, h.writer_status), (6 * S as u64, 4242, 0));
    let h = hd_guard::pico_estop::Header::parse(&fixture("xr_state_stopped_clean"));
    assert_eq!((h.heartbeat_ns, h.writer_status), (0, 1));

    assert_eq!(read_snapshot(fixture("xr_state_never_written").as_slice(), &mut buf()), Err(ReadError::NoData));
}

#[test]
fn encoder_matches_the_golden_layout() {
    // encode_state (used by the guard_ipc test and benches) == xr_ipc's bytes for the
    // fields it sets: same header, same CRC rule
    let g = fixture("xr_state_r3");
    let e = encode_state(4, 5 * S as u64, BUTTON_R3, FLAG_HAS_FRAME, 1_000_000_456);
    assert_eq!(&e[0..24], &g[0..24], "magic, version, seq, heartbeat");
    let s = read_snapshot(e.as_slice(), &mut buf()).unwrap();
    assert_eq!((s.seq, s.buttons, s.flags, s.stamp_ns), (4, BUTTON_R3, FLAG_HAS_FRAME, 1_000_000_456));
}

#[test]
fn crc_mismatch_is_rejected() {
    let mut b = fixture("xr_state_r3");
    b[32 + 100] ^= 0x01; // a body pose byte: the buttons still read R3, but the copy is bad
    assert_eq!(read_snapshot(b.as_slice(), &mut buf()), Err(ReadError::Crc));
    let mut b = fixture("xr_state_r3");
    b[STATE_SIZE - 1] ^= 0x80; // the CRC itself
    assert_eq!(read_snapshot(b.as_slice(), &mut buf()), Err(ReadError::Crc));
}

/// A writer that moves the sequence between the copy and the re-check, every time.
struct Racing {
    data: Vec<u8>,
    bumps: Cell<u64>,
}

impl ReadAt for Racing {
    fn read_at(&self, out: &mut [u8], off: u64) -> io::Result<usize> {
        self.data.as_slice().read_at(out, off)?;
        if off == 8 && out.len() == 8 {
            // the "seq after" read: the writer has published again meanwhile
            self.bumps.set(self.bumps.get() + 1);
            let seq = u64::from_le_bytes(out[..8].try_into().unwrap()) + 2 * self.bumps.get();
            out[..8].copy_from_slice(&seq.to_le_bytes());
        }
        Ok(out.len())
    }
}

#[test]
fn torn_seqlock_is_rejected() {
    // odd sequence = writer mid-write
    let mut b = fixture("xr_state_r3");
    b[8] = 5;
    assert_eq!(read_snapshot(b.as_slice(), &mut buf()), Err(ReadError::Torn));
    // sequence moved during the copy on every attempt
    let r = Racing { data: fixture("xr_state_r3"), bumps: Cell::new(0) };
    assert_eq!(read_snapshot(&r, &mut buf()), Err(ReadError::Torn));
    assert_eq!(r.bumps.get(), 3, "bounded retries");
}

#[test]
fn short_or_foreign_file_is_invalid() {
    let b = fixture("xr_state_r3");
    assert_eq!(read_snapshot(&b[..STATE_SIZE - 1], &mut buf()), Err(ReadError::Short));
    let mut b = fixture("xr_state_r3");
    b[0] = 0;
    assert_eq!(read_snapshot(b.as_slice(), &mut buf()), Err(ReadError::BadHeader));
    let mut b = fixture("xr_state_r3");
    b[4] = 2; // a future layout version
    assert_eq!(read_snapshot(b.as_slice(), &mut buf()), Err(ReadError::BadHeader));
}

// ---------------------------------------------------------------- reader (files)

#[test]
fn reader_on_golden_files_edge_and_staleness() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("xr_state");
    let mut p = reader(&path);
    // heartbeat in the fixtures: 5 s
    std::fs::write(&path, fixture("xr_state_idle")).unwrap();
    let poll = p.poll(5 * S + S / 10);
    assert_eq!(p.status(), Some(PicoStatus::Ok));
    assert!(!poll.pressed);
    assert!(poll.notice.unwrap().contains("stream up"));
    std::fs::write(&path, fixture("xr_state_r3")).unwrap();
    let poll = p.poll(5 * S + S / 5);
    assert!(poll.pressed);
    assert_eq!(poll.notice, None, "no notice without a status change");
    assert!(!p.poll(5 * S + S / 4).pressed, "held: no new edge");
    assert_eq!(p.stats().presses, 1);
    assert_eq!(p.stats().frames, 2);
    // the same (pressed) snapshot with a heartbeat 0.6 s old: stale, nothing evaluated
    let poll = p.poll(5 * S + 6 * S / 10);
    assert_eq!(p.status(), Some(PicoStatus::Stale));
    assert!(!poll.pressed);
    assert!(poll.notice.unwrap().contains("stale"));
    // a heartbeat from the future (another clock?) is stale too
    p.poll(4 * S);
    assert_eq!(p.status(), Some(PicoStatus::Stale));
    // writer stopped cleanly
    std::fs::write(&path, fixture("xr_state_stopped_clean")).unwrap();
    let poll = p.poll(5 * S);
    assert_eq!(p.status(), Some(PicoStatus::Stopped));
    assert!(poll.notice.unwrap().contains("stopped cleanly"));
    // running writer, nothing published yet
    std::fs::write(&path, fixture("xr_state_never_written")).unwrap();
    p.poll(5 * S);
    assert_eq!(p.status(), Some(PicoStatus::NoData));
}

#[test]
fn reader_stale_then_fresh_press_counts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("xr_state");
    let mut p = reader(&path);
    // R3 already set, but the heartbeat is stale: not evaluated
    std::fs::write(&path, encode_state(2, S as u64, BUTTON_R3, FLAG_HAS_FRAME, 1)).unwrap();
    assert!(!p.poll(3 * S).pressed);
    assert_eq!(p.status(), Some(PicoStatus::Stale));
    // the writer beats again with R3 held: a press always counts (never released
    // before -- the edge detector starts "released")
    std::fs::write(&path, encode_state(2, 3 * S as u64, BUTTON_R3, FLAG_HAS_FRAME, 1)).unwrap();
    assert!(p.poll(3 * S).pressed);
}

#[test]
fn reader_crc_errors_never_press_and_report_corrupt() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("xr_state");
    let mut p = reader(&path);
    let mut b = encode_state(2, 6 * S as u64, BUTTON_R3, FLAG_HAS_FRAME, 1);
    b[STATE_SIZE - 2] ^= 1;
    std::fs::write(&path, &b).unwrap();
    let mut pressed = false;
    for i in 0..40 {
        pressed |= p.poll(5 * S + 6 * S / 10 + i * S / 50).pressed;
    }
    assert!(!pressed, "a bad copy never presses");
    assert_eq!(p.status(), Some(PicoStatus::Corrupt));
    assert!(p.stats().crc_errors >= 40);
}

#[test]
fn reader_missing_invalid_and_recreated_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("xr_state");
    let mut p = reader(&path);
    let poll = p.poll(10 * S);
    assert_eq!(p.status(), Some(PicoStatus::Missing));
    assert!(poll.notice.unwrap().contains("not found"));
    // retried only every reopen_s (1 s)
    std::fs::write(&path, encode_state(2, 11 * S as u64, 0, FLAG_HAS_FRAME, 1)).unwrap();
    p.poll(10 * S + S / 2);
    assert_eq!(p.status(), Some(PicoStatus::Missing));
    assert_eq!(p.stats().open_failures, 1);
    p.poll(11 * S);
    assert_eq!(p.status(), Some(PicoStatus::Ok));
    // short file
    std::fs::write(&path, &encode_state(2, 11 * S as u64, 0, 0, 1)[..100]).unwrap();
    p.poll(11 * S);
    assert_eq!(p.status(), Some(PicoStatus::Invalid));
    // deleted and re-created (new inode) by a restarted writer: re-opened
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, encode_state(2, 13 * S as u64, BUTTON_R3, FLAG_HAS_FRAME, 1)).unwrap();
    let poll = p.poll(13 * S);
    assert_eq!(p.status(), Some(PicoStatus::Ok));
    assert!(poll.pressed);
    assert_eq!(p.stats().opens, 2);
}

// ---------------------------------------------------------------- guard core

struct Rig {
    core: GuardCore,
    t: f64,
    path: PathBuf,
    seq: u64,
    _dir: tempfile::TempDir,
}

impl Rig {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("holomotion_operator_xr_state");
        let cfg = GuardConfig {
            // reopen_s 0: the reader's clock is CLOCK_MONOTONIC, the rig's is simulated
            pico_estop: PicoEstopConfig { enabled: true, path: path.clone(), reopen_s: 0.0, ..Default::default() },
            ..GuardConfig::default()
        };
        let g = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
        let hal = NullHal::new(&g).lockstep(true);
        let mut core = GuardCore::new(g.clone(), Box::new(hal), g.stand_q.clone(), cfg).unwrap();
        core.start().unwrap();
        let mut r = Self { core, t: 0.0, path, seq: 0, _dir: dir };
        r.pico(false);
        r.tick();
        r
    }

    /// Publish a snapshot (fresh heartbeat) with the e-stop bit held or not.
    fn pico(&mut self, r3: bool) {
        self.seq += 2;
        let b = encode_state(self.seq, monotonic_ns() as u64, if r3 { BUTTON_R3 } else { 0 }, FLAG_HAS_FRAME, 1);
        std::fs::write(&self.path, b).unwrap();
    }

    fn tick(&mut self) {
        self.t += DT;
        self.core.step(DT);
        let now_ns = (self.t * 1e9).round() as i64;
        self.core.read_state();
        self.core.check(now_ns, self.t);
        if self.core.mode() != Mode::Active {
            self.core.command(None, self.t, now_ns);
        }
    }

    fn ticks(&mut self, seconds: f64) {
        for _ in 0..(seconds / DT).round() as usize {
            self.tick();
        }
    }

    fn stand(&mut self) {
        assert_eq!(self.core.handle_event(events::STANDUP, self.t, Ok(())).refused, None);
        self.ticks(3.2);
        assert_eq!(self.core.mode(), Mode::Hold);
    }

    fn messages(&mut self) -> String {
        self.core.take_messages().join("\n")
    }
}

#[test]
fn press_while_active_estops_and_latches() {
    let mut r = Rig::new();
    r.stand();
    assert_eq!(r.core.handle_event(events::ACTIVATE, r.t, Ok(())).refused, None);
    assert_eq!(r.core.mode(), Mode::Active);
    r.pico(true);
    r.tick();
    assert_eq!(r.core.mode(), Mode::Estop);
    let latch = r.core.latch().expect("latched").to_string();
    assert!(latch.contains("PICO e-stop (R3"), "{latch}");
    assert!(r.core.last_cmd().is_some_and(|c| c.kp.iter().all(|&k| k == 0.0)), "damping");
    let (_, s) = r.core.pico_estop_stats().unwrap();
    assert_eq!((s.presses, s.estops), (1, 1));
}

#[test]
fn press_in_hold_estops_and_blocks_activation() {
    let mut r = Rig::new();
    r.stand();
    r.pico(true);
    r.tick();
    assert_eq!(r.core.mode(), Mode::Estop);
    assert!(r.core.latch().is_some());
    assert!(r.messages().contains("LATCH: PICO e-stop"));
}

#[test]
fn press_in_standup_and_damping_estops() {
    let mut r = Rig::new();
    assert_eq!(r.core.handle_event(events::STANDUP, r.t, Ok(())).refused, None);
    r.ticks(0.5);
    assert_eq!(r.core.mode(), Mode::Standup);
    r.pico(true);
    r.tick();
    assert_eq!(r.core.mode(), Mode::Estop);

    let mut r = Rig::new();
    r.stand();
    r.core.handle_event(events::DAMP, r.t, Ok(()));
    r.tick();
    assert_eq!(r.core.mode(), Mode::Damping);
    r.pico(true);
    r.tick();
    assert_eq!(r.core.mode(), Mode::Estop);
    assert!(r.core.latch().is_some());
}

#[test]
fn press_in_passive_is_ignored_and_consumed() {
    let mut r = Rig::new();
    r.pico(true);
    r.tick();
    assert_eq!(r.core.mode(), Mode::Passive);
    assert!(r.core.latch().is_none(), "PASSIVE: no latch");
    assert!(r.messages().contains("pressed in PASSIVE: ignored"));
    // still held: standing up works and the held bit does not fire later
    r.stand();
    r.ticks(0.5);
    assert_eq!(r.core.mode(), Mode::Hold);
    let (_, s) = r.core.pico_estop_stats().unwrap();
    assert_eq!((s.presses, s.estops, s.ignored), (1, 0, 1));
}

#[test]
fn stuck_bit_does_not_relatch_after_rearm() {
    let mut r = Rig::new();
    r.stand();
    r.pico(true);
    r.tick();
    assert_eq!(r.core.mode(), Mode::Estop);
    // ESTOP damping (2 s) -> PASSIVE; the bit stays set the whole time (stuck)
    r.ticks(2.2);
    assert_eq!(r.core.mode(), Mode::Passive);
    // standup clears the latch and re-arms; the stuck bit must not re-latch
    r.stand();
    assert!(r.core.latch().is_none());
    r.pico(true); // re-published, still held (new seq, fresh heartbeat)
    r.ticks(0.5);
    assert_eq!(r.core.mode(), Mode::Hold);
    // released, then pressed again: a new e-stop
    r.pico(false);
    r.tick();
    assert_eq!(r.core.mode(), Mode::Hold);
    r.pico(true);
    r.tick();
    assert_eq!(r.core.mode(), Mode::Estop);
    assert!(r.core.latch().is_some());
    let (_, s) = r.core.pico_estop_stats().unwrap();
    assert_eq!((s.presses, s.estops), (2, 2));
}

#[test]
fn stuck_bit_through_a_stale_gap_does_not_refire() {
    let mut r = Rig::new();
    r.stand();
    r.pico(true);
    r.tick();
    r.ticks(2.2);
    r.stand();
    // the writer goes silent with R3 still in the file, then comes back with it held
    let b = encode_state(100, (monotonic_ns() - 2 * S) as u64, BUTTON_R3, FLAG_HAS_FRAME, 1);
    std::fs::write(&r.path, b).unwrap();
    r.ticks(0.2);
    assert_eq!(r.core.pico_estop().unwrap().status(), Some(PicoStatus::Stale));
    r.seq = 100;
    r.pico(true);
    r.ticks(0.2);
    assert_eq!(r.core.pico_estop().unwrap().status(), Some(PicoStatus::Ok));
    assert_eq!(r.core.mode(), Mode::Hold, "a held bit is not a new press");
}

#[test]
fn reader_problems_never_fault_or_latch() {
    let mut r = Rig::new();
    r.stand();
    r.messages();
    // stale heartbeat with R3 set
    let b = encode_state(50, (monotonic_ns() - 3 * S) as u64, BUTTON_R3, FLAG_HAS_FRAME, 1);
    std::fs::write(&r.path, b).unwrap();
    r.ticks(0.3);
    // CRC mismatch with R3 set
    let mut b = encode_state(52, monotonic_ns() as u64, BUTTON_R3, FLAG_HAS_FRAME, 1);
    b[STATE_SIZE - 1] ^= 1;
    std::fs::write(&r.path, &b).unwrap();
    r.ticks(0.2);
    std::thread::sleep(std::time::Duration::from_millis(600)); // > max_age_s without a clean copy
    let mut b = encode_state(52, monotonic_ns() as u64, BUTTON_R3, FLAG_HAS_FRAME, 1);
    b[STATE_SIZE - 1] ^= 1;
    std::fs::write(&r.path, &b).unwrap();
    r.ticks(0.2);
    assert_eq!(r.core.pico_estop().unwrap().status(), Some(PicoStatus::Corrupt));
    // wrong magic, then deleted
    let mut b = encode_state(54, monotonic_ns() as u64, BUTTON_R3, FLAG_HAS_FRAME, 1);
    b[0] ^= 0xFF;
    std::fs::write(&r.path, &b).unwrap();
    r.ticks(0.3);
    std::fs::remove_file(&r.path).unwrap();
    r.ticks(1.5);
    assert_eq!(r.core.pico_estop().unwrap().status(), Some(PicoStatus::Missing));
    assert_eq!(r.core.mode(), Mode::Hold);
    assert!(r.core.latch().is_none());
    let msgs = r.messages();
    for needle in ["stale", "no clean snapshot", "not an Operator XR state", "not found"] {
        assert_eq!(msgs.matches(needle).count(), 1, "one notice for {needle:?}:\n{msgs}");
    }
    let (_, s) = r.core.pico_estop_stats().unwrap();
    assert_eq!((s.presses, s.estops), (0, 0));
}

#[test]
fn disabled_by_default() {
    let g = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
    let core = GuardCore::new(g.clone(), Box::new(NullHal::new(&g)), g.stand_q.clone(), GuardConfig::default()).unwrap();
    assert!(core.pico_estop().is_none());
    let v: serde_yaml::Value = serde_yaml::from_str("pico_estop: {enabled: true, buttons: [bogus]}").unwrap();
    let cfg = GuardConfig::from_values(&serde_yaml::Value::Null, &v);
    assert!(cfg.pico_estop.enabled);
    assert!(GuardCore::new(g.clone(), Box::new(NullHal::new(&g)), g.stand_q.clone(), cfg).is_err());
}
