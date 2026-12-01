//! Video sources that feed relayed H.264 NALs into a feed's broadcast channel.
//!
//! [`RtspSource`] pulls an encoded stream through ffmpeg without transcoding.
//! [`AnnexBCommandSource`] runs a trusted local producer for robot-specific
//! capture paths. Both feed the same parser, cache, and network fan-out.

use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::broadcast;

use crate::protocol::{TimedVideoFrame, VIDEO_PIPELINE_MODE_FFMPEG};
use crate::video::nal::{nal_type_of, Codec, NalParser, ParamSetCache, HEVC_NAL_AUD};

/// Shared inputs every source needs to publish into a feed.
#[derive(Clone)]
pub struct SourceCtx {
    /// Where to publish relayed frames (one per NAL).
    pub nal_tx: broadcast::Sender<TimedVideoFrame>,
    /// Per-feed parameter-set cache (updated as SPS/PPS go by).
    pub params: ParamSetCache,
    /// Feed name, for logging.
    pub name: String,
}

/// A producer of H.264 NALs for one feed.
///
/// `run` should loop forever, reconnecting on failure; it only returns on an
/// unrecoverable error (callers treat that as "this feed is dead" but keep the
/// other feeds alive).
#[async_trait]
pub trait VideoSource: Send + 'static {
    async fn run(self: Box<Self>, ctx: SourceCtx) -> Result<()>;
}

/// Pulls one RTSP stream via ffmpeg and relays its NALs, with reconnect.
pub struct RtspSource {
    pub url: String,
}

impl RtspSource {
    pub fn new(url: impl Into<String>) -> Self {
        Self { url: url.into() }
    }

    /// ffmpeg args for low-latency RTSP ingest of an H.264 stream. Equivalent
    /// to [`Self::ffmpeg_args_for`] with [`Codec::H264`]; kept as a
    /// convenience for the H.264-only call sites and tests.
    pub fn ffmpeg_args(url: &str) -> Vec<String> {
        Self::ffmpeg_args_for(url, Codec::H264)
    }

    /// ffmpeg args for low-latency RTSP ingest → Annex-B bytestream on stdout.
    /// No transcode: `-c:v copy` keeps the upstream bytes. The bitstream filter
    /// and output muxer are codec-specific — `h264_mp4toannexb` / `-f h264` for
    /// AVC, `hevc_mp4toannexb` / `-f hevc` for HEVC — and ffmpeg rejects the
    /// mismatched pairing, so they stay locked to `codec` here.
    pub fn ffmpeg_args_for(url: &str, codec: Codec) -> Vec<String> {
        let (bsf, muxer) = match codec {
            Codec::H264 => ("h264_mp4toannexb", "h264"),
            Codec::Hevc => ("hevc_mp4toannexb", "hevc"),
        };
        [
            "-nostdin",
            "-rtsp_transport",
            "tcp",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-i",
            url,
            "-an",
            "-c:v",
            "copy",
            "-bsf:v",
            bsf,
            "-f",
            muxer,
            "pipe:1",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }
}

#[async_trait]
impl VideoSource for RtspSource {
    async fn run(self: Box<Self>, ctx: SourceCtx) -> Result<()> {
        run_rtsp_source(&self.url, ctx).await
    }
}

/// Runs a trusted local process that writes Annex-B H.264/H.265 to stdout.
pub struct AnnexBCommandSource {
    pub command: Vec<String>,
}

impl AnnexBCommandSource {
    pub fn new(command: Vec<String>) -> Self {
        Self { command }
    }
}

#[async_trait]
impl VideoSource for AnnexBCommandSource {
    async fn run(self: Box<Self>, ctx: SourceCtx) -> Result<()> {
        run_command_source(self.command, ctx).await
    }
}

/// Backoff bounds for the reconnect loop.
const BACKOFF_MIN: Duration = Duration::from_millis(500);
const BACKOFF_MAX: Duration = Duration::from_secs(2);

/// Supervised RTSP ingest loop. Spawns ffmpeg, relays its NALs, and on any
/// failure (ffmpeg exit, stdout EOF, spawn error — e.g. Isaac not up yet)
/// logs a warning, backs off (0.5s→2s, capped), and respawns. Never crashes
/// the process; only returns if the broadcast channel is permanently closed
/// (no receivers will ever exist again — which doesn't happen while the
/// fan-out servers hold the Sender).
pub async fn run_rtsp_source(url: &str, ctx: SourceCtx) -> Result<()> {
    // The feed's codec lives on its parameter-set cache (single source of
    // truth, set from config when the feed is wired up in `mod.rs::run`). Use
    // it to pick the matching bitstream filter / muxer for the stream-copy.
    let args = RtspSource::ffmpeg_args_for(url, ctx.params.codec());
    run_ffmpeg_source(args, ctx).await
}

/// Supervised ingest loop for arbitrary ffmpeg args that emit an Annex-B H.264
/// bytestream on `pipe:1`. [`run_rtsp_source`] is the RTSP specialisation;
/// tests use this directly with a self-contained `lavfi` input so the live
/// ffmpeg→relay path is exercised without an external RTSP server.
pub async fn run_ffmpeg_source(args: Vec<String>, ctx: SourceCtx) -> Result<()> {
    run_process_source("ffmpeg".to_string(), args, ctx).await
}

/// Supervised ingest loop for a trusted local process that emits an Annex-B
/// bytestream on stdout.
pub async fn run_command_source(command: Vec<String>, ctx: SourceCtx) -> Result<()> {
    let (program, args) = command
        .split_first()
        .ok_or_else(|| anyhow::anyhow!("video command must contain an executable"))?;
    run_process_source(program.clone(), args.to_vec(), ctx).await
}

async fn run_process_source(program: String, args: Vec<String>, ctx: SourceCtx) -> Result<()> {
    let mut backoff = BACKOFF_MIN;
    let mut frame_id: u64 = 0;

    loop {
        match ingest_once(&program, &args, &ctx, &mut frame_id).await {
            Ok(()) => {
                tracing::warn!(
                    "[{}] video source ended (stdout EOF); reconnecting in {:?}",
                    ctx.name,
                    backoff
                );
            }
            Err(e) => {
                tracing::warn!(
                    "[{}] video source failed: {e}; reconnecting in {:?}",
                    ctx.name,
                    backoff
                );
            }
        }

        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(BACKOFF_MAX);
    }
}

/// A source task can be cancelled while its session runtime is being dropped.
/// Tokio's orphan reaper cannot then be relied on to run again. Reap this owned
/// child in Drop so close returns without a live process or zombie. No mutex or
/// runtime progress is needed by try_wait after SIGKILL.
struct ReapedChild(tokio::process::Child);
impl std::ops::Deref for ReapedChild {
    type Target = tokio::process::Child;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl std::ops::DerefMut for ReapedChild {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
impl Drop for ReapedChild {
    fn drop(&mut self) {
        let _ = self.0.start_kill();
        while let Ok(None) = self.0.try_wait() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// One source-process lifetime: spawn, read stdout, relay NALs until EOF/exit.
///
/// Returns `Ok(())` on a clean stdout EOF (stream gap / Isaac restart) and
/// `Err` if the process couldn't be spawned or stdout couldn't be taken.
async fn ingest_once(
    program: &str,
    args: &[String],
    ctx: &SourceCtx,
    frame_id: &mut u64,
) -> Result<()> {
    tracing::info!(
        "[{}] Starting video source: {} {}",
        ctx.name,
        program,
        args.join(" ")
    );

    let mut child = ReapedChild(
        Command::new(program)
            .args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(false)
            .spawn()?,
    );

    // Drain stderr so ffmpeg never blocks on a full pipe and so connection
    // errors are visible in the log.
    if let Some(stderr) = child.stderr.take() {
        let name = ctx.name.clone();
        tokio::spawn(async move {
            use tokio::io::{AsyncBufReadExt, BufReader};
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if !line.trim().is_empty() {
                    tracing::debug!("[{name}] video source: {line}");
                }
            }
        });
    }

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow::anyhow!("ffmpeg stdout not available"))?;

    let mut parser = NalParser::new();
    let mut access_units = AccessUnitAssembler::new(ctx.params.codec());
    let mut buf = [0u8; 65536];
    let mut nal_total: u64 = 0;

    loop {
        let n = match stdout.read(&mut buf).await {
            Ok(0) => break, // EOF: ffmpeg exited / stream closed.
            Ok(n) => n,
            Err(e) => {
                let _ = child.start_kill();
                return Err(e.into());
            }
        };

        for nal in parser.feed(&buf[..n]) {
            // Keep SPS/PPS current for late-joiner priming.
            ctx.params.observe(&nal);

            for access_unit in access_units.push(nal) {
                publish_access_unit(access_unit, ctx, frame_id, &mut nal_total);
            }
        }
    }

    if let Some(access_unit) = access_units.flush() {
        publish_access_unit(access_unit, ctx, frame_id, &mut nal_total);
    }

    let _ = child.wait().await;
    if nal_total > 0 {
        tracing::info!("[{}] relayed {} NALs before EOF", ctx.name, nal_total);
    }
    Ok(())
}

/// Groups Annex-B NAL units back into H.264 access units.
///
/// ffmpeg's `-f h264` output is a raw NAL bytestream. Android MediaCodec is
/// much happier when each input buffer is a complete access unit, especially
/// for the first keyframe where SPS+PPS must arrive before the IDR slice. The
/// XR wire protocol already carries `nal_index`/`nal_count`, so we keep NALs
/// separate on the wire but assign a shared frame id/count for each access
/// unit and let the headset concatenate them before submitting to MediaCodec.
struct AccessUnitAssembler {
    pending: Vec<Vec<u8>>,
    has_vcl: bool,
    codec: Codec,
}

impl AccessUnitAssembler {
    fn new(codec: Codec) -> Self {
        Self {
            pending: Vec::new(),
            has_vcl: false,
            codec,
        }
    }

    fn push(&mut self, nal: Vec<u8>) -> Vec<Vec<Vec<u8>>> {
        let mut complete = Vec::new();
        let typ = nal_type_of(&nal, self.codec);
        // VCL (coded slice) NAL types: 1..=5 for H.264; 0..=31 for HEVC (the
        // parameter sets and other non-VCL types start at 32). AUD is type 9
        // for H.264, 35 for HEVC.
        let (is_vcl, is_aud) = match self.codec {
            Codec::H264 => (matches!(typ, Some(1..=5)), typ == Some(9)),
            Codec::Hevc => (matches!(typ, Some(0..=31)), typ == Some(HEVC_NAL_AUD)),
        };

        if (is_aud && !self.pending.is_empty())
            || (is_vcl && self.has_vcl && starts_new_picture(&nal, self.codec))
        {
            if let Some(unit) = self.take_pending() {
                complete.push(unit);
            }
        } else if !is_vcl && self.has_vcl {
            // Parameter sets/SEI after VCL belong to the next picture in the
            // streams we relay. Flush the completed picture before queuing
            // those non-VCL NALs for the next access unit.
            if let Some(unit) = self.take_pending() {
                complete.push(unit);
            }
        }

        self.has_vcl |= is_vcl;
        self.pending.push(nal);
        complete
    }

    fn flush(&mut self) -> Option<Vec<Vec<u8>>> {
        self.take_pending()
    }

    fn take_pending(&mut self) -> Option<Vec<Vec<u8>>> {
        if self.pending.is_empty() {
            return None;
        }
        self.has_vcl = false;
        Some(std::mem::take(&mut self.pending))
    }
}

fn publish_access_unit(
    access_unit: Vec<Vec<u8>>,
    ctx: &SourceCtx,
    frame_id: &mut u64,
    nal_total: &mut u64,
) {
    if access_unit.is_empty() {
        return;
    }
    let now = now_ns();
    let nal_count = access_unit.len() as u32;
    let current_frame_id = *frame_id;
    for (idx, nal) in access_unit.into_iter().enumerate() {
        let frame = TimedVideoFrame {
            frame_id: current_frame_id,
            nal_index: idx as u32,
            nal_count,
            pipeline_mode: VIDEO_PIPELINE_MODE_FFMPEG,
            // No capture/encode stages on the relay path: stamp arrival
            // wall-clock into the read fields so XR-side latency logging
            // still sees a sensible producer timestamp.
            capture_start_ns: now,
            capture_end_ns: now,
            encode_start_ns: now,
            encode_end_ns: now,
            read_wait_ns: 0,
            parse_ns: 0,
            send_ns: now,
            nal,
        };
        // Ignore send errors: with no subscribers the frame is simply dropped
        // (broadcast semantics). We keep relaying regardless.
        let _ = ctx.nal_tx.send(frame);
        *nal_total += 1;
    }
    *frame_id = frame_id.wrapping_add(1);
}

/// Best-effort access-unit boundary check for VCL NALs.
///
/// H.264 starts every picture with a VCL slice whose `first_mb_in_slice` is 0;
/// HEVC starts one whose `first_slice_segment_in_pic_flag` is 1. Subsequent
/// slices of a multi-slice picture have `first_mb_in_slice != 0` (H.264) /
/// `first_slice_segment_in_pic_flag == 0` (HEVC) and stay in the same access
/// unit. If parsing fails, assume a new picture so the relay favours decoder
/// progress over unbounded buffering.
fn starts_new_picture(nal: &[u8], codec: Codec) -> bool {
    match codec {
        Codec::H264 => first_mb_in_slice(nal).is_none_or(|v| v == 0),
        Codec::Hevc => hevc_first_slice_in_pic(nal).unwrap_or(true),
    }
}

/// HEVC `first_slice_segment_in_pic_flag`: the most-significant bit of the slice
/// segment header, which begins immediately after the 2-byte NAL header. `None`
/// if the NAL is too short to contain it.
fn hevc_first_slice_in_pic(nal: &[u8]) -> Option<bool> {
    let start = start_code_len(nal);
    // 2-byte NAL header, then the slice segment header's first bit.
    let first = nal.get(start + 2)?;
    Some((first & 0x80) != 0)
}

fn first_mb_in_slice(nal: &[u8]) -> Option<u32> {
    let start = start_code_len(nal);
    if nal.len() <= start + 1 {
        return None;
    }
    // Skip the NAL header byte; the slice header begins immediately after it.
    let rbsp = rbsp_unescape(&nal[start + 1..]);
    read_ue(&rbsp)
}

fn start_code_len(nal: &[u8]) -> usize {
    if nal.len() >= 4 && nal[0] == 0 && nal[1] == 0 && nal[2] == 0 && nal[3] == 1 {
        4
    } else if nal.len() >= 3 && nal[0] == 0 && nal[1] == 0 && nal[2] == 1 {
        3
    } else {
        0
    }
}

fn rbsp_unescape(ebsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ebsp.len());
    let mut i = 0;
    while i < ebsp.len() {
        if i + 2 < ebsp.len() && ebsp[i] == 0 && ebsp[i + 1] == 0 && ebsp[i + 2] == 3 {
            out.push(0);
            out.push(0);
            i += 3;
        } else {
            out.push(ebsp[i]);
            i += 1;
        }
    }
    out
}

fn read_ue(data: &[u8]) -> Option<u32> {
    let mut bit_pos = 0usize;
    let mut leading_zero_bits = 0u32;
    while bit_pos < data.len() * 8 {
        if read_bit(data, bit_pos)? {
            break;
        }
        leading_zero_bits += 1;
        bit_pos += 1;
    }
    if bit_pos >= data.len() * 8 || leading_zero_bits >= 32 {
        return None;
    }
    bit_pos += 1; // marker one bit

    let mut suffix = 0u32;
    for _ in 0..leading_zero_bits {
        suffix = (suffix << 1) | u32::from(read_bit(data, bit_pos)?);
        bit_pos += 1;
    }
    Some((1u32 << leading_zero_bits) - 1 + suffix)
}

fn read_bit(data: &[u8], bit_pos: usize) -> Option<bool> {
    let byte = *data.get(bit_pos / 8)?;
    let shift = 7 - (bit_pos % 8);
    Some(((byte >> shift) & 1) != 0)
}

fn now_ns() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffmpeg_args_are_low_latency_stream_copy() {
        let args = RtspSource::ffmpeg_args("rtsp://127.0.0.1:8554/wrist_left");
        let joined = args.join(" ");
        // Stream copy (no transcode) + Annex-B bitstream filter + RTSP-over-TCP.
        assert!(joined.contains("-c:v copy"));
        assert!(joined.contains("h264_mp4toannexb"));
        assert!(joined.contains("-rtsp_transport tcp"));
        assert!(joined.contains("-fflags nobuffer"));
        assert!(joined.contains("-flags low_delay"));
        assert!(joined.ends_with("pipe:1"));
        assert!(joined.contains("rtsp://127.0.0.1:8554/wrist_left"));
    }

    #[test]
    fn hevc_ffmpeg_args_use_hevc_bsf_and_muxer() {
        let args = RtspSource::ffmpeg_args_for("rtsp://127.0.0.1:8554/head", Codec::Hevc);
        let joined = args.join(" ");
        // Still a pure stream-copy — only the codec-specific filter/muxer flip.
        assert!(joined.contains("-c:v copy"));
        assert!(joined.contains("hevc_mp4toannexb"));
        assert!(joined.contains("-f hevc"));
        assert!(!joined.contains("h264_mp4toannexb"));
        assert!(!joined.contains("-f h264"));
        assert!(joined.ends_with("pipe:1"));
        // The H.264 default helper must be unchanged.
        let h264 = RtspSource::ffmpeg_args("rtsp://127.0.0.1:8554/head").join(" ");
        assert!(h264.contains("h264_mp4toannexb") && h264.contains("-f h264"));
    }

    #[test]
    fn hevc_access_unit_assembler_groups_by_first_slice_flag() {
        // HEVC bytes (2-byte NAL header). first_slice_segment_in_pic_flag is the
        // top bit of the byte after the header: 0x80 → new picture, 0x00 → same.
        let sc = [0x00u8, 0x00, 0x00, 0x01];
        let mk = |t: u8, first: bool| {
            let mut v = sc.to_vec();
            v.push(t << 1); // HEVC NAL type in bits 6..1
            v.push(0x01); // layer/tid byte
            v.push(if first { 0x80 } else { 0x00 });
            v
        };
        let vps = mk(32, false);
        let sps = mk(33, false);
        let pps = mk(34, false);
        let idr = mk(19, true); // IDR_W_RADL, first slice of a picture
        let slice2 = mk(19, false); // second slice of the same picture
        let next = mk(1, true); // TRAIL_R, first slice of the next picture

        let mut asm = AccessUnitAssembler::new(Codec::Hevc);
        // VPS/SPS/PPS + IDR + its second slice accumulate into one access unit;
        // it is only emitted when the next picture's first slice arrives.
        assert!(asm.push(vps).is_empty());
        assert!(asm.push(sps).is_empty());
        assert!(asm.push(pps).is_empty());
        assert!(asm.push(idr).is_empty());
        assert!(asm.push(slice2).is_empty());
        let done = asm.push(next);
        assert_eq!(done.len(), 1, "first AU completes when next picture starts");
        assert_eq!(done[0].len(), 5, "VPS,SPS,PPS,IDR,slice2 grouped together");
    }
}
