//! HoloMotion numpy wire codec and reference packet, independent of transport.
use anyhow::{anyhow, bail, Context, Result};

/// Fixed JSON header size of the HoloMotion numpy-over-ZMQ format.
pub const HEADER_SIZE: usize = 1280;
/// Default reference topic (`reference_zmq_topic`).
pub const DEFAULT_TOPIC: &str = "reference_qpos";
/// Default reference endpoint (HoloMotion's Orin publisher binds `tcp://*:6002`).
pub const DEFAULT_ENDPOINT: &str = "tcp://127.0.0.1:6002";
/// qpos field name.
pub const QPOS_FIELD: &str = "reference_qpos";
/// Joints of the G1 29-DoF reference.
pub const NUM_JOINTS: usize = 29;
/// `reference_qpos` width: root pos (3) + quat wxyz (4) + 29 dof.
pub const QPOS_DIM: usize = 7 + NUM_JOINTS;
/// Accepted |root quaternion norm - 1|.
pub const QUAT_NORM_TOL: f64 = 0.05;
/// `extras` key understood by the `holomotion_motion` controller.
pub const STALE_EXTRA: &str = "reference_stale";
// ---------------------------------------------------------------- generic codec
/// Wire dtypes of the HoloMotion format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireDType {
    F32,
    F64,
    I32,
    I64,
    U8,
    Bool,
}

impl WireDType {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "f32" => Self::F32,
            "f64" => Self::F64,
            "i32" => Self::I32,
            "i64" => Self::I64,
            "u8" => Self::U8,
            "bool" => Self::Bool,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::Bool => "bool",
        }
    }

    pub fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::U8 | Self::Bool => 1,
        }
    }
}

/// One array to pack: raw little-endian bytes (`data.len()` must equal
/// `prod(shape) * dtype.size()`).
#[derive(Clone, Debug, PartialEq)]
pub struct WireField {
    pub name: String,
    pub dtype: WireDType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl WireField {
    pub fn f32(name: &str, shape: &[usize], values: impl IntoIterator<Item = f32>) -> Self {
        Self::raw(
            name,
            WireDType::F32,
            shape,
            values.into_iter().flat_map(f32::to_le_bytes).collect(),
        )
    }
    pub fn f64(name: &str, shape: &[usize], values: impl IntoIterator<Item = f64>) -> Self {
        Self::raw(
            name,
            WireDType::F64,
            shape,
            values.into_iter().flat_map(f64::to_le_bytes).collect(),
        )
    }
    pub fn i64(name: &str, shape: &[usize], values: impl IntoIterator<Item = i64>) -> Self {
        Self::raw(
            name,
            WireDType::I64,
            shape,
            values.into_iter().flat_map(i64::to_le_bytes).collect(),
        )
    }
    pub fn u8(name: &str, shape: &[usize], values: impl IntoIterator<Item = u8>) -> Self {
        Self::raw(name, WireDType::U8, shape, values.into_iter().collect())
    }
    fn raw(name: &str, dtype: WireDType, shape: &[usize], data: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape: shape.to_vec(),
            data,
        }
    }
}

/// Pack fields as one HoloMotion message (`topic + header + arrays`). The header is
/// byte-identical to HoloMotion's / `holomotion_wire.pack_numpy_message` (compact JSON,
/// keys `v, endian, count, fields` and `name, dtype, shape` in that order).
pub fn pack_message(topic: &[u8], fields: &[WireField]) -> Result<Vec<u8>> {
    let mut header = String::from(r#"{"v":1,"endian":"le","count":1,"fields":["#);
    let mut len = 0;
    for (k, f) in fields.iter().enumerate() {
        let count: usize = f.shape.iter().product();
        if count * f.dtype.size() != f.data.len() {
            bail!(
                "field {}: {} bytes for shape {:?} {}",
                f.name,
                f.data.len(),
                f.shape,
                f.dtype.name()
            );
        }
        if k > 0 {
            header.push(',');
        }
        let shape: Vec<String> = f.shape.iter().map(usize::to_string).collect();
        header.push_str(&format!(
            r#"{{"name":{},"dtype":"{}","shape":[{}]}}"#,
            serde_json::Value::from(f.name.as_str()),
            f.dtype.name(),
            shape.join(",")
        ));
        len += f.data.len();
    }
    header.push_str("]}");
    if header.len() > HEADER_SIZE {
        bail!("wire header exceeds {HEADER_SIZE} bytes ({})", header.len());
    }
    let mut out = Vec::with_capacity(topic.len() + HEADER_SIZE + len);
    out.extend_from_slice(topic);
    out.extend_from_slice(header.as_bytes());
    out.resize(topic.len() + HEADER_SIZE, 0);
    for f in fields {
        out.extend_from_slice(&f.data);
    }
    Ok(out)
}

/// One decoded field (bytes borrowed from the packet).
#[derive(Clone, Debug)]
pub struct RawField<'a> {
    pub name: String,
    pub dtype: WireDType,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}

impl RawField<'_> {
    pub fn count(&self) -> usize {
        self.shape.iter().product()
    }

    /// Values as f64 (f32 / f64 fields only).
    pub fn to_f64(&self) -> Result<Vec<f64>> {
        Ok(match self.dtype {
            WireDType::F32 => self
                .bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().expect("4")) as f64)
                .collect(),
            WireDType::F64 => self
                .bytes
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().expect("8")))
                .collect(),
            d => bail!("expected f32/f64, got {d:?}"),
        })
    }

    /// Values as i64 (integer, u8 and bool fields; floats truncated).
    pub fn to_i64(&self) -> Vec<i64> {
        match self.dtype {
            WireDType::I64 => self
                .bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().expect("8")))
                .collect(),
            WireDType::I32 => self
                .bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().expect("4")) as i64)
                .collect(),
            WireDType::U8 | WireDType::Bool => self.bytes.iter().map(|b| *b as i64).collect(),
            WireDType::F32 | WireDType::F64 => self
                .to_f64()
                .unwrap_or_default()
                .into_iter()
                .map(|v| v as i64)
                .collect(),
        }
    }

    /// Single integer (i64 / i32 fields with one value).
    pub fn scalar_i64(&self) -> Result<i64> {
        if self.count() != 1 {
            bail!("must hold 1 value, got {}", self.count());
        }
        match self.dtype {
            WireDType::I64 | WireDType::I32 => Ok(self.to_i64()[0]),
            d => bail!("expected i64/i32, got {d:?}"),
        }
    }

    /// Single float (f32 / f64 fields with one value).
    pub fn scalar_f64(&self) -> Result<f64> {
        if self.count() != 1 {
            bail!("must hold 1 value, got {}", self.count());
        }
        Ok(self.to_f64()?[0])
    }
}

/// Split a message into its fields (strict: version 1, little endian, count 1,
/// known dtypes, unique names, arrays exactly filling the message).
pub fn unpack_message<'a>(packet: &'a [u8], topic: &[u8]) -> Result<Vec<RawField<'a>>> {
    let body = packet
        .strip_prefix(topic)
        .ok_or_else(|| anyhow!("topic mismatch"))?;
    if body.len() < HEADER_SIZE {
        bail!(
            "packet too short: {} < {HEADER_SIZE} header bytes",
            body.len()
        );
    }
    let (hdr, mut data) = body.split_at(HEADER_SIZE);
    let hdr = &hdr[..hdr.iter().rposition(|&b| b != 0).map_or(0, |p| p + 1)];
    if hdr.is_empty() {
        bail!("empty header");
    }
    let h: serde_json::Value = serde_json::from_slice(hdr).context("header is not JSON")?;
    if h.get("v").and_then(serde_json::Value::as_i64) != Some(1) {
        bail!("header version {:?}, expected 1", h.get("v"));
    }
    if h.get("endian").and_then(serde_json::Value::as_str) != Some("le") {
        bail!("header endian {:?}, expected \"le\"", h.get("endian"));
    }
    if let Some(c) = h.get("count") {
        if c.as_i64() != Some(1) {
            bail!("header count {c}, expected 1");
        }
    }
    let fields = h
        .get("fields")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow!("header has no fields"))?;
    let mut out: Vec<RawField<'a>> = Vec::with_capacity(fields.len());
    for f in fields {
        let name = f
            .get("name")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| anyhow!("field without name"))?;
        let dname = f
            .get("dtype")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let dtype = WireDType::parse(dname)
            .ok_or_else(|| anyhow!("field {name}: unsupported dtype '{dname}'"))?;
        let mut count: usize = 1;
        let mut shape = Vec::new();
        if let Some(sh) = f.get("shape") {
            let sh = sh
                .as_array()
                .ok_or_else(|| anyhow!("field {name}: shape is not a list"))?;
            for d in sh {
                let d = d
                    .as_u64()
                    .ok_or_else(|| anyhow!("field {name}: bad shape {sh:?}"))?;
                let d = usize::try_from(d).map_err(|_| anyhow!("field {name}: shape overflow"))?;
                count = count
                    .checked_mul(d)
                    .ok_or_else(|| anyhow!("field {name}: shape overflow"))?;
                shape.push(d);
            }
        }
        let nbytes = count
            .checked_mul(dtype.size())
            .ok_or_else(|| anyhow!("field {name}: size overflow"))?;
        if nbytes > data.len() {
            bail!(
                "field {name} ({nbytes} bytes) exceeds the packet ({} left)",
                data.len()
            );
        }
        if out.iter().any(|o| o.name == name) {
            bail!("duplicate field {name}");
        }
        let (bytes, rest) = data.split_at(nbytes);
        data = rest;
        out.push(RawField {
            name: name.to_string(),
            dtype,
            shape,
            bytes,
        });
    }
    if !data.is_empty() {
        bail!("{} trailing bytes after the last field", data.len());
    }
    Ok(out)
}

// ---------------------------------------------------------------- reference packet
/// One decoded, validated reference packet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefPacket {
    pub qpos: [f64; QPOS_DIM],
    pub frame_index: Option<i64>,
    pub timestamp_realtime: Option<f64>,
    pub timestamp_monotonic: Option<f64>,
    /// sidecar retarget time of this frame (ms)
    pub retarget_ms: Option<f64>,
    /// skeleton `frame_seq` this frame was retargeted from
    pub source_frame_seq: Option<i64>,
}

impl RefPacket {
    /// Packet with only a pose and an index.
    pub fn new(qpos: [f64; QPOS_DIM], frame_index: Option<i64>) -> Self {
        Self {
            qpos,
            frame_index,
            timestamp_realtime: None,
            timestamp_monotonic: None,
            retarget_ms: None,
            source_frame_seq: None,
        }
    }
}

/// Decode + validate one reference message. `reference_qpos` must be f32/f64[36],
/// finite, with a unit root quaternion (+-[`QUAT_NORM_TOL`]).
pub fn decode(packet: &[u8], topic: &[u8]) -> Result<RefPacket> {
    let mut out = RefPacket::new([0.0; QPOS_DIM], None);
    let mut qpos = None;
    for f in unpack_message(packet, topic)? {
        let ctx = || format!("field {}", f.name);
        match f.name.as_str() {
            QPOS_FIELD => {
                if f.shape.len() != 1 || f.count() != QPOS_DIM {
                    bail!(
                        "{QPOS_FIELD} must have shape [{QPOS_DIM}], got {:?}",
                        f.shape
                    );
                }
                let v = f.to_f64().with_context(ctx)?;
                let mut q = [0.0; QPOS_DIM];
                q.copy_from_slice(&v);
                qpos = Some(q);
            }
            "frame_index" => out.frame_index = Some(f.scalar_i64().with_context(ctx)?),
            "source_frame_seq" => out.source_frame_seq = Some(f.scalar_i64().with_context(ctx)?),
            "timestamp_realtime" => {
                out.timestamp_realtime = Some(f.scalar_f64().with_context(ctx)?)
            }
            "timestamp_monotonic" => {
                out.timestamp_monotonic = Some(f.scalar_f64().with_context(ctx)?)
            }
            "retarget_ms" => out.retarget_ms = Some(f.scalar_f64().with_context(ctx)?),
            _ => {}
        }
    }
    let qpos = qpos.ok_or_else(|| anyhow!("missing field {QPOS_FIELD}"))?;
    if !qpos.iter().all(|v| v.is_finite()) {
        bail!("{QPOS_FIELD} contains NaN/Inf");
    }
    let norm = qpos[3..7].iter().map(|v| v * v).sum::<f64>().sqrt();
    if (norm - 1.0).abs() > QUAT_NORM_TOL {
        bail!("root quaternion norm {norm:.4} (expected 1 +- {QUAT_NORM_TOL})");
    }
    out.qpos = qpos;
    for v in [
        &mut out.timestamp_realtime,
        &mut out.timestamp_monotonic,
        &mut out.retarget_ms,
    ] {
        *v = v.filter(|t| t.is_finite());
    }
    Ok(out)
}

/// Encode a reference packet in the HoloMotion format (tests / tools): `reference_qpos`
/// f32[36] and every optional field that is set.
pub fn encode_packet(topic: &[u8], p: &RefPacket) -> Vec<u8> {
    let mut fields = vec![WireField::f32(
        QPOS_FIELD,
        &[QPOS_DIM],
        p.qpos.iter().map(|v| *v as f32),
    )];
    if let Some(i) = p.frame_index {
        fields.push(WireField::i64("frame_index", &[1], [i]));
    }
    if let Some(t) = p.timestamp_realtime {
        fields.push(WireField::f64("timestamp_realtime", &[1], [t]));
    }
    if let Some(t) = p.timestamp_monotonic {
        fields.push(WireField::f64("timestamp_monotonic", &[1], [t]));
    }
    if let Some(t) = p.retarget_ms {
        fields.push(WireField::f32("retarget_ms", &[1], [t as f32]));
    }
    if let Some(s) = p.source_frame_seq {
        fields.push(WireField::i64("source_frame_seq", &[1], [s]));
    }
    pack_message(topic, &fields).expect("reference header fits")
}

/// [`encode_packet`] with `reference_qpos`, `frame_index` and `timestamp_realtime`.
pub fn encode(
    topic: &[u8],
    qpos: &[f64; QPOS_DIM],
    frame_index: Option<i64>,
    timestamp_realtime: Option<f64>,
) -> Vec<u8> {
    encode_packet(
        topic,
        &RefPacket {
            timestamp_realtime,
            ..RefPacket::new(*qpos, frame_index)
        },
    )
}
