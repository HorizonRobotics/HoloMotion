//! Port of `python/holodeploy/core/codec.py`: `CommandFrame` / `RobotState` <-> flat
//! named arrays, and msgpack with numpy arrays encoded as
//! `{"__nd__": true, "dtype": "<f4", "shape": [...], "data": <bin>}`.
//!
//! The flat form is both the recording schema (`contracts/episode_schema.md`) and the
//! DAgger policy protocol payload (`contracts/policy_protocol.md`). Key names, dtypes
//! and shapes are identical to the Python implementation.

use anyhow::{anyhow, bail, Result};
use hd_core::{
    Array2, CommandFrame, FrameMode, HandCommand, LocomotionCommand, RemoteState, RobotState,
    Vr3Point,
};
pub use rmpv::Value as MsgValue;

use crate::ndarray::{DType, FlatArrays, NdArray};

/// Variable-size channels, only present when set.
const VARIABLE: &[&str] = &[
    "joint_reference",
    "joint_velocity_reference",
    "root_reference",
    "smpl_joints",
    "smpl_root_quat",
    "points5",
];

fn var_get<'a>(f: &'a CommandFrame, name: &str) -> Option<&'a Array2> {
    match name {
        "joint_reference" => f.joint_reference.as_ref(),
        "joint_velocity_reference" => f.joint_velocity_reference.as_ref(),
        "root_reference" => f.root_reference.as_ref(),
        "smpl_joints" => f.smpl_joints.as_ref(),
        "smpl_root_quat" => f.smpl_root_quat.as_ref(),
        "points5" => f.points5.as_ref(),
        _ => None,
    }
}

fn var_set(f: &mut CommandFrame, name: &str, v: Array2) {
    let slot = match name {
        "joint_reference" => &mut f.joint_reference,
        "joint_velocity_reference" => &mut f.joint_velocity_reference,
        "root_reference" => &mut f.root_reference,
        "smpl_joints" => &mut f.smpl_joints,
        "smpl_root_quat" => &mut f.smpl_root_quat,
        "points5" => &mut f.points5,
        _ => return,
    };
    *slot = Some(v);
}

/// Python stores the SMPL window as `[T, 24, 3]` and the 5-point interface as
/// `[T, 5, 7]`; `Array2` keeps them flattened per row.
fn var_shape(name: &str, a: &Array2) -> Vec<usize> {
    match (name, a.cols) {
        ("smpl_joints", 72) => vec![a.rows, 24, 3],
        ("points5", 35) => vec![a.rows, 5, 7],
        _ => vec![a.rows, a.cols],
    }
}

/// Any array -> `Array2` (axis 0 = rows, remaining axes flattened).
pub fn nd_to_array2(a: &NdArray) -> Array2 {
    let (rows, cols) = match a.shape.as_slice() {
        [] => (1, 1),
        [n] => (1, *n),
        [r, rest @ ..] => (*r, rest.iter().product()),
    };
    Array2::new(rows, cols, a.to_f64_vec())
}

/// `frame_to_arrays(f, fixed=...)`. With `fixed` every fixed-size channel is present
/// (zeros + `<name>_valid = False`) so per-tick records stack into dense arrays.
pub fn frame_to_arrays(f: &CommandFrame, fixed: bool) -> FlatArrays {
    let mut out = FlatArrays::new();
    out.insert("stamp_ns".into(), NdArray::from_i64(&[1], &[f.stamp_ns]));
    out.insert("mode".into(), NdArray::from_i8(&[1], &[f.mode.code()]));
    let mut put = |name: &str, value: Option<&[f64]>, size: Option<usize>| match value {
        None => {
            if let (true, Some(n)) = (fixed, size) {
                out.insert(name.into(), NdArray::f32_from_f64(&[n], &vec![0.0; n]));
                out.insert(format!("{name}_valid"), NdArray::from_bool(&[1], &[false]));
            }
        }
        Some(v) => {
            out.insert(name.into(), NdArray::vec_f32(v));
            out.insert(format!("{name}_valid"), NdArray::from_bool(&[1], &[true]));
        }
    };
    put("velocity", f.velocity.as_ref().map(|v| &v[..]), Some(3));
    let loco = f.locomotion.map(|l| l.to_array());
    put("locomotion", loco.as_ref().map(|v| &v[..]), Some(9));
    let bh = f.base_height.map(|h| [h]);
    put("base_height", bh.as_ref().map(|v| &v[..]), Some(1));
    let vr = f.vr_3point.map(|v| v.to_array());
    put("vr_3point", vr.as_ref().map(|v| &v[..]), Some(21));
    for (side, h) in [("left", &f.left_hand), ("right", &f.right_hand)] {
        let closure = h.as_ref().and_then(|h| h.closure).map(|c| [c]);
        put(
            &format!("{side}_hand_closure"),
            closure.as_ref().map(|v| &v[..]),
            Some(1),
        );
        if let Some(j) = h.as_ref().and_then(|h| h.joints.as_ref()) {
            put(&format!("{side}_hand_joints"), Some(j), None);
        }
    }
    put(
        "upper_body_position",
        f.upper_body_position.as_deref(),
        Some(17),
    );
    for name in VARIABLE {
        if let Some(a) = var_get(f, name) {
            out.insert(
                (*name).into(),
                NdArray::f32_from_f64(&var_shape(name, a), &a.data),
            );
            out.insert(format!("{name}_valid"), NdArray::from_bool(&[1], &[true]));
        }
    }
    if f.joint_reference.is_some() {
        out.insert(
            "reference_dt".into(),
            NdArray::f32_from_f64(&[1], &[f.reference_dt]),
        );
    }
    out.insert(
        "reference_gap_filled".into(),
        NdArray::from_bool(&[1], &[f.reference_identity.gap_filled]),
    );
    for (name, value) in [
        ("reference_frame_index", f.reference_identity.frame_index),
        (
            "reference_source_frame_seq",
            f.reference_identity.source_frame_seq,
        ),
    ] {
        out.insert(name.into(), NdArray::from_i64(&[1], &[value.unwrap_or(0)]));
        out.insert(
            format!("{name}_valid"),
            NdArray::from_bool(&[1], &[value.is_some()]),
        );
    }
    encode_action(f, fixed, &mut out);
    out
}

/// `arrays_to_frame(d, source)`.
fn arrays_to_frame_legacy(d: &FlatArrays, source: &str) -> CommandFrame {
    let ok = |name: &str| -> bool {
        d.contains_key(name)
            && d.get(&format!("{name}_valid"))
                .map(|v| v.first_bool().unwrap_or(false))
                .unwrap_or(true)
    };
    let vec = |name: &str| d[name].to_f64_vec();
    let mut f = CommandFrame {
        source: source.into(),
        ..Default::default()
    };
    f.stamp_ns = d.get("stamp_ns").and_then(|a| a.first_i64()).unwrap_or(0);
    f.mode = FrameMode::from_code(d.get("mode").and_then(|a| a.first_i64()).unwrap_or(-1));
    if ok("velocity") {
        let v = vec("velocity");
        if v.len() == 3 {
            f.velocity = Some([v[0], v[1], v[2]]);
        }
    }
    if ok("locomotion") {
        let v = vec("locomotion");
        if v.len() >= 9 {
            f.locomotion = Some(LocomotionCommand::from_array(&v));
        }
    }
    if ok("base_height") {
        f.base_height = d["base_height"].first_f64();
    }
    if ok("vr_3point") {
        let v = vec("vr_3point");
        if v.len() == 21 {
            f.vr_3point = Some(Vr3Point::from_array(&v));
        }
    }
    for side in ["left", "right"] {
        let ck = format!("{side}_hand_closure");
        let jk = format!("{side}_hand_joints");
        let closure = if ok(&ck) { d[&ck].first_f64() } else { None };
        let joints = if ok(&jk) { Some(vec(&jk)) } else { None };
        if closure.is_some() || joints.is_some() {
            let h = Some(HandCommand { closure, joints });
            if side == "left" {
                f.left_hand = h;
            } else {
                f.right_hand = h;
            }
        }
    }
    if ok("upper_body_position") {
        f.upper_body_position = Some(vec("upper_body_position"));
    }
    for name in VARIABLE {
        if ok(name) {
            var_set(&mut f, name, nd_to_array2(&d[*name]));
        }
    }
    if let Some(dt) = d.get("reference_dt").and_then(|a| a.first_f64()) {
        f.reference_dt = dt;
    }
    if let Some(a) = d.get("reference_gap_filled") {
        f.reference_identity.gap_filled = a.first_bool().unwrap_or(false);
    }
    if ok("reference_frame_index") {
        f.reference_identity.frame_index = d["reference_frame_index"].first_i64();
    }
    if ok("reference_source_frame_seq") {
        f.reference_identity.source_frame_seq = d["reference_source_frame_seq"].first_i64();
    }
    f
}

/// `state_to_arrays(s)`.
pub fn state_to_arrays(s: &RobotState) -> FlatArrays {
    let mut out = FlatArrays::new();
    out.insert("stamp_ns".into(), NdArray::from_i64(&[1], &[s.stamp_ns]));
    out.insert("q".into(), NdArray::vec_f32(&s.q));
    out.insert("dq".into(), NdArray::vec_f32(&s.dq));
    out.insert("tau".into(), NdArray::vec_f32(&s.tau));
    out.insert("base_quat".into(), NdArray::vec_f32(&s.base_quat));
    out.insert("base_gyro".into(), NdArray::vec_f32(&s.base_gyro));
    out.insert("base_acc".into(), NdArray::vec_f32(&s.base_acc));
    if let Some(p) = &s.base_pos {
        out.insert("base_pos".into(), NdArray::vec_f32(p));
    }
    if let Some(v) = &s.base_lin_vel {
        out.insert("base_lin_vel".into(), NdArray::vec_f32(v));
    }
    out
}

fn arr3(a: &NdArray) -> Result<[f64; 3]> {
    let v = a.to_f64_vec();
    v.get(..3)
        .map(|s| [s[0], s[1], s[2]])
        .ok_or_else(|| anyhow!("expected 3 values"))
}

/// `arrays_to_state(d)`: requires `stamp_ns, q, dq, base_quat, base_gyro`.
pub fn arrays_to_state(d: &FlatArrays) -> Result<RobotState> {
    let get = |k: &str| d.get(k).ok_or_else(|| anyhow!("state lacks '{k}'"));
    let q = get("q")?.to_f64_vec();
    let quat = get("base_quat")?.to_f64_vec();
    if quat.len() != 4 {
        bail!("base_quat must have 4 values");
    }
    Ok(RobotState {
        stamp_ns: get("stamp_ns")?.first_i64().unwrap_or(0),
        dq: get("dq")?.to_f64_vec(),
        tau: d
            .get("tau")
            .map(|a| a.to_f64_vec())
            .unwrap_or_else(|| vec![0.0; q.len()]),
        base_quat: [quat[0], quat[1], quat[2], quat[3]],
        base_gyro: arr3(get("base_gyro")?)?,
        base_acc: d.get("base_acc").map(arr3).transpose()?.unwrap_or([0.0; 3]),
        remote: RemoteState::default(),
        base_pos: d.get("base_pos").map(arr3).transpose()?,
        base_lin_vel: d.get("base_lin_vel").map(arr3).transpose()?,
        q,
        ..Default::default()
    })
}

// ------------------------------------------------------------------ msgpack
/// `NdArray` -> `{"__nd__": true, "dtype", "shape", "data"}`.
pub fn nd_to_msg(a: &NdArray) -> MsgValue {
    MsgValue::Map(vec![
        (MsgValue::from("__nd__"), MsgValue::Boolean(true)),
        (MsgValue::from("dtype"), MsgValue::from(a.dtype.numpy_str())),
        (
            MsgValue::from("shape"),
            MsgValue::Array(a.shape.iter().map(|&s| MsgValue::from(s as u64)).collect()),
        ),
        (MsgValue::from("data"), MsgValue::Binary(a.data.clone())),
    ])
}

/// Look up a string key in a msgpack map.
pub fn msg_get<'a>(v: &'a MsgValue, key: &str) -> Option<&'a MsgValue> {
    v.as_map()?
        .iter()
        .find(|(k, _)| k.as_str() == Some(key))
        .map(|(_, v)| v)
}

/// Decode a `__nd__` map (as produced by Python `packb`), `None` if `v` is not one.
pub fn msg_to_nd(v: &MsgValue) -> Option<Result<NdArray>> {
    if !msg_get(v, "__nd__")
        .and_then(|b| b.as_bool())
        .unwrap_or(false)
    {
        return None;
    }
    Some((|| {
        let dtype = DType::from_numpy_str(
            msg_get(v, "dtype")
                .and_then(|d| d.as_str())
                .ok_or_else(|| anyhow!("__nd__ lacks dtype"))?,
        )?;
        let shape = msg_get(v, "shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| anyhow!("__nd__ lacks shape"))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .map(|u| u as usize)
                    .ok_or_else(|| anyhow!("bad shape entry"))
            })
            .collect::<Result<Vec<_>>>()?;
        let data = match msg_get(v, "data") {
            Some(MsgValue::Binary(b)) => b.clone(),
            Some(MsgValue::String(s)) => s.as_bytes().to_vec(),
            _ => bail!("__nd__ lacks data"),
        };
        NdArray::from_raw(dtype, shape, data)
    })())
}

fn nested_shape(v: &MsgValue, shape: &mut Vec<usize>, out: &mut Vec<f64>) -> Result<()> {
    match v {
        MsgValue::Array(xs) => {
            let mut first_sub: Option<Vec<usize>> = None;
            for x in xs {
                let mut sub = Vec::new();
                nested_shape(x, &mut sub, out)?;
                match &first_sub {
                    None => first_sub = Some(sub),
                    Some(s) if *s != sub => bail!("ragged list"),
                    _ => {}
                }
            }
            shape.push(xs.len());
            shape.extend(first_sub.unwrap_or_default());
            Ok(())
        }
        MsgValue::Integer(i) => {
            out.push(i.as_f64().unwrap_or(f64::NAN));
            Ok(())
        }
        MsgValue::F32(x) => {
            out.push(*x as f64);
            Ok(())
        }
        MsgValue::F64(x) => {
            out.push(*x);
            Ok(())
        }
        MsgValue::Boolean(b) => {
            out.push(*b as u8 as f64);
            Ok(())
        }
        _ => bail!("not numeric"),
    }
}

/// Anything numpy's `np.asarray` would accept (nd map, scalar, nested list) -> array.
/// Integers become `int64`, bools `bool`, floats / lists `float64`.
pub fn msg_as_nd(v: &MsgValue) -> Result<NdArray> {
    if let Some(r) = msg_to_nd(v) {
        return r;
    }
    match v {
        MsgValue::Integer(i) => Ok(NdArray::from_i64(&[], &[i.as_i64().unwrap_or(i64::MAX)])),
        MsgValue::Boolean(b) => Ok(NdArray::from_bool(&[], &[*b])),
        MsgValue::F32(x) => Ok(NdArray::from_f64(&[], &[*x as f64])),
        MsgValue::F64(x) => Ok(NdArray::from_f64(&[], &[*x])),
        MsgValue::Array(_) => {
            let mut shape = Vec::new();
            let mut data = Vec::new();
            nested_shape(v, &mut shape, &mut data)?;
            Ok(NdArray::from_f64(&shape, &data))
        }
        other => bail!("cannot convert {other} to an array"),
    }
}

/// Flat arrays -> msgpack map of `__nd__` entries.
pub fn flat_to_msg(d: &FlatArrays) -> MsgValue {
    MsgValue::Map(
        d.iter()
            .map(|(k, a)| (MsgValue::from(k.as_str()), nd_to_msg(a)))
            .collect(),
    )
}

/// msgpack map -> flat arrays (non-array values that numpy could coerce are
/// converted; nested maps / strings are skipped).
pub fn msg_to_flat(v: &MsgValue) -> Result<FlatArrays> {
    let m = v
        .as_map()
        .ok_or_else(|| anyhow!("expected a map of arrays"))?;
    let mut out = FlatArrays::new();
    for (k, x) in m {
        let Some(k) = k.as_str() else { continue };
        match msg_as_nd(x) {
            Ok(a) => {
                out.insert(k.to_string(), a);
            }
            Err(e) if k.starts_with("action_") => {
                return Err(anyhow!("malformed typed action array {k}: {e}"))
            }
            Err(_) => {}
        }
    }
    Ok(out)
}

/// Serialize a msgpack value (Python `msgpack.packb(..., use_bin_type=True)`).
pub fn packb(v: &MsgValue) -> Vec<u8> {
    let mut buf = Vec::new();
    rmpv::encode::write_value(&mut buf, v).expect("writing to a Vec cannot fail");
    buf
}

/// Parse one msgpack value.
pub fn unpackb(data: &[u8]) -> Result<MsgValue> {
    let mut cur = std::io::Cursor::new(data);
    let v = rmpv::decode::read_value(&mut cur).map_err(|e| anyhow!("msgpack decode: {e}"))?;
    Ok(v)
}

/// Build a msgpack map from `(key, value)` pairs.
pub fn msg_map<I, K>(items: I) -> MsgValue
where
    I: IntoIterator<Item = (K, MsgValue)>,
    K: Into<String>,
{
    MsgValue::Map(
        items
            .into_iter()
            .map(|(k, v)| (MsgValue::from(k.into()), v))
            .collect(),
    )
}

/// msgpack -> JSON (arrays become nested lists, binary becomes a byte count string).
pub fn msg_to_json(v: &MsgValue) -> serde_json::Value {
    use serde_json::Value as J;
    if let Some(Ok(a)) = msg_to_nd(v) {
        return J::from(a.to_f64_vec());
    }
    match v {
        MsgValue::Nil => J::Null,
        MsgValue::Boolean(b) => J::Bool(*b),
        MsgValue::Integer(i) => i
            .as_i64()
            .map(J::from)
            .or_else(|| i.as_u64().map(J::from))
            .unwrap_or(J::Null),
        MsgValue::F32(x) => J::from(*x as f64),
        MsgValue::F64(x) => J::from(*x),
        MsgValue::String(s) => J::String(s.as_str().unwrap_or_default().to_string()),
        MsgValue::Binary(b) => J::String(format!("<{} bytes>", b.len())),
        MsgValue::Array(xs) => J::Array(xs.iter().map(msg_to_json).collect()),
        MsgValue::Map(m) => J::Object(
            m.iter()
                .map(|(k, v)| {
                    (
                        k.as_str()
                            .map(str::to_string)
                            .unwrap_or_else(|| k.to_string()),
                        msg_to_json(v),
                    )
                })
                .collect(),
        ),
        MsgValue::Ext(_, b) => J::String(format!("<ext {} bytes>", b.len())),
    }
}

/// Compatibility entry point. Network callers use the fallible checked decoder.
pub fn arrays_to_frame(d: &FlatArrays, source: &str) -> CommandFrame {
    arrays_to_frame_checked(d, source)
        .expect("invalid command frame; use arrays_to_frame_checked for untrusted input")
}
/// Decode legacy frames unchanged and reject malformed declared typed envelopes.
pub fn arrays_to_frame_checked(d: &FlatArrays, source: &str) -> Result<CommandFrame> {
    let mut frame = arrays_to_frame_legacy(d, source);
    frame.action = decode_action(d)?;
    frame.action_context = decode_action_context(d)?;
    if frame.action_context.is_some() && frame.action.is_none() {
        bail!("action context requires typed action");
    }
    Ok(frame)
}
fn encode_action(frame: &CommandFrame, fixed: bool, out: &mut FlatArrays) {
    use hd_core::ActionPayload;
    if fixed || frame.action.is_some() {
        out.insert(
            "action_valid".into(),
            NdArray::from_bool(&[1], &[frame.action.is_some()]),
        );
    }
    if let Some(context) = &frame.action_context {
        let bytes = serde_json::to_vec(&serde_json::to_value(context).expect("action context"))
            .expect("context JSON");
        out.insert(
            "action_context".into(),
            NdArray::from_u8(&[bytes.len()], &bytes),
        );
        out.insert(
            "action_context_len".into(),
            NdArray::from_i64(&[1], &[bytes.len() as i64]),
        );
    }
    let Some(a) = &frame.action else { return };
    // Object keys are ordered canonically by serde_json's default BTreeMap.
    let spec = serde_json::to_vec(&serde_json::to_value(&a.spec).expect("action spec"))
        .expect("action spec JSON");
    out.insert("action_spec".into(), NdArray::from_u8(&[spec.len()], &spec));
    out.insert(
        "action_spec_len".into(),
        NdArray::from_i64(&[1], &[spec.len() as i64]),
    );
    out.insert(
        "action_stamp_ns".into(),
        NdArray::from_i64(&[1], &[a.stamp_ns]),
    );
    out.insert(
        "action_valid_until_ns".into(),
        NdArray::from_i64(&[1], &[a.valid_until_ns]),
    );
    let data: &[f64] = match &a.payload {
        ActionPayload::Velocity(v) => v,
        ActionPayload::JointTargets(v)
        | ActionPayload::SonicLatent(v)
        | ActionPayload::RigidBodyTrajectory(v)
        | ActionPayload::Custom(v) => v,
        ActionPayload::JointReference {
            positions,
            velocities,
            root,
        } => {
            if let Some(v) = velocities {
                out.insert(
                    "action_velocities".into(),
                    NdArray::f32_from_f64(&[v.rows, v.cols], &v.data),
                );
            }
            if let Some(r) = root {
                out.insert(
                    "action_root".into(),
                    NdArray::f32_from_f64(&[r.rows, r.cols], &r.data),
                );
            }
            &positions.data
        }
    };
    out.insert(
        "action_payload".into(),
        NdArray::f32_from_f64(&a.spec.shape, data),
    );
}
fn decode_action_context(d: &FlatArrays) -> Result<Option<hd_core::ActionContext>> {
    let Some(bytes) = d.get("action_context") else {
        return Ok(None);
    };
    let len = usize::try_from(action_integer(d, "action_context_len")?)
        .map_err(|_| anyhow!("invalid context length"))?;
    if len == 0 {
        return Ok(None);
    } // absent row in a mixed padded recording
    if bytes.dtype != DType::U8 || bytes.shape.len() != 1 || len > bytes.len() || len > 262144 {
        bail!("invalid action context bytes");
    }
    let context: hd_core::ActionContext = serde_json::from_slice(&bytes.data[..len])?;
    context.validate()?;
    Ok(Some(context))
}
fn action_integer(d: &FlatArrays, name: &str) -> Result<i64> {
    let a = d
        .get(name)
        .ok_or_else(|| anyhow!("typed action lacks {name}"))?;
    if a.dtype != DType::I64 || a.shape != [1] {
        bail!("{name} must be int64[1]");
    }
    a.first_i64().ok_or_else(|| anyhow!("invalid {name}"))
}
fn action_data(d: &FlatArrays, name: &str, shape: &[usize]) -> Result<Vec<f64>> {
    let a = d
        .get(name)
        .ok_or_else(|| anyhow!("typed action lacks {name}"))?;
    if !matches!(a.dtype, DType::F32 | DType::F64) {
        bail!("{name} must be float32 or float64");
    }
    let n = shape
        .iter()
        .try_fold(1usize, |n, v| n.checked_mul(*v))
        .ok_or_else(|| anyhow!("action shape overflow"))?;
    let length_key = format!("{name}_length");
    if d.contains_key(&length_key) {
        if action_integer(d, &length_key)? != n as i64 || a.len() < n {
            bail!("invalid ragged action length");
        }
        return Ok(a.to_f64_vec()[..n].to_vec());
    }
    if a.shape != shape {
        bail!("{name} has shape {:?}, expected {shape:?}", a.shape);
    }
    Ok(a.to_f64_vec())
}
fn decode_action(d: &FlatArrays) -> Result<Option<hd_core::ActionEnvelope>> {
    use hd_core::{ActionEnvelope, ActionPayload, ActionSpec};
    let present = match d.get("action_valid") {
        Some(a) if a.dtype == DType::Bool && a.shape == [1] => a.first_bool().unwrap_or(false),
        Some(_) => bail!("action_valid must be bool[1]"),
        None => {
            if d.keys().any(|k| k.starts_with("action_")) {
                bail!("typed action fields lack action_valid");
            }
            false
        }
    };
    if !present {
        return Ok(None);
    }
    let bytes = d
        .get("action_spec")
        .ok_or_else(|| anyhow!("typed action lacks action_spec"))?;
    if bytes.dtype != DType::U8 || bytes.shape.len() != 1 {
        bail!("action_spec must be uint8 JSON bytes");
    }
    let len = usize::try_from(action_integer(d, "action_spec_len")?)
        .map_err(|_| anyhow!("invalid action_spec_len"))?;
    if len == 0 || len > bytes.data.len() || len > 262_144 {
        bail!("invalid action spec byte length");
    }
    let spec: ActionSpec = serde_json::from_slice(&bytes.data[..len])?;
    spec.validate(false)?;
    let v = action_data(d, "action_payload", &spec.shape)?;
    let has = |c: &str| spec.channels.iter().any(|x| x == c);
    if has("velocities") != d.contains_key("action_velocities")
        || has("root") != d.contains_key("action_root")
    {
        // Missing components in a padded recording may exist with zero lengths. Required
        // components are still validated below; irrelevant optional arrays are ignored only
        // when this row explicitly records an absent ragged value.
        for (c, k) in [("velocities", "action_velocities"), ("root", "action_root")] {
            if has(c) && !d.contains_key(k) {
                bail!("typed action lacks {c}");
            }
            if !has(c) && d.contains_key(k) && !d.contains_key(&format!("{k}_length")) {
                bail!("unexpected action component {c}");
            }
        }
    }
    let payload = match spec.schema.as_str() {
        hd_core::VELOCITY_SCHEMA => {
            ActionPayload::Velocity(v.try_into().map_err(|_| anyhow!("velocity shape"))?)
        }
        hd_core::JOINT_TARGETS_SCHEMA => ActionPayload::JointTargets(v),
        hd_core::SONIC_LATENT_SCHEMA => ActionPayload::SonicLatent(v),
        hd_core::RIGID_BODY_TRAJECTORY_SCHEMA => ActionPayload::RigidBodyTrajectory(v),
        hd_core::JOINT_REFERENCE_SCHEMA => ActionPayload::JointReference {
            positions: Array2::new(spec.shape[0], spec.shape[1], v),
            velocities: if has("velocities") {
                Some(Array2::new(
                    spec.shape[0],
                    spec.shape[1],
                    action_data(d, "action_velocities", &spec.shape)?,
                ))
            } else {
                None
            },
            root: if has("root") {
                Some(Array2::new(
                    spec.shape[0],
                    7,
                    action_data(d, "action_root", &[spec.shape[0], 7])?,
                ))
            } else {
                None
            },
        },
        _ => ActionPayload::Custom(v),
    };
    let envelope = ActionEnvelope {
        spec,
        stamp_ns: action_integer(d, "action_stamp_ns")?,
        valid_until_ns: action_integer(d, "action_valid_until_ns")?,
        payload,
    };
    envelope.validate(envelope.stamp_ns)?;
    Ok(Some(envelope))
}

/// JSON metadata -> msgpack; preserve signed/unsigned integer precision.
pub fn json_to_msg(value: &serde_json::Value) -> MsgValue {
    match value {
        serde_json::Value::Null => MsgValue::Nil,
        serde_json::Value::Bool(v) => MsgValue::Boolean(*v),
        serde_json::Value::Number(v) => {
            if let Some(i) = v.as_i64() {
                MsgValue::from(i)
            } else if let Some(i) = v.as_u64() {
                MsgValue::from(i)
            } else {
                MsgValue::F64(v.as_f64().unwrap())
            }
        }
        serde_json::Value::String(v) => MsgValue::from(v.as_str()),
        serde_json::Value::Array(v) => MsgValue::Array(v.iter().map(json_to_msg).collect()),
        serde_json::Value::Object(v) => MsgValue::Map(
            v.iter()
                .map(|(k, v)| (MsgValue::from(k.as_str()), json_to_msg(v)))
                .collect(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hd_core::Pose;

    fn frame() -> CommandFrame {
        let p = |i: usize| Pose {
            pos: [0.1 * i as f64, 0.2, 0.3],
            quat: [1.0, 0.0, 0.0, 0.0],
        };
        CommandFrame {
            stamp_ns: 5,
            mode: FrameMode::Teleop,
            vr_3point: Some(Vr3Point {
                left_wrist: p(0),
                right_wrist: p(1),
                head: p(2),
            }),
            locomotion: Some(LocomotionCommand {
                mode: 2,
                movement: [1.0, 0.0, 0.0],
                facing: [0.0, 1.0, 0.0],
                speed: 0.5,
                height: -1.0,
            }),
            left_hand: Some(HandCommand {
                closure: Some(0.5),
                joints: None,
            }),
            joint_reference: Some(Array2::new(3, 29, vec![1.0; 87])),
            smpl_joints: Some(Array2::zeros(10, 72)),
            ..Default::default()
        }
    }

    #[test]
    fn reference_identity_is_exact_int64_and_optional_for_legacy() {
        let mut frame = frame();
        frame.reference_identity = hd_core::ReferenceIdentity {
            gap_filled: true,
            frame_index: Some(9007199254740993),
            source_frame_seq: Some(-7),
        };
        for fixed in [true, false] {
            let arrays = frame_to_arrays(&frame, fixed);
            assert_eq!(arrays["reference_frame_index"].dtype, DType::I64);
            let decoded = arrays_to_frame(&arrays, "decoded");
            assert_eq!(decoded.reference_identity, frame.reference_identity);
        }
        assert_eq!(
            arrays_to_frame(&FlatArrays::new(), "legacy").reference_identity,
            hd_core::ReferenceIdentity::default()
        );
    }

    #[test]
    fn frame_roundtrip() {
        let f = frame();
        let a = frame_to_arrays(&f, true);
        assert_eq!(a["smpl_joints"].shape, vec![10, 24, 3]);
        assert_eq!(a["velocity"].shape, vec![3]);
        assert!(!a["velocity_valid"].first_bool().unwrap());
        assert_eq!(a["mode"].dtype, DType::I8);
        let g = arrays_to_frame(&a, "x");
        assert_eq!(g.mode, FrameMode::Teleop);
        assert_eq!(g.stamp_ns, 5);
        assert_eq!(g.locomotion, f.locomotion);
        assert!((g.vr_3point.unwrap().right_wrist.pos[0] - 0.1).abs() < 1e-6);
        assert_eq!(g.left_hand.as_ref().unwrap().closure, Some(0.5));
        assert!(g.right_hand.is_none() && g.velocity.is_none());
        assert_eq!(g.joint_reference.as_ref().unwrap().rows, 3);
        assert_eq!(g.smpl_joints.as_ref().unwrap().cols, 72);
    }

    #[test]
    fn msgpack_roundtrip() {
        let a = NdArray::from_f32(&[2, 3], &[0., 1., 2., 3., 4., 5.]);
        let v = msg_map([("a", nd_to_msg(&a)), ("b", MsgValue::from(3))]);
        let back = unpackb(&packb(&v)).unwrap();
        let flat = msg_to_flat(&back).unwrap();
        assert_eq!(flat["a"], a);
        assert_eq!(flat["b"].first_i64(), Some(3));
        let nested = msg_as_nd(&MsgValue::Array(vec![
            MsgValue::Array(vec![1.into(), 2.into()]),
            MsgValue::Array(vec![3.into(), 4.into()]),
        ]))
        .unwrap();
        assert_eq!(nested.shape, vec![2, 2]);
    }
}
