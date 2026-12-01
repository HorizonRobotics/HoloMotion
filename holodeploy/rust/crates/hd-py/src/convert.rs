//! Python <-> Rust conversions.
//!
//! * states / frames: dicts of numpy arrays with the flattened key names of
//!   `python/holodeploy/core/codec.py` (`state_to_arrays` / `frame_to_arrays`); the
//!   Python dataclasses (`RobotState`, `CommandFrame`) are accepted as input too;
//! * `NdArray` (dtype-tagged, bit exact) <-> numpy;
//! * YAML / JSON values <-> Python objects;
//! * msgpack values (policy protocol) <-> Python objects.

use std::collections::BTreeMap;

use hd_core::{
    CommandFrame, ControllerInfo, JointCommand, RemoteState, RobotState, Telemetry, QUAT_IDENTITY,
};
use hd_io::codec::{self, MsgValue};
use hd_io::{DType, FlatArrays, NdArray};
use numpy::{PyArray1, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::GILOnceCell;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

static NUMPY: GILOnceCell<Py<PyModule>> = GILOnceCell::new();

pub fn numpy_mod(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    NUMPY
        .get_or_try_init(py, || Ok(py.import("numpy")?.unbind()))
        .map(|m| m.bind(py))
}

pub fn to_pyerr(e: anyhow::Error) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(format!("{e:#}"))
}

// ------------------------------------------------------------------ numbers
/// Any array-like (numpy array of any numeric dtype, list, scalar) -> flat f64 values.
pub fn vec_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(a) = obj.downcast::<PyArrayDyn<f64>>() {
        return Ok(a.readonly().as_array().iter().copied().collect());
    }
    if let Ok(a) = obj.downcast::<PyArrayDyn<f32>>() {
        return Ok(a.readonly().as_array().iter().map(|&x| x as f64).collect());
    }
    if obj.is_instance_of::<PyFloat>() || obj.is_instance_of::<PyInt>() {
        return Ok(vec![obj.extract::<f64>()?]);
    }
    let a = numpy_mod(obj.py())?.call_method1("asarray", (obj, "float64"))?;
    let a = a.downcast::<PyArrayDyn<f64>>()?;
    Ok(a.readonly().as_array().iter().copied().collect())
}

fn vec_n<const N: usize>(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<[f64; N]> {
    let v = vec_f64(obj)?;
    v.as_slice()
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{what}: expected {N} values, got {}", v.len())))
}

/// Python int / numpy integer / 1-element array -> i64.
pub fn scalar_i64(obj: &Bound<'_, PyAny>) -> PyResult<i64> {
    if let Ok(x) = obj.extract::<i64>() {
        return Ok(x);
    }
    let a = numpy_mod(obj.py())?
        .call_method1("asarray", (obj,))?
        .call_method1("reshape", (-1,))?;
    let first = a.get_item(0)?;
    match first.extract::<i64>() {
        Ok(x) => Ok(x),
        Err(_) => Ok(first.extract::<f64>()? as i64),
    }
}

pub fn f64_array<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_slice(py, v)
}

// ------------------------------------------------------------------ NdArray
/// numpy-compatible object -> dtype-tagged array (bit exact).
pub fn py_to_nd(obj: &Bound<'_, PyAny>) -> PyResult<NdArray> {
    let np = numpy_mod(obj.py())?;
    let a = np.call_method1("ascontiguousarray", (obj,))?;
    let mut dstr: String = a.getattr("dtype")?.getattr("str")?.extract()?;
    let a = if dstr.starts_with('>') {
        let le = format!("<{}", &dstr[1..]);
        let b = a.call_method1("astype", (le.as_str(),))?;
        dstr = le;
        b
    } else {
        a
    };
    let dtype = DType::from_numpy_str(&dstr).map_err(|e| PyTypeError::new_err(format!("{e}")))?;
    let shape: Vec<usize> = a.getattr("shape")?.extract()?;
    let data: Vec<u8> = a.call_method0("tobytes")?.extract()?;
    NdArray::from_raw(dtype, shape, data).map_err(|e| PyValueError::new_err(format!("{e}")))
}

/// Array -> numpy array (copy, same dtype and shape).
pub fn nd_to_py<'py>(py: Python<'py>, a: &NdArray) -> PyResult<Bound<'py, PyAny>> {
    let np = numpy_mod(py)?;
    let buf = PyBytes::new(py, &a.data);
    let shape = PyTuple::new(py, &a.shape)?;
    np.call_method1("frombuffer", (buf, a.dtype.numpy_str()))?
        .call_method1("reshape", (shape,))?
        .call_method0("copy")
}

pub fn flat_to_py<'py>(py: Python<'py>, d: &FlatArrays) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (k, a) in d {
        out.set_item(k, nd_to_py(py, a)?)?;
    }
    Ok(out)
}

/// Dict of array-likes -> flat arrays. Non-numeric values (strings, None) are skipped.
pub fn py_to_flat(d: &Bound<'_, PyDict>) -> PyResult<FlatArrays> {
    let mut out = FlatArrays::new();
    for (k, v) in d.iter() {
        if v.is_none() || v.is_instance_of::<PyString>() || v.is_instance_of::<PyDict>() {
            continue;
        }
        out.insert(k.extract::<String>()?, py_to_nd(&v)?);
    }
    Ok(out)
}

// ------------------------------------------------------------------ RobotState
/// Field of a dict (`key`) or attribute of an object (`key`, then `alt`); `None` values
/// count as missing.
fn field<'py>(
    obj: &Bound<'py, PyAny>,
    key: &str,
    alt: Option<&str>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let v = if let Ok(d) = obj.downcast::<PyDict>() {
        match d.get_item(key)? {
            Some(v) => Some(v),
            None => match alt {
                Some(a) => d.get_item(a)?,
                None => None,
            },
        }
    } else {
        match obj.getattr(key) {
            Ok(v) => Some(v),
            Err(_) => match alt {
                Some(a) => obj.getattr(a).ok(),
                None => None,
            },
        }
    };
    Ok(v.filter(|v| !v.is_none()))
}

fn required<'py>(
    obj: &Bound<'py, PyAny>,
    key: &str,
    alt: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    field(obj, key, alt)?.ok_or_else(|| PyKeyError::new_err(format!("robot state lacks '{key}'")))
}

fn remote_from_py(obj: &Bound<'_, PyAny>) -> PyResult<RemoteState> {
    let mut r = RemoteState::default();
    if let Some(b) = field(obj, "buttons", None)? {
        for x in b.try_iter()? {
            r.buttons.push(x?.extract::<String>()?);
        }
        r.buttons.sort();
    }
    let f = |k: &str| -> PyResult<f64> {
        Ok(field(obj, k, None)?
            .map(|v| v.extract::<f64>())
            .transpose()?
            .unwrap_or(0.0))
    };
    r.lx = f("lx")?;
    r.ly = f("ly")?;
    r.rx = f("rx")?;
    r.ry = f("ry")?;
    Ok(r)
}

/// Codec-keyed dict (`stamp_ns q dq tau base_quat base_gyro base_acc [base_pos
/// base_lin_vel]`, plus optional `tick`, `motor_temperature`, `remote`) or a Python
/// `RobotState` -> `RobotState` (f64, no precision loss).
pub fn state_from_py(obj: &Bound<'_, PyAny>) -> PyResult<RobotState> {
    let q = vec_f64(&required(obj, "q", None)?)?;
    let n = q.len();
    let dq = vec_f64(&required(obj, "dq", None)?)?;
    if dq.len() != n {
        return Err(PyValueError::new_err(format!(
            "dq has {} values, q has {n}",
            dq.len()
        )));
    }
    let opt3 = |k: &str| -> PyResult<Option<[f64; 3]>> {
        field(obj, k, None)?.map(|v| vec_n::<3>(&v, k)).transpose()
    };
    Ok(RobotState {
        stamp_ns: field(obj, "stamp_ns", None)?
            .map(|v| scalar_i64(&v))
            .transpose()?
            .unwrap_or(0),
        tau: field(obj, "tau", None)?
            .map(|v| vec_f64(&v))
            .transpose()?
            .unwrap_or_else(|| vec![0.0; n]),
        base_quat: field(obj, "base_quat", Some("base_quat_wxyz"))?
            .map(|v| vec_n::<4>(&v, "base_quat"))
            .transpose()?
            .unwrap_or(QUAT_IDENTITY),
        base_gyro: opt3("base_gyro")?.unwrap_or([0.0; 3]),
        base_acc: opt3("base_acc")?.unwrap_or([0.0; 3]),
        remote: field(obj, "remote", None)?
            .map(|v| remote_from_py(&v))
            .transpose()?
            .unwrap_or_default(),
        tick: field(obj, "tick", None)?
            .map(|v| scalar_i64(&v))
            .transpose()?
            .unwrap_or(0)
            .max(0) as u64,
        base_pos: opt3("base_pos")?,
        base_lin_vel: opt3("base_lin_vel")?,
        motor_temperature: field(obj, "motor_temperature", None)?
            .map(|v| vec_f64(&v))
            .transpose()?,
        q,
        dq,
        // Python HALs (MuJoCo) report no motor health
        ..Default::default()
    })
}

/// `codec.state_to_arrays` (float32) + `tick`.
pub fn state_to_py<'py>(py: Python<'py>, s: &RobotState) -> PyResult<Bound<'py, PyDict>> {
    let d = flat_to_py(py, &codec::state_to_arrays(s))?;
    d.set_item("tick", s.tick)?;
    Ok(d)
}

// ------------------------------------------------------------------ CommandFrame
static PY_CODEC: GILOnceCell<Py<PyAny>> = GILOnceCell::new();

/// Codec-keyed dict (`frame_to_arrays` output, `fixed` or not) or a Python
/// `CommandFrame` -> `CommandFrame`. Extra dict keys: `source` (str),
/// `reinit_heading` (bool), `delta_heading` (float).
pub fn frame_from_py(obj: &Bound<'_, PyAny>) -> PyResult<CommandFrame> {
    let py = obj.py();
    let (dict, pyframe) = match obj.downcast::<PyDict>() {
        Ok(d) => (d.clone(), false),
        Err(_) => {
            // Python CommandFrame dataclass -> its codec arrays
            let f = PY_CODEC
                .get_or_try_init(py, || -> PyResult<Py<PyAny>> {
                    Ok(py
                        .import("holodeploy.core.codec")?
                        .getattr("frame_to_arrays")?
                        .unbind())
                })?
                .bind(py);
            let kw = PyDict::new(py);
            kw.set_item("fixed", false)?;
            (f.call((obj,), Some(&kw))?.downcast_into::<PyDict>()?, true)
        }
    };
    let source: String = if pyframe {
        obj.getattr("source")?.extract()?
    } else {
        dict.get_item("source")?
            .map(|s| s.extract())
            .transpose()?
            .unwrap_or_else(|| "python".into())
    };
    let flat = py_to_flat(&dict)?;
    let mut f = codec::arrays_to_frame_checked(&flat, &source).map_err(to_pyerr)?;
    for reference_key in [
        hd_controllers::supermimic::REFERENCE_KEY,
        hd_core::heft_reference::KEY,
        "reference_stale",
    ] {
        let reference = if pyframe {
            obj.getattr("extras")?.downcast_into::<PyDict>()?.get_item(reference_key)?
        } else {
            dict.get_item(reference_key)?
        };
        if let Some(reference) = reference {
            f.extras.insert(reference_key.into(), vec_f64(&reference)?);
        }
    }
    if pyframe {
        let ev = obj.getattr("events")?;
        if let Ok(ev) = ev.downcast::<PyDict>() {
            if let Some(v) = ev.get_item("reinit_heading")? {
                f.events.reinit_heading = v.is_truthy()?;
            }
            if let Some(v) = ev.get_item("delta_heading")? {
                f.events.delta_heading = Some(v.extract()?);
            }
        }
    } else {
        if let Some(v) = dict.get_item("reinit_heading")? {
            f.events.reinit_heading = vec_f64(&v)?.first().is_some_and(|&x| x != 0.0);
        }
        if let Some(v) = dict.get_item("delta_heading")? {
            f.events.delta_heading = vec_f64(&v)?.first().copied();
        }
    }
    Ok(f)
}

pub fn frame_to_py<'py>(
    py: Python<'py>,
    f: &CommandFrame,
    fixed: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = flat_to_py(py, &codec::frame_to_arrays(f, fixed))?;
    d.set_item("source", &f.source)?;
    Ok(d)
}

// ------------------------------------------------------------------ JointCommand / info
/// `{q, dq, kp, kd, tau_ff: float64[N], stamp_ns: int}`.
pub fn command_to_py<'py>(py: Python<'py>, c: &JointCommand) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("q", f64_array(py, &c.q))?;
    d.set_item("dq", f64_array(py, &c.dq))?;
    d.set_item("kp", f64_array(py, &c.kp))?;
    d.set_item("kd", f64_array(py, &c.kd))?;
    d.set_item("tau_ff", f64_array(py, &c.tau_ff))?;
    d.set_item("stamp_ns", c.stamp_ns)?;
    Ok(d)
}

pub fn command_from_py(obj: &Bound<'_, PyAny>) -> PyResult<JointCommand> {
    let get = |k: &str| -> PyResult<Option<Vec<f64>>> {
        field(obj, k, None)?.map(|v| vec_f64(&v)).transpose()
    };
    let q = get("q")?.ok_or_else(|| PyKeyError::new_err("command lacks 'q'"))?;
    let n = q.len();
    let kp = get("kp")?.unwrap_or_else(|| vec![0.0; n]);
    let kd = get("kd")?.unwrap_or_else(|| vec![0.0; n]);
    if kp.len() != n || kd.len() != n {
        return Err(PyValueError::new_err("command q/kp/kd sizes differ"));
    }
    let mut c = JointCommand::new(q, kp, kd);
    if let Some(dq) = get("dq")? {
        c.dq = dq;
    }
    if let Some(t) = get("tau_ff")? {
        c.tau_ff = t;
    }
    c.stamp_ns = field(obj, "stamp_ns", None)?
        .map(|v| scalar_i64(&v))
        .transpose()?
        .unwrap_or(0);
    Ok(c)
}

pub fn info_to_py<'py>(py: Python<'py>, i: &ControllerInfo) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &i.name)?;
    d.set_item("kind", &i.kind)?;
    d.set_item("control_hz", i.control_hz)?;
    d.set_item("default_q", f64_array(py, &i.default_q))?;
    d.set_item("kp", f64_array(py, &i.kp))?;
    d.set_item("kd", f64_array(py, &i.kd))?;
    d.set_item("model_files", i.model_files.clone())?;
    d.set_item("model_sha256", i.model_sha256.clone())?;
    d.set_item("compatible_robots", i.compatible_robots.clone())?;
    let json =
        serde_json::to_string(&i.capabilities).map_err(|e| PyValueError::new_err(e.to_string()))?;
    d.set_item(
        "capabilities",
        py.import("json")?.call_method1("loads", (json,))?,
    )?;
    Ok(d)
}

pub fn telemetry_to_py<'py>(
    py: Python<'py>,
    t: &BTreeMap<String, Telemetry>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in t {
        match v {
            Telemetry::F64(x) => d.set_item(k, *x)?,
            Telemetry::I64(x) => d.set_item(k, *x)?,
            Telemetry::Vec(x) => d.set_item(k, f64_array(py, x))?,
            Telemetry::Str(s) => d.set_item(k, s)?,
        }
    }
    Ok(d)
}

pub fn vecs_to_py<'py>(
    py: Python<'py>,
    t: &BTreeMap<String, Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in t {
        d.set_item(k, f64_array(py, v))?;
    }
    Ok(d)
}

// ------------------------------------------------------------------ YAML / JSON
pub fn py_to_yaml(obj: &Bound<'_, PyAny>) -> PyResult<serde_yaml::Value> {
    use serde_yaml::Value as Y;
    if obj.is_none() {
        return Ok(Y::Null);
    }
    if obj.is_instance_of::<PyBool>() {
        return Ok(Y::Bool(obj.extract()?));
    }
    if obj.is_instance_of::<PyInt>() {
        return Ok(match obj.extract::<i64>() {
            Ok(i) => Y::Number(i.into()),
            Err(_) => Y::Number(obj.extract::<u64>()?.into()),
        });
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(Y::Number(obj.extract::<f64>()?.into()));
    }
    if let Ok(s) = obj.downcast::<PyString>() {
        return Ok(Y::String(s.to_str()?.to_string()));
    }
    if let Ok(d) = obj.downcast::<PyDict>() {
        let mut m = serde_yaml::Mapping::new();
        for (k, v) in d.iter() {
            m.insert(py_to_yaml(&k)?, py_to_yaml(&v)?);
        }
        return Ok(Y::Mapping(m));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        return Ok(Y::Sequence(
            obj.try_iter()?
                .map(|x| py_to_yaml(&x?))
                .collect::<PyResult<_>>()?,
        ));
    }
    // numpy arrays / scalars, pathlib.Path, ...
    if obj.hasattr("tolist")? {
        return py_to_yaml(&obj.call_method0("tolist")?);
    }
    if obj.hasattr("__fspath__")? {
        return Ok(Y::String(obj.call_method0("__fspath__")?.extract()?));
    }
    Err(PyTypeError::new_err(format!(
        "cannot convert {} to a config value",
        obj.get_type().name()?
    )))
}

pub fn yaml_to_py<'py>(py: Python<'py>, v: &serde_yaml::Value) -> PyResult<Bound<'py, PyAny>> {
    use serde_yaml::Value as Y;
    Ok(match v {
        Y::Null => py.None().into_bound(py),
        Y::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Y::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_pyobject(py)?.into_any()
            } else if let Some(u) = n.as_u64() {
                u.into_pyobject(py)?.into_any()
            } else {
                n.as_f64().unwrap_or(f64::NAN).into_pyobject(py)?.into_any()
            }
        }
        Y::String(s) => PyString::new(py, s).into_any(),
        Y::Sequence(s) => {
            let l = PyList::empty(py);
            for x in s {
                l.append(yaml_to_py(py, x)?)?;
            }
            l.into_any()
        }
        Y::Mapping(m) => {
            let d = PyDict::new(py);
            for (k, x) in m {
                d.set_item(yaml_to_py(py, k)?, yaml_to_py(py, x)?)?;
            }
            d.into_any()
        }
        Y::Tagged(t) => yaml_to_py(py, &t.value)?,
    })
}

pub fn json_to_py<'py>(py: Python<'py>, v: &serde_json::Value) -> PyResult<Bound<'py, PyAny>> {
    use serde_json::Value as J;
    Ok(match v {
        J::Null => py.None().into_bound(py),
        J::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        J::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_pyobject(py)?.into_any()
            } else if let Some(u) = n.as_u64() {
                u.into_pyobject(py)?.into_any()
            } else {
                n.as_f64().unwrap_or(f64::NAN).into_pyobject(py)?.into_any()
            }
        }
        J::String(s) => PyString::new(py, s).into_any(),
        J::Array(a) => {
            let l = PyList::empty(py);
            for x in a {
                l.append(json_to_py(py, x)?)?;
            }
            l.into_any()
        }
        J::Object(m) => {
            let d = PyDict::new(py);
            for (k, x) in m {
                d.set_item(k, json_to_py(py, x)?)?;
            }
            d.into_any()
        }
    })
}

// ------------------------------------------------------------------ msgpack
/// Python object -> msgpack value (numpy arrays become `__nd__` maps, numpy scalars
/// their Python value), like `core/codec.py` `packb`.
pub fn py_to_msg(obj: &Bound<'_, PyAny>) -> PyResult<MsgValue> {
    if obj.is_none() {
        return Ok(MsgValue::Nil);
    }
    if obj.is_instance_of::<PyBool>() {
        return Ok(MsgValue::Boolean(obj.extract()?));
    }
    if obj.is_instance_of::<PyInt>() {
        return Ok(match obj.extract::<i64>() {
            Ok(i) => MsgValue::from(i),
            Err(_) => MsgValue::from(obj.extract::<u64>()?),
        });
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(MsgValue::F64(obj.extract()?));
    }
    if let Ok(s) = obj.downcast::<PyString>() {
        return Ok(MsgValue::from(s.to_str()?));
    }
    if let Ok(b) = obj.downcast::<PyBytes>() {
        return Ok(MsgValue::Binary(b.as_bytes().to_vec()));
    }
    if let Ok(d) = obj.downcast::<PyDict>() {
        let mut m = Vec::with_capacity(d.len());
        for (k, v) in d.iter() {
            m.push((py_to_msg(&k)?, py_to_msg(&v)?));
        }
        return Ok(MsgValue::Map(m));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        return Ok(MsgValue::Array(
            obj.try_iter()?
                .map(|x| py_to_msg(&x?))
                .collect::<PyResult<_>>()?,
        ));
    }
    let np = numpy_mod(obj.py())?;
    if obj.is_instance(&np.getattr("ndarray")?)? {
        return Ok(codec::nd_to_msg(&py_to_nd(obj)?));
    }
    if obj.is_instance(&np.getattr("generic")?)? {
        return py_to_msg(&obj.call_method0("item")?);
    }
    Err(PyTypeError::new_err(format!(
        "can not serialize {} object",
        obj.get_type().name()?
    )))
}

/// msgpack value -> Python (`__nd__` maps become numpy arrays), like `core/codec.py` `unpackb`.
pub fn msg_to_py<'py>(py: Python<'py>, v: &MsgValue) -> PyResult<Bound<'py, PyAny>> {
    if let Some(r) = codec::msg_to_nd(v) {
        let a = r.map_err(|e| PyValueError::new_err(format!("{e}")))?;
        return nd_to_py(py, &a);
    }
    Ok(match v {
        MsgValue::Nil => py.None().into_bound(py),
        MsgValue::Boolean(b) => PyBool::new(py, *b).to_owned().into_any(),
        MsgValue::Integer(i) => match i.as_i64() {
            Some(x) => x.into_pyobject(py)?.into_any(),
            None => i.as_u64().unwrap_or(0).into_pyobject(py)?.into_any(),
        },
        MsgValue::F32(x) => (*x as f64).into_pyobject(py)?.into_any(),
        MsgValue::F64(x) => x.into_pyobject(py)?.into_any(),
        MsgValue::String(s) => match s.as_str() {
            Some(s) => PyString::new(py, s).into_any(),
            None => PyBytes::new(py, s.as_bytes()).into_any(),
        },
        MsgValue::Binary(b) => PyBytes::new(py, b).into_any(),
        MsgValue::Array(xs) => {
            let l = PyList::empty(py);
            for x in xs {
                l.append(msg_to_py(py, x)?)?;
            }
            l.into_any()
        }
        MsgValue::Map(m) => {
            let d = PyDict::new(py);
            for (k, x) in m {
                d.set_item(msg_to_py(py, k)?, msg_to_py(py, x)?)?;
            }
            d.into_any()
        }
        MsgValue::Ext(_, b) => PyBytes::new(py, b).into_any(),
    })
}
