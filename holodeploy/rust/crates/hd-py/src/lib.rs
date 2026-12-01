//! `holodeploy_rs`: Python bindings of the Rust holodeploy stack.
//!
//! * [`controller`]: `Controller`, `SonicController`, `create_controller` -- Rust
//!   controllers driven from Python with codec-keyed dicts of numpy arrays;
//! * [`system`]: `System` -- the Rust runtime built from a profile, optionally with a
//!   Python HAL ([`hal::PyHal`], e.g. `holodeploy.hal.mujoco_sim.MujocoSim`);
//! * [`source`]: `PySource` -- a command source fed from Python;
//! * utilities: `load_profile`, `packb` / `unpackb` (policy protocol msgpack),
//!   `frame_arrays` / `state_arrays` (codec normalisation through the Rust types).
//!
//! ONNX Runtime: `$ORT_DYLIB_PATH`, else the `onnxruntime` Python package's
//! `capi/libonnxruntime.so*` (located without importing it), else hd-infer's default.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

pub mod controller;
pub mod convert;
pub mod hal;
pub mod source;
pub mod system;

use convert::*;

/// Resolved profile as a dict (`defaults` composition, `a.b=value` overrides, env expansion).
#[pyfunction]
#[pyo3(signature = (path, overrides=None))]
fn load_profile<'py>(py: Python<'py>, path: &str, overrides: Option<Vec<String>>) -> PyResult<Bound<'py, PyAny>> {
    let cfg = hd_app::load_profile(path, &overrides.unwrap_or_default()).map_err(to_pyerr)?;
    yaml_to_py(py, &cfg)
}

/// msgpack with numpy arrays as `__nd__` maps (`core/codec.py` `packb`).
#[pyfunction]
fn packb<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    let v = py_to_msg(obj)?;
    Ok(PyBytes::new(py, &hd_io::codec::packb(&v)))
}

/// Inverse of [`packb`] (`core/codec.py` `unpackb`).
#[pyfunction]
fn unpackb<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    let v = hd_io::codec::unpackb(data).map_err(to_pyerr)?;
    msg_to_py(py, &v)
}

/// Frame (codec dict or Python `CommandFrame`) -> Rust `CommandFrame` -> codec dict
/// (`frame_to_arrays(f, fixed=fixed)` computed by the Rust codec).
#[pyfunction]
#[pyo3(signature = (frame, fixed=true))]
fn frame_arrays<'py>(py: Python<'py>, frame: &Bound<'py, PyAny>, fixed: bool) -> PyResult<Bound<'py, PyDict>> {
    frame_to_py(py, &frame_from_py(frame)?, fixed)
}

/// State (codec dict or Python `RobotState`) -> Rust `RobotState` -> codec dict.
#[pyfunction]
fn state_arrays<'py>(py: Python<'py>, state: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    state_to_py(py, &state_from_py(state)?)
}

/// Path of the ONNX Runtime library the Rust side loads (may not be loaded yet).
#[pyfunction]
fn ort_dylib_path() -> String {
    hd_infer::ort_dylib_path().display().to_string()
}

/// True if ONNX Runtime can be loaded.
#[pyfunction]
fn ort_available(py: Python<'_>) -> bool {
    py.allow_threads(hd_infer::runtime_available)
}

/// Point `ORT_DYLIB_PATH` at the onnxruntime wheel's library unless set.
fn setup_ort(py: Python<'_>) {
    if std::env::var_os("ORT_DYLIB_PATH").is_some_and(|p| !p.is_empty()) {
        return;
    }
    let found = (|| -> PyResult<Option<String>> {
        let spec = py.import("importlib.util")?.call_method1("find_spec", ("onnxruntime",))?;
        if spec.is_none() {
            return Ok(None);
        }
        let locs = spec.getattr("submodule_search_locations")?;
        for loc in locs.try_iter()? {
            let dir = std::path::PathBuf::from(loc?.extract::<String>()?).join("capi");
            let Ok(rd) = std::fs::read_dir(&dir) else { continue };
            let mut libs: Vec<_> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("libonnxruntime.so"))
                })
                .collect();
            libs.sort();
            if let Some(p) = libs.pop() {
                return Ok(Some(p.display().to_string()));
            }
        }
        Ok(None)
    })();
    if let Ok(Some(p)) = found {
        // single-threaded here: module import holds the GIL, the Rust side has not
        // started any thread that reads the environment yet
        std::env::set_var("ORT_DYLIB_PATH", p);
    }
}

#[pymodule]
fn holodeploy_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    setup_ort(m.py());
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // build.rs: sha256 of the local crate sources this extension was built from
    m.add("SOURCE_FINGERPRINT", env!("HD_PY_SOURCE_FINGERPRINT"))?;
    m.add("SOURCE_DIRS", env!("HD_PY_SOURCE_DIRS"))?;
    m.add_class::<controller::PyController>()?;
    m.add_class::<system::PySystem>()?;
    m.add_class::<source::PySource>()?;
    m.add_function(wrap_pyfunction!(controller::create_controller, m)?)?;
    m.add_function(wrap_pyfunction!(load_profile, m)?)?;
    m.add_function(wrap_pyfunction!(packb, m)?)?;
    m.add_function(wrap_pyfunction!(unpackb, m)?)?;
    m.add_function(wrap_pyfunction!(frame_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(state_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(ort_dylib_path, m)?)?;
    m.add_function(wrap_pyfunction!(ort_available, m)?)?;
    Ok(())
}
