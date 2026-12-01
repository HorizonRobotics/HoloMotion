//! Standalone controllers (`Controller`, `SonicController`, `create_controller`).

use hd_core::{Controller, RobotSpec};
use parking_lot::Mutex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use crate::convert::*;

/// Robot argument: YAML path (relative to `configs/` or absolute) or dict.
pub fn robot_from_py(obj: &Bound<'_, PyAny>) -> PyResult<RobotSpec> {
    if let Ok(s) = obj.downcast::<PyString>() {
        return RobotSpec::load(s.to_str()?).map_err(to_pyerr);
    }
    if obj.hasattr("__fspath__")? {
        let p: String = obj.call_method0("__fspath__")?.extract()?;
        return RobotSpec::load(&p).map_err(to_pyerr);
    }
    RobotSpec::from_value(&py_to_yaml(obj)?).map_err(to_pyerr)
}

/// Config argument: dict, or YAML path (composed like a profile).
pub fn cfg_from_py(obj: &Bound<'_, PyAny>) -> PyResult<serde_yaml::Value> {
    if let Ok(s) = obj.downcast::<PyString>() {
        return hd_core::config::load_profile(s.to_str()?, &[]).map_err(to_pyerr);
    }
    Ok(hd_core::config::expand_env(&py_to_yaml(obj)?))
}

/// A Rust controller driven from Python. States and frames are dicts with the
/// codec key names (or the Python `RobotState` / `CommandFrame` dataclasses).
/// Calls release the GIL while the controller runs.
#[pyclass(name = "Controller", module = "holodeploy_rs", subclass)]
pub struct PyController {
    inner: Mutex<Box<dyn Controller>>,
    robot: RobotSpec,
}

impl PyController {
    pub fn build(
        robot: &Bound<'_, PyAny>,
        cfg: &Bound<'_, PyAny>,
        force_kind: Option<&str>,
    ) -> PyResult<Self> {
        let robot = robot_from_py(robot)?;
        let mut cfg = cfg_from_py(cfg)?;
        if let Some(k) = force_kind {
            match cfg.get("kind").and_then(|v| v.as_str()) {
                None => {
                    if let Some(m) = cfg.as_mapping_mut() {
                        m.insert("kind".into(), k.into());
                    }
                }
                Some(x) if x != k => {
                    return Err(PyValueError::new_err(format!(
                        "{k} controller: config has kind '{x}'"
                    )))
                }
                _ => {}
            }
        }
        let c = hd_controllers::create_controller(&robot, &cfg).map_err(to_pyerr)?;
        Ok(Self {
            inner: Mutex::new(c),
            robot,
        })
    }
}

#[pymethods]
impl PyController {
    #[new]
    fn py_new(robot: &Bound<'_, PyAny>, cfg: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::build(robot, cfg, None)
    }

    /// Load weights / warm up.
    fn load(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.lock().load())
            .map_err(to_pyerr)
    }

    /// Controller takes over the robot at `state`.
    fn reset(&self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        let st = state_from_py(state)?;
        py.allow_threads(|| self.inner.lock().reset(&st))
            .map_err(to_pyerr)
    }

    /// Prepare the controller's stand/walk sub-mode using the normal readiness gate.
    fn stand_ready(&self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        let state = state_from_py(state)?;
        py.allow_threads(|| self.inner.lock().stand_ready(&state))
            .map_err(PyValueError::new_err)
    }

    fn set_stand(&self, py: Python<'_>, enabled: bool) {
        py.allow_threads(|| self.inner.lock().set_stand(enabled));
    }

    fn activation_ready(&self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        let state = state_from_py(state)?;
        py.allow_threads(|| self.inner.lock().activation_ready(&state))
            .map_err(PyValueError::new_err)
    }

    /// One tick -> `{q, dq, kp, kd, tau_ff (float64[N]), stamp_ns}`.
    #[pyo3(signature = (state, frame=None))]
    fn step<'py>(
        &self,
        py: Python<'py>,
        state: &Bound<'py, PyAny>,
        frame: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let st = state_from_py(state)?;
        let mut fr = match frame {
            Some(f) if !f.is_none() => frame_from_py(f)?,
            _ => hd_core::CommandFrame::default(),
        };
        let cmd = py
            .allow_threads(|| -> anyhow::Result<_> {
                let mut controller = self.inner.lock();
                if let Some(action) = fr.action.clone() {
                    controller.info().capabilities.validate(&action.spec)?;
                    // Standalone controller calls use the supplied state's clock.
                    fr.stamp_ns = st.stamp_ns;
                    action.apply_to_legacy(&mut fr, st.stamp_ns)?;
                }
                controller.observe_command(&fr);
                controller.step(&st, &fr)
            })
            .map_err(to_pyerr)?;
        command_to_py(py, &cmd)
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        info_to_py(py, &self.inner.lock().info())
    }

    fn telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        telemetry_to_py(py, &self.inner.lock().telemetry())
    }

    fn feedback<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        vecs_to_py(py, &self.inner.lock().feedback())
    }

    fn close(&self, py: Python<'_>) {
        py.allow_threads(|| self.inner.lock().close())
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.lock().info().name
    }

    #[getter]
    fn kind(&self) -> String {
        self.inner.lock().info().kind
    }

    #[getter]
    fn num_joints(&self) -> usize {
        self.robot.num_joints()
    }

    #[getter]
    fn joint_names(&self) -> Vec<String> {
        self.robot.joint_names.clone()
    }

    fn __repr__(&self) -> String {
        let i = self.inner.lock().info();
        format!(
            "<holodeploy_rs.Controller {} ({}) robot={}>",
            i.name, i.kind, self.robot.name
        )
    }
}

/// `create_controller(robot, cfg)` (dispatch on `cfg["kind"]`: onnx_tracker | hold | holomotion_motion).
#[pyfunction]
pub fn create_controller(
    robot: &Bound<'_, PyAny>,
    cfg: &Bound<'_, PyAny>,
) -> PyResult<PyController> {
    PyController::build(robot, cfg, None)
}
