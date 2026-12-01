//! `PySource`: a command source fed from Python. Frames are converted to Rust
//! `CommandFrame`s when pushed (by the pushing thread, under the GIL); the control
//! loop only reads a mutex-protected queue and never calls into Python.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hd_core::{CommandFrame, CommandSource, RobotState, SourceOutput, SourceRole};
use parking_lot::Mutex;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::{frame_from_py, frame_to_py, state_to_py, vecs_to_py};

#[derive(Default)]
struct Shared {
    frame: Option<CommandFrame>,
    /// frames queued with `queue=True`, consumed one per tick
    queue: VecDeque<CommandFrame>,
    events: Vec<String>,
    active: bool,
    engaged: bool,
    info: BTreeMap<String, String>,
    fsm: String,
    feedback: BTreeMap<String, Vec<f64>>,
    last_state: Option<RobotState>,
    polls: u64,
    reset_requests: u64,
}

/// Python-fed command source. Register it with
/// `System.from_profile(..., extra_sources=[src])` (a source can be attached once).
#[pyclass(name = "PySource", module = "holodeploy_rs")]
pub struct PySource {
    name: String,
    role: SourceRole,
    shared: Arc<Mutex<Shared>>,
    attached: AtomicBool,
}

impl PySource {
    /// The Rust `CommandSource` half (fails if already attached to a system).
    pub fn attach(&self) -> PyResult<Box<dyn CommandSource>> {
        if self.attached.swap(true, Ordering::AcqRel) {
            return Err(PyRuntimeError::new_err(format!("PySource '{}' is already attached", self.name)));
        }
        Ok(Box::new(RustSide { name: self.name.clone(), role: self.role, shared: self.shared.clone() }))
    }
}

#[pymethods]
impl PySource {
    /// `role`: human | policy. `active`: initial active flag (operator streaming).
    #[new]
    #[pyo3(signature = (name="python", role="human", active=true))]
    fn new(name: &str, role: &str, active: bool) -> PyResult<Self> {
        let role = match role {
            "human" => SourceRole::Human,
            "policy" => SourceRole::Policy,
            other => return Err(PyValueError::new_err(format!("role must be human|policy, got {other}"))),
        };
        let shared = Shared { active, fsm: "PASSIVE".into(), ..Default::default() };
        Ok(Self { name: name.into(), role, shared: Arc::new(Mutex::new(shared)), attached: AtomicBool::new(false) })
    }

    /// Latest frame (codec-keyed dict or Python `CommandFrame`). It is re-delivered
    /// every tick until replaced (`queue=False`), or delivered exactly once in
    /// order (`queue=True`, then the last queued frame stays latched).
    #[pyo3(signature = (frame, queue=false))]
    fn push_frame(&self, frame: &Bound<'_, PyAny>, queue: bool) -> PyResult<()> {
        let mut f = frame_from_py(frame)?;
        if f.source == "python" {
            f.source = self.name.clone();
        }
        let mut s = self.shared.lock();
        if queue {
            s.queue.push_back(f);
        } else {
            s.queue.clear();
            s.frame = Some(f);
        }
        Ok(())
    }

    /// Queue an operator / FSM / episode event (delivered on the next tick).
    fn push_event(&self, name: &str) {
        self.shared.lock().events.push(name.to_string());
    }

    fn set_active(&self, active: bool) {
        self.shared.lock().active = active;
    }

    /// Operator explicitly engaged (DAgger takeover trigger).
    fn set_engaged(&self, engaged: bool) {
        self.shared.lock().engaged = engaged;
    }

    /// Drop the latched frame (the source then produces no frame).
    fn clear(&self) {
        let mut s = self.shared.lock();
        s.frame = None;
        s.queue.clear();
    }

    fn set_info(&self, key: &str, value: &str) {
        self.shared.lock().info.insert(key.into(), value.into());
    }

    #[getter]
    fn name(&self) -> String {
        self.name.clone()
    }

    #[getter]
    fn role(&self) -> &'static str {
        match self.role {
            SourceRole::Human => "human",
            SourceRole::Policy => "policy",
        }
    }

    #[getter]
    fn active(&self) -> bool {
        self.shared.lock().active
    }

    /// FSM mode last notified by the loop.
    #[getter]
    fn fsm(&self) -> String {
        self.shared.lock().fsm.clone()
    }

    /// Number of loop polls so far.
    #[getter]
    fn polls(&self) -> u64 {
        self.shared.lock().polls
    }

    #[getter]
    fn reset_requests(&self) -> u64 {
        self.shared.lock().reset_requests
    }

    #[getter]
    fn pending(&self) -> usize {
        self.shared.lock().queue.len()
    }

    /// Controller feedback forwarded by the loop (e.g. `body_q_measured`).
    fn feedback<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let fb = self.shared.lock().feedback.clone();
        vecs_to_py(py, &fb)
    }

    /// Robot state seen at the last poll (codec dict) or None.
    fn last_state<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let st = self.shared.lock().last_state.clone();
        st.map(|s| state_to_py(py, &s)).transpose()
    }

    /// Latched frame as a codec dict (or None).
    #[pyo3(signature = (fixed=false))]
    fn current_frame<'py>(&self, py: Python<'py>, fixed: bool) -> PyResult<Option<Bound<'py, PyDict>>> {
        let f = self.shared.lock().frame.clone();
        f.map(|f| frame_to_py(py, &f, fixed)).transpose()
    }

    fn __repr__(&self) -> String {
        format!("<holodeploy_rs.PySource {} ({})>", self.name, self.role())
    }
}

struct RustSide {
    name: String,
    role: SourceRole,
    shared: Arc<Mutex<Shared>>,
}

impl CommandSource for RustSide {
    fn name(&self) -> &str {
        &self.name
    }

    fn role(&self) -> SourceRole {
        self.role
    }

    fn poll(&mut self, state: Option<&RobotState>, _now_ns: i64) -> SourceOutput {
        let mut s = self.shared.lock();
        s.polls += 1;
        if let Some(st) = state {
            match s.last_state.as_mut() {
                Some(dst) => dst.clone_from(st),
                None => s.last_state = Some(st.clone()),
            }
        }
        if let Some(f) = s.queue.pop_front() {
            s.frame = Some(f);
        }
        SourceOutput {
            frame: s.frame.clone(),
            events: std::mem::take(&mut s.events),
            active: s.active && s.frame.is_some(),
            engaged: s.engaged,
            info: s.info.clone(),
            ..Default::default()
        }
    }

    fn publish_feedback(&mut self, feedback: &BTreeMap<String, Vec<f64>>) {
        self.shared.lock().feedback.clone_from(feedback);
    }

    fn notify_fsm(&mut self, mode: &str) {
        self.shared.lock().fsm = mode.to_string();
    }

    fn request_reset(&mut self) {
        self.shared.lock().reset_requests += 1;
    }
}
