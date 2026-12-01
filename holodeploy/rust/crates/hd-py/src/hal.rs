//! `PyHal`: a Python object implementing the HAL protocol wrapped as a Rust
//! [`RobotInterface`]. The GIL is acquired only inside the HAL calls.
//!
//! Protocol: `start() stop() read_state() -> dict | RobotState | None
//! write_command(cmd) step(dt) notify_mode(str)`, attribute `lockstep`, optional
//! `stats() -> dict[str, float]`.
//!
//! Two command conventions:
//! * `native` -- the object is a `holodeploy.hal.base.RobotInterface` (e.g.
//!   `MujocoSim`): `write_command` receives a `holodeploy.core.types.JointCommand`;
//! * `dict` -- anything else: `write_command` receives
//!   `{q, dq, kp, kd, tau_ff: float64[N], stamp_ns}`.
//!
//! `read_state` may return a codec-keyed dict or a Python `RobotState`.
//! A Python exception inside a HAL call (or a pending KeyboardInterrupt, checked
//! after `read_state` when running on the main thread) is stored and stops the
//! loop; `System.run/join/tick` re-raise it.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Result};
use hd_core::{JointCommand, RobotInterface, RobotState, RuntimeHandle};
use hd_runtime::LoopHandle;
use parking_lot::Mutex;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use numpy::PyArray1;

use crate::convert::{command_to_py, state_from_py};

/// Per-method call statistics (inclusive time, Python side included).
#[derive(Default, Debug)]
pub struct CallStat {
    pub calls: AtomicU64,
    pub total_ns: AtomicU64,
    /// time spent inside the Python method itself
    pub py_ns: AtomicU64,
}

impl CallStat {
    fn add(&self, total: u64, py: u64) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.total_ns.fetch_add(total, Ordering::Relaxed);
        self.py_ns.fetch_add(py, Ordering::Relaxed);
    }
    fn reset(&self) {
        self.calls.store(0, Ordering::Relaxed);
        self.total_ns.store(0, Ordering::Relaxed);
        self.py_ns.store(0, Ordering::Relaxed);
    }
}

/// State shared between a [`PyHal`] and the `System` that owns its loop.
#[derive(Default)]
pub struct HalShared {
    pub error: Mutex<Option<PyErr>>,
    pub handle: Mutex<Option<LoopHandle>>,
    pub read: CallStat,
    pub write: CallStat,
    pub step: CallStat,
}

impl HalShared {
    fn fail(&self, e: PyErr) {
        let mut slot = self.error.lock();
        if slot.is_none() {
            *slot = Some(e);
        }
        drop(slot);
        if let Some(h) = self.handle.lock().as_ref() {
            h.request_stop();
        }
    }

    pub fn take_error(&self) -> Option<PyErr> {
        self.error.lock().take()
    }

    pub fn stats_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, s) in [("read_state", &self.read), ("write_command", &self.write), ("step", &self.step)] {
            let n = s.calls.load(Ordering::Relaxed);
            let tot = s.total_ns.load(Ordering::Relaxed) as f64;
            let pyt = s.py_ns.load(Ordering::Relaxed) as f64;
            let e = PyDict::new(py);
            e.set_item("calls", n)?;
            let div = n.max(1) as f64 * 1e3;
            e.set_item("mean_us", tot / div)?;
            e.set_item("python_us", pyt / div)?;
            e.set_item("bridge_us", (tot - pyt) / div)?;
            d.set_item(name, e)?;
        }
        Ok(d)
    }

    pub fn reset_stats(&self) {
        self.read.reset();
        self.write.reset();
        self.step.reset();
    }
}

pub struct PyHal {
    obj: Py<PyAny>,
    lockstep: bool,
    /// `JointCommand` class for native HALs, None for the dict protocol
    joint_command: Option<Py<PyAny>>,
    has_step: bool,
    has_notify: bool,
    has_stats: bool,
    pub shared: Arc<HalShared>,
}

fn ns(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

impl PyHal {
    pub fn new(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = obj.py();
        let lockstep = match obj.getattr("lockstep") {
            Ok(v) => v.is_truthy()?,
            Err(_) => false,
        };
        let proto: Option<String> = obj.getattr("hd_protocol").ok().and_then(|v| v.extract().ok());
        let native = match proto.as_deref() {
            Some("dict") => false,
            Some("native") => true,
            _ => match py.import("holodeploy.hal.base") {
                Ok(m) => obj.is_instance(&m.getattr("RobotInterface")?)?,
                Err(_) => false,
            },
        };
        let joint_command = if native {
            Some(py.import("holodeploy.core.types")?.getattr("JointCommand")?.unbind())
        } else {
            None
        };
        Ok(Self {
            obj: obj.clone().unbind(),
            lockstep,
            joint_command,
            has_step: obj.hasattr("step")?,
            has_notify: obj.hasattr("notify_mode")?,
            has_stats: obj.hasattr("stats")? && obj.getattr("stats")?.is_callable(),
            shared: Arc::new(HalShared::default()),
        })
    }

    pub fn object(&self) -> &Py<PyAny> {
        &self.obj
    }

    fn command_arg<'py>(&self, py: Python<'py>, c: &JointCommand) -> PyResult<Bound<'py, PyAny>> {
        match &self.joint_command {
            None => Ok(command_to_py(py, c)?.into_any()),
            Some(cls) => {
                // float32 like the Python dataclass (its __post_init__ then only reshapes)
                let f32a = |v: &[f64]| PyArray1::<f32>::from_iter(py, v.iter().map(|&x| x as f32));
                let kw = PyDict::new(py);
                kw.set_item("q", f32a(&c.q))?;
                kw.set_item("kp", f32a(&c.kp))?;
                kw.set_item("kd", f32a(&c.kd))?;
                kw.set_item("dq", f32a(&c.dq))?;
                kw.set_item("tau_ff", f32a(&c.tau_ff))?;
                kw.set_item("stamp_ns", c.stamp_ns)?;
                cls.bind(py).call((), Some(&kw))
            }
        }
    }
}

impl RobotInterface for PyHal {
    fn feedback_origin(&self) -> hd_core::FeedbackOrigin {
        if self.lockstep { hd_core::FeedbackOrigin::Simulation } else { hd_core::FeedbackOrigin::Unknown }
    }
    fn start(&mut self) -> Result<()> {
        Python::with_gil(|py| self.obj.bind(py).call_method0("start").map(|_| ()))
            .map_err(|e| anyhow!("python hal start(): {e}"))
    }

    fn stop(&mut self) -> Result<()> {
        Python::with_gil(|py| self.obj.bind(py).call_method0("stop").map(|_| ()))
            .map_err(|e| anyhow!("python hal stop(): {e}"))
    }

    fn read_state(&mut self) -> Option<RobotState> {
        let t0 = Instant::now();
        let mut py_ns = 0;
        let r = Python::with_gil(|py| {
            let t1 = Instant::now();
            let v = self.obj.bind(py).call_method0("read_state");
            py_ns = ns(t1);
            let r = v.and_then(|v| if v.is_none() { Ok(None) } else { state_from_py(&v).map(Some) });
            // KeyboardInterrupt while the loop runs on the main thread
            r.and_then(|s| py.check_signals().map(|_| s))
        });
        self.shared.read.add(ns(t0), py_ns);
        match r {
            Ok(s) => s,
            Err(e) => {
                self.shared.fail(e);
                None
            }
        }
    }

    fn write_command(&mut self, cmd: &JointCommand) {
        let t0 = Instant::now();
        let mut py_ns = 0;
        let r = Python::with_gil(|py| {
            let arg = self.command_arg(py, cmd)?;
            let t1 = Instant::now();
            let r = self.obj.bind(py).call_method1("write_command", (arg,)).map(|_| ());
            py_ns = ns(t1);
            r
        });
        self.shared.write.add(ns(t0), py_ns);
        if let Err(e) = r {
            self.shared.fail(e);
        }
    }

    fn lockstep(&self) -> bool {
        self.lockstep
    }

    fn step(&mut self, dt: f64) {
        if !self.has_step {
            return;
        }
        let t0 = Instant::now();
        let mut py_ns = 0;
        let r = Python::with_gil(|py| {
            let t1 = Instant::now();
            let r = self.obj.bind(py).call_method1("step", (dt,)).map(|_| ());
            py_ns = ns(t1);
            r
        });
        self.shared.step.add(ns(t0), py_ns);
        if let Err(e) = r {
            self.shared.fail(e);
        }
    }

    fn notify_mode(&mut self, mode: &str) {
        if !self.has_notify {
            return;
        }
        if let Err(e) = Python::with_gil(|py| self.obj.bind(py).call_method1("notify_mode", (mode,)).map(|_| ())) {
            self.shared.fail(e);
        }
    }

    fn stats(&self) -> BTreeMap<String, f64> {
        if !self.has_stats {
            return BTreeMap::new();
        }
        Python::with_gil(|py| {
            self.obj
                .bind(py)
                .call_method0("stats")
                .and_then(|d| d.extract::<BTreeMap<String, f64>>())
                .unwrap_or_default()
        })
    }
}
