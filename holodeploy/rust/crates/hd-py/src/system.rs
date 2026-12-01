//! `System`: the Rust runtime (control loop, FSM, safety, arbiter, recorder,
//! episode server) built from a profile, optionally with a Python HAL.
//!
//! Threading:
//! * lockstep Python HALs (`hal.lockstep` true, no `runtime.pace_lockstep`): `run()`
//!   runs the loop on the calling thread with the GIL released; `PyHal` re-acquires it
//!   for each HAL call. Ctrl-C is honoured through the `read_state` signal check.
//! * everything else (real-time HALs, Rust HALs): `run()` = `spawn()` + `join()`; the
//!   loop runs on the `hd-control` thread while the caller waits with the GIL released
//!   (signals checked every 20 ms).
//! * `tick()`: manual stepping on the calling thread (GIL released during the tick).
//!
//! The internal mutex is never held while the loop runs, so status / post_event
//! from other Python threads never deadlock with a PyHal waiting for the GIL.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hd_app::{BuildOptions, RunSummary};
use hd_core::config::ValueExt;
use hd_core::{CommandSource, ControllerInfo, RobotInterface, RuntimeHandle};
use hd_io::EpisodeServer;
use hd_runtime::{ControlLoop, LatencySummary, LoopHandle, RunningLoop};
use parking_lot::Mutex;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::convert::*;
use crate::hal::{HalShared, PyHal};
use crate::source::PySource;

enum Slot {
    /// built, not started
    Built(Option<ControlLoop>, Option<EpisodeServer>),
    /// started by `tick()`
    Manual(ControlLoop, Option<EpisodeServer>),
    /// loop running on a Rust thread
    Running(RunningLoop, Option<EpisodeServer>),
    /// temporarily taken by a method running the loop on the calling thread
    Busy,
    Done(Option<ControlLoop>),
}

#[pyclass(name = "System", module = "holodeploy_rs")]
pub struct PySystem {
    slot: Mutex<Slot>,
    handle: LoopHandle,
    cfg: serde_yaml::Value,
    info: ControllerInfo,
    describe: String,
    source_names: Vec<String>,
    episode_root: Option<String>,
    server_port: Option<u16>,
    lockstep: bool,
    pace_lockstep: bool,
    hal_obj: Option<Py<PyAny>>,
    hal_shared: Option<Arc<HalShared>>,
    summary: Mutex<Option<RunSummary>>,
}

fn latency_py<'py>(py: Python<'py>, s: &LatencySummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("count", s.count)?;
    d.set_item("mean_us", s.mean_us)?;
    d.set_item("p50_us", s.p50_us)?;
    d.set_item("p99_us", s.p99_us)?;
    d.set_item("p999_us", s.p999_us)?;
    d.set_item("max_us", s.max_us)?;
    d.set_item("min_us", s.min_us)?;
    Ok(d)
}

fn summary_py<'py>(py: Python<'py>, s: &RunSummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("ticks", s.ticks)?;
    d.set_item("overruns", s.overruns)?;
    d.set_item("max_step_ms", s.max_step_ms)?;
    d.set_item("mean_step_ms", s.mean_step_ms)?;
    d.set_item("last_fault", s.last_fault.clone())?;
    d.set_item("transitions", s.transitions.clone())?;
    d.set_item("step", latency_py(py, &s.step)?)?;
    d.set_item("wake", latency_py(py, &s.wake)?)?;
    d.set_item("rt_priority", s.rt.priority)?;
    d.set_item("rt_warnings", s.rt.warnings.clone())?;
    d.set_item("status", json_to_py(py, &s.status.to_json())?)?;
    d.set_item("error", s.error.clone())?;
    d.set_item("status_line", s.status_line())?;
    Ok(d)
}

fn busy() -> PyErr {
    PyRuntimeError::new_err("System is busy (the loop is running on another call)")
}

impl PySystem {
    fn build(
        py: Python<'_>,
        cfg: serde_yaml::Value,
        hal: Option<&Bound<'_, PyAny>>,
        extra_sources: Option<&Bound<'_, PyAny>>,
        load_models: bool,
    ) -> PyResult<Self> {
        let mut hal_obj = None;
        let mut hal_shared = None;
        let mut hal_box: Option<Box<dyn RobotInterface>> = None;
        let mut py_lockstep = None;
        if let Some(h) = hal.filter(|h| !h.is_none()) {
            let ph = PyHal::new(h)?;
            py_lockstep = Some(ph.lockstep());
            hal_shared = Some(ph.shared.clone());
            hal_obj = Some(h.clone().unbind());
            hal_box = Some(Box::new(ph));
        }
        let mut sources: Vec<Box<dyn CommandSource>> = Vec::new();
        if let Some(list) = extra_sources.filter(|s| !s.is_none()) {
            for s in list.try_iter()? {
                let s = s?;
                let src = s.downcast::<PySource>()?;
                sources.push(src.borrow().attach()?);
            }
        }
        let opts = BuildOptions {
            hal: hal_box,
            load_models,
            extra_sources: sources,
            ..Default::default()
        };
        let cfg2 = cfg.clone();
        let mut sys = py
            .allow_threads(move || hd_app::build_system(&cfg2, opts))
            .map_err(to_pyerr)?;
        let handle = sys.handle();
        if let Some(s) = &hal_shared {
            *s.handle.lock() = Some(handle.clone());
        }
        let lockstep = py_lockstep.unwrap_or_else(|| {
            hd_app::hal_kind(&cfg) == "null"
                && cfg
                    .at("hal.lockstep")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
        });
        let pace_lockstep = cfg
            .at("runtime.pace_lockstep")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let describe = sys.describe();
        let server_port = sys.server_port();
        let lp = sys.control_loop.take();
        let server = sys.server.take();
        Ok(Self {
            slot: Mutex::new(Slot::Built(lp, server)),
            handle,
            cfg,
            info: sys.controller_info.clone(),
            describe,
            source_names: sys.source_names.clone(),
            episode_root: sys.episode_root.as_ref().map(|p| p.display().to_string()),
            server_port,
            lockstep,
            pace_lockstep,
            hal_obj,
            hal_shared,
            summary: Mutex::new(None),
        })
    }

    fn take_loop(&self) -> PyResult<(ControlLoop, Option<EpisodeServer>, bool)> {
        let mut slot = self.slot.lock();
        match std::mem::replace(&mut *slot, Slot::Busy) {
            Slot::Built(Some(lp), srv) => Ok((lp, srv, false)),
            Slot::Manual(lp, srv) => Ok((lp, srv, true)),
            other => {
                let msg = match &other {
                    Slot::Running(..) => "System is already running",
                    Slot::Busy => "System is busy (the loop is running on another call)",
                    _ => "System has finished (build a new one)",
                };
                *slot = other;
                Err(PyRuntimeError::new_err(msg))
            }
        }
    }

    fn hal_error(&self) -> PyResult<()> {
        match self.hal_shared.as_ref().and_then(|s| s.take_error()) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn finish<'py>(
        &self,
        py: Python<'py>,
        lp: ControlLoop,
        error: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let s = RunSummary::from_loop(&lp, error);
        *self.slot.lock() = Slot::Done(Some(lp));
        let d = summary_py(py, &s)?;
        *self.summary.lock() = Some(s);
        Ok(d)
    }

    /// Wait for a spawned loop. `timeout` None = until it ends. Returns None on timeout.
    fn join_inner<'py>(
        &self,
        py: Python<'py>,
        timeout: Option<f64>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let (running, mut server) = {
            let mut slot = self.slot.lock();
            match std::mem::replace(&mut *slot, Slot::Busy) {
                Slot::Running(r, s) => (r, s),
                other => {
                    let done = matches!(other, Slot::Done(_));
                    *slot = other;
                    if done {
                        let s = self.summary.lock();
                        return s.as_ref().map(|s| summary_py(py, s)).transpose();
                    }
                    return Err(PyRuntimeError::new_err(
                        "System is not running (call spawn() first)",
                    ));
                }
            }
        };
        let t0 = Instant::now();
        let mut interrupt: Option<PyErr> = None;
        while !running.is_finished() {
            if timeout.is_some_and(|t| t0.elapsed().as_secs_f64() >= t) && interrupt.is_none() {
                *self.slot.lock() = Slot::Running(running, server);
                return Ok(None);
            }
            py.allow_threads(|| {
                let end = Instant::now() + Duration::from_millis(20);
                while !running.is_finished() && Instant::now() < end {
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            if let Err(e) = py.check_signals() {
                self.handle.request_stop();
                interrupt.get_or_insert(e);
            }
        }
        let joined = py.allow_threads(|| running.join());
        if let Some(s) = server.as_mut() {
            s.stop();
        }
        let (lp, res) = match joined {
            Ok(x) => x,
            Err(e) => {
                *self.slot.lock() = Slot::Done(None);
                return Err(to_pyerr(e));
            }
        };
        let d = self.finish(py, lp, res.err().map(|e| format!("{e:#}")))?;
        if let Some(e) = interrupt {
            return Err(e);
        }
        self.hal_error()?;
        Ok(Some(d))
    }

    fn spawn_inner(&self, py: Python<'_>, duration_s: Option<f64>) -> PyResult<()> {
        let (lp, mut server, _) = self.take_loop()?;
        if let Some(s) = server.as_mut() {
            if let Err(e) = s.start() {
                *self.slot.lock() = Slot::Built(Some(lp), server);
                return Err(to_pyerr(e));
            }
        }
        match py.allow_threads(|| lp.spawn(duration_s)) {
            Ok(r) => {
                *self.slot.lock() = Slot::Running(r, server);
                Ok(())
            }
            Err(e) => {
                *self.slot.lock() = Slot::Done(None);
                Err(to_pyerr(e))
            }
        }
    }

    fn with_loop<R>(&self, f: impl FnOnce(&ControlLoop) -> R) -> Option<R> {
        match &*self.slot.lock() {
            Slot::Built(Some(lp), _) | Slot::Manual(lp, _) | Slot::Done(Some(lp)) => Some(f(lp)),
            _ => None,
        }
    }
}

#[pymethods]
impl PySystem {
    /// Build from a profile. `hal`: Python HAL object (e.g. `MujocoSim`), else the
    /// profile's Rust HAL (`null`, `unitree_hg`). `extra_sources`: `PySource`s.
    #[staticmethod]
    #[pyo3(signature = (path, overrides=None, hal=None, extra_sources=None, load_models=true))]
    fn from_profile(
        py: Python<'_>,
        path: &str,
        overrides: Option<Vec<String>>,
        hal: Option<&Bound<'_, PyAny>>,
        extra_sources: Option<&Bound<'_, PyAny>>,
        load_models: bool,
    ) -> PyResult<Self> {
        let cfg = hd_app::load_profile(path, &overrides.unwrap_or_default()).map_err(to_pyerr)?;
        Self::build(py, cfg, hal, extra_sources, load_models)
    }

    /// Build from an already resolved profile dict (e.g. Python `load_profile`).
    #[staticmethod]
    #[pyo3(signature = (cfg, hal=None, extra_sources=None, load_models=true))]
    fn from_config(
        py: Python<'_>,
        cfg: &Bound<'_, PyAny>,
        hal: Option<&Bound<'_, PyAny>>,
        extra_sources: Option<&Bound<'_, PyAny>>,
        load_models: bool,
    ) -> PyResult<Self> {
        let cfg = hd_core::config::expand_env(&py_to_yaml(cfg)?);
        Self::build(py, cfg, hal, extra_sources, load_models)
    }

    /// Run until `duration_s` (lockstep: simulated seconds), a stop, or an error.
    /// Returns the run summary dict.
    #[pyo3(signature = (duration_s=None))]
    fn run<'py>(&self, py: Python<'py>, duration_s: Option<f64>) -> PyResult<Bound<'py, PyDict>> {
        // calling thread only for a lockstep Python HAL (one GIL owner, no hand-offs);
        // Rust HALs and real-time HALs run on the hd-control thread
        if self.hal_obj.is_none() || !self.lockstep || self.pace_lockstep {
            self.spawn_inner(py, duration_s)?;
            return self.join_inner(py, None)?.ok_or_else(busy);
        }
        let (mut lp, mut server, _) = self.take_loop()?;
        if let Some(s) = server.as_mut() {
            if let Err(e) = s.start() {
                *self.slot.lock() = Slot::Built(Some(lp), server);
                return Err(to_pyerr(e));
            }
        }
        let (lp, res) = py.allow_threads(move || {
            let r = lp.run(duration_s);
            (lp, r)
        });
        if let Some(s) = server.as_mut() {
            s.stop();
        }
        let d = self.finish(py, lp, res.err().map(|e| format!("{e:#}")))?;
        self.hal_error()?;
        Ok(d)
    }

    /// Run the loop on the `hd-control` thread; use `join()` / `stop()`.
    #[pyo3(signature = (duration_s=None))]
    fn spawn(&self, py: Python<'_>, duration_s: Option<f64>) -> PyResult<()> {
        self.spawn_inner(py, duration_s)
    }

    /// Wait for a spawned loop (None on timeout), returns the summary dict.
    #[pyo3(signature = (timeout=None))]
    fn join<'py>(
        &self,
        py: Python<'py>,
        timeout: Option<f64>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.join_inner(py, timeout)
    }

    /// Manual stepping: `n` control ticks on the calling thread (the first call starts
    /// sources + HAL and waits for a state). Lockstep HALs are stepped by the tick.
    /// Returns the FSM mode after the last tick.
    #[pyo3(signature = (n=1))]
    fn tick(&self, py: Python<'_>, n: usize) -> PyResult<String> {
        let (mut lp, server, started) = self.take_loop()?;
        let (lp, r) = py.allow_threads(move || {
            let r = if started { Ok(()) } else { lp.start() };
            if r.is_ok() {
                for _ in 0..n {
                    lp.tick();
                }
            }
            (lp, r)
        });
        let mode = lp.mode().name().to_string();
        *self.slot.lock() = Slot::Manual(lp, server);
        r.map_err(to_pyerr)?;
        self.hal_error()?;
        Ok(mode)
    }

    /// Request a graceful (damped) stop. Spawned loops are joined; manually ticked
    /// loops are shut down. Returns the summary dict (None if never started).
    fn stop<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.handle.request_stop();
        let manual = {
            let mut slot = self.slot.lock();
            match std::mem::replace(&mut *slot, Slot::Busy) {
                Slot::Manual(lp, srv) => Some((lp, srv)),
                Slot::Built(lp, srv) => {
                    drop(srv);
                    *slot = Slot::Done(lp);
                    return Ok(None);
                }
                other => {
                    *slot = other;
                    None
                }
            }
        };
        if let Some((mut lp, _srv)) = manual {
            let lp = py.allow_threads(move || {
                lp.shutdown();
                lp
            });
            let d = self.finish(py, lp, None)?;
            self.hal_error()?;
            return Ok(Some(d));
        }
        if matches!(&*self.slot.lock(), Slot::Running(..)) {
            return self.join_inner(py, None);
        }
        let s = self.summary.lock();
        s.as_ref().map(|s| summary_py(py, s)).transpose()
    }

    /// Queue an FSM / episode / DAgger event; keyword arguments become the string
    /// payload (task, instruction, operator, outcome).
    #[pyo3(signature = (name, **payload))]
    fn post_event(&self, name: &str, payload: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        let mut p = BTreeMap::new();
        if let Some(d) = payload {
            for (k, v) in d.iter() {
                let v = if let Ok(s) = v.extract::<String>() {
                    s
                } else {
                    v.str()?.to_string()
                };
                p.insert(k.extract::<String>()?, v);
            }
        }
        self.handle.post_event(name, p);
        Ok(())
    }

    /// Label the last finished episode (success | failure | discarded).
    fn label_last(&self, outcome: &str) -> bool {
        self.handle.label_last(outcome)
    }

    /// Status snapshot (same keys as Python `ControlLoop.status()` + running/timing).
    fn status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let j = self
            .with_loop(|lp| lp.status().to_json())
            .unwrap_or_else(|| self.handle.status().to_json());
        json_to_py(py, &j)
    }

    /// Current FSM mode name.
    fn fsm(&self) -> String {
        self.with_loop(|lp| lp.mode().name().to_string())
            .unwrap_or_else(|| self.handle.fsm())
    }

    /// Last robot state seen by the loop (codec dict; only while not spawned).
    fn last_state<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let st = self.with_loop(|lp| lp.last_state().cloned()).flatten();
        st.map(|s| state_to_py(py, &s)).transpose()
    }

    /// Last command written to the HAL (only while not spawned).
    fn last_command<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let c = self.with_loop(|lp| lp.last_cmd().cloned()).flatten();
        c.map(|c| command_to_py(py, &c)).transpose()
    }

    /// Summary of the finished run (None before).
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let s = self.summary.lock();
        s.as_ref().map(|s| summary_py(py, s)).transpose()
    }

    /// PyHal call statistics: per method calls, mean_us (inclusive), python_us
    /// (inside the Python method), bridge_us (GIL + conversion overhead).
    fn hal_stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.hal_shared
            .as_ref()
            .map(|s| s.stats_dict(py))
            .transpose()
    }

    fn reset_hal_stats(&self) {
        if let Some(s) = &self.hal_shared {
            s.reset_stats();
        }
    }

    #[getter]
    fn is_running(&self) -> bool {
        match &*self.slot.lock() {
            Slot::Running(r, _) => !r.is_finished(),
            Slot::Busy => true,
            _ => false,
        }
    }

    #[getter]
    fn cfg<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        yaml_to_py(py, &self.cfg)
    }

    #[getter]
    fn controller_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        info_to_py(py, &self.info)
    }

    #[getter]
    fn source_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, &self.source_names)
    }

    #[getter]
    fn episode_root(&self) -> Option<String> {
        self.episode_root.clone()
    }

    #[getter]
    fn server_port(&self) -> Option<u16> {
        self.server_port
    }

    #[getter]
    fn lockstep(&self) -> bool {
        self.lockstep
    }

    /// The Python HAL object, if one was given.
    #[getter]
    fn hal(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.hal_obj.as_ref().map(|h| h.clone_ref(py))
    }

    fn describe(&self) -> String {
        self.describe.clone()
    }

    fn __repr__(&self) -> String {
        format!("<holodeploy_rs.System {}>", self.describe)
    }
}

impl Drop for PySystem {
    fn drop(&mut self) {
        // never leave a control thread running (or a manually ticked robot un-damped)
        let slot = std::mem::replace(self.slot.get_mut(), Slot::Done(None));
        let handle = self.handle.clone();
        let work = move || match slot {
            Slot::Running(r, mut srv) => {
                handle.request_stop();
                let _ = r.join();
                if let Some(s) = srv.as_mut() {
                    s.stop();
                }
            }
            Slot::Manual(mut lp, _) => lp.shutdown(),
            _ => {}
        };
        Python::with_gil(|py| py.allow_threads(work));
    }
}
