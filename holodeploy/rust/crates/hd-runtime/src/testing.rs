//! Test doubles: a configurable [`MockController`] and an in-memory
//! [`MemorySink`] episode recorder. Both expose shared probes so a test (or a
//! dry-run app) can inject failures and inspect what the loop did from any thread.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{bail, Result};
use hd_core::{
    CommandFrame, Controller, ControllerInfo, EpisodeSink, EpisodeStart, JointCommand, RobotState,
    Telemetry, TickRecord,
};
use parking_lot::Mutex;

use crate::rt::monotonic_ns;

/// Shared state of a [`MockController`].
#[derive(Clone, Debug, Default)]
pub struct MockProbeState {
    pub loads: u64,
    pub resets: u64,
    pub steps: u64,
    pub closed: bool,
    /// `step` returns an error while set
    pub fail_step: bool,
    /// `step` panics while set
    pub panic_step: bool,
    /// `reset` returns an error while set
    pub fail_reset: bool,
    /// busy-wait inside `step` (simulates inference cost)
    pub busy_us: u64,
    /// added to the default pose in the returned target
    pub q_offset: Option<Vec<f64>>,
    /// return NaN targets while set
    pub nan_output: bool,
    pub last_frame: Option<CommandFrame>,
    pub reinit_heading_seen: u64,
    /// `activation_ready` returns this error while set
    pub not_ready: Option<String>,
    /// `stand_ready` returns this error while set (`None` = stand supported)
    pub stand_unsupported: Option<String>,
    /// stand sub-mode as last set by the loop
    pub stand: bool,
}

/// Cloneable handle to a [`MockController`]'s state.
#[derive(Clone, Debug, Default)]
pub struct MockProbe(pub Arc<Mutex<MockProbeState>>);

impl MockProbe {
    pub fn lock(&self) -> parking_lot::MutexGuard<'_, MockProbeState> {
        self.0.lock()
    }
}

/// Controller that holds its default pose with fixed gains.
pub struct MockController {
    info: ControllerInfo,
    probe: MockProbe,
}

impl MockController {
    pub fn new(name: &str, control_hz: f64, default_q: Vec<f64>, kp: Vec<f64>, kd: Vec<f64>) -> Self {
        let info = ControllerInfo {
            name: name.into(),
            kind: "mock".into(),
            control_hz,
            default_q,
            kp,
            kd,
            ..Default::default()
        };
        Self { info, probe: MockProbe::default() }
    }

    /// Default pose = robot stand pose, gains = robot stand gains.
    pub fn for_robot(robot: &hd_core::RobotSpec, control_hz: f64) -> Self {
        Self::new("mock", control_hz, robot.stand_q.clone(), robot.stand_kp.clone(), robot.stand_kd.clone())
    }

    pub fn probe(&self) -> MockProbe {
        self.probe.clone()
    }
}

impl Controller for MockController {
    fn info(&self) -> ControllerInfo {
        self.info.clone()
    }

    fn load(&mut self) -> Result<()> {
        self.probe.lock().loads += 1;
        Ok(())
    }

    fn activation_ready(&mut self, _state: &RobotState) -> std::result::Result<(), String> {
        self.probe.lock().not_ready.clone().map_or(Ok(()), Err)
    }

    fn reset(&mut self, _state: &RobotState) -> Result<()> {
        let mut p = self.probe.lock();
        if p.fail_reset {
            bail!("injected reset failure");
        }
        p.resets += 1;
        p.stand = false;
        Ok(())
    }

    fn stand_ready(&mut self, _state: &RobotState) -> std::result::Result<(), String> {
        self.probe.lock().stand_unsupported.clone().map_or(Ok(()), Err)
    }

    fn set_stand(&mut self, on: bool) {
        self.probe.lock().stand = on;
    }

    fn step(&mut self, _state: &RobotState, frame: &CommandFrame) -> Result<JointCommand> {
        let (busy_us, offset, nan) = {
            let mut p = self.probe.lock();
            p.steps += 1;
            if frame.events.reinit_heading {
                p.reinit_heading_seen += 1;
            }
            p.last_frame = Some(frame.clone());
            if p.panic_step {
                drop(p);
                panic!("injected controller panic");
            }
            if p.fail_step {
                bail!("injected controller failure");
            }
            (p.busy_us, p.q_offset.clone(), p.nan_output)
        };
        if busy_us > 0 {
            let until = monotonic_ns() + busy_us as i64 * 1000;
            while monotonic_ns() < until {
                std::hint::spin_loop();
            }
        }
        let mut q = self.info.default_q.clone();
        if let Some(o) = offset {
            q.iter_mut().zip(o).for_each(|(a, b)| *a += b);
        }
        if nan {
            q.iter_mut().for_each(|a| *a = f64::NAN);
        }
        Ok(JointCommand::new(q, self.info.kp.clone(), self.info.kd.clone()))
    }

    fn telemetry(&self) -> BTreeMap<String, Telemetry> {
        BTreeMap::from([("steps".to_string(), Telemetry::I64(self.probe.lock().steps as i64))])
    }

    fn feedback(&self) -> BTreeMap<String, Vec<f64>> {
        BTreeMap::from([("body_q_measured".to_string(), self.info.default_q.clone())])
    }

    fn close(&mut self) {
        self.probe.lock().closed = true;
    }
}

/// One in-memory episode.
#[derive(Clone, Debug)]
pub struct MemoryEpisode {
    pub id: String,
    pub meta: EpisodeStart,
    pub ticks: Vec<TickRecord>,
    pub outcome: Option<String>,
    pub finished: bool,
    pub events: Vec<(String, BTreeMap<String, String>)>,
}

/// Shared state of a [`MemorySink`].
#[derive(Clone, Debug, Default)]
pub struct MemorySinkState {
    pub episodes: Vec<MemoryEpisode>,
    pub current: Option<usize>,
    pub last_finished: Option<usize>,
    /// every `log_event` call, recording or not
    pub events: Vec<(String, BTreeMap<String, String>)>,
    pub closed: bool,
}

/// In-memory [`EpisodeSink`]; clones share the same storage.
#[derive(Clone, Debug, Default)]
pub struct MemorySink(pub Arc<Mutex<MemorySinkState>>);

impl MemorySink {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn lock(&self) -> parking_lot::MutexGuard<'_, MemorySinkState> {
        self.0.lock()
    }
}

impl EpisodeSink for MemorySink {
    fn recording(&self) -> bool {
        self.lock().current.is_some()
    }

    fn start(&mut self, meta: EpisodeStart) -> Result<String> {
        let mut s = self.lock();
        if let Some(i) = s.current {
            return Ok(s.episodes[i].id.clone());
        }
        let id = format!("ep{:04}", s.episodes.len());
        s.episodes.push(MemoryEpisode {
            id: id.clone(),
            meta,
            ticks: vec![],
            outcome: None,
            finished: false,
            events: vec![],
        });
        s.current = Some(s.episodes.len() - 1);
        Ok(id)
    }

    fn stop(&mut self, outcome: Option<&str>) -> Option<String> {
        let mut s = self.lock();
        let i = s.current.take()?;
        let ep = &mut s.episodes[i];
        ep.outcome = outcome.map(String::from);
        ep.finished = true;
        let id = ep.id.clone();
        s.last_finished = Some(i);
        Some(id)
    }

    fn label_last(&mut self, outcome: &str) {
        let mut s = self.lock();
        if let Some(i) = s.last_finished {
            s.episodes[i].outcome = Some(outcome.to_string());
        }
    }

    fn record(&mut self, tick: &TickRecord) {
        let mut s = self.lock();
        if let Some(i) = s.current {
            s.episodes[i].ticks.push(tick.clone());
        }
    }

    fn log_event(&mut self, kind: &str, data: &BTreeMap<String, String>) {
        let mut s = self.lock();
        s.events.push((kind.to_string(), data.clone()));
        if let Some(i) = s.current {
            s.episodes[i].events.push((kind.to_string(), data.clone()));
        }
    }

    fn current_id(&self) -> Option<String> {
        let s = self.lock();
        s.current.map(|i| s.episodes[i].id.clone())
    }

    fn current_ticks(&self) -> u64 {
        let s = self.lock();
        s.current.map(|i| s.episodes[i].ticks.len() as u64).unwrap_or(0)
    }

    fn last_finished_id(&self) -> Option<String> {
        let s = self.lock();
        s.last_finished.map(|i| s.episodes[i].id.clone())
    }

    fn close(&mut self) {
        let mut s = self.lock();
        if let Some(i) = s.current.take() {
            s.episodes[i].finished = true;
            s.last_finished = Some(i);
        }
        s.closed = true;
    }
}
