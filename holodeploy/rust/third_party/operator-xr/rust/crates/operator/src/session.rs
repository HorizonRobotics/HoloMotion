//! Shared blocking session runtime. No Python runtime is needed.
use crate::{BlueprintPublisher, BridgeConfig};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;
use teleop_protocol::{Blueprint, BlueprintEvent, BlueprintState, StreamsControl, XrStateFrame};
use tokio::sync::{mpsc, oneshot, watch};
use xr_bridge::media::{MediaChannels, MediaDownError, MediaFrame};
use xr_bridge::sdk::{
    run_sdk_mode_with_startup_blueprint_and_streams, state_channel, BlueprintStreams,
    StreamsChannels, StreamsControlError, XrStateStats,
};
const MAX_PENDING_BLUEPRINT_EVENTS: usize = 256;
const MAX_TRACKED_INPUT_ACTIONS: usize = 1024;
const MAX_TRACKED_INPUT_ACTION_BYTES: usize = 64 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Runtime(String),
    #[error("{0}")]
    Unsupported(String),
    #[error("{0}")]
    QueueFull(String),
}
impl SessionError {
    fn runtime(value: impl Into<String>) -> Self {
        Self::Runtime(value.into())
    }
    pub(crate) fn invalid(value: impl Into<String>) -> Self {
        Self::Invalid(value.into())
    }
}
pub type SessionResult<T> = Result<T, SessionError>;

pub fn timeout_duration(seconds: Option<f64>) -> SessionResult<Option<Duration>> {
    let timeout = seconds
        .map(|s| {
            Duration::try_from_secs_f64(s).map_err(|_| {
                SessionError::invalid(
                    "timeout_seconds must be finite and non-negative, and representable",
                )
            })
        })
        .transpose()?;
    validate_timeout(timeout)?;
    Ok(timeout)
}
fn validate_timeout(timeout: Option<Duration>) -> SessionResult<()> {
    if timeout.is_some_and(|t| std::time::Instant::now().checked_add(t).is_none()) {
        return Err(SessionError::invalid(
            "timeout exceeds host monotonic clock range",
        ));
    }
    Ok(())
}

#[derive(Default)]
struct LatestState {
    frame: Option<Arc<XrStateFrame>>,
    running: bool,
    error: Option<String>,
    generation: u64,
    connection_generation: u64,
    frame_connection_generation: u64,
    connected: bool,
    blueprint_supported: bool,
    receive_sequence: u64,
    received_timestamp_ns: u64,
    origin: Option<std::time::Instant>,
    time_domain_id: String,
    input_present: [bool; 2],
    inputs: BTreeMap<(String, String), bool>,
    input_action_bytes: usize,
    input_baseline_exhausted: bool,
    input_baseline_overflows: u64,
    input_events: VecDeque<InputEvent>,
    input_events_dropped: u64,
}

#[derive(Default)]
struct SharedState {
    latest: Mutex<LatestState>,
    changed: Condvar,
    stats: Mutex<Option<Arc<XrStateStats>>>,
    /// Capture-stream ctrl channels of the current run; `None` before start.
    streams: Mutex<Option<StreamsChannels>>,
    /// Session media relay of the current run; `None` before start.
    media: Mutex<Option<MediaChannels>>,
    blueprint_events: Mutex<BlueprintEventState>,
    blueprint_event_changed: Condvar,
}

#[derive(Default)]
struct BlueprintEventState {
    events: VecDeque<BlueprintEventEnvelope>,
    running: bool,
    active_blueprint: Option<BlueprintTarget>,
    last_sequence: Option<u64>,
    dropped: u64,
    duplicates: u64,
    generation: u64,
    connection_generation: u64,
    received_timestamp_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BlueprintTarget {
    blueprint_id: String,
    blueprint_revision: u64,
}

impl BlueprintEventState {
    fn replace_blueprint(&mut self, blueprint: Option<&Blueprint>) {
        self.events.clear();
        self.last_sequence = None;
        self.active_blueprint = blueprint.map(|blueprint| BlueprintTarget {
            blueprint_id: blueprint.blueprint_id.clone(),
            blueprint_revision: blueprint.revision,
        });
    }

    fn push_if_current(&mut self, event: BlueprintEvent) -> bool {
        let Some(active) = &self.active_blueprint else {
            return false;
        };
        if event.blueprint_id != active.blueprint_id
            || event.blueprint_revision != active.blueprint_revision
        {
            return false;
        }
        if self.last_sequence.is_some_and(|seq| event.sequence <= seq) {
            self.duplicates += 1;
            return false;
        }
        self.last_sequence = Some(event.sequence);
        if self.events.len() >= MAX_PENDING_BLUEPRINT_EVENTS {
            self.dropped += 1;
            self.events.pop_front();
        }
        self.events.push_back(BlueprintEventEnvelope {
            generation: self.generation,
            connection_generation: self.connection_generation,
            received_timestamp_ns: self.received_timestamp_ns,
            event,
        });
        true
    }
}

pub struct XrSession {
    config: Mutex<xr_bridge::config::BridgeConfig>,
    shared: Arc<SharedState>,
    blueprint: Arc<BlueprintPublisher>,
    shutdown: Mutex<Option<watch::Sender<bool>>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl XrSession {
    pub fn new(config: BridgeConfig) -> SessionResult<Self> {
        config.validate()?;
        Ok(Self {
            config: Mutex::new(config.into_bridge()),
            shared: Arc::new(SharedState::default()),
            blueprint: Arc::new(BlueprintPublisher::new()),
            shutdown: Mutex::new(None),
            thread: Mutex::new(None),
        })
    }

    pub fn start(&self) -> SessionResult<()> {
        let mut thread_slot = self
            .thread
            .lock()
            .map_err(|_| SessionError::runtime("native session thread lock poisoned"))?;
        if thread_slot
            .as_ref()
            .is_some_and(|thread| !thread.is_finished())
        {
            return Ok(());
        }
        if let Some(finished) = thread_slot.take() {
            let _ = finished.join();
        }

        let config = self
            .config
            .lock()
            .map_err(|_| SessionError::runtime("native session config lock poisoned"))?
            .clone();
        let shared = self.shared.clone();
        let media = MediaChannels::new();
        let streams = StreamsChannels::with_media(media.clone());
        let blueprint_rx = self.blueprint.blueprint_receiver();
        let blueprint_state_rx = self.blueprint.state_receiver();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let mut shutdown_slot = self
            .shutdown
            .lock()
            .map_err(|_| SessionError::runtime("native session shutdown lock poisoned"))?;
        reset_for_start(&shared, &streams, &media)?;
        let (startup_tx, startup_rx) = std::sync::mpsc::sync_channel(1);

        let thread = match std::thread::Builder::new()
            .name("operator".into())
            .spawn(move || {
                let failure_state = shared.clone();
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_background(
                        config,
                        shared,
                        shutdown_rx,
                        startup_tx,
                        blueprint_rx,
                        blueprint_state_rx,
                        streams,
                    )
                }))
                .is_err()
                {
                    finish_with_error(&failure_state, "session worker panicked".into());
                }
            }) {
            Ok(thread) => thread,
            Err(error) => {
                let message = format!("starting pyoperator thread: {error}");
                finish_with_error(&self.shared, message.clone());
                return Err(SessionError::runtime(message));
            }
        };
        // Publish owned handles only after readiness. A failed startup keeps
        // both local so rollback cannot lose a sender or join handle.
        match startup_rx.recv() {
            Ok(Ok(())) => {
                *thread_slot = Some(thread);
                *shutdown_slot = Some(shutdown_tx);
                Ok(())
            }
            startup => {
                let message = match startup {
                    Ok(Err(error)) => error,
                    Err(_) => {
                        "pyoperator startup thread exited before reporting readiness".to_string()
                    }
                    Ok(Ok(())) => unreachable!(),
                };
                let _ = shutdown_tx.send(true);
                let _ = thread.join();
                finish_with_error(&self.shared, message.clone());
                Err(SessionError::runtime(format!(
                    "starting pyoperator: {message}"
                )))
            }
        }
    }

    pub fn close(&self) -> SessionResult<()> {
        let mut slot = self
            .thread
            .lock()
            .map_err(|_| SessionError::runtime("session lifecycle lock poisoned"))?;
        if let Some(sender) = self
            .shutdown
            .lock()
            .map_err(|_| SessionError::runtime("session shutdown lock poisoned"))?
            .take()
        {
            let _ = sender.send(true);
        }
        if let Some(thread) = slot.take() {
            thread
                .join()
                .map_err(|_| SessionError::runtime("session worker panicked"))?;
        }
        Ok(())
    }

    pub fn is_running(&self) -> bool {
        self.shared
            .latest
            .lock()
            .map(|state| state.running)
            .unwrap_or(false)
    }

    pub fn blueprint_spec_sha256(&self) -> &'static str {
        crate::SPEC_SHA256
    }

    pub fn blueprint_spec_version(&self) -> u32 {
        crate::SPEC_VERSION
    }

    /// Latest validated headset `StreamsStatus` JSON; `None` before the
    /// connected headset reports and after it disconnects.
    pub fn streams_status_json(&self) -> SessionResult<Option<String>> {
        let streams = self.streams()?;
        if let Some(status) = streams.as_ref().and_then(|s| s.latest_status()) {
            return serde_json::to_string(status.as_ref())
                .map(Some)
                .map_err(|e| SessionError::runtime(e.to_string()));
        }
        let connected = self
            .shared
            .latest
            .lock()
            .map_err(|_| SessionError::runtime("state lock poisoned"))?
            .connected;
        if connected && !streams.is_some_and(|s| s.headset_supported()) {
            let config = self
                .config
                .lock()
                .map_err(|_| SessionError::runtime("config lock poisoned"))?;
            if let Some(capture) = &config.capture_streams {
                let denied = serde_json::json!({"state":"denied","reason":"unsupported"});
                let streams: serde_json::Map<String, serde_json::Value> = capture
                    .streams
                    .iter()
                    .map(|s| (s.name.clone(), denied.clone()))
                    .collect();
                let tasks: serde_json::Map<String, serde_json::Value> = capture
                    .local_tasks
                    .iter()
                    .map(|s| (s.kind.clone(), denied.clone()))
                    .collect();
                return Ok(Some(serde_json::json!({"schema":"operator.streams_status.v1","streams":streams,"local_tasks":tasks}).to_string()));
            }
        }
        Ok(None)
    }

    /// Queue a `StreamsControl` for the connected headset, in order.
    /// `ValueError`: invalid payload. `RuntimeError`: the session is not
    /// running, no headset is connected, the headset lacks
    /// `capture_streams_v1`, or the ordered queue is full.
    pub fn send_streams_control_json(&self, payload: &str) -> SessionResult<()> {
        let control: StreamsControl = serde_json::from_str(payload)
            .map_err(|error| SessionError::invalid(format!("invalid StreamsControl: {error}")))?;
        control
            .validate()
            .map_err(|error| SessionError::invalid(format!("invalid StreamsControl: {error}")))?;
        let streams = self
            .streams()?
            .filter(|_| self.is_running())
            .ok_or_else(|| SessionError::runtime("pyoperator session is not running"))?;
        {
            let config = self
                .config
                .lock()
                .map_err(|_| SessionError::runtime("config lock poisoned"))?;
            let declared = config.capture_streams.as_ref().ok_or_else(|| {
                SessionError::runtime("streams_control requires BridgeConfig.capture_streams")
            })?;
            for name in control.streams.keys() {
                if !declared.streams.iter().any(|s| &s.name == name) {
                    return Err(SessionError::invalid(format!(
                        "stream {name:?} not declared in capture_streams"
                    )));
                }
            }
            for kind in control.local_tasks.keys() {
                if !declared.local_tasks.iter().any(|s| &s.kind == kind) {
                    return Err(SessionError::invalid(format!(
                        "local task {kind:?} not declared in capture_streams"
                    )));
                }
            }
        }
        streams.send_control(control).map_err(|error| match error {
            StreamsControlError::Invalid(_) => SessionError::invalid(error.to_string()),
            StreamsControlError::Unsupported => SessionError::Unsupported(error.to_string()),
            StreamsControlError::QueueFull => SessionError::QueueFull(error.to_string()),
            _ => SessionError::runtime(error.to_string()),
        })
    }

    pub fn poll_media_frame(&self, timeout: Option<Duration>) -> SessionResult<Option<MediaFrame>> {
        validate_timeout(timeout)?;
        Ok(self.media()?.and_then(|media| media.recv_up(timeout)))
    }

    pub fn send_media_down_frame(&self, frame: MediaFrame) -> SessionResult<()> {
        let media = self
            .media()?
            .filter(|_| self.is_running())
            .ok_or_else(|| SessionError::runtime("session is not running"))?;
        media.send_down(frame).map_err(|error| match error {
            MediaDownError::TooLarge(_) => SessionError::invalid(error.to_string()),
            _ => SessionError::runtime(error.to_string()),
        })
    }

    pub fn latest(&self) -> SessionResult<Option<Arc<XrStateFrame>>> {
        Ok(self
            .shared
            .latest
            .lock()
            .map_err(|_| SessionError::runtime("state lock poisoned"))?
            .frame
            .clone())
    }

    pub fn wait_next(
        &self,
        after_frame_id: u64,
        timeout: Option<Duration>,
    ) -> SessionResult<Option<Arc<XrStateFrame>>> {
        validate_timeout(timeout)?;
        wait_for_frame(&self.shared, after_frame_id, timeout)
    }

    pub fn poll_blueprint_event(
        &self,
        timeout: Option<Duration>,
    ) -> SessionResult<Option<BlueprintEvent>> {
        validate_timeout(timeout)?;
        wait_for_blueprint_event(&self.shared, timeout).map(|e| e.map(|e| e.event))
    }

    pub fn latest_json(&self) -> SessionResult<Option<String>> {
        let state = self
            .shared
            .latest
            .lock()
            .map_err(|_| SessionError::runtime("native session state lock poisoned"))?;
        state.frame.as_ref().map(serialize_frame).transpose()
    }

    pub fn wait_next_json(
        &self,
        after_frame_id: u64,
        timeout_seconds: Option<f64>,
    ) -> SessionResult<Option<String>> {
        self.wait_next(after_frame_id, timeout_duration(timeout_seconds)?)?
            .as_ref()
            .map(serialize_frame)
            .transpose()
    }

    pub fn set_blueprint_json(&self, payload: &str) -> SessionResult<()> {
        let mut events = self
            .shared
            .blueprint_events
            .lock()
            .map_err(|_| SessionError::runtime("native blueprint event lock poisoned"))?;
        self.blueprint
            .set_blueprint_json(payload)
            .map_err(|error| SessionError::invalid(error.to_string()))?;
        let blueprint = self
            .blueprint
            .active_blueprint()
            .map_err(|error| SessionError::runtime(error.to_string()))?
            .ok_or_else(|| SessionError::runtime("Blueprint disappeared after publication"))?;
        events.replace_blueprint(Some(blueprint.as_ref()));
        Ok(())
    }

    pub fn clear_blueprint(&self) -> SessionResult<()> {
        let mut events = self
            .shared
            .blueprint_events
            .lock()
            .map_err(|_| SessionError::runtime("native blueprint event lock poisoned"))?;
        self.blueprint
            .clear()
            .map_err(|error| SessionError::runtime(error.to_string()))?;
        events.replace_blueprint(None);
        Ok(())
    }

    pub fn publish_blueprint_state_json(&self, payload: &str) -> SessionResult<()> {
        self.blueprint
            .publish_state_json(payload)
            .map(|_| ())
            .map_err(|error| SessionError::invalid(error.to_string()))
    }

    pub fn update_blueprint_values_json(
        &self,
        payload: &str,
        timestamp_ns: u64,
    ) -> SessionResult<u64> {
        self.blueprint
            .update_values_json(payload, timestamp_ns)
            .map_err(|error| SessionError::invalid(error.to_string()))
    }

    pub fn poll_blueprint_event_json(
        &self,
        timeout_seconds: Option<f64>,
    ) -> SessionResult<Option<String>> {
        self.poll_blueprint_event(timeout_duration(timeout_seconds)?)?
            .map(|event| {
                serde_json::to_string(&event).map_err(|e| SessionError::runtime(e.to_string()))
            })
            .transpose()
    }

    pub fn stats_json(&self) -> SessionResult<String> {
        let stats = self
            .shared
            .stats
            .lock()
            .map_err(|_| SessionError::runtime("native stats lock poisoned"))?
            .clone();
        let latest = self
            .shared
            .latest
            .lock()
            .map_err(|_| SessionError::runtime("native state lock poisoned"))?;
        let capture_streams_supported = self
            .streams()?
            .is_some_and(|streams| streams.headset_supported());
        let media = self.media()?.map(|media| media.stats()).unwrap_or_default();
        let mut value = if let Some(stats) = stats {
            serde_json::json!({
                "running": latest.running,
                "connected": latest.running && latest.connected,
                "frames_received": stats.frames_received(),
                "parse_errors": stats.parse_errors(),
                "last_frame_id": stats.last_frame_id(),
                "last_timestamp_ns": stats.last_timestamp_ns(),
                "last_error": latest.error.clone().or_else(|| stats.last_error()),
                "capture_streams_supported": capture_streams_supported,
            })
        } else {
            serde_json::json!({
                "running": latest.running,
                "connected": false,
                "frames_received": 0,
                "parse_errors": 0,
                "last_frame_id": 0,
                "last_timestamp_ns": 0,
                "last_error": latest.error,
                "capture_streams_supported": capture_streams_supported,
            })
        };
        value["blueprint_supported"] = (latest.connected && latest.blueprint_supported).into();
        value["generation"] = latest.generation.into();
        value["connection_generation"] = latest.connection_generation.into();
        value["receive_sequence"] = latest.receive_sequence.into();
        value["received_timestamp_ns"] = latest.received_timestamp_ns.into();
        value["input_events_dropped"] = latest.input_events_dropped.into();
        value["input_baseline_exhausted"] = latest.input_baseline_exhausted.into();
        value["input_baseline_overflows"] = latest.input_baseline_overflows.into();
        let events = self
            .shared
            .blueprint_events
            .lock()
            .map_err(|_| SessionError::runtime("event lock poisoned"))?;
        value["blueprint_events_dropped"] = events.dropped.into();
        value["blueprint_events_duplicates"] = events.duplicates.into();
        value["media_up_connected"] = media.up_connected.into();
        value["media_down_connected"] = media.down_connected.into();
        value["media_up_frames"] = media.up_frames.into();
        value["media_up_dropped"] = media.up_dropped.into();
        serde_json::to_string(&value)
            .map_err(|error| SessionError::runtime(format!("serializing stats: {error}")))
    }
}

impl XrSession {
    fn streams(&self) -> SessionResult<Option<StreamsChannels>> {
        Ok(self
            .shared
            .streams
            .lock()
            .map_err(|_| SessionError::runtime("native streams lock poisoned"))?
            .clone())
    }

    fn media(&self) -> SessionResult<Option<MediaChannels>> {
        Ok(self
            .shared
            .media
            .lock()
            .map_err(|_| SessionError::runtime("native media lock poisoned"))?
            .clone())
    }
}

impl Drop for XrSession {
    fn drop(&mut self) {
        if let Ok(mut shutdown) = self.shutdown.lock() {
            if let Some(sender) = shutdown.take() {
                let _ = sender.send(true);
            }
        }
        if let Ok(mut slot) = self.thread.lock() {
            if let Some(thread) = slot.take() {
                let _ = thread.join();
            }
        }
    }
}

fn run_background(
    config: xr_bridge::config::BridgeConfig,
    shared: Arc<SharedState>,
    shutdown_rx: watch::Receiver<bool>,
    startup_tx: std::sync::mpsc::SyncSender<std::result::Result<(), String>>,
    blueprint_rx: watch::Receiver<Option<Arc<Blueprint>>>,
    blueprint_state_rx: watch::Receiver<Option<Arc<BlueprintState>>>,
    streams: StreamsChannels,
) {
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(2)
        .thread_name("operator-io")
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let message = format!("creating Tokio runtime: {error}");
            let _ = startup_tx.send(Err(message.clone()));
            finish_with_error(&shared, message);
            return;
        }
    };

    let (mut sink, _frame_rx) = state_channel();
    sink.observer = Some(shared.clone());
    if let Ok(mut stats) = shared.stats.lock() {
        *stats = Some(sink.stats.clone());
    }

    let result = runtime.block_on(async {
        // This session always installs an ingress observer. The bridge's
        // legacy event channel is only used by consumers without an observer.
        let (blueprint_event_tx, _legacy_event_rx) = mpsc::channel(MAX_PENDING_BLUEPRINT_EVENTS);
        let (ready_tx, ready_rx) = oneshot::channel();
        let mut ready_rx = Some(ready_rx);
        let service = run_sdk_mode_with_startup_blueprint_and_streams(
            config,
            sink,
            shutdown_rx,
            ready_tx,
            BlueprintStreams {
                blueprint_rx,
                state_rx: blueprint_state_rx,
                event_tx: blueprint_event_tx,
            },
            streams,
        );
        tokio::pin!(service);
        loop {
            tokio::select! {
                ready = async { ready_rx.as_mut().unwrap().await }, if ready_rx.is_some() => {
                    let _ = startup_tx.send(ready.unwrap_or_else(|_| Err("startup exited before readiness".into())));
                    ready_rx = None;
                }
                result = &mut service => {
                    if ready_rx.is_some() {
                        let message = result.as_ref().err().map(|e| format!("{e:#}")).unwrap_or_else(|| "service exited during startup".into());
                        let _ = startup_tx.send(Err(message));
                    }
                    break result;
                },

            }
        }
    });

    drop(runtime);
    match result {
        Ok(()) => finish_with_error(&shared, String::new()),
        Err(error) => finish_with_error(&shared, error.to_string()),
    }
}

fn reset_for_start(
    shared: &SharedState,
    streams: &StreamsChannels,
    media: &MediaChannels,
) -> SessionResult<()> {
    *shared
        .stats
        .lock()
        .map_err(|_| SessionError::runtime("native stats lock poisoned"))? = None;
    *shared
        .streams
        .lock()
        .map_err(|_| SessionError::runtime("native streams lock poisoned"))? =
        Some(streams.clone());
    let previous_media = shared
        .media
        .lock()
        .map_err(|_| SessionError::runtime("native media lock poisoned"))?
        .replace(media.clone());
    if let Some(previous) = previous_media {
        previous.close();
    }
    let mut latest = shared
        .latest
        .lock()
        .map_err(|_| SessionError::runtime("native session state lock poisoned"))?;
    let mut blueprint = shared
        .blueprint_events
        .lock()
        .map_err(|_| SessionError::runtime("native blueprint event lock poisoned"))?;
    let mut domain = [0u8; 16];
    getrandom::getrandom(&mut domain)
        .map_err(|e| SessionError::runtime(format!("creating host time domain: {e}")))?;
    latest.time_domain_id = domain.iter().map(|byte| format!("{byte:02x}")).collect();
    latest.frame = None;
    latest.input_present = [false; 2];
    latest.generation += 1;
    latest.connection_generation = 0;
    latest.connected = false;
    latest.received_timestamp_ns = 0;
    latest.origin = Some(std::time::Instant::now());
    latest.inputs.clear();
    latest.input_action_bytes = 0;
    latest.input_baseline_exhausted = false;
    latest.input_baseline_overflows = 0;
    latest.input_events.clear();
    latest.input_events_dropped = 0;
    latest.running = true;
    latest.error = None;
    blueprint.events.clear();
    blueprint.last_sequence = None;
    blueprint.dropped = 0;
    blueprint.duplicates = 0;
    blueprint.generation += 1;
    blueprint.running = true;
    drop(blueprint);
    shared.changed.notify_all();
    shared.blueprint_event_changed.notify_all();
    Ok(())
}

fn finish_with_error(shared: &SharedState, error: String) {
    // Wake media pollers; the relay is gone with the service.
    if let Ok(media) = shared.media.lock() {
        if let Some(media) = media.as_ref() {
            media.close();
        }
    }
    if let Ok(mut state) = shared.latest.lock() {
        state.running = false;
        state.connected = false;
        if !error.is_empty() {
            state.error = Some(error);
        }
        shared.changed.notify_all();
    }
    if let Ok(mut blueprint) = shared.blueprint_events.lock() {
        blueprint.running = false;
        shared.blueprint_event_changed.notify_all();
    }
}

fn wait_for_blueprint_event(
    shared: &SharedState,
    timeout: Option<Duration>,
) -> SessionResult<Option<BlueprintEventEnvelope>> {
    let state = shared
        .blueprint_events
        .lock()
        .map_err(|_| SessionError::runtime("native blueprint event lock poisoned"))?;
    let generation = state.generation;
    let ready = |state: &BlueprintEventState| {
        !state.events.is_empty() || !state.running || state.generation != generation
    };
    let mut state = if ready(&state) {
        state
    } else if let Some(timeout) = timeout {
        shared
            .blueprint_event_changed
            .wait_timeout_while(state, timeout, |state| !ready(state))
            .map_err(|_| SessionError::runtime("native blueprint event lock poisoned"))?
            .0
    } else {
        shared
            .blueprint_event_changed
            .wait_while(state, |state| !ready(state))
            .map_err(|_| SessionError::runtime("native blueprint event lock poisoned"))?
    };
    Ok(state.events.pop_front())
}

fn wait_for_frame(
    shared: &SharedState,
    after_frame_id: u64,
    timeout: Option<Duration>,
) -> SessionResult<Option<Arc<XrStateFrame>>> {
    let state = shared
        .latest
        .lock()
        .map_err(|_| SessionError::runtime("native state lock poisoned"))?;
    let generation = state.generation;
    let ready = |state: &LatestState| {
        state
            .frame
            .as_ref()
            // Frame ids belong to the headset process, not this service. A
            // headset reconnect may therefore reset the id to zero. TCP
            // preserves ordering within a connection, so inequality is the
            // correct "new snapshot" test and also handles counter wrap.
            .is_some_and(|frame| frame.frame_id != after_frame_id)
            || !state.running
            || state.generation != generation
    };
    let state = if ready(&state) {
        state
    } else if let Some(timeout) = timeout {
        shared
            .changed
            .wait_timeout_while(state, timeout, |state| !ready(state))
            .map_err(|_| SessionError::runtime("native state lock poisoned"))?
            .0
    } else {
        shared
            .changed
            .wait_while(state, |state| !ready(state))
            .map_err(|_| SessionError::runtime("native state lock poisoned"))?
    };
    Ok(state
        .frame
        .as_ref()
        .filter(|frame| frame.frame_id != after_frame_id)
        .cloned())
}

fn serialize_frame(frame: &Arc<XrStateFrame>) -> SessionResult<String> {
    serde_json::to_string(frame.as_ref())
        .map_err(|error| SessionError::runtime(format!("serializing XR state: {error}")))
}

#[cfg(test)]
#[path = "../tests/unit/event_state.rs"]
mod tests;

/// A received controller boolean transition. No synthetic release is generated
/// for missing input. Missing controller/input/key is unknown and preserves the
/// last known level in this connection; first observed true generates a press.
/// Threshold is 0.5. Capacity loss disables inference until a new connection.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InputEvent {
    pub generation: u64,
    pub connection_generation: u64,
    pub receive_sequence: u64,
    pub frame_id: u64,
    pub timestamp_ns: u64,
    pub received_timestamp_ns: u64,
    pub hand: String,
    pub action: String,
    pub pressed: bool,
    /// Same wire container, not a claim of simultaneous hardware sampling.
    /// None only for legacy deserialization. No history lookup or latest fallback.
    #[serde(default)]
    pub context: Option<Arc<crate::xr_state::ControllerPair>>,
    /// Left/right input-object presence from the wire, independent of pose validity.
    #[serde(default)]
    pub context_input_present: [bool; 2],
    /// Zero-based position and total edges extracted from this wire frame.
    #[serde(default)]
    pub event_index: usize,
    #[serde(default)]
    pub event_count: usize,
    /// Cumulative discarded edges at dequeue, including connection flushes.
    #[serde(default)]
    pub dropped_before: u64,
}

/// Host metadata and one complete headset sample. `receive_sequence` is a
/// cursor monotonic over this XrSession object's lifetime, even across restart.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FrameSnapshot {
    pub generation: u64,
    pub connection_generation: u64,
    pub receive_sequence: u64,
    pub received_timestamp_ns: u64,
    pub connected: bool,
    pub frame: Arc<XrStateFrame>,
    /// SDK-only left/right wire input-object membership; not pose validity.
    #[serde(default)]
    pub input_present: Option<[bool; 2]>,
    #[serde(default)]
    pub time_domain_id: String,
    #[serde(default)]
    pub host_now_ns: u64,
    #[serde(default)]
    pub age_ns: u64,
}

/// A portable clock-domain receipt token, not an authenticated history lookup.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameAgeToken {
    pub time_domain_id: String,
    pub generation: u64,
    pub receive_sequence: u64,
    pub received_timestamp_ns: u64,
}
impl FrameSnapshot {
    pub fn age_token(&self) -> FrameAgeToken {
        FrameAgeToken {
            time_domain_id: self.time_domain_id.clone(),
            generation: self.generation,
            receive_sequence: self.receive_sequence,
            received_timestamp_ns: self.received_timestamp_ns,
        }
    }
}

/// Nanoseconds since this start's private monotonic origin. Retained on close.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostClock {
    pub time_domain_id: String,
    pub generation: u64,
    pub host_now_ns: u64,
    pub running: bool,
    pub connected: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionStats {
    pub running: bool,
    pub connected: bool,
    pub frames_received: u64,
    pub parse_errors: u64,
    pub last_frame_id: u64,
    pub last_timestamp_ns: u64,
    pub last_error: Option<String>,
    pub blueprint_supported: bool,
    pub capture_streams_supported: bool,
    pub media_up_connected: bool,
    pub media_down_connected: bool,
    pub media_up_frames: u64,
    pub media_up_dropped: u64,
    pub generation: u64,
    pub connection_generation: u64,
    pub receive_sequence: u64,
    pub received_timestamp_ns: u64,
    pub input_events_dropped: u64,
    /// No further inferred input edges until a new connection/start after capacity loss.
    #[serde(default)]
    pub input_baseline_exhausted: bool,
    /// Cumulative baseline capacity losses this start.
    #[serde(default)]
    pub input_baseline_overflows: u64,
    pub blueprint_events_dropped: u64,
    pub blueprint_events_duplicates: u64,
}

impl LatestState {
    fn host_now_ns(&self) -> u64 {
        self.origin
            .map(|t| u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX))
            .unwrap_or(0)
    }
    fn snapshot(&self) -> Option<FrameSnapshot> {
        let host_now_ns = self.host_now_ns();
        self.frame.clone().map(|frame| FrameSnapshot {
            generation: self.generation,
            connection_generation: self.frame_connection_generation,
            receive_sequence: self.receive_sequence,
            received_timestamp_ns: self.received_timestamp_ns,
            connected: self.connected
                && self.running
                && self.frame_connection_generation == self.connection_generation,
            frame,
            input_present: Some(self.input_present),
            time_domain_id: self.time_domain_id.clone(),
            host_now_ns,
            age_ns: host_now_ns.saturating_sub(self.received_timestamp_ns),
        })
    }
}
impl xr_bridge::sdk::XrStateObserver for SharedState {
    fn blueprint_support(&self, supported: bool) {
        if let Ok(mut state) = self.latest.lock() {
            state.blueprint_supported = supported;
        }
    }
    fn connection(&self, connected: bool) {
        if let Ok(mut state) = self.latest.lock() {
            state.connected = connected;
            state.inputs.clear();
            state.input_action_bytes = 0;
            state.input_baseline_exhausted = false;
            // Never deliver old-connection edges as new-session work.
            state.input_events_dropped += state.input_events.len() as u64;
            state.input_events.clear();
            if connected {
                state.connection_generation += 1;
            }
            // Keep the last sample for inspection, but its connected flag is false
            // until the new connection has actually supplied a sample.
            if let Ok(mut bp) = self.blueprint_events.lock() {
                bp.last_sequence = None;
                bp.connection_generation = state.connection_generation;
            }
            self.changed.notify_all();
        }
    }
    fn frame(&self, frame: Arc<XrStateFrame>) {
        let input_present = [
            frame.controllers.left.is_some(),
            frame.controllers.right.is_some(),
        ];
        self.frame_with_input_presence(frame, input_present);
    }
    fn frame_with_input_presence(&self, frame: Arc<XrStateFrame>, input_present: [bool; 2]) {
        if let Ok(mut state) = self.latest.lock() {
            state.input_present = input_present;
            state.frame_connection_generation = state.connection_generation;
            state.receive_sequence += 1;
            state.received_timestamp_ns = state.host_now_ns();
            let context = Arc::new(frame.controllers.clone());
            let mut batch = Vec::new();
            for (hand, controller, present) in [
                ("left", &frame.controllers.left, input_present[0]),
                ("right", &frame.controllers.right, input_present[1]),
            ] {
                let Some(controller) = controller else {
                    continue; // Unknown, not a release or a new comparison baseline.
                };
                if !present || state.input_baseline_exhausted {
                    continue;
                }
                let values: BTreeMap<_, _> = controller
                    .input
                    .values
                    .iter()
                    .filter(|(name, value)| {
                        (name.ends_with("_click")
                            || name.ends_with("_button")
                            || name.ends_with("_touch"))
                            && value.is_finite()
                    })
                    .collect();
                for (action, value) in values {
                    let pressed = *value >= 0.5;
                    let key = (hand.into(), action.clone());
                    if !state.inputs.contains_key(&key) {
                        let bytes = hand.len() + action.len();
                        if state.inputs.len() >= MAX_TRACKED_INPUT_ACTIONS
                            || bytes > MAX_TRACKED_INPUT_ACTION_BYTES - state.input_action_bytes
                        {
                            // Evicting a known level would replay a held press. Fail
                            // closed for this connection, with observable diagnostics.
                            state.input_baseline_exhausted = true;
                            state.input_baseline_overflows += 1;
                            state.inputs.clear();
                            state.input_action_bytes = 0;
                            // Keep earlier complete batches. The current frame is
                            // rejected wholly if inference becomes incomplete.
                            state.input_events_dropped += batch.len() as u64;
                            batch.clear();
                            break;
                        }
                        state.input_action_bytes += bytes;
                    }
                    let previous = state.inputs.insert(key, pressed).unwrap_or(false);
                    if previous == pressed {
                        continue;
                    }
                    let event = InputEvent {
                        generation: state.generation,
                        connection_generation: state.connection_generation,
                        receive_sequence: state.receive_sequence,
                        frame_id: frame.frame_id,
                        timestamp_ns: controller.input.sample_timestamp_ns,
                        received_timestamp_ns: state.received_timestamp_ns,
                        hand: hand.into(),
                        action: action.clone(),
                        pressed,
                        context: Some(context.clone()),
                        context_input_present: input_present,
                        event_index: batch.len(),
                        event_count: 0,
                        dropped_before: 0,
                    };
                    batch.push(event);
                }
            }
            let count = batch.len();
            if count > MAX_PENDING_BLUEPRINT_EVENTS {
                // Oversized batches are wholly rejected; the comparison baseline
                // still advances. Consumers must recover after observed loss.
                state.input_events_dropped += count as u64;
            } else {
                while state.input_events.len() + count > MAX_PENDING_BLUEPRINT_EVENTS {
                    let sequence = state.input_events.front().unwrap().receive_sequence;
                    while state
                        .input_events
                        .front()
                        .is_some_and(|e| e.receive_sequence == sequence)
                    {
                        state.input_events.pop_front();
                        state.input_events_dropped += 1;
                    }
                }
                for mut event in batch {
                    event.event_count = count;
                    state.input_events.push_back(event);
                }
            }
            state.frame = Some(frame);
            self.changed.notify_all();
        }
    }
    fn blueprint_event(&self, event: BlueprintEvent) {
        let received_timestamp_ns = self
            .latest
            .lock()
            .ok()
            .and_then(|state| state.origin)
            .map(|t| t.elapsed().as_nanos() as u64)
            .unwrap_or(0);
        if let Ok(mut events) = self.blueprint_events.lock() {
            events.received_timestamp_ns = received_timestamp_ns;
            if events.push_if_current(event) {
                self.blueprint_event_changed.notify_all();
            }
        }
    }
}
impl XrSession {
    pub fn stats(&self) -> SessionResult<SessionStats> {
        serde_json::from_str(&self.stats_json()?).map_err(|e| SessionError::runtime(e.to_string()))
    }
    pub fn latest_snapshot(&self) -> SessionResult<Option<FrameSnapshot>> {
        Ok(self
            .shared
            .latest
            .lock()
            .map_err(|_| SessionError::runtime("state lock poisoned"))?
            .snapshot())
    }
    /// Before start: None. Disconnect/close retain the domain; restart replaces it.
    pub fn host_clock(&self) -> SessionResult<Option<HostClock>> {
        let state = self
            .shared
            .latest
            .lock()
            .map_err(|_| SessionError::runtime("state lock poisoned"))?;
        Ok(state.origin.map(|_| HostClock {
            time_domain_id: state.time_domain_id.clone(),
            generation: state.generation,
            host_now_ns: state.host_now_ns(),
            running: state.running,
            connected: state.running && state.connected,
        }))
    }
    /// Recompute the age of a cached receipt in the current start's domain.
    /// A closed session can still age receipts; this does not imply freshness.
    pub fn snapshot_age_ns(&self, snapshot: &FrameSnapshot) -> SessionResult<u64> {
        self.frame_age_ns(&snapshot.age_token())
    }
    pub fn frame_age_ns(&self, token: &FrameAgeToken) -> SessionResult<u64> {
        let state = self
            .shared
            .latest
            .lock()
            .map_err(|_| SessionError::runtime("state lock poisoned"))?;
        if state.origin.is_none()
            || token.time_domain_id.is_empty()
            || token.time_domain_id != state.time_domain_id
            || token.generation != state.generation
        {
            return Err(SessionError::invalid("stale host time domain"));
        }
        if token.receive_sequence == 0 || token.receive_sequence > state.receive_sequence {
            return Err(SessionError::invalid("invalid receipt sequence"));
        }
        state
            .host_now_ns()
            .checked_sub(token.received_timestamp_ns)
            .ok_or_else(|| SessionError::invalid("receipt timestamp is in the future"))
    }
    pub fn frame_age_ns_json(&self, payload: &str) -> SessionResult<u64> {
        let token = serde_json::from_str(payload)
            .map_err(|e| SessionError::invalid(format!("invalid age token: {e}")))?;
        self.frame_age_ns(&token)
    }
    pub fn host_clock_json(&self) -> SessionResult<Option<String>> {
        self.host_clock()?
            .map(|clock| {
                serde_json::to_string(&clock).map_err(|e| SessionError::runtime(e.to_string()))
            })
            .transpose()
    }
    pub fn latest_snapshot_json(&self) -> SessionResult<Option<String>> {
        self.latest_snapshot()?
            .map(|snapshot| {
                serde_json::to_string(&snapshot).map_err(|e| SessionError::runtime(e.to_string()))
            })
            .transpose()
    }
    pub fn wait_snapshot(
        &self,
        after_sequence: u64,
        timeout: Option<Duration>,
    ) -> SessionResult<Option<FrameSnapshot>> {
        validate_timeout(timeout)?;
        let state = self
            .shared
            .latest
            .lock()
            .map_err(|_| SessionError::runtime("state lock poisoned"))?;
        let generation = state.generation;
        let pending = |s: &mut LatestState| {
            s.receive_sequence <= after_sequence && s.running && s.generation == generation
        };
        let state = match timeout {
            Some(t) => {
                self.shared
                    .changed
                    .wait_timeout_while(state, t, pending)
                    .map_err(|_| SessionError::runtime("state lock poisoned"))?
                    .0
            }
            None => self
                .shared
                .changed
                .wait_while(state, pending)
                .map_err(|_| SessionError::runtime("state lock poisoned"))?,
        };
        Ok(state
            .snapshot()
            .filter(|s| s.receive_sequence > after_sequence))
    }
    pub fn poll_input_event(&self, timeout: Option<Duration>) -> SessionResult<Option<InputEvent>> {
        validate_timeout(timeout)?;
        let state = self
            .shared
            .latest
            .lock()
            .map_err(|_| SessionError::runtime("state lock poisoned"))?;
        let generation = state.generation;
        let pending = |s: &mut LatestState| {
            s.input_events.is_empty() && s.running && s.generation == generation
        };
        let mut state = match timeout {
            Some(t) => {
                self.shared
                    .changed
                    .wait_timeout_while(state, t, pending)
                    .map_err(|_| SessionError::runtime("state lock poisoned"))?
                    .0
            }
            None => self
                .shared
                .changed
                .wait_while(state, pending)
                .map_err(|_| SessionError::runtime("state lock poisoned"))?,
        };
        Ok(dequeue_input_event(&mut state, generation))
    }
    pub fn poll_input_event_json(
        &self,
        timeout_seconds: Option<f64>,
    ) -> SessionResult<Option<String>> {
        self.poll_input_event(timeout_duration(timeout_seconds)?)?
            .map(|event| {
                serde_json::to_string(&event).map_err(|e| SessionError::runtime(e.to_string()))
            })
            .transpose()
    }
}

// Woken waiters belong to their captured run. Never consume a new run's edge.
fn dequeue_input_event(state: &mut LatestState, generation: u64) -> Option<InputEvent> {
    if state.generation != generation {
        return None;
    }
    let dropped = state.input_events_dropped;
    state.input_events.pop_front().map(|mut event| {
        event.dropped_before = dropped;
        event
    })
}

/// Metadata belongs to the received event, even if polled after reconnect.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlueprintEventEnvelope {
    pub generation: u64,
    pub connection_generation: u64,
    pub received_timestamp_ns: u64,
    pub event: BlueprintEvent,
}
impl XrSession {
    pub fn poll_blueprint_event_envelope(
        &self,
        timeout: Option<Duration>,
    ) -> SessionResult<Option<BlueprintEventEnvelope>> {
        validate_timeout(timeout)?;
        wait_for_blueprint_event(&self.shared, timeout)
    }
}

impl XrSession {
    pub fn streams_status(&self) -> SessionResult<Option<crate::StreamsStatus>> {
        self.streams_status_json()?
            .map(|json| {
                serde_json::from_str(&json).map_err(|e| SessionError::runtime(e.to_string()))
            })
            .transpose()
    }
    pub fn streams_control(&self, control: &StreamsControl) -> SessionResult<()> {
        self.send_streams_control_json(
            &serde_json::to_string(control).map_err(|e| SessionError::invalid(e.to_string()))?,
        )
    }
    pub fn set_blueprint(&self, blueprint: &Blueprint) -> SessionResult<()> {
        self.set_blueprint_json(
            &serde_json::to_string(blueprint).map_err(|e| SessionError::invalid(e.to_string()))?,
        )
    }
    pub fn publish_blueprint_state(&self, state: &BlueprintState) -> SessionResult<()> {
        self.publish_blueprint_state_json(
            &serde_json::to_string(state).map_err(|e| SessionError::invalid(e.to_string()))?,
        )
    }
}

#[cfg(test)]
#[path = "../tests/unit/session_faults.rs"]
mod fault_tests;
