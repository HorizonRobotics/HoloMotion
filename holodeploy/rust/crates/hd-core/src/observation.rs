//! Sensor snapshots for asynchronous brains. Providers must not access actuators.
use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{bail, Result};

/// A captured image, with source clocks preserved independently of the runtime clock.
#[derive(Clone, Debug)]
pub struct ImageSample {
    pub sequence: u64,
    pub capture_mono_ns: i64,
    pub capture_wall_ns: i64,
    /// Identifies the host/boot owning capture_mono_ns.
    pub clock_id: String,
    pub frame_id: String,
    pub width: u32,
    pub height: u32,
    pub encoding: String,
    pub data: Arc<[u8]>,
}

#[derive(Clone, Debug)]
pub struct HandSample {
    pub sequence: u64,
    pub capture_mono_ns: i64,
    pub capture_wall_ns: i64,
    pub clock_id: String,
    pub joints: Vec<f64>,
    pub connected: bool,
    pub armed: bool,
}

/// Only fresh samples belong in a snapshot; absence must not be filled with old data.
#[derive(Clone, Debug, Default)]
pub struct ObservationSnapshot {
    pub snapshot_mono_ns: i64,
    pub images: BTreeMap<String, ImageSample>,
    pub hands: BTreeMap<String, HandSample>,
}

impl ObservationSnapshot {
    pub fn require_images(&self, names: &[String]) -> Result<()> {
        for name in names {
            if !self.images.contains_key(name) {
                bail!("observation image '{name}' is missing, stale or invalid");
            }
        }
        Ok(())
    }
}

/// Called from a brain worker, never from the control thread. Custom providers may
/// use their own clock translation, but must preserve source clocks and freshness.
pub trait ObservationProvider: Send + Sync {
    fn start(&self) -> Result<()> {
        Ok(())
    }
    fn stop(&self) {}
    fn snapshot(&self) -> Result<ObservationSnapshot>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_image_is_explicit() {
        let empty = ObservationSnapshot::default();
        assert!(empty.require_images(&["head_left".into()]).is_err());
        assert!(empty.require_images(&[]).is_ok());
    }
}
