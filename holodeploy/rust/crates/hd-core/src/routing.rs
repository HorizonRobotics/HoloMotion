//! Optional actuator routing after arbitration and successful body execution.
use crate::CommandFrame;
use anyhow::Result;
use std::collections::BTreeMap;

/// Implementations must queue only, never block the control thread. A disabled
/// tick revokes queued commands; independent actuator arming/watchdogs still apply.
pub trait CommandRouter: Send {
    fn start(&mut self) -> Result<()> {
        Ok(())
    }
    fn route(&mut self, frame: &CommandFrame, enabled: bool, now_ns: i64) -> Result<()>;
    fn stats(&self) -> BTreeMap<String, f64> {
        BTreeMap::new()
    }
    fn close(&mut self) {}
}
