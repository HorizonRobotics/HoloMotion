//! Task identity and observation-anchored chunk provenance, independent of model SDKs.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, RwLock};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskContext {
    pub version: u32,
    pub id: String,
    pub revision: i64,
    pub instruction: String,
}
impl TaskContext {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.version == 1, "unsupported task context version");
        ensure!(
            !self.id.trim().is_empty() && self.id.len() <= 256,
            "invalid task id"
        );
        ensure!(self.revision >= 0, "task revision must be nonnegative");
        ensure!(
            !self.instruction.trim().is_empty() && self.instruction.len() <= 65536,
            "task instruction must be nonempty and bounded"
        );
        Ok(())
    }
}

/// Clone this handle before injecting a client. Revisions increase across *all*
/// task changes, including returning to a previous task. Updating never opens IO.
#[derive(Clone, Debug, Default)]
pub struct TaskContextHandle(Arc<RwLock<Option<TaskContext>>>);
impl TaskContextHandle {
    pub fn get(&self) -> Option<TaskContext> {
        self.0.read().unwrap().clone()
    }
    pub fn set(&self, task: TaskContext) -> Result<()> {
        task.validate()?;
        let mut current = self.0.write().unwrap();
        if current.as_ref() == Some(&task) {
            return Ok(());
        }
        ensure!(
            current
                .as_ref()
                .is_none_or(|old| task.revision > old.revision),
            "task changes require an increasing revision"
        );
        *current = Some(task);
        Ok(())
    }
}

/// The producer decodes a complete chunk against this observation before queuing.
/// This is provenance, not a hardware acknowledgement or an RTC guarantee.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionContext {
    pub version: u32,
    pub generation: i64,
    pub request_seq: i64,
    pub observation_stamp_ns: i64,
    pub task: Option<TaskContext>,
    pub sample_index: usize,
    pub chunk_len: usize,
}
impl ActionContext {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.version == 1 && self.generation >= 0 && self.request_seq >= 0,
            "invalid chunk context version or identity"
        );
        ensure!(
            (1..=1024).contains(&self.chunk_len) && self.sample_index < self.chunk_len,
            "invalid chunk sample index/length"
        );
        if let Some(task) = &self.task {
            task.validate()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn task_revisions_do_not_reuse_old_queue_identity() {
        let h = TaskContextHandle::default();
        let t = TaskContext {
            version: 1,
            id: "pick".into(),
            revision: 0,
            instruction: "pick object".into(),
        };
        h.set(t.clone()).unwrap();
        h.set(t.clone()).unwrap();
        let mut changed = t.clone();
        changed.instruction = "place object".into();
        assert!(h.set(changed.clone()).is_err());
        changed.revision = 1;
        h.set(changed).unwrap();
        assert!(h.set(t).is_err());
        assert_eq!(h.clone().get().unwrap().revision, 1);
    }
}
