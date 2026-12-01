//! Complete model bundle identity. Planning validates declarations; loading verifies files.
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelAsset {
    pub id: String,
    /// weights, processor, statistics, tokenizer, metadata, robot_description, etc.
    pub role: String,
    pub path: PathBuf,
    pub sha256: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssetLocation {
    Local,
    External,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssetManifest {
    pub version: u32,
    pub location: AssetLocation,
    pub backend: String,
    /// Exact deployment requirements, e.g. torch, CUDA, engine ABI, embodiment.
    pub requirements: BTreeMap<String, String>,
    pub files: Vec<ModelAsset>,
}
impl AssetManifest {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.version == 1 && !self.backend.trim().is_empty(),
            "invalid asset manifest version/backend"
        );
        ensure!(!self.files.is_empty(), "asset manifest must contain files");
        ensure!(
            self.requirements
                .iter()
                .all(|(k, v)| !k.is_empty() && !v.is_empty()),
            "empty backend requirement"
        );
        for (i, f) in self.files.iter().enumerate() {
            ensure!(
                !f.id.is_empty() && !f.role.is_empty() && !f.path.as_os_str().is_empty(),
                "invalid model asset"
            );
            ensure!(
                !self.files[..i].iter().any(|old| old.id == f.id),
                "duplicate asset id {}",
                f.id
            );
            ensure!(
                f.sha256.len() == 64 && f.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "asset {} needs pinned SHA-256",
                f.id
            );
        }
        Ok(())
    }
    /// Paths and ownership are host-local; identity includes all roles, hashes and requirements.
    pub fn accepts(&self, actual: &Self) -> Result<()> {
        self.validate()?;
        actual.validate()?;
        ensure!(
            self.backend == actual.backend && self.requirements == actual.requirements,
            "model backend/requirements mismatch"
        );
        ensure!(
            self.files.len() == actual.files.len()
                && self
                    .files
                    .iter()
                    .all(|f| actual.files.iter().any(|a| a.id == f.id
                        && a.role == f.role
                        && a.sha256.eq_ignore_ascii_case(&f.sha256))),
            "model bundle asset identity mismatch"
        );
        Ok(())
    }
    pub fn verify_local(&self, base: &Path) -> Result<()> {
        self.validate()?;
        if self.location == AssetLocation::External {
            return Ok(());
        }
        for f in &self.files {
            let path = base.join(&f.path);
            let actual = crate::sha256_file(&path)
                .with_context(|| format!("asset {}: {}", f.id, path.display()))?;
            ensure!(
                actual.eq_ignore_ascii_case(&f.sha256),
                "asset {} SHA-256 mismatch",
                f.id
            );
        }
        Ok(())
    }
    /// Backend implementations call this before loading their engine. Core never loads a framework.
    pub fn check_backend(&self, backend: &str, available: &BTreeMap<String, String>) -> Result<()> {
        self.validate()?;
        ensure!(
            self.backend == backend
                && self
                    .requirements
                    .iter()
                    .all(|(k, v)| available.get(k) == Some(v)),
            "model backend environment does not satisfy manifest"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bundle_pins_cover_processors_and_backend_without_host_path_coupling() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("statistics.json");
        std::fs::write(&path, b"stats").unwrap();
        let mut m = AssetManifest {
            version: 1,
            location: AssetLocation::Local,
            backend: "fake".into(),
            requirements: BTreeMap::from([("abi".into(), "1".into())]),
            files: vec![ModelAsset {
                id: "stats".into(),
                role: "statistics".into(),
                path: path.clone(),
                sha256: crate::sha256_file(&path).unwrap(),
            }],
        };
        m.verify_local(d.path()).unwrap();
        m.check_backend("fake", &m.requirements).unwrap();
        assert!(m.check_backend("onnx", &m.requirements).is_err());
        let mut external = m.clone();
        external.location = AssetLocation::External;
        external.files[0].path = "/remote/stats".into();
        m.accepts(&external).unwrap();
        external.verify_local(d.path()).unwrap();
        external.files[0].sha256 = "a".repeat(64);
        assert!(m.accepts(&external).is_err());
        std::fs::write(&path, b"other").unwrap();
        assert!(m.verify_local(d.path()).is_err());
        m.files.push(m.files[0].clone());
        assert!(m.validate().is_err());
    }
}
