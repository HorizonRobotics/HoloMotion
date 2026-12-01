//! rpath for the Unitree DDS shared libraries (libddsc / libddscxx) so that the
//! extension module imports, and its unit tests run, without `LD_LIBRARY_PATH`. The directory comes from
//! hd-hal-unitree's `links` metadata (`DEP_UNITREE_SDK2_DDS_LIB_DIR`).
//!
//! Also embeds a source fingerprint (`SOURCE_FINGERPRINT`, `SOURCE_DIRS`): sha256 over the
//! Cargo.toml / build.rs / src / csrc files of every local crate the extension is built from
//! (hd-py and its path/workspace dependencies, transitively). `holodeploy.rs.
//! extension_staleness()` recomputes it from the checkout, so a stale `maturin develop`
//! build is reported as such instead of failing parity tests in confusing ways.

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn main() {
    if let Ok(dir) = std::env::var("DEP_UNITREE_SDK2_DDS_LIB_DIR") {
        // extension module and the lib unit-test executable (`cargo test -p hd-py`) alike
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
    println!("cargo:rerun-if-env-changed=DEP_UNITREE_SDK2_DDS_LIB_DIR");

    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.join("../..").canonicalize().unwrap(); // rust/
    let ws = workspace_paths(&root);
    let mut dirs = BTreeSet::new();
    let mut todo = vec![manifest.canonicalize().unwrap()];
    while let Some(dir) = todo.pop() {
        if !dirs.insert(dir.clone()) {
            continue;
        }
        for dep in local_deps(&dir, &ws) {
            todo.push(dep);
        }
    }
    let rel: Vec<String> = dirs.iter().map(|d| rel_path(&root, d)).collect();
    let mut hasher = Sha256::new();
    for (path, file) in source_files(&root, &dirs) {
        hasher.update(path.as_bytes());
        hasher.update([0u8]);
        hasher.update(std::fs::read(&file).unwrap());
        hasher.update([0u8]);
    }
    for d in &dirs {
        println!("cargo:rerun-if-changed={}", d.display());
    }
    let hex: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    println!("cargo:rustc-env=HD_PY_SOURCE_FINGERPRINT={hex}");
    println!("cargo:rustc-env=HD_PY_SOURCE_DIRS={}", rel.join(";"));
}

fn rel_path(root: &Path, p: &Path) -> String {
    p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/")
}

/// `[workspace.dependencies]` entries with a `path`.
fn workspace_paths(root: &Path) -> BTreeMap<String, PathBuf> {
    let text = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let mut out = BTreeMap::new();
    let mut section = String::new();
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            section = l.to_string();
        } else if section == "[workspace.dependencies]" {
            if let (Some(name), Some(path)) = (dep_name(l), path_value(l)) {
                out.insert(name, root.join(path).canonicalize().unwrap());
            }
        }
    }
    out
}

/// Local crates in `[dependencies]` / `[build-dependencies]` / `[target.*.dependencies]`.
fn local_deps(dir: &Path, ws: &BTreeMap<String, PathBuf>) -> Vec<PathBuf> {
    let text = std::fs::read_to_string(dir.join("Cargo.toml")).unwrap();
    let mut out = Vec::new();
    let mut active = false;
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            active = l == "[dependencies]" || l == "[build-dependencies]"
                || (l.starts_with("[target.") && l.ends_with(".dependencies]"));
        } else if active {
            let Some(name) = dep_name(l) else { continue };
            if let Some(path) = path_value(l) {
                out.push(dir.join(path).canonicalize().unwrap());
            } else if l.contains("workspace") {
                if let Some(p) = ws.get(&name) {
                    out.push(p.clone());
                }
            }
        }
    }
    out
}

fn dep_name(l: &str) -> Option<String> {
    let name: String = l.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
    (!name.is_empty() && !l.starts_with('#')).then_some(name)
}

fn path_value(l: &str) -> Option<String> {
    let i = l.find("path")?;
    let rest = &l[i + 4..];
    let rest = rest.trim_start().strip_prefix('=')?.trim_start().strip_prefix('"')?;
    Some(rest[..rest.find('"')?].to_string())
}

/// (relative path, file) of the fingerprinted files, sorted by relative path.
fn source_files(root: &Path, dirs: &BTreeSet<PathBuf>) -> Vec<(String, PathBuf)> {
    let mut files = Vec::new();
    for d in dirs {
        for name in ["Cargo.toml", "build.rs"] {
            let f = d.join(name);
            if f.is_file() {
                files.push((rel_path(root, &f), f));
            }
        }
        for sub in ["src", "csrc"] {
            walk(&d.join(sub), root, &mut files);
        }
    }
    files.sort();
    files
}

fn walk(dir: &Path, root: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, root, out);
        } else if p.is_file() {
            out.push((rel_path(root, &p), p));
        }
    }
}
