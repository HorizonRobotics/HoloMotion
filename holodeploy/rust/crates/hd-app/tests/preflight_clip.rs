use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use hd_io::NdArray;

fn write_clip(directory: &Path, joints: usize, fps: f64, finite: bool) -> PathBuf {
    let mut arrays = BTreeMap::new();
    let mut positions = vec![0.0; joints];
    if !finite {
        positions[0] = f64::NAN;
    }
    arrays.insert("ref_dof_pos".into(), NdArray::f32_from_f64(&[1, joints], &positions));
    arrays.insert("ref_global_translation".into(), NdArray::f32_from_f64(&[1, 1, 3], &[0.0, 0.0, 0.79]));
    arrays.insert("ref_global_rotation_quat".into(), NdArray::f32_from_f64(&[1, 1, 4], &[0.0, 0.0, 0.0, 1.0]));
    arrays.insert("fps".into(), NdArray::f32_from_f64(&[1], &[fps]));
    let path = directory.join("clip.npz");
    hd_io::npz::write_npz(&path, &arrays).unwrap();
    path
}

fn preflight(directory: &Path, clip: &Path) -> (bool, String) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let profile = directory.join("profile.json");
    let config = serde_json::json!({
        "defaults": {"robot": root.join("configs/robots/unitree_g1.yaml")},
        "controller": {"kind": "hold"},
        "hal": {"kind": "null"},
        "sources": {"clip": {"kind": "holomotion_clip", "clip": clip, "fps": 50}},
        "recording": {"enabled": false},
        "episode_server": {"enabled": false}
    });
    std::fs::write(&profile, serde_json::to_vec(&config).unwrap()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_holodeploy-rs"))
        .arg("preflight").arg(&profile).output().unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    (output.status.success(), text)
}

#[test]
fn preflight_validates_clips_without_starting_a_runtime() {
    for (joints, fps, finite, expected) in [
        (29, 50.0, true, true),
        (28, 50.0, true, false),
        (29, 30.0, true, false),
        (29, 50.0, false, false),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let clip = write_clip(directory.path(), joints, fps, finite);
        let (success, output) = preflight(directory.path(), &clip);
        assert_eq!(success, expected, "{output}");
        let status = if expected { "PASS" } else { "FAIL" };
        assert!(output.contains(&format!("[{status}] source clip: motion clip")), "{output}");
    }
}

#[test]
fn preflight_rejects_missing_or_unreadable_clips() {
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("missing.npz");
    let (success, output) = preflight(directory.path(), &clip);
    assert!(!success && output.contains("[FAIL] source clip: motion clip"), "{output}");
    std::fs::write(&clip, b"not a motion npz").unwrap();
    let (success, output) = preflight(directory.path(), &clip);
    assert!(!success && output.contains("[FAIL] source clip: motion clip"), "{output}");
}
