use std::collections::BTreeMap;

use anyhow::{anyhow, ensure, Result};
use hd_core::config::{resolve_path, ValueExt};
use hd_core::{
    Array2, CommandFrame, CommandSource, ReferenceIdentity, RobotState, SourceOutput, SourceRole,
};
use serde_yaml::Value;

use crate::holomotion_clip::MotionClip;

const KEY: &str = "supermimic_reference_v1";
const DIM: usize = 1334;

pub struct SuperMimicClipSource {
    name: String,
    clip: MotionClip,
    reference: Option<Vec<f64>>,
    heft_references: Vec<(&'static str, Vec<f64>)>,
    playing: bool,
    index: usize,
    done: bool,
}

impl SuperMimicClipSource {
    pub fn from_value(name: &str, cfg: &Value) -> Result<Self> {
        ensure!(
            cfg.str_or("role", "human") == "human",
            "SuperMimic offline clips require role=human"
        );
        ensure!(
            !cfg.bool_or("loop", false),
            "SuperMimic looping is not validated; use separate episodes"
        );
        ensure!(cfg.f64_or("fps", 50.) == 50., "SuperMimic requires 50 Hz");
        let path = resolve_path(cfg.str_or("clip", ""));
        let expected = cfg.str_or("sha256", "");
        ensure!(
            expected.len() == 64 && hd_core::sha256_file(&path)? == expected,
            "prepared SuperMimic clip SHA-256 mismatch or missing pin"
        );
        let clip = MotionClip::load(&path, 50.)?;
        ensure!(
            clip.num_joints == 29 && clip.len() >= 2,
            "SuperMimic requires at least two frames and 29 joints"
        );
        let arrays = hd_io::npz::read_npz(&path)?;
        let schema = arrays
            .get("supermimic_schema_version")
            .ok_or_else(|| anyhow!("clip lacks SuperMimic schema version"))?;
        ensure!(
            schema.to_f64_vec() == vec![1.],
            "unsupported SuperMimic clip schema"
        );
        let reference = arrays
            .get(KEY)
            .map(|values| -> Result<Vec<f64>> {
                ensure!(
                    values.shape == vec![clip.len(), DIM],
                    "SuperMimic reference shape mismatch"
                );
                let reference = values.to_f64_vec();
                ensure!(
                    reference.iter().all(|value| value.is_finite()),
                    "nonfinite SuperMimic reference"
                );
                Ok(reference)
            })
            .transpose()?;
        let mut heft_references = Vec::new();
        for (_, key) in hd_core::heft_reference::LAYOUTS {
            if let Some(values) = arrays.get(key) {
                ensure!(
                    values.shape == vec![clip.len(), hd_core::heft_reference::DIM],
                    "HEFT reference shape mismatch for {key}"
                );
                let data = values.to_f64_vec();
                ensure!(
                    data.iter().all(|value| value.is_finite()),
                    "nonfinite HEFT reference for {key}"
                );
                heft_references.push((key, data));
            }
        }
        ensure!(
            reference.is_some() || !heft_references.is_empty(),
            "clip lacks a supported SuperMimic reference"
        );
        Ok(Self {
            name: name.into(),
            clip,
            reference,
            heft_references,
            playing: false,
            index: 0,
            done: false,
        })
    }

    pub fn len(&self) -> usize {
        self.clip.len()
    }
    pub fn is_empty(&self) -> bool {
        self.clip.len() == 0
    }
}

impl CommandSource for SuperMimicClipSource {
    fn name(&self) -> &str {
        &self.name
    }
    fn role(&self) -> SourceRole {
        SourceRole::Human
    }
    fn poll(&mut self, _state: Option<&RobotState>, now_ns: i64) -> SourceOutput {
        let current = self.index.min(self.clip.len() - 1);
        let row = &self.clip.rows[current];
        let mut frame = CommandFrame {
            stamp_ns: now_ns,
            source: self.name.clone(),
            joint_reference: Some(Array2::new(1, 29, row[7..].to_vec())),
            root_reference: Some(Array2::new(1, 7, row[..7].to_vec())),
            reference_identity: ReferenceIdentity {
                frame_index: Some(current as i64),
                ..Default::default()
            },
            extras: BTreeMap::new(),
            ..Default::default()
        };
        if let Some(reference) = &self.reference {
            frame.extras.insert(
                KEY.into(),
                reference[current * DIM..(current + 1) * DIM].to_vec(),
            );
        }
        for (key, reference) in &self.heft_references {
            let dim = hd_core::heft_reference::DIM;
            frame.extras.insert(
                (*key).into(),
                reference[current * dim..(current + 1) * dim].to_vec(),
            );
        }
        let mut events = vec![];
        if self.playing {
            if self.index >= self.clip.len() && !self.done {
                events.push("hold".into());
                self.done = true;
            }
            self.index += 1;
        }
        SourceOutput {
            frame: Some(frame),
            events,
            active: true,
            engaged: false,
            ..Default::default()
        }
    }
    fn notify_fsm(&mut self, mode: &str) {
        if mode == "ACTIVE" {
            if !self.playing {
                self.playing = true;
                self.index = 1;
                self.done = false;
            }
        } else {
            self.playing = false;
            self.index = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hd_io::NdArray;

    fn fixture(directory: &std::path::Path) -> Value {
        let mut arrays = hd_io::FlatArrays::new();
        arrays.insert(
            "ref_dof_pos".into(),
            NdArray::f32_from_f64(&[3, 29], &[0.; 87]),
        );
        arrays.insert(
            "ref_global_translation".into(),
            NdArray::f32_from_f64(&[3, 1, 3], &[0., 0., 0.793, 0., 0., 0.793, 0., 0., 0.793]),
        );
        arrays.insert(
            "ref_global_rotation_quat".into(),
            NdArray::f32_from_f64(
                &[3, 1, 4],
                &[0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.],
            ),
        );
        arrays.insert(
            KEY.into(),
            NdArray::f32_from_f64(&[3, DIM], &vec![0.; 3 * DIM]),
        );
        arrays.insert(
            "supermimic_schema_version".into(),
            NdArray::f32_from_f64(&[1], &[1.]),
        );
        let path = directory.join("clip.npz");
        hd_io::npz::write_npz(&path, &arrays).unwrap();
        let hash = hd_core::sha256_file(&path).unwrap();
        serde_yaml::from_str(&format!("clip: {}\nsha256: '{hash}'", path.display())).unwrap()
    }

    #[test]
    fn independent_playback_stops_at_end_and_rewinds() {
        let directory = tempfile::tempdir().unwrap();
        let config = fixture(directory.path());
        let mut source = SuperMimicClipSource::from_value("clip", &config).unwrap();
        assert_eq!(
            source
                .poll(None, 0)
                .frame
                .unwrap()
                .reference_identity
                .frame_index,
            Some(0)
        );
        source.notify_fsm("ACTIVE");
        assert_eq!(
            source
                .poll(None, 20_000_000)
                .frame
                .unwrap()
                .reference_identity
                .frame_index,
            Some(1)
        );
        assert!(source.poll(None, 40_000_000).events.is_empty());
        assert_eq!(source.poll(None, 60_000_000).events, vec!["hold"]);
        assert!(source.poll(None, 80_000_000).events.is_empty());
        source.notify_fsm("HOLD");
        assert_eq!(
            source
                .poll(None, 100_000_000)
                .frame
                .unwrap()
                .reference_identity
                .frame_index,
            Some(0)
        );
    }

    #[test]
    fn heft_only_prepared_clip_uses_distinct_reference_key() {
        let directory = tempfile::tempdir().unwrap();
        let mut arrays = hd_io::FlatArrays::new();
        arrays.insert(
            "ref_dof_pos".into(),
            NdArray::f32_from_f64(&[3, 29], &[0.; 87]),
        );
        arrays.insert(
            "ref_global_translation".into(),
            NdArray::f32_from_f64(&[3, 1, 3], &[0., 0., 0.793, 0., 0., 0.793, 0., 0., 0.793]),
        );
        arrays.insert(
            "ref_global_rotation_quat".into(),
            NdArray::f32_from_f64(
                &[3, 1, 4],
                &[0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.],
            ),
        );
        arrays.insert(
            "supermimic_schema_version".into(),
            NdArray::f32_from_f64(&[1], &[1.]),
        );
        for (_, key) in hd_core::heft_reference::LAYOUTS {
            arrays.insert(
                key.into(),
                NdArray::f32_from_f64(
                    &[3, hd_core::heft_reference::DIM],
                    &vec![0.; 3 * hd_core::heft_reference::DIM],
                ),
            );
            let path = directory.path().join("heft.npz");
            hd_io::npz::write_npz(&path, &arrays).unwrap();
            let hash = hd_core::sha256_file(&path).unwrap();
            let cfg = serde_yaml::from_str(&format!(
                "clip: {}\nsha256: '{hash}'", path.display(),
            ))
            .unwrap();
            let mut source = SuperMimicClipSource::from_value("clip", &cfg).unwrap();
            let frame = source.poll(None, 0).frame.unwrap();
            assert_eq!(frame.extras[key].len(), hd_core::heft_reference::DIM);
            assert_eq!(frame.extras.len(), 1);
            arrays.remove(key);
        }
    }

    #[test]
    fn checksum_rate_and_loop_are_fail_closed() {
        let directory = tempfile::tempdir().unwrap();
        let config = fixture(directory.path());
        for (key, value) in [
            ("sha256", Value::String("0".repeat(64))),
            ("fps", Value::Number(100.into())),
            ("loop", Value::Bool(true)),
        ] {
            let mut invalid = config.clone();
            invalid
                .as_mapping_mut()
                .unwrap()
                .insert(Value::String(key.into()), value);
            assert!(SuperMimicClipSource::from_value("clip", &invalid).is_err());
        }
    }
}
