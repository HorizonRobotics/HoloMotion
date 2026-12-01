//! Offline HoloMotion motion clip as a command source (`kind: holomotion_clip`).
//!
//! Reads a HoloMotion motion npz (the format of `deployment/.../motion_data`):
//!
//! | key | shape | |
//! | --- | --- | --- |
//! | `ref_dof_pos` | T x 29 | joint positions, URDF order (== robot order for the G1) |
//! | `ref_global_translation` | T x Nb x 3 | body positions, body 0 = root (pelvis), world, m |
//! | `ref_global_rotation_quat` | T x Nb x 4 | body quaternions **xyzw** |
//! | `fps` (optional) | scalar | must equal `fps` of the source config (default 50) |
//!
//! and emits the 13-frame HoloMotion window of `hd_adapters::holomotion` per tick:
//! rows `[i-1, i, i+1 .. i+11]` with indices clamped to `[0, T-1]` (HoloMotion's
//! offline path clamps future frames to the last frame the same way). Before the FSM
//! is ACTIVE the window of frame 0 is served (so the controller can be activated);
//! on ACTIVE playback starts, one frame per tick; at the end the last frame is held
//! (stationary window) unless `loop: true`. Leaving ACTIVE rewinds to frame 0.
//!
//! ```yaml
//! sources:
//!   clip:
//!     kind: holomotion_clip
//!     role: human
//!     clip: ${HOLODEPLOY_DATA:-~/holodeploy_data}/holomotion_clips/arm_wave.npz  # scripts/holomotion_make_clip.py
//!     fps: 50
//!     loop: false
//! ```
//!
//! The clip is loaded when the source is built; `poll` only copies pre-loaded rows.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use hd_core::config::{as_f64, ValueExt};
use hd_adapters::holomotion::{CURRENT_INDEX, ROOT_DIM, WINDOW_FRAMES};
use hd_core::{Array2, CommandFrame, CommandSource, RobotState, SourceOutput, SourceRole};
use serde_yaml::Value;

/// qpos rows `[root_pos, root_quat_wxyz, dof]` of a clip.
#[derive(Clone, Debug)]
pub struct MotionClip {
    pub num_joints: usize,
    pub fps: f64,
    /// T rows of 7 + N values
    pub rows: Vec<Vec<f64>>,
}

impl MotionClip {
    pub fn load(path: &Path, expected_fps: f64) -> Result<Self> {
        let a = hd_io::npz::read_npz(path).with_context(|| format!("reading {}", path.display()))?;
        let get = |k: &str| a.get(k).ok_or_else(|| anyhow!("{}: missing key '{k}'", path.display()));
        let dof = get("ref_dof_pos")?;
        let tr = get("ref_global_translation")?;
        let rot = get("ref_global_rotation_quat")?;
        if dof.shape.len() != 2 || dof.shape[0] == 0 {
            bail!("{}: ref_dof_pos must be T x N, got {:?}", path.display(), dof.shape);
        }
        let (t, n) = (dof.shape[0], dof.shape[1]);
        if tr.shape.len() != 3 || tr.shape[0] != t || tr.shape[2] != 3 || tr.shape[1] == 0 {
            bail!("{}: ref_global_translation must be {t} x Nb x 3, got {:?}", path.display(), tr.shape);
        }
        if rot.shape.len() != 3 || rot.shape[0] != t || rot.shape[2] != 4 || rot.shape[1] == 0 {
            bail!("{}: ref_global_rotation_quat must be {t} x Nb x 4 (xyzw), got {:?}", path.display(), rot.shape);
        }
        let fps = match a.get("fps") {
            Some(f) => f.first_f64().ok_or_else(|| anyhow!("{}: bad fps", path.display()))?,
            None => expected_fps,
        };
        if (fps - expected_fps).abs() > 1e-6 {
            bail!("{}: clip fps {fps} != {expected_fps} (resampling is not supported)", path.display());
        }
        let (d, p, q) = (dof.to_f64_vec(), tr.to_f64_vec(), rot.to_f64_vec());
        let (nb_t, nb_r) = (tr.shape[1], rot.shape[1]);
        let rows: Vec<Vec<f64>> = (0..t)
            .map(|i| {
                let pos = &p[i * nb_t * 3..i * nb_t * 3 + 3];
                let xyzw = &q[i * nb_r * 4..i * nb_r * 4 + 4];
                let mut r = Vec::with_capacity(ROOT_DIM + n);
                r.extend_from_slice(pos);
                r.extend_from_slice(&[xyzw[3], xyzw[0], xyzw[1], xyzw[2]]);
                r.extend_from_slice(&d[i * n..(i + 1) * n]);
                r
            })
            .collect();
        if !rows.iter().flatten().all(|v| v.is_finite()) {
            bail!("{}: clip contains non-finite values", path.display());
        }
        Ok(Self { num_joints: n, fps, rows })
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Clip row of window row `k` when the current frame is `i` (clamped to the clip).
    pub fn window_index(&self, i: usize, k: usize) -> usize {
        (i + k).saturating_sub(CURRENT_INDEX).min(self.rows.len() - 1)
    }

    /// Write the window of current frame `i` into `frame`.
    pub fn write_window(&self, i: usize, frame: &mut CommandFrame) {
        let n = self.num_joints;
        let mut j = Array2::zeros(WINDOW_FRAMES, n);
        let mut r = Array2::zeros(WINDOW_FRAMES, ROOT_DIM);
        for k in 0..WINDOW_FRAMES {
            let row = &self.rows[self.window_index(i, k)];
            r.row_mut(k).copy_from_slice(&row[..ROOT_DIM]);
            j.row_mut(k).copy_from_slice(&row[ROOT_DIM..]);
        }
        frame.joint_reference = Some(j);
        frame.root_reference = Some(r);
        frame.reference_dt = 1.0 / self.fps;
    }
}

/// `kind: holomotion_clip` command source.
pub struct HoloMotionClipSource {
    name: String,
    role: SourceRole,
    clip: MotionClip,
    looping: bool,
    playing: bool,
    i: usize,
}

impl HoloMotionClipSource {
    pub fn from_value(name: &str, cfg: &Value) -> Result<Self> {
        let role = match cfg.str_or("role", "human") {
            "human" => SourceRole::Human,
            "policy" => SourceRole::Policy,
            r => bail!("source {name}: role must be human|policy, got {r}"),
        };
        let clip = cfg.at("clip").and_then(Value::as_str).ok_or_else(|| anyhow!("source {name}: needs `clip`"))?;
        let path = hd_core::config::resolve_path(&hd_core::config::expand_str(clip));
        let fps = cfg.at("fps").and_then(as_f64).unwrap_or(50.0);
        let clip = MotionClip::load(&path, fps).with_context(|| format!("source {name}"))?;
        Ok(Self { name: name.into(), role, clip, looping: cfg.bool_or("loop", false), playing: false, i: 0 })
    }

    pub fn clip(&self) -> &MotionClip {
        &self.clip
    }
}

impl CommandSource for HoloMotionClipSource {
    fn name(&self) -> &str {
        &self.name
    }

    fn role(&self) -> SourceRole {
        self.role
    }

    fn poll(&mut self, _state: Option<&RobotState>, now_ns: i64) -> SourceOutput {
        let n = self.clip.len();
        let cur = if self.playing {
            if self.i >= n && self.looping {
                self.i = 0;
            }
            let c = self.i.min(n - 1);
            self.i += 1;
            c
        } else {
            0
        };
        let mut f = CommandFrame { stamp_ns: now_ns, source: self.name.clone(), ..Default::default() };
        let done = self.playing && !self.looping && self.i > n;
        // past the end: every row = last frame (stationary, zero velocity; HoloMotion
        // would switch to its velocity policy here, which is not ported)
        self.clip.write_window(if done { n - 1 + WINDOW_FRAMES } else { cur }, &mut f);
        let info = if done { format!("done {n}/{n} (holding last frame)") } else { format!("{}/{n}", cur + 1) };
        SourceOutput {
            frame: Some(f),
            events: vec![],
            active: true,
            engaged: false,
            info: BTreeMap::from([("holomotion_clip".into(), info)]),
            ..Default::default()
        }
    }

    fn notify_fsm(&mut self, mode: &str) {
        if mode == "ACTIVE" {
            // frame 0 was served on the activation tick already
            self.playing = true;
            self.i = 1;
        } else {
            self.playing = false;
            self.i = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hd_io::NdArray;

    fn write_clip(dir: &Path, t: usize) -> std::path::PathBuf {
        let n = 29;
        let dof: Vec<f64> = (0..t * n).map(|k| (k / n) as f64 * 0.01).collect();
        let tr: Vec<f64> = (0..t).flat_map(|i| [i as f64 * 0.01, 0.0, 0.79, 9.0, 9.0, 9.0]).collect();
        let rot: Vec<f64> = (0..t).flat_map(|_| [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).collect();
        let mut a = hd_io::FlatArrays::new();
        a.insert("ref_dof_pos".into(), NdArray::f32_from_f64(&[t, n], &dof));
        a.insert("ref_global_translation".into(), NdArray::f32_from_f64(&[t, 2, 3], &tr));
        a.insert("ref_global_rotation_quat".into(), NdArray::f32_from_f64(&[t, 2, 4], &rot));
        let p = dir.join("c.npz");
        hd_io::npz::write_npz(&p, &a).unwrap();
        p
    }

    #[test]
    fn clip_windows_clamp_and_playback() {
        let dir = tempfile::tempdir().unwrap();
        let p = write_clip(dir.path(), 20);
        let cfg: Value = serde_yaml::from_str(&format!("kind: holomotion_clip\nclip: {}", p.display())).unwrap();
        let mut s = HoloMotionClipSource::from_value("clip", &cfg).unwrap();
        assert_eq!(s.clip().len(), 20);
        let win = |o: &SourceOutput| {
            let f = o.frame.as_ref().unwrap();
            let (j, r) = hd_adapters::holomotion::window_of(f, 29).unwrap().unwrap();
            assert_eq!(&r.row(0)[3..7], &[1.0, 0.0, 0.0, 0.0]); // xyzw -> wxyz
            (0..WINDOW_FRAMES).map(|k| (j.row(k)[0] * 100.0).round() as usize).collect::<Vec<_>>()
        };
        // before ACTIVE: frame 0 window, past clamped to 0
        assert_eq!(win(&s.poll(None, 0))[..3], [0, 0, 1]);
        s.notify_fsm("ACTIVE");
        let w = win(&s.poll(None, 0));
        assert_eq!(w[0..3], [0, 1, 2]);
        assert_eq!(w[12], 12);
        for _ in 0..30 {
            s.poll(None, 0);
        }
        assert_eq!(win(&s.poll(None, 0)), vec![19; 13]); // end: stationary window
        s.notify_fsm("HOLD");
        assert_eq!(win(&s.poll(None, 0))[1], 0);
        let missing: Value = serde_yaml::from_str("kind: holomotion_clip\nclip: /nonexistent.npz").unwrap();
        assert!(HoloMotionClipSource::from_value("clip", &missing).is_err());
    }
}
