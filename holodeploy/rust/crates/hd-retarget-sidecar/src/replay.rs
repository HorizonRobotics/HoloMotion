//! Deterministic offline replay (`holodeploy-retarget-rs --replay IN.npz --replay-out OUT.npz`):
//! one `Retargeter::retarget` call per input frame, in order, with `reset` before the
//! frames flagged in `reset` - the same call sequence `scripts/retarget_ab.py replay`
//! gives the Python `HoloRetargeter`, so differences come from the implementation alone.
//!
//! IN: `body_poses` f32/f64 [N, 24, 7] (PICO frame, xyzw), optional `reset` [N] (bool or
//! integer; frame 0 always starts a fresh sequence). OUT: `qpos` f32 [N, 36] (root xyz,
//! root quat wxyz, 29 dof), `retarget_us` f64 [N], `accepted` u8 [N] (LM step accepted).

use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use hd_protocol::ndarray::{DType, FlatArrays, NdArray};
use hd_protocol::npz::{read_npz, write_npz};
use hd_retarget::{BodyPoses, Retargeter, QPOS_DIM};

pub struct ReplayInput {
    pub body_poses: Vec<BodyPoses>,
    pub reset: Vec<bool>,
}

pub struct ReplayOutput {
    pub qpos: Vec<[f32; QPOS_DIM]>,
    pub retarget_us: Vec<f64>,
    pub accepted: Vec<u8>,
}

pub fn read_input(path: &Path) -> Result<ReplayInput> {
    let a = read_npz(path).with_context(|| format!("reading {}", path.display()))?;
    let bp = a
        .get("body_poses")
        .context("replay input has no body_poses")?;
    if bp.shape.len() != 3
        || bp.shape[1] != 24
        || bp.shape[2] != 7
        || !matches!(bp.dtype, DType::F32 | DType::F64)
    {
        bail!(
            "body_poses must be float [N, 24, 7], got {:?} {:?}",
            bp.dtype,
            bp.shape
        );
    }
    let n = bp.shape[0];
    let v = bp.to_f64_vec();
    let body_poses = (0..n)
        .map(|i| std::array::from_fn(|j| std::array::from_fn(|k| v[(i * 24 + j) * 7 + k] as f32)))
        .collect();
    let mut reset = vec![false; n];
    if let Some(r) = a.get("reset") {
        if r.len() != n {
            bail!("reset has {} entries for {n} frames", r.len());
        }
        for (i, x) in reset.iter_mut().enumerate() {
            *x = r.get_f64(i) != 0.0;
        }
    }
    Ok(ReplayInput { body_poses, reset })
}

pub fn run(r: &mut Retargeter, inp: &ReplayInput) -> ReplayOutput {
    let n = inp.body_poses.len();
    let mut out = ReplayOutput {
        qpos: Vec::with_capacity(n),
        retarget_us: Vec::with_capacity(n),
        accepted: Vec::with_capacity(n),
    };
    r.reset();
    for (i, body) in inp.body_poses.iter().enumerate() {
        if i > 0 && inp.reset[i] {
            r.reset();
        }
        let t = Instant::now();
        let q = r.retarget(body);
        out.retarget_us.push(t.elapsed().as_secs_f64() * 1e6);
        out.accepted.push(r.last_stats().accepted.min(255) as u8);
        out.qpos.push(q);
    }
    out
}

pub fn write_output(path: &Path, out: &ReplayOutput) -> Result<()> {
    let n = out.qpos.len();
    let flat: Vec<f32> = out.qpos.iter().flatten().copied().collect();
    let mut a = FlatArrays::new();
    a.insert("qpos".into(), NdArray::from_f32(&[n, QPOS_DIM], &flat));
    a.insert(
        "retarget_us".into(),
        NdArray::from_f64(&[n], &out.retarget_us),
    );
    a.insert("accepted".into(), NdArray::from_u8(&[n], &out.accepted));
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    write_npz(path, &a).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_round_trip_matches_direct_calls() {
        let dir = tempfile::tempdir().unwrap();
        let pose = crate::synth::standing_pose(std::f64::consts::PI);
        let mut frames = vec![pose; 6];
        frames[3][0][1] -= 0.1; // squat a little
        let flat: Vec<f32> = frames.iter().flatten().flatten().copied().collect();
        let mut a = FlatArrays::new();
        a.insert("body_poses".into(), NdArray::from_f32(&[6, 24, 7], &flat));
        a.insert("reset".into(), NdArray::from_u8(&[6], &[0, 0, 0, 0, 1, 0]));
        let inp_path = dir.path().join("in.npz");
        write_npz(&inp_path, &a).unwrap();
        let inp = read_input(&inp_path).unwrap();
        let mut r = Retargeter::new(&Default::default()).unwrap();
        let out = run(&mut r, &inp);
        let out_path = dir.path().join("out.npz");
        write_output(&out_path, &out).unwrap();
        let back = read_npz(&out_path).unwrap();
        assert_eq!(back["qpos"].shape, vec![6, QPOS_DIM]);
        // the same calls by hand
        let mut r2 = Retargeter::new(&Default::default()).unwrap();
        for (i, f) in frames.iter().enumerate() {
            if i == 4 {
                r2.reset();
            }
            assert_eq!(r2.retarget(f), out.qpos[i], "frame {i}");
        }
        // reset makes frame 4 identical to a fresh first call on that pose
        let mut r3 = Retargeter::new(&Default::default()).unwrap();
        assert_eq!(r3.retarget(&frames[4]), out.qpos[4]);
    }
}
