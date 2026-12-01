//! RoPE coordinate rebasing for a full, rotated-K ring cache.
//!
//! Adapted from the HoloMotion runtime at 11f53389. Host buffers are already
//! the inference boundary here, so the same operation works with CPU/CUDA/TRT.
//! R(p+d)q dot R(t+d)k = R(p)q dot R(t)k. V and ring order are unchanged.

use anyhow::{bail, Result};

#[cfg(feature = "holomotion")]
use crate::holomotion::KvState;

#[derive(Debug)]
pub struct RopeRollover {
    shape: [usize; 6],
    at: i64,
    theta: f64,
    pub count: u64,
    pub last_shift: i64,
    pub last_seconds: f64,
}

impl RopeRollover {
    pub fn new(shape: [usize; 6], at: i64, theta: f64) -> Result<Self> {
        if shape.contains(&0) || shape[1] != 2 || shape[5] % 2 != 0 {
            bail!(
                "RoPE rollover requires [layers,2,batch,time,heads,even_head_dim], got {shape:?}"
            );
        }
        if at < 2 * shape[3] as i64 {
            bail!("RoPE rollover boundary must be at least twice the cache length");
        }
        if !theta.is_finite() || theta <= 0.0 {
            bail!("rope_theta must be finite and positive");
        }
        Ok(Self {
            shape,
            at,
            theta,
            count: 0,
            last_shift: 0,
            last_seconds: 0.0,
        })
    }

    /// Rebase only the active input K cache. The next inference overwrites present.
    #[cfg(feature = "holomotion")]
    pub fn before_step(&mut self, kv: &mut KvState) -> Result<bool> {
        self.before_cache_step(&mut kv.past, &mut kv.step_idx)
    }

    /// Shared cache operation for v2 and SuperMimic Transformer runtimes.
    pub fn before_cache_step(&mut self, past: &mut [f32], step_idx: &mut i64) -> Result<bool> {
        self.last_seconds = 0.0;
        if *step_idx < self.at {
            return Ok(false);
        }
        if past.len() != self.shape.iter().product::<usize>() {
            bail!("RoPE cache length differs from the validated model shape");
        }
        let started = std::time::Instant::now();
        let [layers, _, batch, length, heads, dim] = self.shape;
        let new_step = length as i64 + *step_idx % length as i64;
        let shift = new_step - *step_idx;
        let half = dim / 2;
        let phase: Vec<_> = (0..half)
            .map(|j| {
                let angle = shift as f64 / self.theta.powf(2.0 * j as f64 / dim as f64);
                let (sin, cos) = angle.sin_cos();
                (cos as f32, sin as f32)
            })
            .collect();
        let span = batch * length * heads * dim;
        for layer in 0..layers {
            // Packed layout [layer,K/V,batch,time,head,dim], rotate_half pairs.
            for key in past[layer * 2 * span..(layer * 2 + 1) * span].chunks_exact_mut(dim) {
                for (j, &(cos, sin)) in phase.iter().enumerate() {
                    let (a, b) = (key[j], key[j + half]);
                    key[j] = a * cos - b * sin;
                    key[j + half] = b * cos + a * sin;
                }
            }
        }
        *step_idx = new_step;
        self.count += 1;
        self.last_shift = shift;
        self.last_seconds = started.elapsed().as_secs_f64();
        Ok(true)
    }
}

#[cfg(all(test, feature = "holomotion"))]
mod tests {
    use super::*;

    #[test]
    fn preserves_ring_values_and_attention_across_repeated_boundaries() {
        let shape = [2, 2, 2, 3, 2, 4];
        let mut kv = KvState::new(shape.iter().product(), 100, 10);
        for (i, v) in kv.past.iter_mut().enumerate() {
            *v = (i as f32 * 0.13).sin();
        }
        kv.present.fill(42.0);
        let original = kv.past.clone();
        let mut r = RopeRollover::new(shape, 90, 10000.0).unwrap();
        kv.step_idx = 89;
        assert!(!r.before_step(&mut kv).unwrap());
        assert_eq!(kv.past, original);
        // Includes a nonzero write slot, multiple layers/batches/heads.
        kv.step_idx = 91;
        assert!(r.before_step(&mut kv).unwrap());
        assert_eq!(kv.step_idx, 4);
        assert_eq!(91 % 3, kv.step_idx % 3);
        let span = 2 * 3 * 2 * 4;
        for layer in 0..2 {
            let start = (2 * layer + 1) * span;
            assert_eq!(
                &kv.past[start..start + span],
                &original[start..start + span]
            );
        }
        let query = [0.3, -0.8, 0.7, 1.1];
        let mut rotated_query = query;
        for j in 0..2 {
            let angle = r.last_shift as f64 / 10000f64.powf(j as f64 / 2.0);
            let (s, c) = angle.sin_cos();
            rotated_query[j] = query[j] * c as f32 - query[j + 2] * s as f32;
            rotated_query[j + 2] = query[j + 2] * c as f32 + query[j] * s as f32;
        }
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        assert!((dot(&query, &original[..4]) - dot(&rotated_query, &kv.past[..4])).abs() < 1e-6);
        assert!(kv.past.iter().any(|v| *v != 0.0));
        assert!(kv.present.iter().all(|v| *v == 42.0));
        assert_eq!(kv.resets, 0);
        kv.step_idx = 90;
        assert!(r.before_step(&mut kv).unwrap());
        assert_eq!(r.count, 2);
    }

    #[test]
    fn rejects_incompatible_contracts() {
        for shape in [
            [1, 1, 1, 32, 4, 64],
            [1, 2, 1, 32, 4, 63],
            [0, 2, 1, 32, 4, 64],
        ] {
            assert!(RopeRollover::new(shape, 8128, 10000.0).is_err());
        }
        assert!(RopeRollover::new([1, 2, 1, 32, 4, 64], 63, 10000.0).is_err());
        assert!(RopeRollover::new([1, 2, 1, 32, 4, 64], 8128, f64::NAN).is_err());
    }
}
