//! Per-tick target-step statistics of the controller output while ACTIVE, per joint
//! group (legs / waist / arms). The per-tick step clamp is off by default; these
//! numbers ("how much would a clamp at `threshold` have cut") are recorded so the
//! threshold can be decided from real SONIC runs.
//!
//! Recorded per tick (controller telemetry, i.e. `controller/<key>` in episodes):
//! `step_max_<group>` (rad, max |q_t - q_{t-1}| over the group's joints) and
//! `step_clip_<group>` (number of the group's joints above `threshold`). The first
//! ACTIVE tick is measured against the measured pose (like the clamp would).

use std::collections::BTreeMap;

use hd_core::Telemetry;
use hd_guard::safety::joint_group;

pub const GROUPS: [&str; 3] = ["legs", "waist", "arms"];
const BIN: f64 = 1e-3; // 1 mrad
const NBINS: usize = 3000; // 3 rad, then overflow

#[derive(Clone, Debug)]
struct Group {
    hist: Vec<u32>,
    overflow: u64,
    ticks: u64,
    clip_ticks: u64,
    clipped_joints: u64,
    max: f64,
    last_max: f64,
    last_clip: u32,
}

impl Group {
    fn new() -> Self {
        Self { hist: vec![0; NBINS], overflow: 0, ticks: 0, clip_ticks: 0, clipped_joints: 0, max: 0.0, last_max: 0.0, last_clip: 0 }
    }

    fn quantile(&self, q: f64) -> f64 {
        if self.ticks == 0 {
            return 0.0;
        }
        let target = ((q * self.ticks as f64).ceil() as u64).clamp(1, self.ticks);
        let mut acc = 0u64;
        for (i, &b) in self.hist.iter().enumerate() {
            acc += b as u64;
            if acc >= target {
                return ((i + 1) as f64 * BIN).min(self.max);
            }
        }
        self.max
    }
}

/// Step statistics (see module docs).
#[derive(Clone, Debug)]
pub struct StepStats {
    group_of: Vec<usize>,
    threshold: f64,
    last: Option<Vec<f64>>,
    groups: [Group; 3],
}

impl StepStats {
    pub fn new(joint_names: &[String], threshold: f64) -> Self {
        let group_of = joint_names.iter().map(|n| GROUPS.iter().position(|g| *g == joint_group(n)).unwrap_or(2)).collect();
        Self { group_of, threshold, last: None, groups: [Group::new(), Group::new(), Group::new()] }
    }

    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Controller (re)activated: the next step is measured against the measured pose.
    pub fn reset(&mut self) {
        self.last = None;
    }

    /// One ACTIVE tick: controller target `q`, measured pose `q_meas`.
    pub fn observe(&mut self, q: &[f64], q_meas: &[f64]) {
        let reference = self.last.as_deref().unwrap_or(q_meas);
        let mut mx = [0.0f64; 3];
        let mut clip = [0u32; 3];
        for (i, (&a, &b)) in q.iter().zip(reference).enumerate() {
            let g = self.group_of.get(i).copied().unwrap_or(2);
            let d = (a - b).abs();
            if d.is_finite() {
                mx[g] = mx[g].max(d);
            }
            if d > self.threshold {
                clip[g] += 1;
            }
        }
        for (g, grp) in self.groups.iter_mut().enumerate() {
            grp.ticks += 1;
            grp.max = grp.max.max(mx[g]);
            let bin = (mx[g] / BIN) as usize;
            if bin < NBINS {
                grp.hist[bin] += 1;
            } else {
                grp.overflow += 1;
            }
            if clip[g] > 0 {
                grp.clip_ticks += 1;
            }
            grp.clipped_joints += clip[g] as u64;
            grp.last_max = mx[g];
            grp.last_clip = clip[g];
        }
        match &mut self.last {
            Some(l) => l.clone_from_slice(q),
            None => self.last = Some(q.to_vec()),
        }
    }

    /// Telemetry of the last observed tick.
    pub fn telemetry(&self, out: &mut BTreeMap<String, Telemetry>) {
        for (g, grp) in GROUPS.iter().zip(&self.groups) {
            out.insert(format!("step_max_{g}"), Telemetry::F64(grp.last_max));
            out.insert(format!("step_clip_{g}"), Telemetry::I64(grp.last_clip as i64));
        }
    }

    /// Summary for status: `<group>_{ticks,clip_ticks,clip_frac,p50,p99,max}`.
    pub fn summary(&self) -> BTreeMap<String, f64> {
        let mut m = BTreeMap::new();
        m.insert("threshold_rad".into(), self.threshold);
        for (g, grp) in GROUPS.iter().zip(&self.groups) {
            m.insert(format!("{g}_ticks"), grp.ticks as f64);
            m.insert(format!("{g}_clip_ticks"), grp.clip_ticks as f64);
            m.insert(format!("{g}_clip_frac"), if grp.ticks > 0 { grp.clip_ticks as f64 / grp.ticks as f64 } else { 0.0 });
            m.insert(format!("{g}_p50_rad"), grp.quantile(0.5));
            m.insert(format!("{g}_p99_rad"), grp.quantile(0.99));
            m.insert(format!("{g}_max_rad"), grp.max);
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_and_would_clip() {
        let names: Vec<String> = ["left_knee_joint", "waist_yaw_joint", "left_elbow_joint"].iter().map(|s| s.to_string()).collect();
        let mut s = StepStats::new(&names, 0.35);
        s.observe(&[0.5, 0.0, 0.1], &[0.0, 0.0, 0.0]); // first tick vs measured: knee 0.5 > 0.35
        s.observe(&[0.6, 0.4, 0.1], &[9.0, 9.0, 9.0]); // vs last target: waist 0.4
        let m = s.summary();
        assert_eq!(m["legs_clip_ticks"], 1.0);
        assert_eq!(m["waist_clip_ticks"], 1.0);
        assert_eq!(m["arms_clip_ticks"], 0.0);
        assert!((m["legs_max_rad"] - 0.5).abs() < 1e-12);
        let mut t = BTreeMap::new();
        s.telemetry(&mut t);
        assert_eq!(t["step_clip_waist"], Telemetry::I64(1));
        assert_eq!(t["step_max_legs"], Telemetry::F64(0.09999999999999998));
        s.reset();
        s.observe(&[0.0, 0.0, 0.0], &[0.0, 0.0, 0.0]);
        assert_eq!(s.summary()["legs_ticks"], 3.0);
    }
}
