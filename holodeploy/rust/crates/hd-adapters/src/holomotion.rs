//! HoloMotion v1.4.1 motion-tracking reference windows (`contracts/command_frame.md`,
//! `docs/controller/holomotion_v141.md`).
//!
//! The `holomotion_motion` controller consumes a fixed 13-frame window per tick:
//!
//! ```text
//! row 0   past    (t - 1)
//! row 1   current (t)            <- CURRENT_INDEX
//! row 2.. future 1..10
//! row 12  tail    (t + 11)       <- only used for the finite difference of future 10
//! ```
//!
//! carried by a [`CommandFrame`] as `joint_reference` (13 x N, robot joint order),
//! `root_reference` (13 x 7: world root position xyz in m + root quaternion wxyz) and
//! `reference_dt` (frame spacing, 1/50 s).
//!
//! Sources that know the future (offline clips) build the window directly. Streaming
//! sources that receive one newest qpos per tick (HoloMotion `pico_local`: one
//! HoloRetarget frame per policy tick) push it into a [`QposRing`]; the ring's window
//! then has its *current* frame 11 slots behind the newest one (the deployed policy
//! tracks the operator with an 11-frame = 220 ms delay).

use anyhow::{bail, Result};

use hd_core::{Array2, CommandFrame, Quat, ReferenceIdentity, Vec3};

/// Frames per reference window: past + current + 10 future + derivative tail.
pub const WINDOW_FRAMES: usize = 13;
/// Row of the current frame in the window.
pub const CURRENT_INDEX: usize = 1;
/// Future frames observed by the policy.
pub const NUM_FUTURE: usize = 10;
/// Root part of a qpos row: position (3) + quaternion wxyz (4).
pub const ROOT_DIM: usize = 7;

/// Fixed-capacity ring of the newest [`WINDOW_FRAMES`] qpos samples
/// (`[root_pos(3), root_quat_wxyz(4), dof(N)]`, robot joint order).
///
/// Mirrors HoloMotion's `GpuReferenceQueue`: the window is available once 13 frames
/// have been pushed; [`freeze`](Self::freeze) replaces the whole ring by copies of the
/// current frame (reference velocities become zero), as the deployed policy does when
/// the live reference goes stale. `push` / `write_frame` do not allocate once the
/// frame's arrays have the right shape.
#[derive(Clone, Debug)]
pub struct QposRing {
    n: usize,
    /// WINDOW_FRAMES x (7 + n), slot-indexed
    slots: Vec<f64>,
    identities: [ReferenceIdentity; WINDOW_FRAMES],
    write: usize,
    seen: u64,
}

impl QposRing {
    pub fn new(num_joints: usize) -> Self {
        Self {
            identities: [ReferenceIdentity::default(); WINDOW_FRAMES],
            n: num_joints,
            slots: vec![0.0; WINDOW_FRAMES * (ROOT_DIM + num_joints)],
            write: 0,
            seen: 0,
        }
    }

    pub fn num_joints(&self) -> usize {
        self.n
    }

    fn width(&self) -> usize {
        ROOT_DIM + self.n
    }

    /// Frames pushed since construction / [`clear`](Self::clear).
    pub fn seen(&self) -> u64 {
        self.seen
    }

    /// A full window is available (>= 13 frames pushed).
    pub fn ready(&self) -> bool {
        self.seen >= WINDOW_FRAMES as u64
    }

    pub fn clear(&mut self) {
        self.write = 0;
        self.seen = 0;
        self.slots.fill(0.0);
        self.identities.fill(ReferenceIdentity::default());
    }

    /// Push the newest sample.
    pub fn push(&mut self, root_pos: Vec3, root_quat: Quat, dof: &[f64]) -> Result<()> {
        self.push_identified(root_pos, root_quat, dof, ReferenceIdentity::default())
    }

    pub fn push_identified(
        &mut self,
        root_pos: Vec3,
        root_quat: Quat,
        dof: &[f64],
        identity: ReferenceIdentity,
    ) -> Result<()> {
        if dof.len() != self.n {
            bail!(
                "reference qpos has {} joints, ring expects {}",
                dof.len(),
                self.n
            );
        }
        let w = self.width();
        let s = &mut self.slots[self.write * w..(self.write + 1) * w];
        s[..3].copy_from_slice(&root_pos);
        s[3..7].copy_from_slice(&root_quat);
        s[7..].copy_from_slice(dof);
        self.identities[self.write] = identity;
        self.write = (self.write + 1) % WINDOW_FRAMES;
        self.seen += 1;
        Ok(())
    }

    /// Window row `r` (0 = oldest) as a qpos slice.
    pub fn row(&self, r: usize) -> &[f64] {
        let w = self.width();
        let slot = (self.write + r) % WINDOW_FRAMES;
        &self.slots[slot * w..(slot + 1) * w]
    }

    /// Current frame (window row [`CURRENT_INDEX`], 11 behind the newest sample).
    pub fn current(&self) -> &[f64] {
        self.row(CURRENT_INDEX)
    }

    /// Replace every slot by the current frame (stationary reference, zero velocity).
    /// Returns false (and does nothing) when no full window exists yet.
    pub fn freeze(&mut self) -> bool {
        if !self.ready() {
            return false;
        }
        let w = self.width();
        let cur_slot = (self.write + CURRENT_INDEX) % WINDOW_FRAMES;
        let identity = self.identities[cur_slot];
        self.identities.fill(identity);
        for k in (0..WINDOW_FRAMES).filter(|&k| k != cur_slot) {
            self.slots
                .copy_within(cur_slot * w..(cur_slot + 1) * w, k * w);
        }
        true
    }

    /// Write the window into `frame.joint_reference` / `frame.root_reference`
    /// (`reference_dt` is set to `dt`). Fails when the window is not ready.
    pub fn write_frame(&self, frame: &mut CommandFrame, dt: f64) -> Result<()> {
        if !self.ready() {
            bail!(
                "reference window not ready ({} of {WINDOW_FRAMES} frames)",
                self.seen
            );
        }
        let jr = reuse(&mut frame.joint_reference, WINDOW_FRAMES, self.n);
        for r in 0..WINDOW_FRAMES {
            jr.row_mut(r).copy_from_slice(&self.row(r)[ROOT_DIM..]);
        }
        let rr = reuse(&mut frame.root_reference, WINDOW_FRAMES, ROOT_DIM);
        for r in 0..WINDOW_FRAMES {
            rr.row_mut(r).copy_from_slice(&self.row(r)[..ROOT_DIM]);
        }
        frame.reference_dt = dt;
        frame.reference_identity = self.identities[(self.write + CURRENT_INDEX) % WINDOW_FRAMES];
        Ok(())
    }
}

fn reuse(slot: &mut Option<Array2>, rows: usize, cols: usize) -> &mut Array2 {
    if !slot
        .as_ref()
        .is_some_and(|a| a.rows == rows && a.cols == cols && a.data.len() == rows * cols)
    {
        *slot = Some(Array2::zeros(rows, cols));
    }
    slot.as_mut().expect("just set")
}

/// Validate the window carried by `frame` for `num_joints` joints.
///
/// * `Ok(None)`: the frame carries no reference at all (neither array);
/// * `Ok(Some((joint, root)))`: a complete 13 x N / 13 x 7 window;
/// * `Err`: anything else (only one of the two arrays, wrong shape, non-finite).
pub fn window_of(frame: &CommandFrame, num_joints: usize) -> Result<Option<(&Array2, &Array2)>> {
    match (&frame.joint_reference, &frame.root_reference) {
        (None, None) => Ok(None),
        (Some(j), Some(r)) => {
            if j.rows != WINDOW_FRAMES
                || j.cols != num_joints
                || j.data.len() != WINDOW_FRAMES * num_joints
            {
                bail!(
                    "joint_reference must be {WINDOW_FRAMES} x {num_joints} [past, current, 10 future, tail], got {} x {}",
                    j.rows,
                    j.cols
                );
            }
            if r.rows != WINDOW_FRAMES
                || r.cols != ROOT_DIM
                || r.data.len() != WINDOW_FRAMES * ROOT_DIM
            {
                bail!(
                    "root_reference must be {WINDOW_FRAMES} x {ROOT_DIM} (xyz + wxyz), got {} x {}",
                    r.rows,
                    r.cols
                );
            }
            if !j.data.iter().chain(&r.data).all(|v| v.is_finite()) {
                bail!("reference window contains non-finite values");
            }
            Ok(Some((j, r)))
        }
        (Some(_), None) => bail!("joint_reference without root_reference (HoloMotion needs both)"),
        (None, Some(_)) => bail!("root_reference without joint_reference (HoloMotion needs both)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_window_order_and_freeze() {
        let mut r = QposRing::new(2);
        let mut f = CommandFrame::default();
        assert!(r.write_frame(&mut f, 0.02).is_err());
        for k in 0..15 {
            r.push(
                [k as f64, 0.0, 0.8],
                [1.0, 0.0, 0.0, 0.0],
                &[k as f64, -(k as f64)],
            )
            .unwrap();
        }
        assert!(r.push([0.0; 3], [1.0, 0.0, 0.0, 0.0], &[0.0]).is_err());
        // newest = 14, oldest = 2, current = 3 (11 behind the newest)
        assert_eq!(r.row(0)[0], 2.0);
        assert_eq!(r.current()[0], 3.0);
        assert_eq!(r.row(WINDOW_FRAMES - 1)[7], 14.0);
        r.write_frame(&mut f, 0.02).unwrap();
        let (j, rr) = window_of(&f, 2).unwrap().unwrap();
        assert_eq!(j.row(1), &[3.0, -3.0]);
        assert_eq!(rr.row(12)[0], 14.0);
        assert!(r.freeze());
        for k in 0..WINDOW_FRAMES {
            assert_eq!(r.row(k)[0], 3.0);
        }
        assert!(window_of(&f, 3).is_err());
        f.root_reference = None;
        assert!(window_of(&f, 2).is_err());
        f.joint_reference = None;
        assert!(window_of(&f, 2).unwrap().is_none());
    }
}
