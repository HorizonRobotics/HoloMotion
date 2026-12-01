//! Stand-walk gait for the HoloMotion `stand` sub-mode (`stand_walk` controller key).
//!
//! The stand sub-mode tracks a reference window generated here instead of a fixed pose:
//! a velocity command `[vx, vy, wz]` (heading frame, `CommandFrame::velocity`) moves a
//! root `(x, y, psi)` and selects a cyclic gait from a pre-recorded library
//! (`scripts/holomotion_make_gait.py`, SONIC planner, 8 walking directions 45 deg apart,
//! all clips start at the left-foot liftoff). Per row:
//!
//! ```text
//! v      <- accel-limited command (|v| <= library speed of its direction), wz rate-limited
//! a      =  |v| / clip speed(direction)          gait amplitude (0 = stand pose)
//! phase  += dt / period(direction)              (reset to 0 while |v| = 0)
//! joints =  stand + a * (blend of the 2 neighbouring clips at phase - stand)
//! root   =  (x, y) + R(psi) * a * clip xy sway, stand_height + a * clip dz
//! quat   =  yaw(psi + a * clip yaw) * tilt(a * clip roll/pitch)
//! ```
//!
//! Turning rotates the root. With a `turn` table (in-place stepping synthesised by the
//! script, since the planner turns in place by sliding the feet) turning in place also
//! steps: each foot keeps its heading about the pelvis axis relative to the pelvis
//! (`WalkState::foot`); in stance it follows `-wz` (fixed on the ground whatever `wz` does),
//! in swing it moves to the heading that centres its next stance at the current `wz`. Leg
//! joints come from the table at (foot heading, phase), weighted `1 - a`. Stepping starts
//! and stops at a double-support midpoint (feet down, no sway) once both feet are back at
//! heading 0, so it never jumps. The table is at walking height (pelvis and legs); its
//! offset from the stand pose at rest (`TurnTable::rest`, root z) is ramped in over one turn
//! period while turning or walking and out before stepping stops (`WalkState::rise`).
//! Without the table turning in place keeps the stand pose.
//! A zero command reproduces the static stand window.

use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use hd_core::config::{as_f64, ValueExt};
use serde_yaml::Value;

/// Library format written by `scripts/holomotion_make_gait.py`.
pub const GAIT_FORMAT: &str = "holodeploy.holomotion_gait/1";
/// qpos row: root xyz, root quat wxyz, joints.
const ROOT_DIM: usize = 7;
/// Below this speed (m/s) the gait is off (stand pose, phase reset).
const MOVING: f32 = 1e-3;

#[derive(Clone, Debug)]
struct Clip {
    angle: f32,
    period: f32,
    speed: f32,
    /// samples x joints
    q: Vec<f32>,
    root: Vec<[f32; 3]>,
    yaw: Vec<f32>,
    tilt: Vec<[f32; 2]>,
}

/// One leg of the turn table.
#[derive(Clone, Debug)]
struct TurnLeg {
    /// robot joint indices
    joints: Vec<usize>,
    /// theta x samples x joints: offsets from the stand pose (rad)
    dq: Vec<f32>,
}

/// In-place turn stepping (`turn:`): left swing on phase `[0, swing)`, right on
/// `[0.5, 0.5 + swing)`.
#[derive(Clone, Debug)]
struct TurnTable {
    period: f32,
    swing: f32,
    /// foot heading about the pelvis axis relative to the pelvis (rad), ascending
    theta: Vec<f32>,
    /// samples: pelvis offset (heading frame)
    root: Vec<[f32; 3]>,
    legs: [TurnLeg; 2],
    /// phase samples
    n: usize,
    /// per leg: offsets at rest (heading 0, `rests()[1]`), i.e. walking height minus stand
    rest: [Vec<f32>; 2],
}

impl TurnTable {
    /// Swing progress of foot `f` at `phase` (`>= 1`: stance).
    fn swing_u(&self, f: usize, phase: f32) -> f32 {
        (phase - 0.5 * f as f32).rem_euclid(1.0) / self.swing
    }

    /// Double-support midpoints (both feet down, no sway): where stepping starts and stops.
    fn rests(&self) -> [f32; 2] {
        let r = 0.25 + 0.5 * self.swing;
        [r, r + 0.5]
    }

    /// Landing heading that centres the next stance at yaw rate `wz`.
    fn land(&self, wz: f32) -> f32 {
        0.5 * wz * (1.0 - self.swing) * self.period
    }

    /// Offset of joint `j` of leg `f` at foot heading `th` and `phase` (bilinear).
    fn dq(&self, f: usize, th: f32, phase: f32, j: usize) -> f32 {
        let (leg, n, m) = (&self.legs[f], self.n, self.theta.len());
        let x = phase * n as f32;
        let k0 = (x.floor() as usize) % n;
        let k1 = (k0 + 1) % n;
        let w = x - x.floor();
        let i = self.theta.partition_point(|&v| v <= th).clamp(1, m - 1) - 1;
        let v = ((th - self.theta[i]) / (self.theta[i + 1] - self.theta[i])).clamp(0.0, 1.0);
        let nl = leg.joints.len();
        let at = |ti: usize, k: usize| leg.dq[(ti * n + k) * nl + j];
        let g = |ti| at(ti, k0) + w * (at(ti, k1) - at(ti, k0));
        g(i) + v * (g(i + 1) - g(i))
    }
}

/// Cyclic walking clips, sorted by direction (rad, `[0, 2pi)`).
#[derive(Clone, Debug)]
pub struct GaitLibrary {
    samples: usize,
    nj: usize,
    clips: Vec<Clip>,
    turn: Option<TurnTable>,
}

fn floats(v: &Value, what: &str) -> Result<Vec<f32>> {
    let s = v
        .as_sequence()
        .ok_or_else(|| anyhow!("{what}: expected a list"))?;
    s.iter()
        .map(|x| {
            as_f64(x)
                .filter(|f| f.is_finite())
                .map(|f| f as f32)
                .ok_or_else(|| anyhow!("{what}: bad number"))
        })
        .collect()
}

fn rows(v: Option<&Value>, n: usize, width: usize, what: &str) -> Result<Vec<f32>> {
    let s = v
        .and_then(Value::as_sequence)
        .ok_or_else(|| anyhow!("{what}: missing"))?;
    ensure!(s.len() == n, "{what}: {} rows, expected {n}", s.len());
    let mut out = Vec::with_capacity(n * width);
    for r in s {
        let r = floats(r, what)?;
        ensure!(
            r.len() == width,
            "{what}: row of {} values, expected {width}",
            r.len()
        );
        out.extend(r);
    }
    Ok(out)
}

fn parse_turn(t: &Value, n: usize, joint_names: &[String]) -> Result<TurnTable> {
    let num = |k: &str| t.at(k).and_then(as_f64).filter(|v| v.is_finite());
    let period = num("period_s").filter(|p| *p > 0.0).ok_or_else(|| anyhow!("period_s: must be > 0"))?;
    let swing = num("swing")
        .filter(|s| *s > 0.0 && *s < 0.5)
        .ok_or_else(|| anyhow!("swing: must be in (0, 0.5)"))?;
    let theta = floats(t.at("theta").ok_or_else(|| anyhow!("theta: missing"))?, "theta")?;
    ensure!(
        theta.len() >= 2 && theta.windows(2).all(|w| w[1] > w[0]) && theta[0] < 0.0 && theta[theta.len() - 1] > 0.0,
        "theta: ascending grid around 0 expected"
    );
    let root = rows(t.at("root"), n, 3, "root")?;
    let mut used = vec![false; joint_names.len()];
    let mut leg = |side: &str| -> Result<TurnLeg> {
        let l = t.at(side).ok_or_else(|| anyhow!("{side}: missing"))?;
        let names = l.at("joints").and_then(Value::as_sequence).ok_or_else(|| anyhow!("{side}.joints: missing"))?;
        let mut joints = Vec::with_capacity(names.len());
        for nm in names {
            let nm = nm.as_str().unwrap_or("");
            let j = joint_names
                .iter()
                .position(|r| r == nm)
                .ok_or_else(|| anyhow!("{side}.joints: unknown joint '{nm}'"))?;
            ensure!(!std::mem::replace(&mut used[j], true), "{side}.joints: '{nm}' used twice");
            joints.push(j);
        }
        let dq = l.at("dq").and_then(Value::as_sequence).ok_or_else(|| anyhow!("{side}.dq: missing"))?;
        ensure!(dq.len() == theta.len(), "{side}.dq: {} theta entries, expected {}", dq.len(), theta.len());
        let mut out = Vec::with_capacity(theta.len() * n * joints.len());
        for d in dq {
            out.extend(rows(Some(d), n, joints.len(), &format!("{side}.dq"))?);
        }
        Ok(TurnLeg { joints, dq: out })
    };
    let legs = [leg("left")?, leg("right")?];
    let mut t = TurnTable {
        period: period as f32,
        swing: swing as f32,
        theta,
        root: root.chunks(3).map(|r| [r[0], r[1], r[2]]).collect(),
        legs,
        n,
        rest: [vec![], vec![]],
    };
    let r = t.rests()[1];
    t.rest = [0, 1].map(|f| (0..t.legs[f].joints.len()).map(|j| t.dq(f, 0.0, r, j)).collect());
    Ok(t)
}

impl GaitLibrary {
    pub fn load(path: &Path, joint_names: &[String]) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("gait library {}", path.display()))?;
        Self::parse(&text, joint_names).with_context(|| format!("gait library {}", path.display()))
    }

    /// Parse + validate (format, robot joint order, shapes, finite values).
    pub fn parse(text: &str, joint_names: &[String]) -> Result<Self> {
        let doc: Value = serde_yaml::from_str(text)?;
        let format = doc.at("format").and_then(Value::as_str).unwrap_or("");
        ensure!(
            format == GAIT_FORMAT,
            "format '{format}', expected '{GAIT_FORMAT}'"
        );
        let names: Vec<&str> = doc
            .at("joint_names")
            .and_then(Value::as_sequence)
            .map(|s| s.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        ensure!(
            names
                .iter()
                .copied()
                .eq(joint_names.iter().map(String::as_str)),
            "joint_names differ from the robot joint order"
        );
        let nj = joint_names.len();
        let samples = doc.i64_or("samples", 0);
        ensure!(samples >= 4, "samples must be >= 4");
        let n = samples as usize;
        let list = doc
            .at("clips")
            .and_then(Value::as_sequence)
            .ok_or_else(|| anyhow!("clips: missing"))?;
        ensure!(list.len() >= 2, "at least 2 clips needed");
        let mut clips = Vec::with_capacity(list.len());
        for (i, c) in list.iter().enumerate() {
            let what = |k: &str| format!("clips[{i}].{k}");
            let num = |k: &str| c.at(k).and_then(as_f64).filter(|v| v.is_finite());
            let angle =
                num("angle_deg").ok_or_else(|| anyhow!("{}: missing", what("angle_deg")))?;
            let period = num("period_s")
                .filter(|p| *p > 0.0)
                .ok_or_else(|| anyhow!("{}: must be > 0", what("period_s")))?;
            let vel = floats(
                c.at("velocity")
                    .ok_or_else(|| anyhow!("{}: missing", what("velocity")))?,
                &what("velocity"),
            )?;
            ensure!(vel.len() == 2, "{}: expected [vx, vy]", what("velocity"));
            let speed = vel[0].hypot(vel[1]);
            ensure!(
                speed > 0.05,
                "{}: clip speed {speed} m/s too small",
                what("velocity")
            );
            let root = rows(c.at("root"), n, 3, &what("root"))?;
            let tilt = rows(c.at("tilt"), n, 2, &what("tilt"))?;
            let yaw = floats(
                c.at("yaw")
                    .ok_or_else(|| anyhow!("{}: missing", what("yaw")))?,
                &what("yaw"),
            )?;
            ensure!(
                yaw.len() == n,
                "{}: {} values, expected {n}",
                what("yaw"),
                yaw.len()
            );
            clips.push(Clip {
                angle: (angle as f32)
                    .to_radians()
                    .rem_euclid(std::f32::consts::TAU),
                period: period as f32,
                speed,
                q: rows(c.at("q"), n, nj, &what("q"))?,
                root: root.chunks(3).map(|r| [r[0], r[1], r[2]]).collect(),
                yaw,
                tilt: tilt.chunks(2).map(|r| [r[0], r[1]]).collect(),
            });
        }
        clips.sort_by(|a, b| a.angle.total_cmp(&b.angle));
        if clips.windows(2).any(|w| w[1].angle - w[0].angle < 1e-3) {
            bail!("duplicate clip directions");
        }
        let turn = match doc.at("turn") {
            Some(t) => Some(parse_turn(t, n, joint_names).context("turn")?),
            None => None,
        };
        Ok(Self {
            samples: n,
            nj,
            clips,
            turn,
        })
    }

    /// Neighbouring clips around direction `th` and the weight of the second.
    fn neighbours(&self, th: f32) -> (usize, usize, f32) {
        let tau = std::f32::consts::TAU;
        let th = th.rem_euclid(tau);
        let n = self.clips.len();
        let j = self.clips.iter().position(|c| c.angle > th).unwrap_or(n) % n;
        let i = (j + n - 1) % n;
        let span = (self.clips[j].angle - self.clips[i].angle).rem_euclid(tau);
        let off = (th - self.clips[i].angle).rem_euclid(tau);
        (
            i,
            j,
            if span > 0.0 {
                (off / span).clamp(0.0, 1.0)
            } else {
                0.0
            },
        )
    }

    /// Clip speed (m/s) in direction `th`.
    pub fn speed(&self, th: f32) -> f32 {
        let (i, j, u) = self.neighbours(th);
        self.clips[i].speed * (1.0 - u) + self.clips[j].speed * u
    }

    /// Cycle duration (s) in direction `th`.
    pub fn period(&self, th: f32) -> f32 {
        let (i, j, u) = self.neighbours(th);
        self.clips[i].period * (1.0 - u) + self.clips[j].period * u
    }
}

/// Speed limits and smoothing of the stand-walk command.
#[derive(Clone, Debug, PartialEq)]
pub struct WalkParams {
    pub max_vx: f32,
    pub max_vx_back: f32,
    pub max_vy: f32,
    pub max_wz: f32,
    /// m/s^2
    pub accel: f32,
    /// rad/s^2
    pub yaw_accel: f32,
    /// max reference heading lead over the robot heading (rad)
    pub yaw_lead: f32,
}

impl WalkParams {
    pub fn from_value(cfg: &Value) -> Result<Self> {
        let f = |k: &str, d: f64| cfg.f64_or(k, d) as f32;
        let max_vx = f("max_vx", 0.6);
        let p = Self {
            max_vx,
            max_vx_back: f("max_vx_back", max_vx as f64),
            max_vy: f("max_vy", 0.4),
            max_wz: f("max_wz", 1.0),
            accel: f("accel", 1.0),
            yaw_accel: f("yaw_accel", 2.0),
            yaw_lead: f("yaw_lead", 0.5),
        };
        let all = [
            p.max_vx,
            p.max_vx_back,
            p.max_vy,
            p.max_wz,
            p.accel,
            p.yaw_accel,
            p.yaw_lead,
        ];
        ensure!(
            all.iter().all(|v| v.is_finite() && *v >= 0.0),
            "stand_walk limits must be finite and >= 0"
        );
        ensure!(
            p.accel > 0.0 && p.yaw_accel > 0.0 && p.yaw_lead > 0.0,
            "stand_walk accel / yaw_accel / yaw_lead must be > 0"
        );
        Ok(p)
    }
}

/// Walking state: root pose, smoothed velocity (heading frame) and gait phase.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WalkState {
    pub x: f32,
    pub y: f32,
    pub psi: f32,
    pub vx: f32,
    pub vy: f32,
    pub wz: f32,
    pub phase: f32,
    /// turning in place steps (`turn` table)
    pub stepping: bool,
    /// left / right foot heading about the pelvis axis relative to the pelvis (rad)
    pub foot: [f32; 2],
    /// foot heading at the last liftoff
    pub lift: [f32; 2],
    /// turn table height weight (0 = stand height, 1 = walking height)
    pub rise: f32,
}

impl WalkState {
    pub fn moving(&self) -> bool {
        self.vx.hypot(self.vy) >= MOVING
    }

    pub fn turning(&self) -> bool {
        self.wz.abs() >= MOVING
    }
}

/// Gait library + limits: advances a [`WalkState`] and renders qpos rows.
#[derive(Clone, Debug)]
pub struct StandWalk {
    pub lib: GaitLibrary,
    pub params: WalkParams,
}

fn wrap(a: f32) -> f32 {
    let pi = std::f32::consts::PI;
    (a + pi).rem_euclid(2.0 * pi) - pi
}

impl StandWalk {
    pub fn new(lib: GaitLibrary, params: WalkParams) -> Self {
        Self { lib, params }
    }

    /// Clamp a raw `[vx, vy, wz]` command to the limits and the library speed.
    pub fn target(&self, cmd: [f64; 3]) -> [f32; 3] {
        let p = &self.params;
        let c = cmd.map(|v| if v.is_finite() { v as f32 } else { 0.0 });
        let (vx, vy) = (c[0], c[1]);
        let sp = vx.hypot(vy);
        let mut scale = 1.0f32;
        if sp >= MOVING {
            let ax = if vx >= 0.0 { p.max_vx } else { p.max_vx_back };
            // ellipse limit; a zero axis limit forbids that axis
            let e = |v: f32, m: f32| {
                if m > 0.0 {
                    (v / m).powi(2)
                } else if v.abs() > 0.0 {
                    f32::INFINITY
                } else {
                    0.0
                }
            };
            let r = (e(vx, ax) + e(vy, p.max_vy)).sqrt();
            if r > 1.0 {
                scale = 1.0 / r;
            }
            scale = scale.min(self.lib.speed(vy.atan2(vx)) / sp);
        }
        [vx * scale, vy * scale, c[2].clamp(-p.max_wz, p.max_wz)]
    }

    /// Smooth the velocity toward `target` (accel limits), then integrate `dt`.
    pub fn advance(&self, st: &mut WalkState, target: [f32; 3], dt: f32) {
        let (dx, dy) = (target[0] - st.vx, target[1] - st.vy);
        let d = dx.hypot(dy);
        let max = self.params.accel * dt;
        let k = if d > max { max / d } else { 1.0 };
        st.vx += dx * k;
        st.vy += dy * k;
        let dw = self.params.yaw_accel * dt;
        st.wz += (target[2] - st.wz).clamp(-dw, dw);
        self.integrate(st, dt);
    }

    /// Kinematics only (also backwards, `dt < 0`).
    pub fn integrate(&self, st: &mut WalkState, dt: f32) {
        st.psi = wrap(st.psi + st.wz * dt);
        let (s, c) = st.psi.sin_cos();
        st.x += (c * st.vx - s * st.vy) * dt;
        st.y += (s * st.vx + c * st.vy) * dt;
        let turn = self.lib.turn.as_ref();
        if let Some(t) = turn.filter(|_| !st.stepping && dt > 0.0 && st.turning() && !st.moving()) {
            *st = WalkState { stepping: true, phase: t.rests()[1], foot: [0.0; 2], lift: [0.0; 2], rise: 0.0, ..*st };
        }
        let prev = st.phase;
        if st.moving() {
            st.phase = (st.phase + dt / self.lib.period(st.vy.atan2(st.vx))).rem_euclid(1.0);
            if self.amplitude(st) >= 1.0 {
                st.stepping = false; // turn weight 0: nothing to blend out
            }
        } else if let Some(t) = turn.filter(|_| st.stepping) {
            st.phase = (st.phase + dt / t.period).rem_euclid(1.0);
        } else {
            st.phase = 0.0;
        }
        if let Some(t) = turn.filter(|_| st.stepping) {
            if dt > 0.0 {
                let up = if st.turning() || st.moving() { 1.0 } else { -1.0 };
                st.rise = (st.rise + up * dt / t.period).clamp(0.0, 1.0);
            }
            let land = t.land(st.wz);
            for f in 0..2 {
                let (u0, u) = (t.swing_u(f, prev), t.swing_u(f, st.phase));
                if u < 1.0 {
                    if dt > 0.0 && u0 >= 1.0 {
                        st.lift[f] = st.foot[f];
                    }
                    let k = u * u * (3.0 - 2.0 * u);
                    st.foot[f] = st.lift[f] + k * (land - st.lift[f]);
                } else if u0 < 1.0 {
                    st.foot[f] = if dt > 0.0 { land } else { st.lift[f] };
                } else {
                    st.foot[f] -= st.wz * dt; // stance: fixed on the ground
                }
            }
            let crossed = |r: f32| {
                let (a, b) = (prev, st.phase);
                if a <= b { a < r && r <= b } else { a < r || r <= b }
            };
            if dt > 0.0
                && !st.turning()
                && !st.moving()
                && st.foot.iter().all(|v| v.abs() < 1e-4)
                && st.rise == 0.0
                && t.rests().into_iter().any(crossed)
            {
                *st = WalkState { stepping: false, phase: 0.0, foot: [0.0; 2], lift: [0.0; 2], rise: 0.0, ..*st };
            }
        }
    }

    /// Keep the root near the origin (only differences within a window matter). Apply to
    /// the live state before rendering a window, never between its rows.
    pub fn recenter(st: &mut WalkState) {
        if st.x.abs() > 1e3 || st.y.abs() > 1e3 {
            st.x = 0.0;
            st.y = 0.0;
        }
    }

    /// Keep the reference heading within `yaw_lead` of the robot heading (reference frame).
    pub fn leash(&self, st: &mut WalkState, robot_psi: f32) {
        let e = wrap(st.psi - robot_psi);
        let l = self.params.yaw_lead;
        if e.abs() > l {
            let psi = wrap(robot_psi + e.clamp(-l, l));
            // the feet stay where they are on the ground
            let d = wrap(psi - st.psi);
            for f in 0..2 {
                st.foot[f] -= d;
                st.lift[f] -= d;
            }
            st.psi = psi;
        }
    }

    /// Gait amplitude `|v| / clip speed` of `st` (0 = stand pose).
    pub fn amplitude(&self, st: &WalkState) -> f32 {
        if st.moving() {
            (st.vx.hypot(st.vy) / self.lib.speed(st.vy.atan2(st.vx))).min(1.0)
        } else {
            0.0
        }
    }

    /// Turn table weight `1 - amplitude` while stepping in place (0 otherwise).
    pub fn turn_amplitude(&self, st: &WalkState) -> f32 {
        if self.lib.turn.is_some() && st.stepping {
            1.0 - self.amplitude(st)
        } else {
            0.0
        }
    }

    /// One control tick of the live state: smooth toward `target` over `dt`, keep the
    /// root near the origin, then (when known) leash the heading to `robot_psi`.
    pub fn tick(&self, st: &mut WalkState, target: [f32; 3], dt: f32, robot_psi: Option<f32>) {
        self.advance(st, target, dt);
        Self::recenter(st);
        if let Some(psi) = robot_psi {
            self.leash(st, psi);
        }
    }

    /// Reference window around the live state `st`: consecutive qpos rows
    /// ([`Self::row`]) `dt_row` apart filling `out`, and each row's gait amplitude
    /// ([`Self::amplitude`]) in `amp` (one per row); rows before `current` integrate `st`
    /// backwards, later rows advance it toward `target`. Shared by every controller that
    /// tracks a reference window, so it can walk on a velocity command.
    #[allow(clippy::too_many_arguments)]
    pub fn window(
        &self,
        st: &WalkState,
        target: [f32; 3],
        stand_q: &[f64],
        height: f32,
        dt_row: f32,
        current: usize,
        out: &mut [f32],
        amp: &mut [f32],
    ) {
        let width = ROOT_DIM + self.lib.nj;
        debug_assert!(out.len() % width == 0 && current < out.len() / width);
        debug_assert_eq!(amp.len(), out.len() / width);
        let mut s = *st;
        for k in (0..current).rev() {
            self.integrate(&mut s, -dt_row);
            self.row(&s, stand_q, height, &mut out[k * width..(k + 1) * width]);
            amp[k] = self.amplitude(&s);
        }
        let mut s = *st;
        for (k, (row, a)) in out.chunks_exact_mut(width).zip(amp.iter_mut()).enumerate().skip(current) {
            if k > current {
                self.advance(&mut s, target, dt_row);
            }
            self.row(&s, stand_q, height, row);
            *a = self.amplitude(&s);
        }
    }

    /// qpos row (root xyz, quat wxyz, joints) of `st` around the stand pose `stand_q`.
    pub fn row(&self, st: &WalkState, stand_q: &[f64], height: f32, out: &mut [f32]) {
        let nj = self.lib.nj;
        debug_assert_eq!(out.len(), ROOT_DIM + nj);
        let th = st.vy.atan2(st.vx);
        let a = self.amplitude(st);
        let mut off = [0.0f32; 3];
        let (mut dyaw, mut tilt) = (0.0f32, [0.0f32; 2]);
        if a > 0.0 {
            let (i, j, u) = self.lib.neighbours(th);
            let n = self.lib.samples;
            let f = st.phase * n as f32;
            let k0 = (f.floor() as usize) % n;
            let k1 = (k0 + 1) % n;
            let w = f - f.floor();
            let (ci, cj) = (&self.lib.clips[i], &self.lib.clips[j]);
            // bilinear: direction (u) x phase (w)
            let wts = [
                (ci, k0, (1.0 - u) * (1.0 - w)),
                (ci, k1, (1.0 - u) * w),
                (cj, k0, u * (1.0 - w)),
                (cj, k1, u * w),
            ];
            for d in 0..nj {
                let g: f32 = wts.iter().map(|(c, k, wt)| c.q[k * nj + d] * wt).sum();
                let s = stand_q[d] as f32;
                out[ROOT_DIM + d] = s + a * (g - s);
            }
            for (c, k, wt) in wts {
                for (o, r) in off.iter_mut().zip(c.root[k]) {
                    *o += a * wt * r;
                }
                dyaw += a * wt * c.yaw[k];
                tilt[0] += a * wt * c.tilt[k][0];
                tilt[1] += a * wt * c.tilt[k][1];
            }
        } else {
            for d in 0..nj {
                out[ROOT_DIM + d] = stand_q[d] as f32;
            }
        }
        let b = self.turn_amplitude(st);
        if let Some(t) = self.lib.turn.as_ref().filter(|_| b > 0.0) {
            let n = self.lib.samples;
            let f = st.phase * n as f32;
            let k0 = (f.floor() as usize) % n;
            let k1 = (k0 + 1) % n;
            let w = f - f.floor();
            // walking height ramped in: lower by (1 - r) * the rest offset
            let r = st.rise * st.rise * (3.0 - 2.0 * st.rise);
            for (d, (o, (r0, r1))) in off.iter_mut().zip(t.root[k0].iter().zip(&t.root[k1])).enumerate() {
                *o += b * (r0 + w * (r1 - r0)) * if d == 2 { r } else { 1.0 };
            }
            for (fi, (leg, &th)) in t.legs.iter().zip(&st.foot).enumerate() {
                for (j, &d) in leg.joints.iter().enumerate() {
                    out[ROOT_DIM + d] += b * (t.dq(fi, th, st.phase, j) - (1.0 - r) * t.rest[fi][j]);
                }
            }
        }
        let (s, c) = st.psi.sin_cos();
        out[0] = st.x + c * off[0] - s * off[1];
        out[1] = st.y + s * off[0] + c * off[1];
        out[2] = height + off[2];
        // yaw(psi + dyaw) * rotvec(tilt)
        let h = 0.5 * (st.psi + dyaw);
        let qy = [h.cos(), 0.0, 0.0, h.sin()];
        let ang = tilt[0].hypot(tilt[1]);
        let qt = if ang > 1e-9 {
            let (sh, ch) = (0.5 * ang).sin_cos();
            [ch, tilt[0] / ang * sh, tilt[1] / ang * sh, 0.0]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        };
        let q = [
            qy[0] * qt[0] - qy[3] * qt[3],
            qy[0] * qt[1] - qy[3] * qt[2],
            qy[0] * qt[2] + qy[3] * qt[1],
            qy[0] * qt[3] + qy[3] * qt[0],
        ];
        let q = if q[0] < 0.0 { q.map(|v| -v) } else { q };
        out[3..ROOT_DIM].copy_from_slice(&q);
    }
}

/// `stand_walk:` controller section -> library + limits (None = stand only).
pub fn from_config(cfg: Option<&Value>, joint_names: &[String]) -> Result<Option<StandWalk>> {
    let Some(cfg) = cfg.filter(|c| !c.is_null()) else {
        return Ok(None);
    };
    if !cfg.bool_or("enabled", true) {
        return Ok(None);
    }
    let lib = cfg
        .at("library")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("stand_walk: `library` is required"))?;
    let lib = GaitLibrary::load(&hd_core::config::resolve_path(lib), joint_names)?;
    Ok(Some(StandWalk::new(lib, WalkParams::from_value(cfg)?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NJ: usize = 3;

    fn names() -> Vec<String> {
        (0..NJ).map(|i| format!("j{i}")).collect()
    }

    /// 4 directions, 8 samples; joint 0 swings sin(phase), joint 1 encodes the direction.
    fn lib_yaml() -> String {
        let n = 8;
        let mut s =
            format!("format: {GAIT_FORMAT}\njoint_names: [j0, j1, j2]\nsamples: {n}\nclips:\n");
        for (k, (ang, v)) in [
            (0.0, [0.6, 0.0]),
            (90.0, [0.0, 0.4]),
            (180.0, [-0.6, 0.0]),
            (270.0, [0.0, -0.4]),
        ]
        .into_iter()
        .enumerate()
        {
            let q: Vec<String> = (0..n)
                .map(|i| {
                    let ph = i as f32 / n as f32 * std::f32::consts::TAU;
                    format!("[{}, {}, 0.5]", ph.sin(), k as f32)
                })
                .collect();
            let root: Vec<String> = (0..n)
                .map(|i| format!("[0.0, {}, -0.03]", 0.01 * (i as f32)))
                .collect();
            let tilt: Vec<String> = (0..n).map(|_| "[0.0, 0.05]".to_string()).collect();
            s += &format!(
                "- {{angle_deg: {ang}, period_s: 1.0, velocity: [{}, {}], q: [{}], root: [{}], yaw: [{}], tilt: [{}]}}\n",
                v[0],
                v[1],
                q.join(", "),
                root.join(", "),
                vec!["0.0"; n].join(", "),
                tilt.join(", ")
            );
        }
        s
    }

    fn walk() -> StandWalk {
        let lib = GaitLibrary::parse(&lib_yaml(), &names()).unwrap();
        StandWalk::new(
            lib,
            WalkParams::from_value(&serde_yaml::from_str("{}").unwrap()).unwrap(),
        )
    }

    const STAND: [f64; NJ] = [0.1, 0.2, 0.3];

    #[test]
    fn zero_command_is_the_static_stand_row() {
        let w = walk();
        let mut st = WalkState::default();
        let mut row = vec![0.0f32; ROOT_DIM + NJ];
        for _ in 0..100 {
            w.advance(&mut st, w.target([0.0; 3]), 0.02);
        }
        w.row(&st, &STAND, 0.79, &mut row);
        let want: Vec<f32> = [0.0, 0.0, 0.79, 1.0, 0.0, 0.0, 0.0]
            .into_iter()
            .chain(STAND.map(|v| v as f32))
            .collect();
        assert_eq!(row, want);
    }

    #[test]
    fn library_is_validated() {
        let other: Vec<String> = ["j0", "j2", "j1"].map(String::from).to_vec();
        assert!(GaitLibrary::parse(&lib_yaml(), &other)
            .unwrap_err()
            .to_string()
            .contains("joint order"));
        let bad = lib_yaml().replace(GAIT_FORMAT, "other/1");
        assert!(GaitLibrary::parse(&bad, &names()).is_err());
        let short = lib_yaml().replacen("samples: 8", "samples: 9", 1);
        assert!(GaitLibrary::parse(&short, &names()).is_err());
    }

    #[test]
    fn target_respects_limits_and_library_speed() {
        let w = walk();
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
        assert!(near(w.target([2.0, 0.0, 3.0]), [0.6, 0.0, 1.0]));
        assert!(near(w.target([0.0, -2.0, -3.0]), [0.0, -0.4, -1.0]));
        let t = w.target([1.0, 1.0, 0.0]);
        assert!(((t[0] / 0.6).powi(2) + (t[1] / 0.4).powi(2) - 1.0).abs() < 1e-4);
        assert!((t[0] - t[1]).abs() < 1e-6, "direction kept");
        assert_eq!(w.target([f64::NAN, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn velocity_is_accel_limited_and_root_follows_it() {
        let w = walk();
        let mut st = WalkState::default();
        w.advance(&mut st, [0.6, 0.0, 0.0], 0.02);
        assert!((st.vx - 0.02).abs() < 1e-6, "1 m/s^2 * 0.02 s");
        for _ in 0..100 {
            w.advance(&mut st, [0.6, 0.0, 0.0], 0.02);
        }
        assert!((st.vx - 0.6).abs() < 1e-6);
        let (x0, ph0) = (st.x, st.phase);
        w.advance(&mut st, [0.6, 0.0, 0.0], 0.02);
        assert!((st.x - x0 - 0.012).abs() < 1e-5);
        assert!(
            ((st.phase - ph0).rem_euclid(1.0) - 0.02).abs() < 1e-5,
            "period 1 s"
        );
        // reversing passes through zero (no jump between opposite clips)
        let mut min_speed = f32::MAX;
        for _ in 0..100 {
            w.advance(&mut st, [-0.6, 0.0, 0.0], 0.02);
            min_speed = min_speed.min(st.vx.hypot(st.vy));
        }
        assert!(min_speed < 0.03 && (st.vx + 0.6).abs() < 1e-6);
    }

    #[test]
    fn gait_amplitude_and_direction_blend() {
        let w = walk();
        let mut row = vec![0.0f32; ROOT_DIM + NJ];
        let st = WalkState {
            vx: 0.6,
            phase: 0.25,
            ..Default::default()
        };
        w.row(&st, &STAND, 0.79, &mut row);
        assert!(
            (row[ROOT_DIM] - 1.0).abs() < 1e-5,
            "full amplitude, sin(pi/2)"
        );
        assert!((row[2] - 0.76).abs() < 1e-5, "clip dz");
        let half = WalkState { vx: 0.3, ..st };
        w.row(&half, &STAND, 0.79, &mut row);
        assert!(
            (row[ROOT_DIM] - (0.1 + 0.5 * 0.9)).abs() < 1e-5,
            "half amplitude around the stand pose"
        );
        // 45 deg between the 0 deg (j1 = 0) and 90 deg (j1 = 1) clips
        let diag = WalkState {
            vx: 0.2,
            vy: 0.2,
            phase: 0.0,
            ..Default::default()
        };
        let a = (0.2f32.hypot(0.2) / 0.5).min(1.0);
        w.row(&diag, &STAND, 0.79, &mut row);
        assert!((row[ROOT_DIM + 1] - (0.2 + a * (0.5 - 0.2))).abs() < 1e-5);
        // 350 deg wraps between the 270 and 0 deg clips
        let (i, j, u) = w.lib.neighbours((-10.0f32).to_radians());
        assert_eq!((i, j), (3, 0));
        assert!((u - 80.0 / 90.0).abs() < 1e-5);
    }

    #[test]
    fn turning_rotates_the_root_and_the_leash_bounds_the_lead() {
        let w = walk();
        let mut st = WalkState::default();
        for _ in 0..50 {
            w.advance(&mut st, [0.0, 0.0, 1.0], 0.02);
        }
        assert!((st.wz - 1.0).abs() < 1e-6 && st.psi > 0.2 && st.phase == 0.0);
        let mut row = vec![0.0f32; ROOT_DIM + NJ];
        w.row(&st, &STAND, 0.79, &mut row);
        let yaw = 2.0 * row[6].atan2(row[3]);
        assert!((yaw - st.psi).abs() < 1e-5);
        assert_eq!(
            &row[ROOT_DIM..],
            &STAND.map(|v| v as f32),
            "turning in place keeps the stand pose"
        );
        st.psi = 1.5;
        w.leash(&mut st, 0.2);
        assert!((st.psi - 0.7).abs() < 1e-6);
        st.psi = 3.0;
        w.leash(&mut st, -3.0); // across +-pi: lead 0.28 rad, unchanged
        assert!((st.psi - 3.0).abs() < 1e-6);
    }

    /// `lib_yaml()` + a turn table: left leg drives j0, right leg j1, offset = foot heading.
    fn turn_yaml() -> String {
        turn_yaml_at(0.0, 0.0)
    }

    /// `turn_yaml()` at a walking height: leg offsets + `dq`, root z `z`.
    fn turn_yaml_at(dq: f32, z: f32) -> String {
        let n = 8;
        let leg = |j: &str| {
            let dq: Vec<String> = [-1.0f32, 0.0, 1.0]
                .iter()
                .map(|th| format!("[{}]", vec![format!("[{}]", th + dq); n].join(", ")))
                .collect();
            format!("{{joints: [{j}], dq: [{}]}}", dq.join(", "))
        };
        let root: Vec<String> = (0..n)
            .map(|i| format!("[0.0, {}, {z}]", 0.04 * (i as f32 / n as f32 * std::f32::consts::TAU).sin()))
            .collect();
        format!(
            "{}turn: {{period_s: 1.0, swing: 0.4, theta: [-1.0, 0.0, 1.0], root: [{}], left: {}, right: {}}}\n",
            lib_yaml(),
            root.join(", "),
            leg("j0"),
            leg("j1")
        )
    }

    fn turn_walk() -> StandWalk {
        let lib = GaitLibrary::parse(&turn_yaml(), &names()).unwrap();
        StandWalk::new(lib, WalkParams::from_value(&serde_yaml::from_str("{}").unwrap()).unwrap())
    }

    #[test]
    fn turn_stepping_keeps_stance_feet_on_the_ground_and_stops_at_the_stand_pose() {
        let w = turn_walk();
        let t = w.lib.turn.as_ref().unwrap();
        let mut st = WalkState::default();
        let mut row = vec![0.0f32; ROOT_DIM + NJ];
        let mut last = vec![0.0f32; ROOT_DIM + NJ];
        w.row(&st, &STAND, 0.79, &mut last);
        let mut stepped = 0;
        // ramp up, hold, slow down, reverse, release
        for k in 0..600 {
            let wz = match k {
                0..=99 => 0.8,
                100..=199 => 0.3,
                200..=299 => -0.6,
                _ => 0.0,
            };
            let before = st;
            w.advance(&mut st, [0.0, 0.0, wz], 0.02);
            stepped += usize::from(st.stepping);
            for f in 0..2 {
                if t.swing_u(f, before.phase) >= 1.0 && t.swing_u(f, st.phase) >= 1.0 && before.stepping {
                    let (a, b) = (before.psi + before.foot[f], st.psi + st.foot[f]);
                    assert!(wrap(a - b).abs() < 1e-5, "tick {k}: stance foot {f} turned on the ground");
                }
            }
            w.row(&st, &STAND, 0.79, &mut row);
            let jump = row[ROOT_DIM..].iter().zip(&last[ROOT_DIM..]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(jump < 0.1, "tick {k}: joint jump {jump}");
            assert!((row[1] - last[1]).abs() < 0.01, "tick {k}: root jump");
            last.copy_from_slice(&row);
        }
        assert!(stepped > 300, "turning in place steps");
        assert!(!st.stepping && st.phase == 0.0 && st.foot == [0.0; 2], "stopped after the release: {st:?}");
        assert_eq!(&row[ROOT_DIM..], &STAND.map(|v| v as f32), "back at the stand pose");
        assert!(row[1].abs() < 1e-6);
    }

    #[test]
    fn turn_stepping_starts_at_the_stand_pose_and_lands_centred() {
        let w = turn_walk();
        let t = w.lib.turn.as_ref().unwrap();
        let mut st = WalkState::default();
        w.advance(&mut st, [0.0, 0.0, 0.5], 0.02);
        assert!(st.stepping && (st.phase - t.rests()[1] - 0.02).abs() < 1e-5);
        let mut row = vec![0.0f32; ROOT_DIM + NJ];
        w.row(&st, &STAND, 0.79, &mut row);
        assert!(row[ROOT_DIM..].iter().zip(&STAND).all(|(a, b)| (a - *b as f32).abs() < 1e-3));
        for _ in 0..200 {
            w.advance(&mut st, [0.0, 0.0, 0.5], 0.02);
        }
        // a foot landing now is centred on its next stance: +land, ending at -land
        assert!((t.land(0.5) - 0.15).abs() < 1e-6);
        assert!(st.foot.iter().all(|v| v.abs() <= 0.15 + 1e-4), "{:?}", st.foot);
        w.row(&st, &STAND, 0.79, &mut row);
        assert!((row[ROOT_DIM] - (0.1 + st.foot[0])).abs() < 1e-5, "left leg from the table at its heading");
        assert!((row[ROOT_DIM + 1] - (0.2 + st.foot[1])).abs() < 1e-5);
        assert_eq!(row[ROOT_DIM + 2], 0.3, "joints outside the table keep the stand pose");
        // full walking amplitude ends the stepping
        for _ in 0..100 {
            w.advance(&mut st, [0.6, 0.0, 0.5], 0.02);
        }
        assert!(!st.stepping && w.turn_amplitude(&st) == 0.0);
    }

    #[test]
    fn turn_stepping_ramps_to_the_walking_height_and_back() {
        let lib = GaitLibrary::parse(&turn_yaml_at(0.05, -0.02), &names()).unwrap();
        let w = StandWalk::new(lib, WalkParams::from_value(&serde_yaml::from_str("{}").unwrap()).unwrap());
        let mut st = WalkState::default();
        let mut row = vec![0.0f32; ROOT_DIM + NJ];
        let mut last = vec![0.0f32; ROOT_DIM + NJ];
        w.row(&st, &STAND, 0.79, &mut last);
        for k in 0..400 {
            w.advance(&mut st, [0.0, 0.0, if k < 200 { 0.5 } else { 0.0 }], 0.02);
            w.row(&st, &STAND, 0.79, &mut row);
            let jump = row[ROOT_DIM..].iter().zip(&last[ROOT_DIM..]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(jump < 0.05 && (row[2] - last[2]).abs() < 1e-3, "tick {k}: jump");
            if k == 199 {
                assert_eq!(st.rise, 1.0);
                assert!((row[2] - 0.77).abs() < 1e-5, "walking root height");
                assert!((row[ROOT_DIM] - (0.1 + 0.05 + st.foot[0])).abs() < 1e-5, "walking leg offset");
            }
            last.copy_from_slice(&row);
        }
        assert!(!st.stepping && st.rise == 0.0, "stopped: {st:?}");
        assert_eq!(&row[ROOT_DIM..], &STAND.map(|v| v as f32), "back at the stand pose");
        assert_eq!(row[2], 0.79);
    }

    #[test]
    fn leash_keeps_the_feet_on_the_ground() {
        let w = turn_walk();
        let mut st = WalkState::default();
        for _ in 0..30 {
            w.advance(&mut st, [0.0, 0.0, 1.0], 0.02);
        }
        let world = [st.psi + st.foot[0], st.psi + st.foot[1]];
        let robot = st.psi - 1.5;
        w.leash(&mut st, robot);
        for (foot, world) in st.foot.iter().zip(world) {
            assert!(wrap(st.psi + foot - world).abs() < 1e-5);
        }
    }

    #[test]
    fn turn_table_is_validated() {
        let ok = turn_yaml();
        assert!(GaitLibrary::parse(&ok, &names()).is_ok());
        for (from, to) in [
            ("swing: 0.4", "swing: 0.6"),
            ("joints: [j1]", "joints: [j0]"),
            ("joints: [j1]", "joints: [x]"),
            ("theta: [-1.0, 0.0, 1.0]", "theta: [0.0, 1.0, 2.0]"),
            ("theta: [-1.0, 0.0, 1.0]", "theta: [-1.0, 1.0]"),
        ] {
            assert!(GaitLibrary::parse(&ok.replacen(from, to, 1), &names()).is_err(), "{to}");
        }
    }

    #[test]
    fn backwards_integration_undoes_forward() {
        let w = walk();
        let mut st = WalkState {
            vx: 0.3,
            vy: 0.1,
            wz: 0.5,
            phase: 0.4,
            ..Default::default()
        };
        let s0 = st;
        w.integrate(&mut st, 0.02);
        w.integrate(&mut st, -0.02);
        assert!((st.x - s0.x).abs() < 1e-4 && (st.y - s0.y).abs() < 1e-4);
        assert!((st.psi - s0.psi).abs() < 1e-6 && (st.phase - s0.phase).abs() < 1e-5);
    }
}
