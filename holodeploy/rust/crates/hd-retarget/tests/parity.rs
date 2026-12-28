//! Parity of `hd-retarget` against the production HoloRetarget GPU path (HoloMotion v1.4.1,
//! warp 1.12 / newton 1.0, CUDA graph, float32), replaying
//! `tests/golden/data/holoretarget_v141.json` (`scripts/holoretarget_golden.py`).
//!
//! * `model_matches_newton`: the MJCF reader vs `newton.ModelBuilder.add_mjcf`;
//! * `targets_match`: objective targets incl. ground calibration and resets;
//! * `single_lm_step`: one IK step from the GPU's seed and targets (teacher-forced);
//! * `pack_matches`: projection / packing from the GPU's solved state and history;
//! * `free_running`: the whole pipeline on smooth input, like the sidecar runs it.
//!
//! Tolerances sit an order of magnitude above the observed float32-vs-float64 differences
//! and above `meta.self_noise` (how far the GPU drifts from itself under 1e-6 input noise).
//! The adversarial `stress` scenario is chaotic (see `claw/architecture/hd_retarget.md`), so it is only
//! checked stage-wise.

use std::path::Path;

use hd_retarget::kinematics::JointKind;
use hd_retarget::math::{Quat, Vec3};
use hd_retarget::targets::TargetTable;
use hd_retarget::{
    mjcf, BodyPoses, Qpos, RetargetConfig, Retargeter, BUILTIN_MJCF, BUILTIN_TARGET_CONFIG,
};
use serde_json::Value as Json;

fn golden() -> &'static Json {
    static G: std::sync::OnceLock<Json> = std::sync::OnceLock::new();
    G.get_or_init(|| {
        let p =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/data/holoretarget_v141.json");
        serde_json::from_str(&std::fs::read_to_string(p).expect("golden data")).unwrap()
    })
}

fn b64_f32(v: &Json) -> Vec<f32> {
    use base64::Engine as _;
    let b = base64::engine::general_purpose::STANDARD
        .decode(v.as_str().unwrap())
        .unwrap();
    b.chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn fvec(v: &Json) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn ivec(v: &Json) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}

struct Frame {
    body: BodyPoses,
    obj_pos: Vec<Vec3>,
    obj_rot: Vec<Quat>,
    q_seed: Vec<f64>,
    q_solved: Vec<f64>,
    accept: i64,
    reference: Qpos,
}

struct Scenario {
    name: String,
    reset_before: Vec<usize>,
    frames: Vec<Frame>,
}

fn scenarios() -> Vec<Scenario> {
    golden()["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| Scenario {
            name: s["name"].as_str().unwrap().to_string(),
            reset_before: ivec(&s["reset_before"])
                .into_iter()
                .map(|i| i as usize)
                .collect(),
            frames: s["frames"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| {
                    let b = b64_f32(&f["body"]);
                    let mut body = [[0f32; 7]; 24];
                    for (j, row) in body.iter_mut().enumerate() {
                        row.copy_from_slice(&b[j * 7..j * 7 + 7]);
                    }
                    let p = b64_f32(&f["obj_pos"]);
                    let r = b64_f32(&f["obj_rot_xyzw"]);
                    Frame {
                        body,
                        obj_pos: p
                            .chunks(3)
                            .map(|c| Vec3::new(c[0] as f64, c[1] as f64, c[2] as f64))
                            .collect(),
                        obj_rot: r
                            .chunks(4)
                            .map(|c| Quat::new(c[3] as f64, c[0] as f64, c[1] as f64, c[2] as f64))
                            .collect(),
                        q_seed: b64_f32(&f["q_seed"]).iter().map(|x| *x as f64).collect(),
                        q_solved: b64_f32(&f["q_solved"]).iter().map(|x| *x as f64).collect(),
                        accept: f["accept"].as_i64().unwrap(),
                        reference: b64_f32(&f["ref"]).try_into().unwrap(),
                    }
                })
                .collect(),
        })
        .collect()
}

fn retargeter() -> Retargeter {
    Retargeter::new(&RetargetConfig::default()).unwrap()
}

#[test]
fn auto_leg_length_norm_restores_short_operator_standing_height() {
    let mut raw_r = Retargeter::new(&RetargetConfig {
        auto_leg_length_norm: false,
        ..RetargetConfig::default()
    })
    .unwrap();
    let normalized = RetargetConfig {
        auto_leg_length_norm: true,
        ..RetargetConfig::default()
    };
    let mut norm_r = Retargeter::new(&normalized).unwrap();
    // Take standard standing scenario frame 0 and scale skeleton down to 0.80x (~74cm pelvis-to-foot)
    let base = scenarios().into_iter().find(|s| s.name == "stand_wave_squat").unwrap().frames[0].body;
    let mut short = base;
    for row in &mut short {
        row[0] *= 0.80;
        row[1] *= 0.80;
        row[2] *= 0.80;
    }
    let mut q_raw = [0.0f32; 36];
    let mut q_norm = [0.0f32; 36];
    let mut q_std = [0.0f32; 36];
    let mut std_r = Retargeter::new(&normalized).unwrap();
    for _ in 0..60 {
        q_raw = raw_r.retarget(&short);
        q_norm = norm_r.retarget(&short);
        q_std = std_r.retarget(&base);
    }
    // Raw drops root_z ~12cm and bends knees; normalized matches standard standing height & straight knees!
    assert!(q_raw[2] < 0.73, "expected raw short root_z < 0.73, got {}", q_raw[2]);
    assert!((q_norm[2] - q_std[2]).abs() < 1e-3, "norm root_z {} vs std {}", q_norm[2], q_std[2]);
    assert!((q_norm[10] - q_std[10]).abs() < 1e-2, "norm left knee {} vs std {}", q_norm[10], q_std[10]);
}

/// Running max of |a - b| with its location.
#[derive(Default)]
struct MaxErr {
    v: f64,
    at: String,
}

impl MaxErr {
    fn add(&mut self, d: f64, at: impl FnOnce() -> String) {
        assert!(d.is_finite(), "non-finite difference at {}", at());
        if d > self.v {
            self.v = d;
            self.at = at();
        }
    }
    fn check(&self, what: &str, tol: f64) {
        eprintln!(
            "{what}: max |d| = {:.3e} (tol {tol:.0e}) at {}",
            self.v, self.at
        );
        assert!(
            self.v <= tol,
            "{what}: max |d| = {:.3e} > {tol:.0e} at {}",
            self.v,
            self.at
        );
    }
}

#[test]
fn model_matches_newton() {
    let g = &golden()["model"];
    let m = mjcf::parse(BUILTIN_MJCF).unwrap();
    let names: Vec<String> = g["body_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        m.joints.iter().map(|j| j.body.clone()).collect::<Vec<_>>(),
        names
    );
    let tn = &g["joint_type_names"];
    let code = |k: JointKind| match k {
        JointKind::Free => tn["FREE"].as_i64().unwrap(),
        JointKind::Revolute => tn["REVOLUTE"].as_i64().unwrap(),
        JointKind::Fixed => tn["FIXED"].as_i64().unwrap(),
    };
    let types = ivec(&g["joint_type"]);
    let parents = ivec(&g["joint_parent"]);
    let q_start = ivec(&g["joint_q_start"]);
    let qd_start = ivec(&g["joint_qd_start"]);
    let axes: Vec<Vec<f64>> = g["joint_axis"]
        .as_array()
        .unwrap()
        .iter()
        .map(fvec)
        .collect();
    let mut err = MaxErr::default();
    for (i, j) in m.joints.iter().enumerate() {
        assert_eq!(code(j.kind), types[i], "joint {i} type");
        assert_eq!(
            j.parent.map(|p| p as i64).unwrap_or(-1),
            parents[i],
            "joint {i} parent"
        );
        assert_eq!(j.q_start as i64, q_start[i]);
        assert_eq!(j.qd_start as i64, qd_start[i]);
        for (key, tf) in [("joint_X_p", j.x_p), ("joint_X_c", j.x_c)] {
            let n = fvec(&g[key][i]);
            let d = (tf.p - Vec3::new(n[0], n[1], n[2])).norm();
            err.add(d, || format!("{key}[{i}].p"));
            let q = Quat::new(n[6], n[3], n[4], n[5]);
            err.add(1.0 - tf.q.dot(q).abs(), || format!("{key}[{i}].q"));
        }
        if j.kind == JointKind::Revolute {
            let a = &axes[j.qd_start];
            err.add((j.axis - Vec3::new(a[0], a[1], a[2])).norm(), || {
                format!("axis {i}")
            });
        }
    }
    // newton's *_start arrays have one trailing entry (= total count)
    assert_eq!(q_start.len(), m.joints.len() + 1);
    assert_eq!(*q_start.last().unwrap(), m.coord_count as i64);
    assert_eq!(*qd_start.last().unwrap(), m.dof_count as i64);
    for (k, (lo, hi)) in fvec(&g["joint_limit_lower"])
        .iter()
        .zip(fvec(&g["joint_limit_upper"]))
        .enumerate()
    {
        assert_eq!(m.limit_lower[k], *lo, "lower limit of dof {k}");
        assert_eq!(m.limit_upper[k], hi, "upper limit of dof {k}");
    }
    for (a, b) in m.q0.iter().zip(fvec(&g["joint_q"])) {
        err.add((a - b).abs(), || "q0".into());
    }
    err.check("kinematic model", 1e-6);

    // objective links and the dofs that move them
    let table = TargetTable::from_json(BUILTIN_TARGET_CONFIG, "ik_match_table2").unwrap();
    let links: Vec<i64> = table
        .defs
        .iter()
        .map(|d| m.body_index(&d.robot_body).unwrap() as i64)
        .collect();
    assert_eq!(links, ivec(&g["target_link_index"]));
    let pos_defs: Vec<i64> = (0..table.defs.len())
        .filter(|&i| table.defs[i].pos_weight != 0.0)
        .map(|i| i as i64)
        .collect();
    let rot_defs: Vec<i64> = (0..table.defs.len())
        .filter(|&i| table.defs[i].rot_weight != 0.0)
        .map(|i| i as i64)
        .collect();
    assert_eq!(pos_defs, ivec(&g["position_def_indices"]));
    assert_eq!(rot_defs, ivec(&g["rotation_def_indices"]));
    for (defs, key) in [
        (&pos_defs, "pos_affects_dof"),
        (&rot_defs, "rot_affects_dof"),
    ] {
        for (k, &d) in defs.iter().enumerate() {
            let mask = ivec(&g[key][k]);
            let ours = m.ancestor_dofs(links[d as usize] as usize);
            let theirs: Vec<usize> = (0..mask.len()).filter(|&i| mask[i] != 0).collect();
            assert_eq!(ours, theirs, "{key}[{k}]");
        }
    }
    assert_eq!(
        retargeter().residual_count() as i64,
        g["n_residuals"].as_i64().unwrap()
    );
}

#[test]
fn targets_match() {
    let mut r = retargeter();
    let (mut pos, mut rot, mut seed) = (MaxErr::default(), MaxErr::default(), MaxErr::default());
    for s in scenarios() {
        r.reset();
        for (i, f) in s.frames.iter().enumerate() {
            if s.reset_before.contains(&i) {
                r.reset();
            }
            r.set_targets(&f.body);
            let (p, q) = r.objectives();
            for (k, (a, b)) in p.iter().zip(&f.obj_pos).enumerate() {
                pos.add((*a - *b).norm(), || {
                    format!("{} frame {i} pos target {k}", s.name)
                });
            }
            for (k, (a, b)) in q.iter().zip(&f.obj_rot).enumerate() {
                rot.add(
                    (a.to_wxyz()
                        .iter()
                        .zip(b.to_wxyz())
                        .map(|(x, y)| (x - y).abs()))
                    .fold(0.0, f64::max),
                    || format!("{} frame {i} rot target {k}", s.name),
                );
            }
            for c in 0..7 {
                seed.add((r.joint_q()[c] - f.q_seed[c]).abs(), || {
                    format!("{} frame {i} root seed {c}", s.name)
                });
            }
            // keep the warm start on the GPU's trajectory
            r.set_joint_q(&f.q_solved);
        }
    }
    pos.check("position targets (m)", 1e-5);
    rot.check("rotation targets", 1e-5);
    seed.check("root seed", 1e-5);
}

#[test]
fn single_lm_step() {
    let mut r = retargeter();
    for s in scenarios() {
        let mut e = MaxErr::default();
        for (i, f) in s.frames.iter().enumerate() {
            r.set_objectives(&f.obj_pos, &f.obj_rot);
            r.set_joint_q(&f.q_seed);
            let st = r.solve();
            assert_eq!(
                st.accepted as i64, f.accept,
                "{} frame {i}: LM accept flag",
                s.name
            );
            for (c, (a, b)) in r.joint_q().iter().zip(&f.q_solved).enumerate() {
                e.add((a - b).abs(), || format!("frame {i} coord {c}"));
            }
        }
        // stress: random 0.15 quaternion noise makes the step ill-conditioned
        let tol = if s.name == "stress" { 2e-3 } else { 2e-4 };
        e.check(&format!("{}: one LM step, joint_q", s.name), tol);
    }
}

#[test]
fn pack_matches() {
    let mut r = retargeter();
    let mut e = MaxErr::default();
    for s in scenarios() {
        for (i, f) in s.frames.iter().enumerate() {
            let first = i == 0 || s.reset_before.contains(&i);
            r.set_previous_output(if first {
                None
            } else {
                Some(&s.frames[i - 1].reference)
            });
            r.set_joint_q(&f.q_solved);
            let out = r.pack();
            for (c, (a, b)) in out.iter().zip(&f.reference).enumerate() {
                e.add((*a as f64 - *b as f64).abs(), || {
                    format!("{} frame {i} [{c}]", s.name)
                });
            }
        }
    }
    e.check("packed qpos", 1e-5);
}

#[test]
fn free_running() {
    let self_noise = &golden()["meta"]["self_noise"]["stand_wave_squat"];
    eprintln!("GPU self-noise (1e-6 input noise), stand_wave_squat: {self_noise}");
    let mut r = retargeter();
    for s in scenarios() {
        let (lo, hi) = (r.dof_limits().0.to_vec(), r.dof_limits().1.to_vec());
        let (mut root_p, mut root_q, mut dof) =
            (MaxErr::default(), MaxErr::default(), MaxErr::default());
        r.reset();
        for (i, f) in s.frames.iter().enumerate() {
            if s.reset_before.contains(&i) {
                r.reset();
            }
            let out = r.retarget(&f.body);
            assert!(
                out.iter().all(|x| x.is_finite()),
                "{} frame {i}: non-finite output",
                s.name
            );
            for k in 0..29 {
                let v = out[7 + k] as f64;
                assert!(
                    v >= lo[k] - 1e-6 && v <= hi[k] + 1e-6,
                    "{} frame {i}: joint {k} outside its limits",
                    s.name
                );
            }
            let d = |c: usize| (out[c] as f64 - f.reference[c] as f64).abs();
            (0..3).for_each(|c| root_p.add(d(c), || format!("frame {i}")));
            (3..7).for_each(|c| root_q.add(d(c), || format!("frame {i}")));
            (7..36).for_each(|c| dof.add(d(c), || format!("frame {i} joint {}", c - 7)));
        }
        if s.name == "stress" {
            eprintln!(
                "{}: free-running not compared (chaotic); dof max |d| = {:.3e}",
                s.name, dof.v
            );
            continue;
        }
        root_p.check(&format!("{}: root position (m)", s.name), 1e-5);
        root_q.check(&format!("{}: root quaternion", s.name), 5e-5);
        dof.check(&format!("{}: joints (rad)", s.name), 5e-4);
    }
}
