//! HoloMotion v1.4.1 parity against the canonical kernel of the v1.4.1 tag, replaying
//! `tests/golden/data/holomotion_v141.json` (`scripts/holomotion_golden.py`).
//!
//! * `observation_parity`: the Rust observation builder vs the Warp kernel, obs
//!   max-abs-err <= 1e-5 (no model needed);
//! * `controller_parity`: the full controller (window handling, yaw alignment, freeze,
//!   KV loop) vs Python + onnxruntime: obs <= 1e-5, actions <= 1e-4. Skipped when
//!   `models/holomotion_v141/model_16200.onnx` (not committed, `make models`) is absent;
//! * `rope_reset_restarts_the_window`: RoPE reset at step 8128 == fresh start.

use std::path::{Path, PathBuf};

use hd_controllers::holomotion::{
    build_observation, sample_times, yaw_alignment, HoloMotionController, ObsInputs, NJ, OBS_DIM, QPOS_DIM,
};
use hd_core::{Array2, CommandFrame, Controller, RobotSpec, RobotState};
use serde_json::Value as Json;

const WINDOW: usize = 13;

fn golden() -> Json {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/data/holomotion_v141.json");
    serde_json::from_str(&std::fs::read_to_string(p).expect("golden data")).unwrap()
}

fn fvec(v: &Json) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn hex_f32(s: &str) -> Vec<f32> {
    let b: Vec<u8> = (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect();
    b.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn max_err(a: &[f32], b: &[f32]) -> (f64, usize) {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).enumerate().map(|(i, (x, y))| (((*x as f64) - (*y as f64)).abs(), i)).fold((0.0, 0), |m, e| {
        if e.0 > m.0 {
            e
        } else {
            m
        }
    })
}

struct Scenario {
    name: String,
    traj: Vec<Vec<f64>>,
    freeze_from: Option<usize>,
    states: Vec<RobotState>,
    align: Vec<f32>,
    obs: Vec<Vec<f32>>,
    actions: Vec<Vec<f32>>,
}

fn scenarios(g: &Json) -> Vec<Scenario> {
    g["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| Scenario {
            name: s["name"].as_str().unwrap().to_string(),
            traj: s["traj"].as_array().unwrap().iter().map(fvec).collect(),
            freeze_from: s["freeze_from"].as_u64().map(|v| v as usize),
            states: s["states"]
                .as_array()
                .unwrap()
                .iter()
                .map(|st| {
                    let mut r = RobotState::at_pose(&fvec(&st["q"]));
                    r.dq = fvec(&st["dq"]);
                    let q = fvec(&st["quat"]);
                    r.base_quat = [q[0], q[1], q[2], q[3]];
                    let w = fvec(&st["gyro"]);
                    r.base_gyro = [w[0], w[1], w[2]];
                    r
                })
                .collect(),
            align: fvec(&s["yaw_alignment"]).iter().map(|v| *v as f32).collect(),
            obs: s["obs_f32le_hex"].as_array().unwrap().iter().map(|h| hex_f32(h.as_str().unwrap())).collect(),
            actions: s["action_f32le_hex"].as_array().unwrap().iter().map(|h| hex_f32(h.as_str().unwrap())).collect(),
        })
        .collect()
}

/// Window rows for step `s` (freeze: 13 x the last received current row).
fn window(sc: &Scenario, s: usize) -> Vec<Vec<f64>> {
    match sc.freeze_from {
        Some(f) if s >= f => vec![sc.traj[f - 1 + 1].clone(); WINDOW],
        _ => sc.traj[s..s + WINDOW].to_vec(),
    }
}

fn frame_of(rows: &[Vec<f64>]) -> CommandFrame {
    let mut j = Array2::zeros(WINDOW, NJ);
    let mut r = Array2::zeros(WINDOW, 7);
    for (k, row) in rows.iter().enumerate() {
        r.row_mut(k).copy_from_slice(&row[..7]);
        j.row_mut(k).copy_from_slice(&row[7..]);
    }
    CommandFrame { joint_reference: Some(j), root_reference: Some(r), reference_dt: 0.02, ..Default::default() }
}

fn p2r(g: &Json) -> Vec<usize> {
    let robot: Vec<String> = g["robot_joint_names"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().into()).collect();
    g["onnx_joint_names"].as_array().unwrap().iter().map(|n| robot.iter().position(|r| r == n.as_str().unwrap()).unwrap()).collect()
}

#[test]
fn observation_parity() {
    let g = golden();
    let idx = p2r(&g);
    let default: Vec<f32> = fvec(&g["default_joint_pos_onnx"]).iter().map(|v| *v as f32).collect();
    let times = sample_times(50.0);
    let mut worst = 0.0f64;
    for sc in scenarios(&g) {
        let mut last_action = vec![0f32; NJ];
        let mut align = None;
        for (s, st) in sc.states.iter().enumerate() {
            let rows = window(&sc, s);
            let qpos: Vec<f32> = rows.iter().flat_map(|r| r.iter().map(|v| *v as f32)).collect();
            assert_eq!(qpos.len(), WINDOW * QPOS_DIM);
            let rq = st.base_quat.map(|v| v as f32);
            if s == 0 {
                align = yaw_alignment([qpos[QPOS_DIM + 3], qpos[QPOS_DIM + 4], qpos[QPOS_DIM + 5], qpos[QPOS_DIM + 6]], rq);
                let a = align.unwrap();
                let (e, _) = max_err(&a, &sc.align);
                assert!(e <= 1e-6, "{}: yaw alignment {a:?} vs {:?}", sc.name, sc.align);
            }
            let dp: Vec<f32> = idx.iter().map(|&i| st.q[i] as f32).collect();
            let dv: Vec<f32> = idx.iter().map(|&i| st.dq[i] as f32).collect();
            let inp = ObsInputs {
                qpos: &qpos,
                times: &times,
                ref_dof_indices: &idx,
                robot_quat: rq,
                robot_gyro: st.base_gyro.map(|v| v as f32),
                dof_pos: &dp,
                dof_vel: &dv,
                last_action: &last_action,
                default_dof_pos: &default,
                yaw_alignment: align,
            };
            let mut out = vec![0f32; OBS_DIM];
            build_observation(&inp, &mut out);
            let (e, i) = max_err(&out, &sc.obs[s]);
            assert!(e <= 1e-5, "{} step {s}: obs[{i}] {} vs golden {} (err {e:.3e})", sc.name, out[i], sc.obs[s][i]);
            worst = worst.max(e);
            last_action.clone_from(&sc.actions[s]);
        }
    }
    eprintln!("observation parity: max abs err {worst:.3e}");
}

fn model_controller(robot: &RobotSpec) -> Option<HoloMotionController> {
    let model = hd_core::config::resolve_path("models/holomotion_v141/model_16200.onnx");
    if !model.is_file() {
        eprintln!("skipping: {} missing (make models)", model.display());
        return None;
    }
    if !hd_infer::runtime_available() {
        eprintln!("skipping: ONNX Runtime not loadable");
        return None;
    }
    // hashing 1.6 GB in a debug test build is slow; the pinned hash is checked by model-check
    let cfg: serde_yaml::Value = serde_yaml::from_str(&format!(
        "kind: holomotion_motion\nmodel: {}\nsha256: ''\nintra_op_threads: 2",
        PathBuf::from(&model).display()
    ))
    .unwrap();
    let mut c = HoloMotionController::new(robot, &cfg).unwrap();
    c.load().unwrap();
    Some(c)
}

#[test]
fn controller_parity() {
    let robot = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
    let Some(mut c) = model_controller(&robot) else { return };
    let g = golden();
    let (mut we, mut wa) = (0.0f64, 0.0f64);
    for sc in scenarios(&g) {
        let mut first = true;
        for (s, st) in sc.states.iter().enumerate() {
            // the freeze scenario: from `freeze_from` on the source sends no window
            let frame = match sc.freeze_from {
                Some(f) if s >= f => CommandFrame::default(),
                _ => frame_of(&window(&sc, s)),
            };
            c.observe_command(&frame);
            if first {
                assert_eq!(c.activation_ready(st), Ok(()));
                c.reset(st).unwrap();
                first = false;
            }
            c.step(st, &frame).unwrap();
            assert_eq!(c.reference_frozen(), sc.freeze_from.is_some_and(|f| s >= f), "{} step {s}", sc.name);
            let (e, i) = max_err(c.last_obs(), &sc.obs[s]);
            assert!(e <= 1e-5, "{} step {s}: obs[{i}] err {e:.3e}", sc.name);
            let (ea, ia) = max_err(c.last_action(), &sc.actions[s]);
            assert!(ea <= 1e-4, "{} step {s}: action[{ia}] {} vs {} (err {ea:.3e})", sc.name, c.last_action()[ia], sc.actions[s][ia]);
            we = we.max(e);
            wa = wa.max(ea);
        }
        assert_eq!(c.kv().unwrap().step_idx, sc.states.len() as i64);
    }
    eprintln!("controller parity: obs max err {we:.3e}, action max err {wa:.3e}");
}

#[test]
fn rope_reset_restarts_the_window() {
    let robot = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
    let Some(mut a) = model_controller(&robot) else { return };
    let g = golden();
    let sc = &scenarios(&g)[0];
    let run = |c: &mut HoloMotionController, s: usize| {
        let f = frame_of(&window(sc, s));
        c.observe_command(&f);
        c.step(&sc.states[s], &f).unwrap();
        c.last_action().to_vec()
    };
    a.observe_command(&frame_of(&window(sc, 0)));
    a.reset(&sc.states[0]).unwrap();
    for s in 0..3 {
        run(&mut a, s); // non-zero KV cache
    }
    let rope = a.kv().unwrap().rope_max;
    assert_eq!(rope, 8192);
    a.set_step_idx(rope - 64 - 1); // 8127: runs normally
    run(&mut a, 3);
    assert_eq!((a.kv().unwrap().step_idx, a.kv().unwrap().resets), (rope - 64, 0));
    let (last, align) = (a.last_action().to_vec(), a.yaw_alignment());
    // 8128 -> KV zeroed and step_idx 0 before the inference
    let x = run(&mut a, 4);
    assert_eq!((a.kv().unwrap().step_idx, a.kv().unwrap().resets), (1, 1));
    // == a fresh controller (KV 0, step 0) with the same last action and alignment
    // (a RoPE reset keeps both, like HoloMotion)
    let mut b = model_controller(&robot).unwrap();
    b.observe_command(&frame_of(&window(sc, 4)));
    b.reset(&sc.states[4]).unwrap();
    b.set_yaw_alignment(align);
    b.set_last_action(&last);
    let y = run(&mut b, 4);
    assert_eq!(x, y);
    assert_eq!(a.last_obs(), b.last_obs());
}
