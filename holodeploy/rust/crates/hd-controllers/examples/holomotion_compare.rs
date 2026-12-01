//! Non-actuating full-controller recurrent replay against checkpoint-specific golden.

use hd_controllers::holomotion::{HoloMotionController, NJ};
use hd_core::{Array2, CommandFrame, Controller, RobotSpec, RobotState};
use serde_json::Value as Json;

const WINDOW: usize = 13;

fn fvec(v: &Json) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn hex_f32(s: &str) -> Vec<f32> {
    let b: Vec<u8> = (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect();
    b.chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn max_err(a: &[f32], b: &[f32]) -> (f64, usize) {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .enumerate()
        .map(|(i, (x, y))| (((*x as f64) - (*y as f64)).abs(), i))
        .fold((0.0, 0), |m, e| if e.0 > m.0 { e } else { m })
}

struct Scenario {
    name: String,
    traj: Vec<Vec<f64>>,
    freeze_from: Option<usize>,
    states: Vec<RobotState>,
    obs: Vec<Vec<f32>>,
    actions: Vec<Vec<f32>>,
    kv: Vec<Vec<f32>>,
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
            obs: s["obs_f32le_hex"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| hex_f32(h.as_str().unwrap()))
                .collect(),
            kv: s["kv_f32le_hex"]
                .as_array()
                .expect("golden must include KV outputs")
                .iter()
                .map(|h| hex_f32(h.as_str().unwrap()))
                .collect(),
            actions: s["action_f32le_hex"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| hex_f32(h.as_str().unwrap()))
                .collect(),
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
    CommandFrame {
        joint_reference: Some(j),
        root_reference: Some(r),
        reference_dt: 0.02,
        ..Default::default()
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    anyhow::ensure!(
        args.len() == 5,
        "usage: holomotion_compare GOLDEN MODEL SHA256 PROVIDER"
    );
    let g: Json = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    // Fail rather than comparing a different checkpoint to these actions.
    anyhow::ensure!(
        g["model_sha256"].as_str() == Some(&args[3]),
        "golden/model sha mismatch"
    );
    let robot = RobotSpec::load("robots/unitree_g1_backpack.yaml")?;
    let cfg = serde_yaml::from_str(&format!(
        "kind: holomotion_motion\nmodel: {}\nsha256: {}\nproviders: {}\nrequire_pinned_sha256: true\nallow_cpu_fallback: false\nintra_op_threads: 2",
        args[2], args[3], args[4]))?;
    let mut c = HoloMotionController::new(&robot, &cfg)?;
    c.load()?;
    let mut worst_obs = 0f64;
    let mut worst_action = 0f64;
    let mut count = 0;
    let mut worst_kv = 0f64;
    for sc in scenarios(&g) {
        let mut wo = 0f64;
        let mut wa = 0f64;
        for (s, st) in sc.states.iter().enumerate() {
            let frame = match sc.freeze_from {
                Some(f) if s >= f => CommandFrame::default(),
                _ => frame_of(&window(&sc, s)),
            };
            c.observe_command(&frame);
            if s == 0 {
                c.activation_ready(st).map_err(|e| anyhow::anyhow!(e))?;
                c.reset(st)?;
            }
            c.step(st, &frame)?;
            anyhow::ensure!(
                c.last_action().iter().all(|x| x.is_finite())
                    && c.last_obs().iter().all(|x| x.is_finite()),
                "nonfinite output"
            );
            let (eo, _) = max_err(c.last_obs(), &sc.obs[s]);
            let (ea, _) = max_err(c.last_action(), &sc.actions[s]);
            let kv = &c.kv().unwrap().past;
            anyhow::ensure!(kv.iter().all(|x| x.is_finite()), "nonfinite KV");
            let (ek, _) = max_err(kv, &sc.kv[s]);
            worst_kv = worst_kv.max(ek);
            wo = wo.max(eo);
            wa = wa.max(ea);
            count += 1;
            println!(
                "tick {} {} obs_max={:.9e} action_max={:.9e} kv_max={:.9e}",
                sc.name, s, eo, ea, ek
            );
        }
        println!(
            "scenario {} obs_max={:.9e} action_max={:.9e}",
            sc.name, wo, wa
        );
        worst_obs = worst_obs.max(wo);
        worst_action = worst_action.max(wa);
    }
    // Closed recurrent loop: last_action and KV both come from each backend's own outputs.
    // TRT FP32 round-off can propagate into the next observation's last_action.
    println!("COMPARE ticks={} obs_max={:.9e} action_max={:.9e} kv_max={:.9e} tolerances: obs=1e-5 action=1e-4 kv=1e-4",count,worst_obs,worst_action,worst_kv);
    anyhow::ensure!(
        worst_obs <= 1e-5 && worst_action <= 1e-4 && worst_kv <= 1e-4,
        "TRT/ORT closed-loop parity exceeds tolerance"
    );
    Ok(())
}
