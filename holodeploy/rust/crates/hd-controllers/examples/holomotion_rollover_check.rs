//! Non-actuating real-model check: identical observations/cache across a rebase.
use anyhow::{bail, Result};
use hd_controllers::holomotion::{static_window_frame, KvState, NJ};
use hd_controllers::holomotion_link::{HoloMotionLinkController, LINK_OBS_DIM};
use hd_controllers::rope_rollover::RopeRollover;
use hd_core::{Controller, RobotSpec, RobotState};
use hd_infer::{InferOptions, OnnxModel, Providers, TensorIn};

fn infer(
    model: &mut OnnxModel,
    kv: &mut KvState,
    shape: &[usize; 6],
    obs: &[f32],
) -> Result<[f32; NJ]> {
    let mut action = [0f32; NJ];
    let step = [kv.step_idx];
    model.run_into(
        [
            TensorIn::f32(&[1, LINK_OBS_DIM], obs),
            TensorIn::f32(shape, &kv.past),
            TensorIn::i64(&[1], &step),
        ],
        &mut [(0, &mut action), (1, &mut kv.present)],
    )?;
    kv.after_step();
    Ok(action)
}

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("usage: holomotion_rollover_check MODEL.onnx"))?;
    let robot = RobotSpec::load("robots/unitree_g1.yaml")?;
    let providers = Providers::parse(&std::env::args().nth(2).unwrap_or("cpu".into()))?;
    let config = serde_yaml::from_str(&format!("kind: holomotion_link\nname: rollover_check\nmodel: {path}\nproviders: {providers}\nintra_op_threads: 1\n"))?;
    let mut controller = HoloMotionLinkController::new(&robot, &config)?;
    controller.load()?;
    let q = controller.info().default_q;
    let state = RobotState::at_pose(&q);
    let frame = static_window_frame(&q, 0.793, 0.02);
    controller.reset(&state)?;
    controller.step(&state, &frame)?;
    let mut obs = controller.last_obs().to_vec();
    let mut model = OnnxModel::load(
        &path,
        &InferOptions {
            intra_threads: 1,
            providers,
            ..Default::default()
        },
    )?;
    let shape: [usize; 6] = model.inputs()[1]
        .shape
        .iter()
        .map(|x| *x as usize)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let mut reference = KvState::new(shape.iter().product(), 8192, 64);
    reference.step_idx = 8128 - shape[3] as i64;
    for _ in 0..shape[3] {
        infer(&mut model, &mut reference, &shape, &obs)?;
    }
    let mut rebased = reference.clone();
    let mut rollover = RopeRollover::new(shape, 8128, 10000.0)?;
    rollover.before_step(&mut rebased)?;
    let write_slot_preserved =
        reference.step_idx % shape[3] as i64 == rebased.step_idx % shape[3] as i64;
    let span = shape[2..].iter().product::<usize>();
    let values_exact = (0..shape[0]).all(|layer| {
        let start = (layer * 2 + 1) * span;
        reference.past[start..start + span] == rebased.past[start..start + span]
    });
    let mut worst = 0f32;
    // Absolute side remains in the original table, positions 8128..8191.
    for i in 0..64 {
        obs[3] = 0.02 * (i as f32 * 0.1).sin();
        let a = infer(&mut model, &mut reference, &shape, &obs)?;
        let b = infer(&mut model, &mut rebased, &shape, &obs)?;
        for (x, y) in a.iter().zip(b) {
            if !x.is_finite() || !y.is_finite() {
                bail!("nonfinite action");
            }
            worst = worst.max((x - y).abs());
        }
    }
    // Explicit FP32 acceptance bound, no clipping or altered input observations.
    if worst > 1e-3 || !values_exact || !write_slot_preserved || rebased.resets != 0 {
        bail!("rollover parity failed: action max error={worst}, V exact={values_exact}, ring={write_slot_preserved}");
    }
    println!(
        "{}",
        serde_json::json!({"passed":true,"providers":model.providers(),"compared_steps":64,"absolute_positions":[8128,8191],"rebased_positions":[32,95],"action_max_abs_error":worst,"action_tolerance":1e-3,"v_bit_exact":values_exact,"ring_slot_preserved":write_slot_preserved,"cache_resets":rebased.resets,"position_shift":rollover.last_shift,"rollover_seconds":rollover.last_seconds})
    );
    Ok(())
}
