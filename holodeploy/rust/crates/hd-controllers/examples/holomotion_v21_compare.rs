//! HoloMotion v2.1 Flow-BFM controller replay for Python cross-checking.
//!
//! Runs `HoloMotionV21FlowController` (93-D proprio history + 5x143 sparse/dense
//! commands + 5x228 Flow noise -> ONNX -> 29-DoF PD targets) in the static
//! standing scenario and prints JSON for elementwise parity checks against
//! Python `Flow5NumpyPolicy`.
//!
//! Usage:
//!     cargo run -p hd-controllers --example holomotion_v21_compare \
//!         --no-default-features --features holomotion -- \
//!         models/holomotion_v21/flow5.onnx 3 WholeBody-14 fixed

use hd_controllers::holomotion::static_window_frame;
use hd_controllers::holomotion_v21_flow::HoloMotionV21FlowController;
use hd_core::{Controller, RobotSpec, RobotState};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = args
        .get(1)
        .map(|s| s.as_str())
        .unwrap_or("models/holomotion_v21/flow5.onnx");
    let steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let command_mode = args.get(3).map(|s| s.as_str()).unwrap_or("WholeBody-14");
    let noise_mode = args.get(4).map(|s| s.as_str()).unwrap_or("fixed");

    let robot = RobotSpec::load("robots/unitree_g1.yaml")?;
    let cfg: serde_yaml::Value = serde_yaml::from_str(&format!(
        "kind: holomotion_v21_flow\nname: holomotion_v21\nmodel: {model}\nproviders: cpu\nintra_op_threads: 2\nallow_cpu_fallback: false\ncommand_mode: {command_mode}\nnoise_mode: {noise_mode}\nnoise_seed: 0\nstand_height: 0.79\nrequire_pinned_sha256: false"
    ))?;
    let mut c = HoloMotionV21FlowController::new(&robot, &cfg)?;
    let info = c.info();
    c.load()?;

    let q = info.default_q.clone();
    let st = RobotState::at_pose(&q);
    let frame = static_window_frame(&q, 0.79, 1.0 / info.control_hz);

    c.observe_command(&frame);
    c.prepare(&st);
    if let Err(e) = c.activation_ready(&st) {
        anyhow::bail!("activation not ready: {e}");
    }
    c.reset(&st)?;

    let mut history_seq = Vec::new();
    let mut commands_seq = Vec::new();
    let mut noise_seq = Vec::new();
    let mut raw_actions = Vec::new();
    let mut q_targets = Vec::new();

    for _ in 0..steps {
        let cmd = c.step(&st, &frame)?;
        history_seq.push(c.last_history().to_vec());
        commands_seq.push(c.last_commands().to_vec());
        noise_seq.push(c.last_noise().to_vec());
        raw_actions.push(c.last_raw_action().to_vec());
        q_targets.push(cmd.q);
    }

    let out = serde_json::json!({
        "default_q": q,
        "command_mode": command_mode,
        "noise_mode": noise_mode,
        "history": history_seq,
        "commands": commands_seq,
        "noise": noise_seq,
        "raw_action": raw_actions,
        "q_target": q_targets,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}
