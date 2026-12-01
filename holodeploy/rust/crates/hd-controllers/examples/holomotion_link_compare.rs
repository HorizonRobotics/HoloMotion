//! HoloMotion v2.0 link-policy controller replay for Python cross-checking.
//!
//! Runs the full controller (obs build + KV loop + action unpacking) in the
//! static-standing scenario used by `holodeploy-rs model-check` and prints the
//! per-step observation and raw action (ONNX order), so it can be diffed
//! against Python + onnxruntime (`scripts`-side reference).
//!
//! Usage:
//!     cargo run -p hd-controllers --example holomotion_link_compare \
//!         --no-default-features --features holomotion -- \
//!         models/model_10500.onnx 3

use hd_controllers::holomotion::static_window_frame;
use hd_controllers::holomotion_link::HoloMotionLinkController;
use hd_core::{Controller, RobotSpec, RobotState};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = args
        .get(1)
        .map(|s| s.as_str())
        .unwrap_or("models/model_10500.onnx");
    let steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);

    let robot = RobotSpec::load("robots/unitree_g1_backpack.yaml")?;
    let cfg: serde_yaml::Value = serde_yaml::from_str(&format!(
        "kind: holomotion_link\nname: holomotion_v2\nmodel: {model}\nproviders: cpu\nintra_op_threads: 2\nallow_cpu_fallback: false\nstand_height: 0.79\nrequire_pinned_sha256: false"
    ))?;
    let mut c = HoloMotionLinkController::new(&robot, &cfg)?;
    let info = c.info();
    c.load()?;

    let q = info.default_q.clone();
    let st = RobotState::at_pose(&q);
    let frame = static_window_frame(&q, 0.79, 1.0 / info.control_hz);

    c.observe_command(&frame);
    c.prepare(&st);
    match c.activation_ready(&st) {
        Ok(()) => {}
        Err(e) => anyhow::bail!("activation not ready: {e}"),
    }
    c.reset(&st)?;

    let mut out = serde_json::Map::new();
    out.insert("default_q".into(), serde_json::json!(q));
    out.insert(
        "onnx_joint_names".into(),
        serde_json::json!(c.metadata().map(|m| m.joint_names.clone())),
    );
    let mut obs_seq = Vec::new();
    let mut action_seq = Vec::new();
    for _ in 0..steps {
        c.step(&st, &frame)?;
        obs_seq.push(c.last_obs().to_vec());
        action_seq.push(c.last_action().to_vec());
    }
    out.insert("obs".into(), serde_json::json!(obs_seq));
    out.insert("action".into(), serde_json::json!(action_seq));
    out.insert(
        "step_idx".into(),
        serde_json::json!(c.kv().map(|k| k.step_idx)),
    );
    println!("{}", serde_json::to_string_pretty(&serde_json::Value::Object(out))?);
    Ok(())
}
