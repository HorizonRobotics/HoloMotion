//! Offline controller check. Builds no HAL, DDS transport, runtime or guard writer.
use anyhow::{ensure, Result};
use hd_core::{RobotSpec, RobotState, Telemetry};

fn main() -> Result<()> {
    let profile = std::env::args().nth(1).expect("profile YAML argument required");
    let config = hd_app::load_profile(&profile, &[])?;
    let robot = RobotSpec::from_value(&config["robot"])?;
    let mut controller = hd_controllers::create_controller(&robot, &config["controller"])?;
    controller.load()?;
    let info = controller.info();
    ensure!(info.model_sha256.contains_key("joystick.policy"), "shared walker required");
    let mut state = RobotState::at_pose(&info.default_q);
    let mut frame = match info.kind.as_str() {
        "supermimic_heft" | "holomotion_1_5" => hd_controllers::supermimic::static_heft_frame(&state.q, 0),
        "supermimic_mlp" | "supermimic_transformer" => hd_controllers::supermimic::static_frame(&state.q, 0),
        "holomotion_link" => hd_controllers::holomotion::static_window_frame(&state.q, 0.793, 0.02),
        _ => anyhow::bail!("unsupported primary tracker"),
    };
    controller.reset(&state)?;
    controller.stand_ready(&state).map_err(anyhow::Error::msg)?;
    controller.set_stand(true);
    let mut last = None;
    for tick in 0..400 {
        state.stamp_ns = tick * 20_000_000;
        frame.stamp_ns = state.stamp_ns;
        frame.velocity = Some(if (150..250).contains(&tick) { [0.15, 0., 0.] } else { [0.; 3] });
        controller.observe_command(&frame);
        let command = controller.step(&state, &frame)?;
        finite(&command)?;
        if tick == 220 { ensure!(controller.activation_ready(&state).is_err(), "moving walker must refuse replay"); }
        last = Some(command);
    }
    ensure!(controller.telemetry()["execution_controller"] == Telemetry::Str("supermimic_transformer".into()));
    controller.activation_ready(&state).map_err(anyhow::Error::msg)?;
    controller.set_stand(false);
    for tick in 400..800 {
        state.stamp_ns = tick * 20_000_000;
        frame.stamp_ns = state.stamp_ns;
        frame.velocity = None;
        controller.observe_command(&frame);
        let command = controller.step(&state, &frame)?;
        finite(&command)?;
        if tick == 400 {
            let previous = last.as_ref().unwrap();
            ensure!(command.q == previous.q && command.kp == previous.kp && command.kd == previous.kd,
                "first replay command must preserve the outgoing command");
        }
    }
    ensure!(controller.telemetry()["execution_controller"] == Telemetry::Str(info.kind.clone()));
    controller.close();
    println!("PASS primary={} walking=400 replay=400 finite=true moving_replay_refused=true entry_continuity=true no_hal=true", info.kind);
    for (key, hash) in info.model_sha256 { println!("{key}: {hash}"); }
    Ok(())
}

fn finite(command: &hd_core::JointCommand) -> Result<()> {
    ensure!(command.q.iter().chain(&command.dq).chain(&command.kp)
        .chain(&command.kd).chain(&command.tau_ff).all(|value| value.is_finite()),
        "nonfinite controller command");
    Ok(())
}
