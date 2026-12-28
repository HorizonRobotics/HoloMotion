//! Offline joystick and replay check. Builds no HAL, DDS transport, runtime or guard writer.
use anyhow::{ensure, Result};
use hd_core::{RobotSpec, RobotState, Telemetry};
use serde_yaml::Value;

pub fn run(config: &Value) -> Result<()> {
    let robot = RobotSpec::from_value(&config["robot"])?;
    let mut controller = hd_controllers::create_controller(&robot, &config["controller"])?;
    controller.load()?;
    let info = controller.info();
    let shared = info.model_sha256.contains_key("joystick.policy");
    ensure!(
        shared || info.kind == "holomotion_v21_flow",
        "shared walker required"
    );
    let mut state = RobotState::at_pose(&info.default_q);
    let mut frame = match info.kind.as_str() {
        "supermimic_heft" | "holomotion_1_5" => {
            hd_controllers::supermimic::static_heft_frame(&state.q, 0)
        }
        "supermimic_mlp" | "supermimic_transformer" => {
            hd_controllers::supermimic::static_frame(&state.q, 0)
        }
        "holomotion_link" | "holomotion_v21_flow" => {
            hd_controllers::holomotion::static_window_frame(&state.q, 0.793, 0.02)
        }
        _ => anyhow::bail!("unsupported primary tracker"),
    };
    controller.reset(&state)?;
    controller.stand_ready(&state).map_err(anyhow::Error::msg)?;
    controller.set_stand(true);
    // Keep the legacy forward check; exercise the new lateral gait in v2.1.
    let moving = if shared {
        [0.15, 0., 0.]
    } else {
        [0., 0.15, 0.]
    };
    let mut last = None;
    for tick in 0..400 {
        state.stamp_ns = tick * 20_000_000;
        frame.stamp_ns = state.stamp_ns;
        frame.velocity = Some(if (150..250).contains(&tick) {
            moving
        } else {
            [0.; 3]
        });
        controller.observe_command(&frame);
        let command = controller.step(&state, &frame)?;
        finite(&command)?;
        if tick == 220 {
            ensure!(
                controller.activation_ready(&state).is_err(),
                "moving walker must refuse replay"
            );
            if !shared {
                ensure!(
                    matches!(controller.telemetry().get("stand_walk"), Some(Telemetry::Vec(v))
                             if v.get(1).is_some_and(|vy| *vy > 0.1)),
                    "v2.1 primary controller must drive the lateral stand/walk gait"
                );
            }
        }
        last = Some(command);
    }
    if shared {
        ensure!(
            controller.telemetry().get("execution_controller")
                == Some(&Telemetry::Str("supermimic_transformer".into()))
        );
    }
    controller
        .activation_ready(&state)
        .map_err(anyhow::Error::msg)?;
    controller.set_stand(false);
    for tick in 400..800 {
        state.stamp_ns = tick * 20_000_000;
        frame.stamp_ns = state.stamp_ns;
        frame.velocity = None;
        controller.observe_command(&frame);
        let command = controller.step(&state, &frame)?;
        finite(&command)?;
        if shared && tick == 400 {
            let previous = last.as_ref().unwrap();
            ensure!(
                command.q == previous.q && command.kp == previous.kp && command.kd == previous.kd,
                "first replay command must preserve the outgoing command"
            );
        }
    }
    let telemetry = controller.telemetry();
    if shared {
        ensure!(telemetry.get("execution_controller") == Some(&Telemetry::Str(info.kind.clone())));
    } else {
        ensure!(
            telemetry.get("stand") == Some(&Telemetry::I64(0))
                && !telemetry.contains_key("stand_walk"),
            "v2.1 did not exit stand/walk for tracking"
        );
    }
    controller.close();
    let entry_continuity = if shared {
        "true"
    } else {
        "not_applicable_same_controller"
    };
    println!("PASS primary={} walking=400 replay=400 finite=true moving_replay_refused=true entry_continuity={entry_continuity} no_hal=true", info.kind);
    for (key, hash) in info.model_sha256 {
        println!("{key}: {hash}");
    }
    Ok(())
}

fn finite(command: &hd_core::JointCommand) -> Result<()> {
    ensure!(
        command
            .q
            .iter()
            .chain(&command.dq)
            .chain(&command.kp)
            .chain(&command.kd)
            .chain(&command.tau_ff)
            .all(|value| value.is_finite()),
        "nonfinite controller command"
    );
    Ok(())
}
