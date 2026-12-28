use hd_app::{load_profile, validate_profile_composition};
use serde_yaml::Value;

#[test]
fn walk_profiles_require_enabled_gait_and_preserve_protective_bindings() {
    for kind in ["mlp", "transformer"] {
        let mut config = load_profile(
            &format!("profiles/real_g1_supermimic_{kind}_walk_clip.yaml"),
            &[],
        )
        .unwrap();
        validate_profile_composition(&config).unwrap();
        assert_eq!(config["guard"]["mode"], Value::from("process"));
        assert_eq!(config["hal"]["kind"], Value::from("unitree_hg"));
        assert_eq!(
            config["sources"]["remote"]["bindings"]["R1"],
            Value::from("stand")
        );
        for (button, event) in [
            ("A", "activate"),
            ("B", "hold"),
            ("L1", "damp"),
            ("select", "estop"),
            ("L2+R2", "estop"),
        ] {
            assert_eq!(
                config["sources"]["remote"]["bindings"][button],
                Value::from(event)
            );
        }
        config["controller"]["stand_walk"]["enabled"] = Value::from(false);
        validate_profile_composition(&config).unwrap();
        config["controller"]["joystick"]["enabled"] = Value::from(false);
        assert!(validate_profile_composition(&config).is_err());
    }
}

#[test]
fn shared_joystick_is_available_for_all_no_backpack_entrypoints() {
    for (kind, primary) in [
        ("supermimic_mlp", "supermimic_mlp"),
        ("supermimic_transformer", "supermimic_transformer"),
        ("holomotion_v2", "holomotion_link"),
    ] {
        for source in ["clip", "operator"] {
            let config =
                load_profile(&format!("profiles/real_g1_{kind}_{source}.yaml"), &[]).unwrap();
            assert_eq!(config["controller"]["kind"], Value::from(primary));
            assert_eq!(config["sources"]["remote"]["locomotion"], Value::from(true));
            assert_eq!(
                config["sources"]["remote"]["bindings"]["R1"],
                Value::from("stand")
            );
            assert_eq!(
                config["sources"]["remote"]["bindings"]["B"],
                Value::from("hold")
            );
            assert_eq!(
                config["sources"]["remote"]["bindings"]["L1"],
                Value::from("damp")
            );
            assert_eq!(
                config["sources"]["remote"]["bindings"]["L2+R2"],
                Value::from("estop")
            );
            assert_eq!(config["guard"]["mode"], Value::from("process"));
            let walking = hd_controllers::joystick::walking_config(&config["controller"])
                .unwrap()
                .unwrap();
            assert_eq!(walking["kind"], Value::from("supermimic_transformer"));
            assert_eq!(walking["require_pinned_sha256"], Value::from(true));
            assert_eq!(walking["allow_cpu_fallback"], Value::from(false));
            assert_eq!(walking["providers"], config["controller"]["providers"]);
            assert_eq!(
                config["announce"]["phrases"]["STAND"],
                Value::from("进入摇杆控制模式")
            );
            assert!(config["controller"].get("stand_walk").is_none());
            validate_profile_composition(&config).unwrap();
        }
    }
}

#[test]
fn shared_joystick_rejects_incompatible_robot_rate_and_disabled_gait() {
    let config = load_profile("profiles/real_g1_holomotion_v2_clip.yaml", &[]).unwrap();
    for (key, value) in [
        ("control_hz", Value::from(100)),
        (
            "compatible_robots",
            serde_yaml::from_str("[other_robot]").unwrap(),
        ),
    ] {
        let mut invalid = config.clone();
        invalid["controller"]["joystick"][key] = value;
        assert!(validate_profile_composition(&invalid).is_err());
    }
    let mut invalid = config;
    invalid["controller"]["joystick"]["stand_walk"]["enabled"] = Value::from(false);
    assert!(validate_profile_composition(&invalid).is_err());
}

#[cfg(feature = "onnx")]
#[test]
fn preflight_checks_both_sessions_and_rejects_secondary_cpu_or_fallback() {
    let mut config: Value = serde_yaml::from_str("kind: holomotion_link\nproviders: cpu\njoystick:\n  kind: supermimic_transformer\n  stand_walk: {enabled: true}").unwrap();
    let real = hd_app::providers::check_providers(&config, true);
    assert_eq!(real.len(), 2);
    assert_eq!(real[1].name, "joystick.policy");
    assert!(real.iter().all(|check| !check.pass));
    assert!(hd_app::providers::check_providers(&config, false)
        .iter()
        .all(|check| check.pass));
    config["joystick"]["allow_cpu_fallback"] = Value::from(true);
    assert!(!hd_app::providers::check_providers(&config, false)[1].pass);
    config["joystick"]["enabled"] = Value::from(false);
    assert_eq!(hd_app::providers::check_providers(&config, true).len(), 1);
}

#[test]
fn holomotion_v21_uses_primary_stand_walk_with_v21_gait() {
    for source in ["clip", "operator"] {
        let config =
            load_profile(&format!("profiles/real_g1_holomotion_v21_{source}.yaml"), &[]).unwrap();
        assert_eq!(config["controller"]["kind"], Value::from("holomotion_v21_flow"));
        assert!(config["controller"].get("joystick").is_none());
        assert_eq!(
            config["controller"]["stand_walk"]["library"],
            Value::from("assets/gaits/holomotion_stand_walk_v21.yaml")
        );
        assert_eq!(config["sources"]["remote"]["locomotion"], Value::from(true));
        assert_eq!(
            config["sources"]["remote"]["bindings"]["R1"],
            Value::from("stand")
        );
        assert_eq!(
            config["sources"]["remote"]["bindings"]["L2+R2"],
            Value::from("estop")
        );
        validate_profile_composition(&config).unwrap();
    }
}

#[test]
fn v2_and_v21_operator_profiles_share_the_normalized_retarget_config() {
    use hd_app::deployment::DeploymentPlan;

    for profile in [
        "real_g1_holomotion_v2_operator",
        "real_g1_holomotion_v2_operator_shadow",
        "orin_jp5_holomotion_v2_operator",
        "sim_holomotion_v2_operator",
        "real_g1_holomotion_v21_operator",
        "real_g1_holomotion_v21_operator_shadow",
        "orin_jp5_holomotion_v21_operator",
        "sim_holomotion_v21_operator",
    ] {
        let config = load_profile(&format!("profiles/{profile}.yaml"), &[]).unwrap();
        let plan = DeploymentPlan::from_config(&config).unwrap();
        assert_eq!(plan.value["decisions"]["retarget"]["enabled"], true, "{profile}");
        assert_eq!(
            plan.value["decisions"]["retarget"]["config"],
            "configs/retarget/holoretarget_v21.yaml",
            "{profile}"
        );
    }
}

#[test]
fn v21_operator_gaits_keep_lateral_and_diagonal_reference_speeds() {
    use hd_controllers::gait::{from_config, WalkState};

    for profile in [
        "real_g1_holomotion_v21_operator",
        "real_g1_holomotion_v21_operator_shadow",
        "orin_jp5_holomotion_v21_operator",
    ] {
        let cfg = load_profile(&format!("profiles/{profile}.yaml"), &[]).unwrap();
        for source in ["remote", "operator"] {
            assert_eq!(
                cfg["sources"][source]["mapper"]["max_lateral_speed"],
                Value::from(0.6),
                "{profile} {source}"
            );
        }
        let robot = hd_core::RobotSpec::from_value(&cfg["robot"]).unwrap();
        let walk = from_config(cfg["controller"].get("stand_walk"), &robot.joint_names)
            .unwrap()
            .unwrap();
        let height = cfg["controller"]["stand_height"].as_f64().unwrap() as f32;
        let mut row = vec![0.0; 7 + robot.joint_names.len()];
        for deg in (0..360).step_by(45) {
            let (y, x) = (deg as f64).to_radians().sin_cos();
            let target = walk.target([x, y, 0.0]);
            let speed = if deg % 90 == 0 { 0.6 } else { 0.392 };
            // The forward and backward clips store rounded velocity components.
            assert!((target[0].hypot(target[1]) - speed).abs() < 0.0003, "{profile} {deg}");
            let mut state = WalkState::default();
            for _ in 0..120 {
                walk.tick(&mut state, target, 0.02, None);
                walk.row(&state, &robot.stand_q, height, &mut row);
                assert!(row.iter().all(|v| v.is_finite()), "{profile} {deg}");
            }
        }
    }
}
