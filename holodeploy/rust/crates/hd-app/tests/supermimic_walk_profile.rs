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
