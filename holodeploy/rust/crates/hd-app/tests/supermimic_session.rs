use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixDatagram;
use std::path::Path;
use std::time::Duration;

use hd_app::supermimic_session::SessionClipSource;
use hd_core::{events, CommandSource};
use hd_io::NdArray;
use serde_json::{json, Value as Json};
use serde_yaml::Value;

fn fixture(directory: &Path) -> Value {
    let mut arrays = hd_io::FlatArrays::new();
    arrays.insert(
        "ref_dof_pos".into(),
        NdArray::f32_from_f64(&[3, 29], &[0.; 87]),
    );
    arrays.insert(
        "ref_global_translation".into(),
        NdArray::f32_from_f64(&[3, 1, 3], &[0., 0., 0.793, 0., 0., 0.793, 0., 0., 0.793]),
    );
    arrays.insert(
        "ref_global_rotation_quat".into(),
        NdArray::f32_from_f64(
            &[3, 1, 4],
            &[0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.],
        ),
    );
    arrays.insert(
        "supermimic_reference_v1".into(),
        NdArray::f32_from_f64(&[3, 1334], &vec![0.; 3 * 1334]),
    );
    arrays.insert(
        "supermimic_schema_version".into(),
        NdArray::f32_from_f64(&[1], &[1.]),
    );
    let clip = directory.join("clip.npz");
    hd_io::npz::write_npz(&clip, &arrays).unwrap();
    let hash = hd_core::sha256_file(&clip).unwrap();
    let catalog = directory.join("catalog.json");
    std::fs::write(&catalog, json!({"version": 1, "policies": [
        {"id": "transformer", "controller": {"kind": "supermimic_transformer", "model": "/missing/transformer.onnx"}, "clip": {"clip": clip, "sha256": hash}},
        {"id": "mlp", "controller": {"kind": "supermimic_mlp", "model": "/missing/mlp.onnx"}, "clip": {"clip": clip, "sha256": hash}}
    ]}).to_string()).unwrap();
    serde_yaml::to_value(json!({"catalog": catalog, "initial_policy": "transformer", "menu_socket": directory.join("menu.sock")})).unwrap()
}

#[test]
fn session_eof_returns_to_walking_and_selection_rewinds_while_legacy_holds() {
    let directory = tempfile::tempdir().unwrap();
    let config = fixture(directory.path());
    let mut source = SessionClipSource::from_value("clip", &config).unwrap();
    assert_eq!(
        source
            .poll(None, 0)
            .frame
            .unwrap()
            .reference_identity
            .frame_index,
        Some(0)
    );
    source.notify_fsm("ACTIVE");
    source.poll(None, 20_000_000);
    source.poll(None, 40_000_000);
    assert_eq!(
        source.poll(None, 60_000_000).events,
        [events::SESSION_CLIP_FINISHED]
    );
    assert_eq!(
        source.poll(None, 80_000_000).events,
        [events::SESSION_CLIP_FINISHED]
    );
    source.notify_fsm("STAND");
    source.select_policy("mlp").unwrap();
    let output = source.poll(None, 100_000_000);
    assert!(output.events.is_empty());
    assert_eq!(
        output.frame.unwrap().reference_identity.frame_index,
        Some(0)
    );
    assert!(source.select_policy("missing").is_err());
    let entry = hd_controllers::session::entries(&config).unwrap().remove(0);
    let mut legacy =
        hd_app::supermimic_clip::SuperMimicClipSource::from_value("clip", &entry.clip).unwrap();
    legacy.notify_fsm("ACTIVE");
    legacy.poll(None, 0);
    legacy.poll(None, 20_000_000);
    assert_eq!(legacy.poll(None, 40_000_000).events, [events::HOLD]);
}

fn request(client: &UnixDatagram, path: &Path, value: Json) -> Json {
    client.send_to(value.to_string().as_bytes(), path).unwrap();
    let mut buffer = [0; 4096];
    let length = client.recv(&mut buffer).unwrap();
    serde_json::from_slice(&buffer[..length]).unwrap()
}

#[test]
fn menu_is_private_bounded_and_cannot_activate_or_replace_another_session() {
    let directory = tempfile::tempdir().unwrap();
    let config = fixture(directory.path());
    let path = directory.path().join("menu.sock");
    let mut source = SessionClipSource::from_value("clip", &config).unwrap();
    source.start().unwrap();
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let mut duplicate = SessionClipSource::from_value("clip", &config).unwrap();
    assert!(duplicate.start().is_err());
    drop(duplicate);
    assert!(path.exists());
    let client = UnixDatagram::bind(directory.path().join("client.sock")).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    for message in [
        json!({"version": 1, "op": "activate"}),
        json!({"version": 2, "op": "status"}),
        json!({"version": 1, "op": "select", "policy": "missing"}),
    ] {
        assert!(request(&client, &path, message).get("error").is_some());
    }
    for _ in 0..8 {
        let queued = request(
            &client,
            &path,
            json!({"version": 1, "op": "select", "policy": "mlp"}),
        );
        assert_eq!(queued["queued"], "mlp");
        assert_eq!(queued["requires_remote_A"], true);
    }
    assert!(request(
        &client,
        &path,
        json!({"version": 1, "op": "select", "policy": "mlp"})
    )
    .get("error")
    .is_some());
    let status = request(&client, &path, json!({"version": 1, "op": "status"}));
    assert_eq!(status["selected_policy"], "transformer");
    assert_eq!(source.poll(None, 0).events, ["select_policy/mlp"]);
    source.notify_fsm("STAND");
    source.select_policy("mlp").unwrap();
    let status = request(&client, &path, json!({"version": 1, "op": "status"}));
    assert_eq!(status["selected_policy"], "mlp");
    assert_eq!(status["mode"], "STAND");
    source.stop();
    assert!(!path.exists());
}

#[test]
fn catalog_and_composition_reject_ambiguous_or_unsafe_session_profiles() {
    let directory = tempfile::tempdir().unwrap();
    let config = fixture(directory.path());
    let mut profile =
        hd_app::load_profile("profiles/real_g1_supermimic_session.yaml", &[]).unwrap();
    profile["controller"]["catalog"] = config["catalog"].clone();
    profile["controller"]["initial_policy"] = config["initial_policy"].clone();
    profile["sources"]["clip"]["catalog"] = config["catalog"].clone();
    profile["sources"]["clip"]["initial_policy"] = config["initial_policy"].clone();
    profile["sources"]["clip"]["menu_socket"] = config["menu_socket"].clone();
    hd_app::validate_profile_composition(&profile).unwrap();
    let plan = hd_app::deployment::DeploymentPlan::from_config(&profile).unwrap();
    let models = plan.value["controller"]["models"].as_array().unwrap();
    assert_eq!(models.len(), 3);
    assert!(models
        .iter()
        .any(|model| model["field"] == "controller.policies.mlp.model"));
    for (key, value) in [
        ("initial_policy", Value::from("mlp")),
        ("events_only", Value::from(true)),
    ] {
        let mut invalid = profile.clone();
        invalid["sources"]["clip"][key] = value;
        assert!(hd_app::validate_profile_composition(&invalid).is_err());
    }
    profile["controller"]["joystick"]["enabled"] = Value::from(false);
    assert!(hd_app::validate_profile_composition(&profile).is_err());
    let path = config["catalog"].as_str().unwrap();
    let original: Json = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for invalid in [
        json!({"version": 2, "policies": original["policies"]}),
        json!({"version": 1, "policies": []}),
        json!({"version": 1, "policies": [original["policies"][0], original["policies"][0]]}),
    ] {
        std::fs::write(path, invalid.to_string()).unwrap();
        assert!(hd_controllers::session::entries(&config).is_err());
    }
}

#[cfg(feature = "onnx")]
#[test]
fn preflight_checks_every_preloaded_policy_and_the_persistent_walker() {
    let directory = tempfile::tempdir().unwrap();
    let mut config = fixture(directory.path());
    config["kind"] = Value::from("supermimic_session");
    config["providers"] = Value::from("cpu");
    config["joystick"] =
        serde_yaml::from_str("kind: supermimic_transformer\nstand_walk: {enabled: true}").unwrap();
    let checks = hd_app::providers::check_providers(&config, false);
    assert_eq!(
        checks
            .iter()
            .map(|check| check.name.as_str())
            .collect::<Vec<_>>(),
        [
            "policies.transformer.policy",
            "policies.mlp.policy",
            "joystick.policy"
        ]
    );
    assert!(checks.iter().all(|check| check.pass));
    assert!(hd_app::providers::check_providers(&config, true)
        .iter()
        .all(|check| !check.pass));
    config["allow_cpu_fallback"] = Value::from(true);
    assert!(hd_app::providers::check_providers(&config, false)
        .iter()
        .all(|check| !check.pass));
}
