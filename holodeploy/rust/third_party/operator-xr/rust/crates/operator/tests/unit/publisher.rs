use super::*;

const BLUEPRINT: &str = r#"{"schema":"operator.blueprint.v1","blueprint_id":"test","revision":1,"components":[{"id":"status","type":"status_lamp","bindings":{"state":"status"}}]}"#;

#[test]
fn publisher_validates_and_builds_wire_messages() {
    let publisher = BlueprintPublisher::new();
    let descriptor = publisher
        .descriptor_message_json(r#"{"device":{"type":"test","name":"Test"},"control_schema":{}}"#)
        .unwrap();
    assert!(descriptor.contains(SPEC_SHA256));
    publisher.set_blueprint_json(BLUEPRINT).unwrap();
    assert!(publisher
        .definition_message_json()
        .unwrap()
        .contains("Blueprint"));
    assert_eq!(
        publisher
            .update_values_json(r#"{"status":"active"}"#, 10)
            .unwrap(),
        1
    );
    assert!(publisher
        .state_message_json()
        .unwrap()
        .contains("BlueprintState"));
    assert_eq!(
        publisher
            .active_blueprint()
            .unwrap()
            .as_ref()
            .map(|blueprint| blueprint.blueprint_id.as_str()),
        Some("test")
    );
}

#[test]
fn failed_patch_does_not_mutate_publisher_state() {
    let publisher = BlueprintPublisher::new();
    publisher.set_blueprint_json(BLUEPRINT).unwrap();
    assert_eq!(
        publisher
            .update_values_json(r#"{"status":"active"}"#, 10)
            .unwrap(),
        1
    );
    assert!(publisher
        .update_values_json(r#"{"unknown":true}"#, 11)
        .is_err());
    assert_eq!(
        publisher
            .update_values_json(r#"{"status":"idle"}"#, 12)
            .unwrap(),
        2
    );
    let message: serde_json::Value =
        serde_json::from_str(&publisher.state_message_json().unwrap()).unwrap();
    assert_eq!(message["state"]["values"]["status"], "idle");
    assert!(message["state"]["values"].get("unknown").is_none());
}

#[test]
fn explicit_state_sequences_must_increase() {
    let publisher = BlueprintPublisher::new();
    publisher.set_blueprint_json(BLUEPRINT).unwrap();
    let state = |sequence| {
        format!(
            r#"{{"schema":"operator.blueprint_state.v1","blueprint_id":"test","blueprint_revision":1,"sequence":{sequence},"timestamp_ns":10,"values":{{"status":"active"}}}}"#
        )
    };
    publisher.publish_state_json(&state(3)).unwrap();
    assert!(matches!(
        publisher.publish_state_json(&state(3)),
        Err(OperatorError::NonIncreasingSequence)
    ));
}
