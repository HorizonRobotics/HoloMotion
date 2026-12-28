//! Fault injection for the documented poisoned-state error and cleanup contract.
use super::*;
fn poison<T>(m: &Mutex<T>) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = m.lock().unwrap();
        panic!("injected worker failure");
    }));
}
fn session() -> XrSession {
    XrSession::new(BridgeConfig::default()).unwrap()
}
#[test]
fn poisoned_frame_storage_reports_errors_instead_of_panicking() {
    let s = session();
    poison(&s.shared.latest);
    assert!(!s.is_running());
    assert!(s.latest().is_err());
    assert!(s.latest_json().is_err());
    assert!(s.latest_snapshot().is_err());
    assert!(s.latest_snapshot_json().is_err());
    assert!(s.host_clock().is_err());
    assert!(s.host_clock_json().is_err());
    assert!(s
        .frame_age_ns(&FrameAgeToken {
            time_domain_id: "test".into(),
            generation: 1,
            receive_sequence: 1,
            received_timestamp_ns: 0,
        })
        .is_err());
    assert!(s.wait_snapshot(0, Some(Duration::ZERO)).is_err());
    assert!(s.wait_next(0, None).is_err());
    assert!(s.poll_input_event(None).is_err());
    assert!(s.stats_json().is_err());
    assert!(s.streams_status_json().is_err());
    use xr_bridge::sdk::XrStateObserver;
    s.shared.blueprint_support(true);
    s.shared.connection(true);
    s.shared.frame(Arc::new(
        serde_json::from_str(r#"{"schema_version":1,"frame_id":1,"timestamp_ns":1}"#).unwrap(),
    ));
    finish_with_error(&s.shared, "failure".into());
    s.close().unwrap();
}
#[test]
fn poisoned_event_storage_rejects_read_and_publication() {
    let s = session();
    poison(&s.shared.blueprint_events);
    assert!(s.poll_blueprint_event(None).is_err());
    assert!(s
        .poll_blueprint_event_envelope(Some(Duration::ZERO))
        .is_err());
    assert!(s.set_blueprint_json("{}").is_err());
    assert!(s.clear_blueprint().is_err());
    assert!(s.stats().is_err());
    finish_with_error(&s.shared, "failure".into());
}
#[test]
fn poisoned_control_and_media_storage_are_observable() {
    let s = session();
    poison(&s.shared.streams);
    assert!(s.streams_status_json().is_err());
    assert!(s.stats_json().is_err());
    assert!(s
        .send_streams_control_json(r#"{"schema":"operator.streams_control.v1"}"#)
        .is_err());
    let s = session();
    poison(&s.shared.media);
    assert!(s.poll_media_frame(None).is_err());
    assert!(s.stats_json().is_err());
    assert!(s
        .send_media_down_frame(MediaFrame::new(1, 0, 0, 0, vec![]))
        .is_err());
    let s = session();
    poison(&s.shared.stats);
    assert!(s.stats_json().is_err());
    assert!(s.start().is_err());
}
#[test]
fn poisoned_lifecycle_storage_does_not_leave_a_running_worker() {
    let s = session();
    poison(&s.config);
    assert!(s.start().is_err());
    let s = session();
    poison(&s.shutdown);
    assert!(s.start().is_err());
    assert!(s.close().is_err());
    let s = session();
    poison(&s.thread);
    assert!(s.start().is_err());
    assert!(s.close().is_err());
    let s = session();
    poison(&s.shared.latest);
    assert!(s.start().is_err());
    let s = session();
    poison(&s.shared.blueprint_events);
    assert!(s.start().is_err());
    assert!(
        !s.is_running(),
        "failed startup must not publish a running state"
    );
    let s = session();
    poison(&s.shared.streams);
    assert!(s.start().is_err());
    let s = session();
    poison(&s.shared.media);
    assert!(s.start().is_err());
}
#[test]
fn failed_publisher_state_is_reported_by_session_publication() {
    let s = session();
    poison(&s.blueprint.inner);
    assert!(s.set_blueprint_json(r#"{"schema":"operator.blueprint.v1","blueprint_id":"test","revision":1,"components":[]}"#).is_err());
    assert!(s.clear_blueprint().is_err());
    assert!(s.publish_blueprint_state_json(r#"{"schema":"operator.blueprint_state.v1","blueprint_id":"test","blueprint_revision":1,"sequence":1,"timestamp_ns":0,"values":{}}"#).is_err());
    assert!(s.update_blueprint_values_json("{}", 0).is_err());
}

fn frame(id: u64, values: serde_json::Value) -> Arc<XrStateFrame> {
    Arc::new(
        serde_json::from_value(
            serde_json::json!({"schema_version":1,"frame_id":id,"timestamp_ns":id,
        "controllers":{"left":{"input":{"sample_timestamp_ns":id,"values":values}},
                       "right":{"input":{"sample_timestamp_ns":id,"values":{"right_touch":1.0}}}}}),
        )
        .unwrap(),
    )
}
#[test]
fn controller_edge_vocabulary_missing_samples_and_retained_snapshot() {
    use xr_bridge::sdk::XrStateObserver;
    let s = session();
    {
        let mut v = s.shared.latest.lock().unwrap();
        v.running = true;
        v.origin = Some(std::time::Instant::now());
    }
    s.shared.connection(true);
    s.shared.frame(frame(
        1,
        serde_json::json!({"trigger_click":1.0,"axis":0.5,"other_touch":1.0,"ax_button":0.0}),
    ));
    let mut actions = vec![];
    for _ in 0..3 {
        actions.push(
            s.poll_input_event(Some(Duration::ZERO))
                .unwrap()
                .unwrap()
                .action,
        );
    }
    assert_eq!(actions, vec!["other_touch", "trigger_click", "right_touch"]);
    s.shared.frame(frame(2, serde_json::json!({"axis":0.9})));
    assert!(s.poll_input_event(Some(Duration::ZERO)).unwrap().is_none());
    s.shared
        .frame(frame(3, serde_json::json!({"trigger_click":1.0})));
    // A missing key is unknown: restoring the same true does not replay press.
    assert!(s.poll_input_event_json(Some(0.0)).unwrap().is_none());
    let snap = s.latest_snapshot().unwrap().unwrap();
    assert!(snap.connected);
    {
        s.shared.latest.lock().unwrap().running = false;
    }
    assert!(!s.latest_snapshot().unwrap().unwrap().connected);
    assert!(s
        .wait_next_json(0, Some(0.0))
        .unwrap()
        .unwrap()
        .contains("frame_id"));
    assert!(s.wait_next_json(3, Some(0.0)).unwrap().is_none());
    finish_with_error(&s.shared, String::new());
}
#[test]
fn ignored_blueprint_events_do_not_consume_sequence_or_queue_capacity() {
    use xr_bridge::sdk::XrStateObserver;
    let s = session();
    let mut e:BlueprintEvent=serde_json::from_str(r#"{"schema":"operator.blueprint_event.v1","blueprint_id":"bp","blueprint_revision":1,"sequence":1,"timestamp_ns":0,"component_id":"button","action":"press","value":true}"#).unwrap();
    s.shared.blueprint_event(e.clone());
    assert!(s.poll_blueprint_event(None).unwrap().is_none());
    s.set_blueprint_json(
        r#"{"schema":"operator.blueprint.v1","blueprint_id":"bp","revision":1,"components":[]}"#,
    )
    .unwrap();
    e.blueprint_revision = 2;
    s.shared.blueprint_event(e.clone());
    assert!(s.poll_blueprint_event(None).unwrap().is_none());
    e.blueprint_revision = 1;
    s.shared.blueprint_event(e);
    assert!(s
        .poll_blueprint_event_json(Some(0.0))
        .unwrap()
        .unwrap()
        .contains("press"));
    poison(&s.shared.blueprint_events);
    s.shared.connection(true);
    s.shared.blueprint_event(serde_json::from_str(r#"{"schema":"operator.blueprint_event.v1","blueprint_id":"bp","blueprint_revision":1,"sequence":2,"timestamp_ns":0,"component_id":"button","action":"press","value":true}"#).unwrap());
}
#[test]
fn restart_reaps_a_finished_worker_and_drop_closes_a_live_worker() {
    let config = BridgeConfig {
        pose_port: 0,
        pose_udp_port: 0,
        telemetry_port: 0,
        discovery_port: 0,
        ..BridgeConfig::default()
    };
    let s = XrSession::new(config).unwrap();
    let done = std::thread::spawn(|| {});
    while !done.is_finished() {
        std::thread::yield_now();
    }
    *s.thread.lock().unwrap() = Some(done);
    s.start().unwrap();
    assert!(s.is_running());
    let shared = s.shared.clone();
    drop(s);
    assert!(!shared.latest.lock().unwrap().running);
    assert!(!shared.blueprint_events.lock().unwrap().running);
}
#[test]
fn channels_reject_missing_declarations_and_clear_connection_flags_on_close() {
    use xr_bridge::sdk::XrStateObserver;
    let s = session();
    let media = MediaChannels::new();
    let streams = StreamsChannels::with_media(media.clone());
    reset_for_start(&s.shared, &streams, &media).unwrap();
    s.shared.connection(true);
    assert!(s.streams_status().unwrap().is_none()); // no capture declaration
    assert!(s
        .send_streams_control_json(r#"{"schema":"operator.streams_control.v1"}"#)
        .is_err());
    {
        s.config.lock().unwrap().capture_streams=Some(serde_json::from_str(r#"{"streams":[{"name":"rgb.hevc"}],"local_tasks":[{"kind":"record","streams":[]}]}"#).unwrap());
    }
    for c in [
        r#"{"schema":"operator.streams_control.v1","streams":{"missing":{"hz":1}}}"#,
        r#"{"schema":"operator.streams_control.v1","local_tasks":{"missing":{"running":true}}}"#,
    ] {
        assert!(matches!(
            s.send_streams_control_json(c),
            Err(SessionError::Invalid(_))
        ));
    }
    assert!(matches!(
        s.send_streams_control_json(
            r#"{"schema":"operator.streams_control.v1","local_tasks":{"record":{"running":true}}}"#
        ),
        Err(SessionError::Unsupported(_)) | Err(SessionError::Runtime(_))
    ));
    poison(&s.config);
    assert!(s.streams_status().is_err());
    assert!(s
        .send_streams_control_json(r#"{"schema":"operator.streams_control.v1"}"#)
        .is_err());
    *s.shared.stats.lock().unwrap() = Some(Arc::new(XrStateStats::default()));
    finish_with_error(&s.shared, "disconnected".into());
    let stats = s.stats().unwrap();
    assert!(!stats.running && !stats.connected);
    assert_eq!(stats.last_error.as_deref(), Some("disconnected"));
    poison(&s.shared.media);
    finish_with_error(&s.shared, String::new());
}
