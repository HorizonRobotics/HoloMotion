use super::*;

fn event(blueprint_id: &str, blueprint_revision: u64) -> BlueprintEvent {
    BlueprintEvent {
        schema: teleop_protocol::BLUEPRINT_EVENT_SCHEMA.to_string(),
        blueprint_id: blueprint_id.to_string(),
        blueprint_revision,
        sequence: 1,
        timestamp_ns: 1,
        component_id: "control".to_string(),
        action: "toggle".to_string(),
        value: serde_json::Value::Bool(true),
    }
}

#[test]
fn blueprint_event_state_drops_events_from_replaced_blueprints() {
    let old = Blueprint {
        schema: teleop_protocol::BLUEPRINT_SCHEMA.to_string(),
        blueprint_id: "old".to_string(),
        revision: 1,
        components: Vec::new(),
    };
    let new = Blueprint {
        schema: teleop_protocol::BLUEPRINT_SCHEMA.to_string(),
        blueprint_id: "new".to_string(),
        revision: 1,
        components: Vec::new(),
    };
    let mut state = BlueprintEventState::default();
    state.replace_blueprint(Some(&old));
    assert!(state.push_if_current(event("old", 1)));
    state.replace_blueprint(Some(&new));
    assert!(state.events.is_empty());
    assert!(!state.push_if_current(event("old", 1)));
    assert!(state.push_if_current(event("new", 1)));
}

#[test]
fn input_context_storage_is_bounded_and_batches_are_detectable() {
    use xr_bridge::sdk::XrStateObserver;
    let shared = SharedState::default();
    shared.connection(true);
    let frame = |count: usize, level: f64| {
        let mut f = XrStateFrame::default();
        let mut c = crate::xr_state::ControllerState::default();
        for n in 0..count {
            c.input.values.insert(format!("{n}_button"), level);
        }
        f.controllers.left = Some(c);
        Arc::new(f)
    };
    shared.frame(frame(4, 1.0));
    let weak = Arc::downgrade(
        shared.latest.lock().unwrap().input_events[0]
            .context
            .as_ref()
            .unwrap(),
    );
    // Simulate a consumer holding the first edge while its remaining batch is
    // evicted. Index/count plus drops make that incomplete group rejectable.
    let first = shared
        .latest
        .lock()
        .unwrap()
        .input_events
        .pop_front()
        .unwrap();
    assert_eq!((first.event_index, first.event_count), (0, 4));
    for i in 0..10_000 {
        shared.frame(frame(4, (i % 2) as f64));
    }
    let state = shared.latest.lock().unwrap();
    assert!(state.input_events.len() <= 256);
    assert!(state.input_events_dropped > 0);
    assert_eq!(state.input_events.front().unwrap().event_index, 0);
    drop(state);
    drop(first);
    assert!(weak.upgrade().is_none()); // no hidden history retains contexts
    shared.frame(frame(300, 1.0));
    let state = shared.latest.lock().unwrap();
    assert!(state.input_events.len() <= 256);
    assert!(!state
        .input_events
        .iter()
        .any(|e| e.receive_sequence == state.receive_sequence));
}

#[test]
fn receipt_age_checks_domain_and_future_without_retaining_history() {
    use xr_bridge::sdk::XrStateObserver;
    let s = XrSession::new(BridgeConfig::default()).unwrap();
    assert!(s.host_clock().unwrap().is_none());
    {
        let mut state = s.shared.latest.lock().unwrap();
        state.origin = Some(std::time::Instant::now());
        state.generation = 1;
        state.time_domain_id = "unit-test-domain".into();
        state.running = true;
    }
    s.shared.connection(true);
    s.shared.frame(Arc::new(XrStateFrame::default()));
    let snap = s.latest_snapshot().unwrap().unwrap();
    let token = snap.age_token();
    assert!(s.snapshot_age_ns(&snap).unwrap() >= snap.age_ns);
    assert!(s
        .frame_age_ns_json(&serde_json::to_string(&token).unwrap())
        .is_ok());
    assert!(s.frame_age_ns_json("{}").is_err());
    let mut invalid = token.clone();
    invalid.received_timestamp_ns = u64::MAX;
    assert!(s.frame_age_ns(&invalid).is_err());
    invalid = token.clone();
    invalid.receive_sequence = 0;
    assert!(s.frame_age_ns(&invalid).is_err());
    invalid = token.clone();
    invalid.generation = 2;
    assert!(s.frame_age_ns(&invalid).is_err());
    let other = XrSession::new(BridgeConfig::default()).unwrap();
    assert!(other.frame_age_ns(&token).is_err());
    s.shared.connection(false);
    assert!(s.frame_age_ns(&token).is_ok());
    s.shared.latest.lock().unwrap().running = false;
    assert!(s.frame_age_ns(&token).is_ok());
}

#[test]
fn sdk_typed_serde_roundtrips_controller_input_presence() {
    use xr_bridge::sdk::XrStateObserver;
    for controller in [
        serde_json::Value::Null,
        serde_json::json!({}),
        serde_json::json!({"input": {}}),
        serde_json::json!({"input": {"sample_timestamp_ns": 9, "values": {"grip": 0.8}}}),
    ] {
        let shared = SharedState::default();
        shared.connection(true);
        let wire = serde_json::json!({"schema_version": 1, "frame_id": 1, "timestamp_ns": 1,
            "controllers": {"left": controller, "right": {"input": {"values": {"ax_button": 1}}}}});
        let (frame, input_present) =
            xr_bridge::sdk::decode_xr_state_receipt(&serde_json::to_vec(&wire).unwrap()).unwrap();
        let has_input = controller.get("input").is_some();
        assert_eq!(input_present, [has_input, true]);
        let encoded = serde_json::to_value(&frame).unwrap();
        assert!(encoded["controllers"]["right"]["input"]
            .get("present")
            .is_none());
        let decoded: XrStateFrame = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, frame);
        shared.frame_with_input_presence(Arc::new(frame), input_present);
        let state = shared.latest.lock().unwrap();
        let snapshot = state.snapshot().unwrap();
        let decoded: FrameSnapshot =
            serde_json::from_str(&serde_json::to_string(&snapshot).unwrap()).unwrap();
        assert_eq!(snapshot.frame, decoded.frame);
        assert_eq!(decoded.input_present, Some([has_input, true]));
        let event = state.input_events.front().unwrap();
        let decoded: InputEvent =
            serde_json::from_str(&serde_json::to_string(event).unwrap()).unwrap();
        assert_eq!(event.context, decoded.context);
        assert_eq!(decoded.context_input_present, [has_input, true]);
    }
}

#[test]
fn missing_input_is_unknown_until_an_observed_transition_or_new_connection() {
    use xr_bridge::sdk::XrStateObserver;
    let shared = SharedState::default();
    shared.connection(true);
    let send = |controller: serde_json::Value| {
        let wire = serde_json::json!({"schema_version": 1,
            "frame_id": 1, "timestamp_ns": 1, "controllers": {"left": controller}});
        let (frame, presence) =
            xr_bridge::sdk::decode_xr_state_receipt(&serde_json::to_vec(&wire).unwrap()).unwrap();
        shared.frame_with_input_presence(Arc::new(frame), presence);
    };
    let down = serde_json::json!({"input": {"values": {"ax_button": 1}}});
    let up = serde_json::json!({"input": {"values": {"ax_button": 0}}});
    for unknown in [
        serde_json::Value::Null,
        serde_json::json!({}),
        serde_json::json!({"input": {}}),
        serde_json::json!({"input": {"values": {"other_button": 0}}}),
    ] {
        send(down.clone());
        shared.latest.lock().unwrap().input_events.clear();
        send(unknown.clone());
        send(down.clone());
        assert!(shared.latest.lock().unwrap().input_events.is_empty());
        send(unknown);
        send(up.clone());
        send(down.clone());
        let mut state = shared.latest.lock().unwrap();
        let levels: Vec<_> = state.input_events.drain(..).map(|e| e.pressed).collect();
        assert_eq!(levels, [false, true]);
    }
    shared.connection(false);
    shared.connection(true);
    send(down);
    let state = shared.latest.lock().unwrap();
    assert_eq!(state.input_events.len(), 1);
    assert_eq!(state.input_events[0].connection_generation, 2);
}

#[test]
fn retained_input_baseline_has_count_and_byte_limits_without_eviction_replay() {
    use xr_bridge::sdk::XrStateObserver;
    for byte_limit in [false, true] {
        let shared = SharedState::default();
        shared.connection(true);
        for n in 0..10_000 {
            let name = if byte_limit {
                format!("{n}_{}_button", "x".repeat(1024))
            } else {
                format!("{n}_button")
            };
            let frame = serde_json::from_value(serde_json::json!({"schema_version": 1,
                "frame_id": n, "timestamp_ns": 1,
                "controllers": {"left": {"input": {"values": {name: 1}}}}}))
            .unwrap();
            shared.frame(Arc::new(frame));
            let state = shared.latest.lock().unwrap();
            assert!(state.inputs.len() <= MAX_TRACKED_INPUT_ACTIONS);
            assert!(state.input_action_bytes <= MAX_TRACKED_INPUT_ACTION_BYTES);
        }
        {
            let state = shared.latest.lock().unwrap();
            assert!(state.input_baseline_exhausted);
            assert_eq!(state.input_baseline_overflows, 1);
            assert!(state.inputs.is_empty());
            assert!(!state.input_events.is_empty());
            assert!(state.input_events.iter().all(|e| e.event_count == 1));
            assert_eq!(state.input_events_dropped > 0, !byte_limit);
        }
        shared.connection(false);
        shared.connection(true);
        let state = shared.latest.lock().unwrap();
        assert!(!state.input_baseline_exhausted);
        assert_eq!(state.input_baseline_overflows, 1);
    }
}

#[test]
fn legacy_wire_controller_input_literal_and_sdk_default_construction() {
    let input = crate::xr_state::ControllerInput {
        sample_timestamp_ns: 7,
        values: std::collections::HashMap::new(),
    };
    assert_eq!(input.sample_timestamp_ns, 7);
    let snapshot = FrameSnapshot {
        generation: 1,
        ..Default::default()
    };
    assert_eq!(snapshot.input_present, None);
    let event = InputEvent {
        action: "ax_button".into(),
        ..Default::default()
    };
    assert!(event.context.is_none() && event.event_count == 0);
}

#[test]
fn legacy_snapshot_presence_is_unknown_not_false_or_true() {
    let mut value = serde_json::to_value(FrameSnapshot::default()).unwrap();
    value.as_object_mut().unwrap().remove("input_present");
    let snapshot: FrameSnapshot = serde_json::from_value(value).unwrap();
    assert!(snapshot.input_present.is_none());
}

#[test]
fn stale_generation_waiter_cannot_dequeue_a_new_runs_complete_batch() {
    let mut state = LatestState {
        generation: 1,
        running: true,
        ..Default::default()
    };
    // Waiter captured run 1 before Condvar released the lock. Model its returned
    // guard after restart has run 2 and populated a new, complete batch.
    let captured_generation = state.generation;
    state.generation = 2;
    for index in 0..2 {
        state.input_events.push_back(InputEvent {
            generation: 2,
            receive_sequence: 10,
            event_index: index,
            event_count: 2,
            pressed: true,
            ..Default::default()
        });
    }
    assert!(dequeue_input_event(&mut state, captured_generation).is_none());
    assert_eq!(state.input_events.len(), 2);
    assert_eq!(state.input_events_dropped, 0);
    let first = dequeue_input_event(&mut state, 2).unwrap();
    assert_eq!((first.event_index, first.event_count), (0, 2));
    assert_eq!(dequeue_input_event(&mut state, 2).unwrap().event_index, 1);
    assert!(dequeue_input_event(&mut state, 2).is_none());
}

#[test]
fn baseline_capacity_rejects_incomplete_current_batch_but_keeps_previous_batches() {
    use xr_bridge::sdk::XrStateObserver;
    let shared = SharedState::default();
    shared.connection(true);
    let send = |values: serde_json::Value| {
        let (frame, presence) = xr_bridge::sdk::decode_xr_state_receipt(
            &serde_json::to_vec(&serde_json::json!({"schema_version": 1, "frame_id": 1,
                "timestamp_ns": 1, "controllers": {"left": {"input": {"values": values}}}}))
            .unwrap(),
        )
        .unwrap();
        shared.frame_with_input_presence(Arc::new(frame), presence);
    };
    send(serde_json::json!({"held_button": 1}));
    let neutral: serde_json::Map<String, serde_json::Value> = (0..1022)
        .map(|n| (format!("{n}_button"), serde_json::json!(0)))
        .collect();
    send(neutral.into());
    send(serde_json::json!({"a_button": 1, "b_button": 1}));
    let state = shared.latest.lock().unwrap();
    assert!(state.input_baseline_exhausted);
    assert_eq!(state.input_baseline_overflows, 1);
    assert_eq!(state.input_events_dropped, 1); // incomplete current frame rejected
    assert_eq!(state.input_events.len(), 1); // previously complete frame retained
    assert_eq!(state.input_events[0].action, "held_button");
    assert_eq!(state.input_events[0].event_count, 1);
}

#[test]
fn input_null_is_still_invalid_wire_and_legacy_models_have_no_presence_field() {
    let wire = br#"{"schema_version":1,"frame_id":1,"timestamp_ns":1,"controllers":{"left":{"input":null}}}"#;
    assert!(xr_bridge::sdk::decode_xr_state_receipt(wire).is_err());
    let input = serde_json::to_value(crate::xr_state::ControllerInput::default()).unwrap();
    assert!(input.get("present").is_none());
}
