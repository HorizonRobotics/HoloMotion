use super::*;
use hd_core::math::quat_from_yaw;

fn pose(index: usize, yaw: f64) -> Pose {
    let mut values = [0.0; QPOS_DIM];
    values[0] = index as f64 * 0.002;
    values[2] = 0.79;
    values[3..7].copy_from_slice(&quat_from_yaw(yaw));
    values[7] = index as f64 * 0.01;
    values
}

fn source() -> SuperMimicLiveSource {
    SuperMimicLiveSource::from_value(
        "live",
        &serde_yaml::from_str("kind: supermimic_live").unwrap(),
    )
    .unwrap()
}

fn fill(source: &mut SuperMimicLiveSource, start: usize, at: Instant) {
    for index in start..start + RING_FRAMES {
        source
            .ingest(&pose(index, 0.0), Some(index as i64), at)
            .unwrap();
    }
}

#[test]
fn joystick_velocity_requires_fresh_finite_nonprotective_operator_data() {
    let mut source = source();
    let now = Instant::now();
    fill(&mut source, 0, now);
    let output = || SourceOutput {
        frame: Some(CommandFrame { velocity: Some([0.2, -0.1, 0.3]), ..Default::default() }),
        ..Default::default()
    };
    assert_eq!(source.output(now, 1, output()).frame.unwrap().velocity, Some([0.2, -0.1, 0.3]));
    for event in [events::HOLD, events::DAMP, events::ESTOP, events::ZERO_TORQUE] {
        let mut protected = output();
        protected.events.push(event.into());
        let result = source.output(now, 2, protected);
        assert_eq!(result.frame.unwrap().velocity, None);
        assert!(result.events.contains(&event.into()));
    }
    let mut invalid = output();
    invalid.frame.as_mut().unwrap().velocity = Some([f64::NAN, 0., 0.]);
    assert_eq!(source.output(now, 3, invalid).frame.unwrap().velocity, None);
    source.operator_ready = false;
    assert_eq!(source.output(now, 4, output()).frame.unwrap().velocity, None);
    source.operator_ready = true;
    let stale = now + source.cfg.stream.stale_after + Duration::from_millis(1);
    assert_eq!(source.output(stale, 5, output()).frame.unwrap().velocity, None);
    source.fault_latched = true;
    assert_eq!(source.output(now, 6, output()).frame.unwrap().velocity, None);
}

#[test]
fn canonical_features_do_not_depend_on_robot_state() {
    let mut source = source();
    let now = Instant::now();
    for index in 0..RING_FRAMES {
        source
            .ingest(
                &pose(index, std::f64::consts::FRAC_PI_2),
                Some(index as i64),
                now,
            )
            .unwrap();
    }
    let first = source.poll(None, 1);
    let robot = RobotState {
        base_quat: quat_from_yaw(1.7),
        q: vec![0.3; 29],
        dq: vec![2.0; 29],
        ..Default::default()
    };
    let second = source.poll(Some(&robot), 2);
    let features = &first.frame.as_ref().unwrap().extras[REFERENCE_KEY];
    assert_eq!(
        features,
        &second.frame.as_ref().unwrap().extras[REFERENCE_KEY]
    );
    assert!((features[GOAL_DIM + 39] - 1.0).abs() < 1e-12);
    assert!(features[GOAL_DIM + 40].abs() < 1e-12);
    assert_eq!(&features[GOAL_DIM + 44..GOAL_DIM + 134], &[0.0; 90]);
    let rotation = quat_to_tan_norm(quat_from_yaw(std::f64::consts::FRAC_PI_2));
    assert_eq!(&features[GOAL_DIM + 544..GOAL_DIM + 550], &rotation);
    let frame = first.frame.as_ref().unwrap();
    for (key, offsets) in [
        (hd_core::heft_reference::KEY, [1, 2, 3, 4]),
        (hd_core::heft_reference::RELEASE_KEY, [1, 6, 11, 16]),
    ] {
        let reference = &frame.extras[key];
        assert_eq!(reference, &second.frame.as_ref().unwrap().extras[key]);
        assert!(hd_core::heft_reference::valid(
            reference,
            &frame.root_reference.as_ref().unwrap().data,
        ));
        for (row, offset) in reference[9..].chunks_exact(42).zip(offsets) {
            assert!((row[12] - (CURRENT_INDEX + offset) as f64 * 0.01).abs() < 1e-12);
        }
    }
}

#[test]
fn holomotion_1_5_fast_path_preserves_the_release_packet() {
    let now = Instant::now();
    let mut all = source();
    let cfg = serde_yaml::from_str("kind: supermimic_live\nreference_layout: holomotion_1_5").unwrap();
    let mut fast = SuperMimicLiveSource::from_value("live", &cfg).unwrap();
    for i in 0..RING_FRAMES {
        let row = pose(i, 0.15 * i as f64);
        all.ingest(&row, Some(i as i64), now).unwrap();
        fast.ingest(&row, Some(i as i64), now).unwrap();
    }
    let all = all.poll(None, 1).frame.unwrap();
    let fast = fast.poll(None, 1).frame.unwrap();
    assert_eq!(fast.extras.len(), 1);
    let key = hd_core::heft_reference::RELEASE_KEY;
    assert_eq!(fast.extras[key], all.extras[key]);
}

#[test]
fn canonical_reference_matches_training_golden_without_external_files() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../tests/fixtures/supermimic_live_reference.json"
    ))
    .unwrap();
    let poses = fixture["qpos"].as_array().unwrap();
    for sample in fixture["samples"].as_array().unwrap() {
        let current = sample["index"].as_u64().unwrap() as usize;
        let mut ring = SuperMimicRing::new();
        for row in &poses[current - 1..current - 1 + RING_FRAMES] {
            let values: Vec<_> = row
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap())
                .collect();
            ring.push(&values).unwrap();
        }
        let expected = sample["reference"].as_array().unwrap();
        let actual = ring.features();
        assert_eq!(expected.len(), REFERENCE_DIM);
        for (index, value) in actual.iter().enumerate() {
            let error = (*value - expected[index].as_f64().unwrap()).abs();
            assert!(
                error < 1e-3,
                "frame {current}, feature {index}: error {error}"
            );
        }
    }
}

#[test]
fn angular_velocity_is_shortest_arc_and_quaternion_sign_invariant() {
    let expected = 0.2_f64.to_radians() / DT;
    for sign in [-1.0, 1.0] {
        let mut ring = SuperMimicRing::new();
        for index in 0..RING_FRAMES {
            let mut values = pose(index, (178.0 + index as f64 * 0.2).to_radians());
            if index % 2 == 0 {
                for value in &mut values[3..7] {
                    *value *= sign;
                }
            }
            ring.push(&values).unwrap();
        }
        let features = ring.features();
        for future in 0..GOAL_FRAMES {
            assert!((features[future * GOAL_FRAME_DIM + 14] - expected).abs() < 1e-10);
            assert!((features[GOAL_DIM + 496 + future * 3] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn ring_has_derivative_halo_and_stride_two_goals() {
    let mut source = source();
    let now = Instant::now();
    for index in 0..RING_FRAMES - 1 {
        source
            .ingest(&pose(index, 0.0), Some(index as i64), now)
            .unwrap();
    }
    assert!(source.activation_ready().is_err());
    source.ingest(&pose(21, 0.0), Some(21), now).unwrap();
    assert!(source.activation_ready().is_ok());
    let output = source.poll(None, 1);
    let frame = output.frame.unwrap();
    assert!((frame.joint_reference.unwrap().data[0] - 0.01).abs() < 1e-12);
    assert_eq!(output.telemetry["reference_delay_s"], Telemetry::F64(0.4));
    let features = &frame.extras[REFERENCE_KEY];
    for future in 0..GOAL_FRAMES {
        assert!(
            (features[future * GOAL_FRAME_DIM + 15] - (2 + 2 * future) as f64 * 0.01).abs() < 1e-12
        );
        assert!((features[future * GOAL_FRAME_DIM + 44] - 0.05).abs() < 1e-12);
    }
}

#[test]
fn stale_references_request_hold_and_never_automatically_resume() {
    let mut source = source();
    let now = Instant::now();
    fill(&mut source, 0, now);
    source.notify_fsm("ACTIVE");
    assert!(source.output(now, 10, SourceOutput::default()).active);
    let stale_at = now + Duration::from_millis(700);
    let stale = source.output(stale_at, 20, SourceOutput::default());
    assert_eq!(stale.events, [events::HOLD]);
    assert!(!stale.active);
    let frame = stale.frame.unwrap();
    assert_eq!(frame.stamp_ns, 10);
    assert!(!frame.extras.contains_key(REFERENCE_KEY));
    assert_eq!(frame.extras[STALE_EXTRA], [1.0]);
    assert!(source.activation_ready().is_err());
    source.ingest(&pose(22, 0.0), Some(22), stale_at).unwrap();
    assert_eq!(source.ring.seen, 1);
    fill(&mut source, 23, stale_at);
    let recovered = source.output(stale_at, 30, SourceOutput::default());
    assert!(!recovered.active && recovered.events.is_empty());
    source.notify_fsm("HOLD");
    assert!(source.output(stale_at, 40, SourceOutput::default()).active);
}

#[test]
fn gaps_duplicates_restarts_and_invalid_input_are_bounded() {
    let mut source = source();
    let now = Instant::now();
    fill(&mut source, 0, now);
    source
        .ingest(&pose(21, 0.0), Some(21), now + Duration::from_millis(500))
        .unwrap();
    assert_eq!(source.last_new, Some(now));
    source.ingest(&pose(24, 0.0), Some(24), now).unwrap();
    assert_eq!(source.ring.row(19)[7], 0.21);
    assert_eq!(source.ring.row(20)[7], 0.21);
    source.ingest(&pose(40, 0.0), Some(40), now).unwrap();
    assert_eq!(source.ring.seen, 1);
    fill(&mut source, 41, now);
    source.ingest(&pose(0, 0.0), Some(0), now).unwrap();
    assert_eq!(source.ring.seen, 1);
    assert!(source.ring.push(&[0.0; 35]).is_err());
    assert!(source.ring.push(&[0.0; 36]).is_err());
    let mut invalid = pose(0, 0.0);
    invalid[7] = f64::NAN;
    assert!(source.ring.push(&invalid).is_err());
}

#[test]
fn a_restart_cannot_hide_inside_a_full_receive_batch() {
    let mut source = source();
    let now = Instant::now();
    fill(&mut source, 0, now);
    source.notify_fsm("ACTIVE");
    fill(&mut source, 0, now);
    assert!(source.ring.ready());
    assert!(source.activation_ready().is_err());
    let output = source.output(now, 10, SourceOutput::default());
    assert_eq!(output.events, [events::HOLD]);
    assert!(!output.frame.unwrap().extras.contains_key(REFERENCE_KEY));
}

#[test]
fn config_rejects_unsupported_rate_blending_and_mismatched_supervisors() {
    for yaml in ["fps: 30", "stale_after_s: 2", "stale_after_s: .nan", "blend_in_s: 1",
        "operator: {kind: operator_xr, mode: buttons}",
        "operator: {kind: operator_xr, mode: holomotion, holomotion: {reference_endpoint: 'tcp://127.0.0.1:7777'}}"] {
        assert!(SuperMimicLiveConfig::from_value("live", &serde_yaml::from_str(yaml).unwrap()).is_err(), "{yaml}");
    }
}

struct TrackingGate {
    valid: bool,
    events: Vec<String>,
}
impl CommandSource for TrackingGate {
    fn name(&self) -> &str {
        "operator"
    }
    fn role(&self) -> SourceRole {
        SourceRole::Human
    }
    fn poll(&mut self, _state: Option<&RobotState>, _now: i64) -> SourceOutput {
        let mut frame = CommandFrame::default();
        if !self.valid {
            frame.extras.insert(STALE_EXTRA.into(), vec![1.0]);
        }
        SourceOutput {
            frame: Some(frame),
            events: self.events.clone(),
            ..Default::default()
        }
    }
}

#[test]
fn tracking_loss_blocks_features_and_preserves_protective_headset_events() {
    let mut source = source();
    fill(&mut source, 0, Instant::now());
    source.operator = Some(Box::new(TrackingGate {
        valid: false,
        events: vec![events::ACTIVATE.into(), events::ESTOP.into()],
    }));
    source.notify_fsm("ACTIVE");
    let output = source.poll(None, 1);
    assert!(output.events.contains(&events::ESTOP.to_string()));
    assert!(output.events.contains(&events::HOLD.to_string()));
    assert!(!output.events.contains(&events::ACTIVATE.to_string()));
    assert!(!output.frame.unwrap().extras.contains_key(REFERENCE_KEY));
    assert_eq!(source.ring.seen, 0);
}

#[test]
fn supermimic_profiles_include_xr_and_plan_the_retarget_dependency() {
    for kind in ["mlp", "transformer"] {
        let config = hd_core::config::load_profile(
            &format!("profiles/real_g1_supermimic_{kind}_operator.yaml"),
            &[],
        )
        .unwrap();
        crate::validate_profile_composition(&config).unwrap();
        let live = config.at("sources.live").unwrap();
        SuperMimicLiveConfig::from_value("live", live).unwrap();
        assert_eq!(live.str_or("operator.kind", ""), "operator_xr");
        assert_eq!(live.str_or("operator.mode", ""), "holomotion");
        let plan = crate::deployment::DeploymentPlan::from_config(&config).unwrap();
        assert_eq!(plan.value["decisions"]["retarget"]["enabled"], true);
        assert!(plan.value["dependencies"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("operator-xr")));
        let shadow = hd_core::config::load_profile(
            &format!("profiles/real_g1_supermimic_{kind}_operator_shadow.yaml"),
            &[],
        )
        .unwrap();
        assert!(crate::is_shadow(&shadow));
        assert!(!crate::is_actuating(&shadow));
    }
}

fn xr_status(frame_timeout: bool, tracking_valid: bool) -> SourceOutput {
    let mut output = SourceOutput::default();
    output.telemetry.insert("xr_frame_timeout".into(), Telemetry::I64(frame_timeout as i64));
    output.telemetry.insert("xr_tracking_valid".into(), Telemetry::I64(tracking_valid as i64));
    output
}

fn release_source() -> SuperMimicLiveSource {
    SuperMimicLiveSource::from_value(
        "live",
        &serde_yaml::from_str("kind: supermimic_live\nreference_layout: holomotion_1_5").unwrap(),
    ).unwrap()
}

#[test]
fn xr_timeout_holds_the_last_current_pose_and_blends_after_repriming() {
    let mut source = release_source();
    let now = Instant::now();
    fill(&mut source, 0, now);
    source.notify_fsm("ACTIVE");
    source.output(now, 1, xr_status(false, true));
    let held_pose = pose(CURRENT_INDEX, 0.);
    source.clear();
    source.operator_ready = false;
    let frozen = source.output(now + Duration::from_millis(205), 2, xr_status(true, false));
    assert!(frozen.active && frozen.events.is_empty());
    assert!(source.activation_ready().is_err());
    let frozen = frozen.frame.unwrap();
    assert_eq!(frozen.extras[hd_core::heft_reference::RELEASE_KEY], hd_core::heft_reference::pack(&held_pose, &[held_pose; 4]));
    assert_eq!(frozen.stamp_ns, 2);
    assert_eq!(frozen.velocity, None);

    source.operator_ready = true;
    let resumed = now + Duration::from_millis(700);
    fill(&mut source, 42, resumed);
    let first = source.output(resumed, 3, xr_status(false, true));
    assert_eq!(first.frame.unwrap().extras[hd_core::heft_reference::RELEASE_KEY], frozen.extras[hd_core::heft_reference::RELEASE_KEY]);
    let middle = source.output(resumed + XR_RESUME_BLEND / 2, 4, xr_status(false, true));
    assert!((middle.frame.unwrap().joint_reference.unwrap().data[0] - 0.22).abs() < 1e-9);
    let live = source.output(resumed + XR_RESUME_BLEND, 5, xr_status(false, true));
    assert!((live.frame.unwrap().joint_reference.unwrap().data[0] - 0.43).abs() < 1e-9);
    assert!(source.xr_hold.is_none());
}

#[test]
fn xr_timeout_during_recovery_keeps_last_emitted_pose_within_original_deadline() {
    let mut source = release_source();
    let now = Instant::now();
    fill(&mut source, 0, now);
    source.notify_fsm("ACTIVE");
    source.output(now, 1, xr_status(false, true));
    let outage = now + Duration::from_millis(200);
    source.clear();
    source.operator_ready = false;
    assert!(source.output(outage, 2, xr_status(true, false)).active);

    let resume = outage + Duration::from_millis(300);
    source.operator_ready = true;
    fill(&mut source, 42, resume);
    assert!(source.output(resume, 3, xr_status(false, true)).active);
    let blended_at = resume + XR_RESUME_BLEND / 2;
    let blended = source.output(blended_at, 4, xr_status(false, true)).frame.unwrap();
    let expected_joints = blended.joint_reference.unwrap().data;

    source.clear();
    source.operator_ready = false;
    let second_outage = blended_at + Duration::from_millis(30);
    let held = source.output(second_outage, 5, xr_status(true, false));
    assert!(held.active && held.events.is_empty());
    assert_eq!(held.frame.unwrap().joint_reference.unwrap().data, expected_joints);
    assert!(source.activation_ready().is_err());

    let ended = source.output(outage + XR_RECOVERY_WINDOW, 6, xr_status(true, false));
    assert!(!ended.active);
    assert!(ended.events.iter().any(|event| event == events::HOLD));
}

#[test]
fn xr_timeout_defers_hold_only_for_a_bounded_gap_and_preserves_estop() {
    for event in [None, Some(events::ESTOP)] {
        let mut source = release_source();
        let now = Instant::now();
        fill(&mut source, 0, now);
        source.notify_fsm("ACTIVE");
        source.output(now, 1, xr_status(false, true));
        source.clear();
        source.operator_ready = false;
        let begin = source.output(now, 2, xr_status(true, false));
        assert!(begin.events.is_empty());
        let mut status = xr_status(true, false);
        let at = if let Some(event) = event {
            status.events.push(event.into());
            now
        } else {
            now + XR_RECOVERY_WINDOW
        };
        let ended = source.output(at, 3, status);
        assert!(!ended.active);
        assert!(ended.events.iter().any(|name| name == event.unwrap_or(events::HOLD)));
        assert!(!ended.frame.unwrap().extras.contains_key(hd_core::heft_reference::RELEASE_KEY));
    }
}
