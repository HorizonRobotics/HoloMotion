//! Unit tests (no DDS traffic). Reference values were produced with the Python stack
//! (`unitree_sdk2py.utils.crc.CRC`, `holodeploy.teleop.remote`), see the
//! generator snippet in each test.

use super::*;

fn g1() -> RobotSpec {
    RobotSpec::load("robots/unitree_g1.yaml").unwrap()
}

fn bitwise_crc(words: &[u32]) -> u32 {
    // Verbatim port of Unitree's crc32_core.
    let mut crc: u32 = 0xFFFF_FFFF;
    for &data in words {
        let mut xbit: u32 = 1 << 31;
        for _ in 0..32 {
            if crc & 0x8000_0000 != 0 {
                crc = (crc << 1) ^ 0x04c1_1db7;
            } else {
                crc <<= 1;
            }
            if data & xbit != 0 {
                crc ^= 0x04c1_1db7;
            }
            xbit >>= 1;
        }
    }
    crc
}

#[test]
fn crc_table_matches_bitwise_reference() {
    let mut x: u32 = 0x1234_5678;
    let words: Vec<u32> = (0..600)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        })
        .collect();
    for n in [0, 1, 2, 7, 250, 522, 600] {
        assert_eq!(crc32_core(&words[..n]), bitwise_crc(&words[..n]), "n={n}");
    }
}

#[test]
fn idl_sizes_match_python_pack_formats() {
    assert_eq!(ffi::bridge::sizeof_lowcmd(), 1004);
    assert_eq!(ffi::bridge::sizeof_lowstate(), 2092);
}

/// Python:
/// ```python
/// m = unitree_hg_msg_dds__LowCmd_(); m.mode_pr = 1; m.mode_machine = 5
/// for i in range(29): c = m.motor_cmd[i]; c.mode = 1; c.q = 0.01*i - 0.1; c.dq = -0.002*i
///     c.kp = 10.0 + i; c.kd = 0.5 + 0.1*i; c.tau = 0.05*i
/// hex(CRC().Crc(m))  # 0x2dd4f6c8
/// ```
#[test]
fn lowcmd_crc_matches_python() {
    let mut p = LowCmdPod { mode_pr: 1, mode_machine: 5, ..Default::default() };
    for i in 0..29 {
        let f = i as f64;
        p.mode[i] = 1;
        p.q[i] = (0.01 * f - 0.1) as f32;
        p.dq[i] = (-0.002 * f) as f32;
        p.kp[i] = (10.0 + f) as f32;
        p.kd[i] = (0.5 + 0.1 * f) as f32;
        p.tau[i] = (0.05 * f) as f32;
    }
    assert_eq!(lowcmd_crc(&p), 0x2dd4_f6c8);
}

/// Python: see `/tmp/hd_vec.py` in the port notes; LowState_ with
/// version [3,7], mode_machine 4, tick 123456, imu quat [.9,.1,-.2,.3] ...,
/// motor i: mode i%3, q .1i, dq -.01i, ddq .5, tau .2i, temp [30+i,31+i], vol 24.5,
/// sensor [i,2i], motorstate 7i, reserve [1,2,3,i]; wireless_remote 0..40,
/// reserve [9,8,7,6] -> CRC 0x0ae88fe4.
pub(crate) fn crafted_state() -> LowStatePod {
    let mut s = LowStatePod {
        version: [3, 7],
        mode_pr: 0,
        mode_machine: 4,
        tick: 123456,
        imu_quat: [0.9, 0.1, -0.2, 0.3],
        imu_gyro: [0.01, -0.02, 0.03],
        imu_acc: [0.1, 0.2, 9.8],
        imu_rpy: [0.4, 0.5, 0.6],
        imu_temperature: 42,
        reserve: [9, 8, 7, 6],
        ..Default::default()
    };
    for i in 0..35 {
        let f = i as f64;
        s.motor_mode[i] = (i % 3) as u8;
        s.q[i] = (0.1 * f) as f32;
        s.dq[i] = (-0.01 * f) as f32;
        s.ddq[i] = 0.5;
        s.tau_est[i] = (0.2 * f) as f32;
        s.temperature[2 * i] = 30 + i as i16;
        s.temperature[2 * i + 1] = 31 + i as i16;
        s.vol[i] = 24.5;
        s.sensor[2 * i] = i as u32;
        s.sensor[2 * i + 1] = 2 * i as u32;
        s.motorstate[i] = 7 * i as u32;
        s.motor_reserve[4 * i..4 * i + 4].copy_from_slice(&[1, 2, 3, i as u32]);
    }
    for k in 0..40 {
        s.wireless_remote[k] = k as u8;
    }
    s
}

#[test]
fn lowstate_crc_matches_python() {
    let mut s = crafted_state();
    assert_eq!(lowstate_crc(&s), 0x0ae8_8fe4);
    // the stored crc / bookkeeping fields do not enter the checksum
    s.crc = 0xdead_beef;
    s.stamp_ns = 99;
    s.seq = 3;
    s.crc_ok = true;
    assert_eq!(lowstate_crc(&s), 0x0ae8_8fe4);
    s.q[3] += 1e-3;
    assert_ne!(lowstate_crc(&s), 0x0ae8_8fe4);
}

#[test]
fn pod_to_state_uses_motor_index() {
    let s = crafted_state();
    // permuted mapping: joint i -> motor idx[i]
    let idx = vec![5usize, 0, 34, 12];
    let mut st = RobotState::default();
    pod_to_state(&s, &idx, &mut st);
    assert_eq!(st.q, idx.iter().map(|&m| s.q[m] as f64).collect::<Vec<_>>());
    assert_eq!(st.dq, idx.iter().map(|&m| s.dq[m] as f64).collect::<Vec<_>>());
    assert_eq!(st.tau, idx.iter().map(|&m| s.tau_est[m] as f64).collect::<Vec<_>>());
    assert_eq!(st.motor_temperature.as_ref().unwrap(), &vec![35.0, 30.0, 64.0, 42.0]);
    assert_eq!(st.motor_mode.as_ref().unwrap(), &vec![2, 0, 1, 0]); // i % 3
    assert_eq!(st.motor_error.as_ref().unwrap(), &vec![35, 0, 238, 84]); // 7 i
    assert_eq!(st.motor_voltage.as_ref().unwrap(), &vec![24.5; 4]);
    assert_eq!(st.base_quat, [0.9f32 as f64, 0.1f32 as f64, -0.2f32 as f64, 0.3f32 as f64]);
    assert_eq!(st.base_gyro, [0.01f32 as f64, -0.02f32 as f64, 0.03f32 as f64]);
    assert_eq!(st.base_acc[2], 9.8f32 as f64);
    assert_eq!(st.tick, 123456);
    // bytes(range(40)): keys = 0x0302 -> L1, A, B (Python: frozenset({'A', 'L1', 'B'}))
    assert_eq!(st.remote.buttons, vec!["L1", "A", "B"]);
    assert_eq!(st.remote.lx, f32::from_le_bytes([4, 5, 6, 7]) as f64);
    assert_eq!(st.remote.ly, f32::from_le_bytes([20, 21, 22, 23]) as f64);
    // in-place refresh keeps sizes
    pod_to_state(&s, &idx, &mut st);
    assert_eq!(st.q.len(), 4);
    assert_eq!(st.remote.buttons.len(), 3);
}

#[test]
fn command_to_pod_maps_and_zeroes_unmapped() {
    let idx = vec![3usize, 1, 20];
    let cmd = JointCommand {
        q: vec![0.1, 0.2, 0.3],
        dq: vec![1.0, 2.0, 3.0],
        kp: vec![10.0, 20.0, 30.0],
        kd: vec![0.1, 0.2, 0.3],
        tau_ff: vec![-1.0, -2.0, -3.0],
        stamp_ns: 0,
    };
    let mut p = LowCmdPod::default();
    p.q[7] = 9.0; // stale content must be cleared
    command_to_pod(&cmd, &idx, 1, &mut p);
    assert_eq!(p.mode_pr, 1);
    for (i, &m) in idx.iter().enumerate() {
        assert_eq!(p.mode[m], 1);
        assert_eq!(p.q[m], cmd.q[i] as f32);
        assert_eq!(p.dq[m], cmd.dq[i] as f32);
        assert_eq!(p.kp[m], cmd.kp[i] as f32);
        assert_eq!(p.kd[m], cmd.kd[i] as f32);
        assert_eq!(p.tau[m], cmd.tau_ff[i] as f32);
    }
    for m in (0..35).filter(|m| !idx.contains(m)) {
        assert_eq!((p.mode[m], p.q[m], p.kp[m], p.kd[m]), (0, 0.0, 0.0, 0.0), "motor {m}");
    }
}

#[test]
fn g1_identity_mapping_roundtrip() {
    let spec = g1();
    assert_eq!(spec.motor_index, (0..29).collect::<Vec<_>>());
    let cmd = JointCommand::new(spec.stand_q.clone(), spec.stand_kp.clone(), spec.stand_kd.clone());
    let mut p = LowCmdPod::default();
    command_to_pod(&cmd, &spec.motor_index, 0, &mut p);
    assert!(p.mode[..29].iter().all(|&m| m == 1) && p.mode[29..].iter().all(|&m| m == 0));
    let s = LowStatePod { q: p.q, ..Default::default() };
    let mut st = RobotState::default();
    pod_to_state(&s, &spec.motor_index, &mut st);
    for i in 0..29 {
        assert_eq!(st.q[i], spec.stand_q[i] as f32 as f64);
    }
}

#[test]
fn config_precedence_hal_then_transport_then_default() {
    let spec = g1();
    let c = HgConfig::from_values(&spec.transport, &Value::Null).unwrap();
    assert_eq!(c.network_interface, "eth0");
    assert_eq!(c.domain_id, 0);
    assert!(c.release_motion_mode);
    assert!(c.check_crc); // transport.check_lowstate_crc
    assert_eq!(c.command_hz, 500.0);
    assert_eq!(c.num_motors, 35);
    assert_eq!(c.mode_pr, 0);
    assert_eq!(c.lowstate_topic, "rt/lowstate");
    assert_eq!(c.lowcmd_topic, "rt/lowcmd");

    let hal: Value = serde_yaml::from_str(
        "{kind: unitree_hg, network_interface: lo, release_motion_mode: false, check_crc: false, \
          domain_id: 1, command_hz: 250, lowcmd_topic: rt/test_cmd}",
    )
    .unwrap();
    let c = HgConfig::from_values(&spec.transport, &hal).unwrap();
    assert_eq!(c.network_interface, "lo");
    assert!(!c.release_motion_mode && !c.check_crc);
    assert_eq!((c.domain_id, c.command_hz), (1, 250.0));
    assert_eq!(c.lowcmd_topic, "rt/test_cmd");
    assert_eq!(c.lowstate_topic, "rt/lowstate");

    // the composed DDS-sim profile
    let prof = hd_core::config::load_profile("profiles/dds_sim_holomotion_operator.yaml", &[]).unwrap();
    let c = HgConfig::from_values(&spec.transport, prof.at("hal").unwrap()).unwrap();
    assert_eq!(c.network_interface, "lo");
    assert!(!c.check_crc && !c.release_motion_mode);

    let bad: Value = serde_yaml::from_str("{num_motors: 36}").unwrap();
    assert!(HgConfig::from_values(&spec.transport, &bad).is_err());
}

#[test]
fn constructor_validates_mapping_and_is_passive() {
    let mut spec = g1();
    let mut hal = UnitreeHg::new(spec.clone(), &Value::Null).unwrap();
    // not started: silent, no state, commands ignored
    assert!(hal.read_state().is_none());
    hal.write_command(&JointCommand::zero_torque(29));
    assert_eq!(hal.writes(), 0);
    assert!(hal.stats().is_empty());
    hal.stop().unwrap();

    spec.motor_index[3] = 40;
    assert!(UnitreeHg::new(spec.clone(), &Value::Null).is_err());
    spec.motor_index[3] = 0; // duplicate of joint 0
    assert!(UnitreeHg::new(spec, &Value::Null).is_err());
}

#[test]
fn shadow_config_forces_motion_switcher_off() {
    let spec = g1();
    let hal: Value = serde_yaml::from_str("{shadow: true, release_motion_mode: true}").unwrap();
    let c = HgConfig::from_values(&spec.transport, &hal).unwrap();
    assert!(c.shadow);
    assert!(!c.release_motion_mode, "shadow must never call the MotionSwitcher");
    let normal = HgConfig::from_values(&spec.transport, &Value::Null).unwrap();
    assert!(!normal.shadow);
}

/// Shadow HAL on loopback: started and fed commands for 1.5 s, a passive monitor on the
/// same interface must see zero lowcmd samples, and no writer thread may exist.
#[test]
fn shadow_mode_never_publishes_lowcmd() {
    let spec = g1();
    let hal_cfg: Value =
        serde_yaml::from_str("{network_interface: lo, shadow: true, check_crc: false}").unwrap();
    let monitor = LowCmdMonitor::new(0, "lo", "rt/lowcmd").unwrap();
    let mut hal = UnitreeHg::new(spec.clone(), &hal_cfg).unwrap();
    hal.start().unwrap();
    assert!(hal.is_shadow());
    assert!(hal.writer.is_none(), "no writer thread in shadow mode");
    let n = spec.num_joints();
    let t0 = std::time::Instant::now();
    let mut k = 0u64;
    while t0.elapsed() < Duration::from_millis(1500) {
        let cmd = JointCommand::new(spec.stand_q.clone(), spec.stand_kp.clone(), spec.stand_kd.clone());
        hal.write_command(&cmd);
        k += 1;
        std::thread::sleep(Duration::from_millis(2));
    }
    hal.stop().unwrap();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(monitor.seen(), 0, "shadow HAL put lowcmd on the wire");
    assert_eq!(hal.writes(), 0);
    let st = hal.stats();
    assert_eq!(st["shadow"], 1.0);
    assert_eq!(st["shadow_commands"], k as f64);
    assert_eq!(hal.shadow_last().unwrap().q.len(), n);
}

#[test]
fn watchdog_config_defaults_precedence_and_validation() {
    let spec = g1();
    let c = HgConfig::from_values(&spec.transport, &Value::Null).unwrap();
    assert_eq!(c.command_timeout_s, 0.06);
    assert!(c.watchdog && c.remote_estop);
    assert_eq!(c.estop_buttons, vec![vec!["select".to_string()], vec!["L2".to_string(), "R2".to_string()]]);
    assert_eq!(c.watchdog_config(), WatchdogConfig::default());

    // hal: wins over transport:, transport: over the default
    let transport: Value = serde_yaml::from_str(
        "{command_timeout_s: 0.2, watchdog: false, remote_estop: false, estop_buttons: [[start]]}",
    )
    .unwrap();
    let c = HgConfig::from_values(&transport, &Value::Null).unwrap();
    assert_eq!((c.command_timeout_s, c.watchdog, c.remote_estop), (0.2, false, false));
    assert_eq!(c.estop_buttons, vec![vec!["start".to_string()]]);
    let hal: Value =
        serde_yaml::from_str("{command_timeout_s: 0.1, watchdog: true, estop_buttons: [[L1, R1], [F1]]}").unwrap();
    let c = HgConfig::from_values(&transport, &hal).unwrap();
    assert_eq!((c.command_timeout_s, c.watchdog, c.remote_estop), (0.1, true, false));
    assert_eq!(c.estop_buttons, vec![vec!["L1".to_string(), "R1".to_string()], vec!["F1".to_string()]]);
    // strings from env expansion
    let hal: Value = serde_yaml::from_str("{command_timeout_s: '0.05', watchdog: 'off'}").unwrap();
    let c = HgConfig::from_values(&spec.transport, &hal).unwrap();
    assert_eq!((c.command_timeout_s, c.watchdog), (0.05, false));

    for bad in [
        "{command_timeout_s: 0}",
        "{command_timeout_s: -0.1}",
        "{command_timeout_s: 1.5}",
        "{command_timeout_s: soon}",
        "{watchdog: maybe}",
        "{remote_estop: 3x}",
        "{estop_buttons: [[select], [L2, Z9]]}",
        "{estop_buttons: [[]]}",
        "{estop_buttons: [select]}",
        "{estop_buttons: select}",
        "{estop_buttons: [[1]]}",
        "{estop_buttons: []}",
    ] {
        let hal: Value = serde_yaml::from_str(bad).unwrap();
        let e = HgConfig::from_values(&spec.transport, &hal);
        assert!(e.is_err(), "{bad} accepted");
    }
    assert!(HgConfig::from_values(&spec.transport, &serde_yaml::from_str("{command_timeout_s: 1.0}").unwrap()).is_ok());
    // no combos is fine once the e-stop is off
    let hal: Value = serde_yaml::from_str("{remote_estop: false, estop_buttons: []}").unwrap();
    assert!(HgConfig::from_values(&spec.transport, &hal).is_ok());
}

#[test]
fn not_started_latch_api_is_inert() {
    let mut hal = UnitreeHg::new(g1(), &Value::Null).unwrap();
    assert_eq!(hal.safety_latch(), None);
    assert_eq!(hal.rearm(), Ok(()));
}

#[test]
fn fake_robot_refuses_non_loopback() {
    for nic in ["eth0", "enp3s0", "", "lo0"] {
        let e = LowStatePublisher::new(0, nic, "rt/test_never").err().expect("must refuse").to_string();
        assert!(e.contains("loopback"), "{e}");
        assert!(FakeRobot::start(0, nic, "rt/test_never", 100.0, LowStatePod::default()).is_err());
    }
}

/// Shadow mode: the latch is inactive (no writer, nothing published) and stats report 0.
#[test]
fn shadow_mode_latch_inactive() {
    let spec = g1();
    let hal_cfg: Value = serde_yaml::from_str(
        "{network_interface: lo, shadow: true, check_crc: false, lowstate_topic: rt/test_shadow_wd_lowstate}",
    )
    .unwrap();
    let mut hal = UnitreeHg::new(spec.clone(), &hal_cfg).unwrap();
    hal.start().unwrap();
    hal.write_command(&JointCommand::new(spec.stand_q.clone(), spec.stand_kp.clone(), spec.stand_kd.clone()));
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(hal.safety_latch(), None);
    assert_eq!(hal.rearm(), Ok(()));
    let st = hal.stats();
    assert_eq!((st["watchdog_trips"], st["estop_trips"], st["latched"]), (0.0, 0.0, 0.0));
    assert_eq!(st["command_age_ms"], -1.0, "shadow commands never reach the slot");
    hal.stop().unwrap();
}

#[test]
fn collection_source_identity_comes_from_real_hal_configuration_without_starting_dds() {
    let normal = UnitreeHg::new(g1(), &serde_yaml::from_str("shadow: false").unwrap()).unwrap();
    let shadow = UnitreeHg::new(g1(), &serde_yaml::from_str("shadow: true").unwrap()).unwrap();
    assert_eq!(normal.feedback_origin(), hd_core::FeedbackOrigin::Physical);
    assert_eq!(shadow.feedback_origin(), hd_core::FeedbackOrigin::PhysicalShadow);
    assert!(normal.shared.is_none() && shadow.shared.is_none());
}

#[test]
fn motion_switcher_timeout_must_be_valid() {
    let spec = g1();
    for raw in ["0", "-1", ".nan", ".inf"] {
        let hal: Value =
            serde_yaml::from_str(&format!("{{motion_switcher_timeout: {raw}}}")).unwrap();
        assert!(HgConfig::from_values(&spec.transport, &hal).is_err());
    }
}

#[test]
fn prepare_shadow_or_opted_out_never_opens_sdk() {
    let spec = g1();
    for flags in ["shadow: true", "release_motion_mode: false"] {
        let hal: Value = serde_yaml::from_str(&format!(
            "{{network_interface: nonexistent-test-nic, {flags}}}"
        ))
        .unwrap();
        let cfg = HgConfig::from_values(&spec.transport, &hal).unwrap();
        prepare_motion_mode(&cfg).unwrap();
    }
}
