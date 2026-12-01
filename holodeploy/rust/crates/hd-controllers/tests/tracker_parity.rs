//! OnnxTrackerController parity with the Python implementation, replaying traces
//! from `tests/golden/export_tracker_golden.py` (skipped when absent).

use std::path::{Path, PathBuf};

use hd_controllers::{create_controller, OnnxTrackerController};
use hd_core::{Array2, CommandFrame, Controller, RobotSpec, RobotState, Vr3Point};
use serde_json::Value as Json;

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/data")
}

fn fvec(v: &Json) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn load(name: &str) -> Option<(Json, PathBuf)> {
    let (j, m) = (data_dir().join(format!("{name}.json")), data_dir().join(format!("{name}.onnx")));
    if !j.is_file() || !m.is_file() {
        eprintln!("skipping {name}: golden data missing (run tests/golden/export_tracker_golden.py)");
        return None;
    }
    if !hd_infer::runtime_available() {
        eprintln!("skipping {name}: ONNX Runtime not loadable");
        return None;
    }
    Some((serde_json::from_str(&std::fs::read_to_string(j).unwrap()).unwrap(), m))
}

fn replay(name: &str) {
    let Some((g, model)) = load(name) else { return };
    let robot = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
    let mut cfg = g["cfg"].clone();
    cfg["model"] = Json::String(model.display().to_string());
    let cfg: serde_yaml::Value = serde_json::from_value(cfg).unwrap();
    // through the factory (trait object) and concretely (to read the observation)
    assert_eq!(create_controller(&robot, &cfg).unwrap().info().kind, "onnx_tracker");
    let mut c = OnnxTrackerController::new(&robot, &cfg).unwrap();
    c.load().unwrap();
    let (mut e_obs, mut e_q) = (0.0f64, 0.0f64);
    for (k, t) in g["ticks"].as_array().unwrap().iter().enumerate() {
        let s = &t["state"];
        let mut st = RobotState::at_pose(&fvec(&s["q"]));
        st.dq = fvec(&s["dq"]);
        let q = fvec(&s["base_quat"]);
        st.base_quat = [q[0], q[1], q[2], q[3]];
        let w = fvec(&s["base_gyro"]);
        st.base_gyro = [w[0], w[1], w[2]];
        if k == 0 {
            c.reset(&st).unwrap();
        }
        let f = &t["frame"];
        let v = fvec(&f["velocity"]);
        let mut fr = CommandFrame { velocity: Some([v[0], v[1], v[2]]), ..Default::default() };
        if !f["joint_reference"].is_null() {
            let d = fvec(&f["joint_reference"]);
            fr.joint_reference = Some(Array2::new(d.len() / 29, 29, d));
            let d = fvec(&f["joint_velocity_reference"]);
            fr.joint_velocity_reference = Some(Array2::new(d.len() / 29, 29, d));
        }
        if !f["vr_3point"].is_null() {
            fr.vr_3point = Some(Vr3Point::from_array(&fvec(&f["vr_3point"])));
        }
        let cmd = c.step(&st, &fr).unwrap();
        let obs: Vec<f64> = c.last_obs().iter().map(|&x| x as f64).collect();
        let want = fvec(&t["obs"]);
        assert_eq!(obs.len(), want.len(), "{name} tick {k}: obs dim");
        e_obs = obs.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(e_obs, f64::max);
        e_q = cmd.q.iter().zip(fvec(&t["q"])).map(|(a, b)| (a - b).abs()).fold(e_q, f64::max);
        assert_eq!(cmd.kp, fvec(&t["kp"]), "{name} tick {k}: kp");
        assert_eq!(cmd.kd, fvec(&t["kd"]), "{name} tick {k}: kd");
    }
    eprintln!("PARITY {name}: max|err| obs={e_obs:.2e} q_target={e_q:.2e}");
    assert!(e_obs < 1e-6 && e_q < 1e-6, "{name}: obs {e_obs:e} q {e_q:e}");
}

#[test]
fn tracker_with_onnx_metadata() {
    replay("tracker_meta");
}

#[test]
fn tracker_time_major() {
    replay("tracker_time_major");
}
