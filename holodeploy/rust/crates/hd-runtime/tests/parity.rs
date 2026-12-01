//! Parity with the Python reference implementation: replays the randomised
//! inputs of `tests/parity/parity.json` (written by `tests/parity/gen_parity.py`
//! from the Python code) through the Rust FSM, safety supervisor, arbiter and a
//! lockstep control loop, and compares every output.
//!
//! If the fixture is missing it is regenerated with the repo's `.venv` Python;
//! without Python the test is skipped with a message.

use std::collections::BTreeMap;
use std::path::PathBuf;

use hd_core::{
    Array2, CommandFrame, FrameMode, LocomotionCommand, RobotSpec, RobotState, SourceOutput,
    SourceRole, Vr3Point,
};
use hd_runtime::testing::{MemorySink, MockController};
use hd_runtime::{
    ArbiterConfig, CommandArbiter, ControlLoop, NullHal, RobotFsm, SafetySupervisor, ScriptedSource,
};
use serde_json::Value as J;

fn fixture() -> Option<J> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/parity");
    let path = dir.join("parity.json");
    if !path.exists() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let py = root.join(".venv/bin/python");
        let ok = std::process::Command::new(&py)
            .arg(dir.join("gen_parity.py"))
            .current_dir(&root)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            eprintln!("SKIP parity: {} missing and could not run {}", path.display(), py.display());
            return None;
        }
    }
    Some(serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap())
}

fn g1() -> RobotSpec {
    RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap()
}

fn f(v: &J) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}
fn fv(v: &J) -> Vec<f64> {
    v.as_array().unwrap().iter().map(f).collect()
}
fn opt_str(v: &J) -> Option<String> {
    v.as_str().map(String::from)
}
fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

#[test]
fn fsm_parity() {
    let Some(fx) = fixture() else { return };
    let mut m = RobotFsm::new(1.0, 2.0);
    let ops = fx["fsm"]["ops"].as_array().unwrap();
    for (i, op) in ops.iter().enumerate() {
        let now = f(&op["now"]);
        let tr = match op["op"].as_str().unwrap() {
            "handle" => m.handle(op["event"].as_str().unwrap(), now, op["ok"].as_bool().unwrap(), "why"),
            "tick" => m.tick(now),
            _ => m.fault(now, "boom"),
        };
        let tr_j = tr.map(|t| serde_json::json!([t.src.name(), t.dst.name(), t.reason])).unwrap_or(J::Null);
        assert_eq!(m.mode.name(), op["mode"].as_str().unwrap(), "op {i}: {op}");
        assert_eq!(tr_j, op["tr"], "op {i}");
    }
    let hist: Vec<J> =
        m.history.iter().map(|t| serde_json::json!([t.src.name(), t.dst.name(), t.reason])).collect();
    assert_eq!(J::Array(hist), fx["fsm"]["history"]);
    eprintln!("fsm parity: {} ops, {} history entries identical", ops.len(), m.history.len());
}

#[test]
fn safety_parity() {
    let Some(fx) = fixture() else { return };
    let g = g1();
    let sx = &fx["safety"];
    let ov: serde_yaml::Value = serde_yaml::to_value(&sx["overrides"]).unwrap();
    let mut s = SafetySupervisor::new(&g, Some(&ov));
    let checks = sx["checks"].as_array().unwrap();
    for (i, c) in checks.iter().enumerate() {
        let mut st = RobotState::at_pose(&fv(&c["q"]));
        st.dq = fv(&c["dq"]);
        let q = fv(&c["quat"]);
        st.base_quat = [q[0], q[1], q[2], q[3]];
        let gy: Vec<f64> =
            c["gyro"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap_or(f64::INFINITY)).collect();
        st.base_gyro = [gy[0], gy[1], gy[2]];
        st.stamp_ns = 0;
        let rep = s.check_state(Some(&st), c["now"].as_i64().unwrap(), c["active"].as_bool().unwrap());
        assert_eq!(rep.fault, opt_str(&c["fault"]), "check {i}");
    }
    let filt = sx["filter"].as_array().unwrap();
    let mut n = 0;
    for (i, c) in filt.iter().enumerate() {
        if c.get("reset").is_some() {
            s.reset();
            continue;
        }
        let st = RobotState::at_pose(&fv(&c["state_q"]));
        let cmd = hd_core::JointCommand::new(fv(&c["q"]), fv(&c["kp"]), fv(&c["kd"]));
        let (out, rep) = s.filter_command(&cmd, &st);
        assert_eq!(rep.fault, opt_str(&c["fault"]), "filter {i}");
        assert!(close(&out.q, &fv(&c["out_q"]), 1e-5), "filter {i} q");
        assert_eq!(out.kp, fv(&c["out_kp"]), "filter {i} kp");
        assert_eq!(out.kd, fv(&c["out_kd"]), "filter {i} kd");
        assert_eq!(rep.clamped_joints as i64, c["clamped"].as_i64().unwrap(), "filter {i} clamped");
        n += 1;
    }
    eprintln!("safety parity: {} state checks, {n} filtered commands identical", checks.len());
}

fn frame_from(j: &J) -> Option<CommandFrame> {
    if j.is_null() {
        return None;
    }
    let mut fr = CommandFrame {
        source: j["source"].as_str().unwrap().into(),
        mode: FrameMode::from_name(j["mode"].as_str().unwrap()).unwrap(),
        ..Default::default()
    };
    if !j["vr"].is_null() {
        fr.vr_3point = Some(Vr3Point::from_array(&fv(&j["vr"])));
    }
    if !j["velocity"].is_null() {
        let v = fv(&j["velocity"]);
        fr.velocity = Some([v[0], v[1], v[2]]);
    }
    if let Some(m) = j["loco_mode"].as_i64() {
        fr.locomotion = Some(LocomotionCommand { mode: m as i32, ..Default::default() });
    }
    if let Some(rows) = j["joint_reference"].as_array() {
        let data: Vec<f64> = rows.iter().flat_map(fv).collect();
        fr.joint_reference = Some(Array2::new(rows.len(), data.len() / rows.len(), data));
    }
    if !j["upper_body_position"].is_null() {
        // Python carries it in extras
        fr.extras.insert("upper_body_position".into(), fv(&j["upper_body_position"]));
    }
    Some(fr)
}

fn assert_frame(fr: &CommandFrame, j: &J, ctx: &str) {
    assert_eq!(fr.source, j["source"].as_str().unwrap(), "{ctx} source");
    assert_eq!(fr.mode.name(), j["mode"].as_str().unwrap(), "{ctx} mode");
    match (&fr.vr_3point, j["vr"].is_null()) {
        (None, true) => {}
        (Some(v), false) => assert!(close(&v.to_array(), &fv(&j["vr"]), 2e-6), "{ctx} vr"),
        _ => panic!("{ctx} vr presence"),
    }
    match (&fr.velocity, j["velocity"].is_null()) {
        (None, true) => {}
        (Some(v), false) => assert!(close(v, &fv(&j["velocity"]), 2e-6), "{ctx} velocity"),
        _ => panic!("{ctx} velocity presence"),
    }
    assert_eq!(fr.locomotion.map(|l| l.mode as i64), j["loco_mode"].as_i64(), "{ctx} loco");
    match (&fr.joint_reference, j["joint_reference"].as_array()) {
        (None, None) => {}
        (Some(a), Some(rows)) => {
            assert_eq!(a.rows, rows.len(), "{ctx} jr rows");
            let data: Vec<f64> = rows.iter().flat_map(fv).collect();
            assert!(close(&a.data, &data, 2e-6), "{ctx} jr");
        }
        _ => panic!("{ctx} joint_reference presence"),
    }
    match (fr.extras.get("upper_body_position"), j["upper_body_position"].is_null()) {
        (None, true) => {}
        (Some(u), false) => assert!(close(u, &fv(&j["upper_body_position"]), 1e-9), "{ctx} ubp"),
        _ => panic!("{ctx} upper_body_position presence"),
    }
}

#[test]
fn arbiter_parity() {
    let Some(fx) = fixture() else { return };
    let mut total = 0;
    for (ci, case) in fx["arbiter"].as_array().unwrap().iter().enumerate() {
        let cfg = ArbiterConfig::from_value(&serde_yaml::to_value(&case["cfg"]).unwrap()).unwrap();
        let srcs: Vec<(String, SourceRole)> = case["sources"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                let role = if s[1] == "human" { SourceRole::Human } else { SourceRole::Policy };
                (s[0].as_str().unwrap().to_string(), role)
            })
            .collect();
        let mut arb = CommandArbiter::new(&cfg, &srcs).unwrap();
        for (si, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            let outs: Vec<SourceOutput> = step["outs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|o| {
                    if o.is_null() {
                        return SourceOutput::default();
                    }
                    SourceOutput {
                        frame: frame_from(&o["frame"]),
                        events: o["events"].as_array().unwrap().iter().map(|e| e.as_str().unwrap().into()).collect(),
                        active: o["active"].as_bool().unwrap(),
                        engaged: o["engaged"].as_bool().unwrap(),
                        info: o["info"]
                            .as_object()
                            .unwrap()
                            .iter()
                            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
                            .collect::<BTreeMap<_, _>>(),
                        ..Default::default()
                    }
                })
                .collect();
            let d = arb.decide(&outs, step["now"].as_i64().unwrap());
            let e = &step["decision"];
            let ctx = format!("case {ci} step {si}");
            assert_eq!(d.actor.name(), e["actor"].as_str().unwrap(), "{ctx} actor");
            assert_eq!(d.intervention, e["intervention"].as_bool().unwrap(), "{ctx} intervention");
            assert!((d.blend_alpha - f(&e["blend_alpha"])).abs() < 1e-12, "{ctx} alpha");
            assert_eq!(d.policy_available, e["policy_available"].as_bool().unwrap(), "{ctx}");
            assert_eq!(serde_json::to_value(&d.events).unwrap(), e["events"], "{ctx} events");
            assert_eq!(d.human.as_ref().map(|h| h.source.clone()), opt_str(&e["human_source"]), "{ctx} human");
            assert_eq!(d.policy.as_ref().map(|h| h.source.clone()), opt_str(&e["policy_source"]), "{ctx}");
            assert_eq!(serde_json::to_value(&d.info).unwrap(), e["info"], "{ctx} info");
            assert_frame(&d.frame, &e["frame"], &ctx);
            total += 1;
        }
    }
    eprintln!("arbiter parity: {total} decisions identical");
}

#[test]
fn loop_parity() {
    let Some(fx) = fixture() else { return };
    let lx = &fx["loop"];
    let g = g1();
    let mut default_q = g.stand_q.clone();
    default_q[3] += f(&lx["knee_offset"]);
    let ctrl = MockController::new("mock", 50.0, default_q, g.stand_kp.clone(), g.stand_kd.clone());
    let cprobe = ctrl.probe();
    let hal = NullHal::new(&g).lockstep(true);
    let hprobe = hal.probe();
    let mk = |name: &str, role: &str, steps: &J| {
        let cfg = serde_json::json!({"role": role, "steps": steps});
        Box::new(ScriptedSource::from_value(name, &serde_yaml::to_value(&cfg).unwrap()).unwrap())
            as Box<dyn hd_core::CommandSource>
    };
    let sources = vec![mk("script", "human", &lx["steps"]), mk("learner", "policy", &lx["policy_steps"])];
    let arb_cfg: serde_yaml::Value = serde_yaml::from_str("{mode: dagger, takeover: event, blend_s: 0.2}").unwrap();
    let arbiter = CommandArbiter::for_sources(&arb_cfg, &sources).unwrap();
    let sink = MemorySink::new();
    let runtime: serde_yaml::Value = serde_yaml::from_str("{verbose: false, activate_max_error_rad: 0.5}").unwrap();
    let mut lp = ControlLoop::new(g, Box::new(hal), Box::new(ctrl), sources, arbiter, Some(Box::new(sink.clone())), &runtime)
        .unwrap();
    let fail = fv(&lx["fail_ticks"]);
    let ticks = lx["ticks"].as_array().unwrap();
    for (i, t) in ticks.iter().enumerate() {
        cprobe.lock().fail_step = (fail[0] as usize..fail[1] as usize).contains(&i);
        match i {
            700 => lp.post_event("episode_start", BTreeMap::from([("task".into(), "posted".into())])),
            760 => lp.post_event("episode_stop", BTreeMap::from([("outcome".into(), "success".into())])),
            770 => lp.post_event("episode_discard", BTreeMap::new()),
            _ => {}
        }
        lp.tick();
        let ctx = format!("tick {i}");
        assert_eq!(lp.mode().code() as i64, t["fsm"].as_i64().unwrap(), "{ctx} fsm");
        match (lp.last_cmd(), t["q"].is_null()) {
            (None, true) => {}
            (Some(c), false) => {
                assert!(close(&c.q, &fv(&t["q"]), 1e-5), "{ctx} q");
                assert_eq!(c.kp[0], f(&t["kp0"]), "{ctx} kp");
            }
            _ => panic!("{ctx} cmd presence"),
        }
        let d = lp.last_decision().unwrap();
        assert_eq!(d.actor.name(), t["actor"].as_str().unwrap(), "{ctx} actor");
        assert!((d.blend_alpha - f(&t["alpha"])).abs() < 1e-12, "{ctx} alpha");
        assert_eq!(d.intervention, t["intervention"].as_bool().unwrap(), "{ctx} intervention");
    }
    assert_eq!(serde_json::to_value(&lp.stats().transitions).unwrap(), lx["transitions"]);
    assert_eq!(lp.stats().last_fault, opt_str(&lx["last_fault"]));
    assert_eq!(serde_json::to_value(&hprobe.lock().modes).unwrap(), lx["hal_modes"]);
    assert_eq!(cprobe.lock().resets as i64, lx["resets"].as_i64().unwrap());
    let s = sink.lock();
    let eps = lx["episodes"].as_array().unwrap();
    assert_eq!(s.episodes.len(), eps.len());
    for (e, p) in s.episodes.iter().zip(eps) {
        assert_eq!(e.meta.task, opt_str(&p["task"]));
        assert_eq!(e.meta.mode, p["mode"].as_str().unwrap());
        assert_eq!(e.outcome, opt_str(&p["outcome"]));
        assert_eq!(e.ticks.len() as i64, p["ticks"].as_i64().unwrap());
        let actors: Vec<i64> = e.ticks.iter().map(|t| t.actor as i64).collect();
        assert_eq!(serde_json::to_value(actors).unwrap(), p["actors"]);
        let fsm: Vec<i64> = e.ticks.iter().map(|t| t.fsm as i64).collect();
        assert_eq!(serde_json::to_value(fsm).unwrap(), p["fsm"]);
        assert_eq!(e.ticks.iter().filter(|t| t.intervention).count() as i64, p["interventions"].as_i64().unwrap());
    }
    let evs: Vec<J> = s.events.iter().map(|(k, d)| serde_json::json!([k, d])).collect();
    assert_eq!(J::Array(evs), lx["events"]);
    eprintln!(
        "loop parity: {} ticks, {} transitions, {} episodes, {} recorder events identical",
        ticks.len(),
        lp.stats().transitions.len(),
        eps.len(),
        s.events.len()
    );
}
