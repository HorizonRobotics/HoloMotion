use hd_core::{ActionEnvelope, ActionPayload, ActionSpec, CommandFrame, RobotSpec};
use hd_protocol::{
    codec::{arrays_to_frame_checked, frame_to_arrays},
    npz::{read_npz, write_npz},
};
use std::{path::Path, process::Command};
#[test]
fn python_rust_typed_actions_are_bidirectional_and_exact() {
    let py = std::env::var("HOLODEPLOY_TEST_PYTHON").unwrap_or_else(|_| "python3".into());
    if !Command::new(&py)
        .args(["-c", "import numpy,msgpack"])
        .status()
        .is_ok_and(|s| s.success())
    {
        eprintln!("skip: python numpy/msgpack unavailable");
        return;
    }
    let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
    let stamp = 9_007_199_254_740_993;
    let f = CommandFrame {
        action: Some(ActionEnvelope {
            spec: ActionSpec::sonic_latent(&robot, 20_000_000, &"a".repeat(64)),
            stamp_ns: stamp,
            valid_until_ns: stamp + 100_000_000,
            payload: ActionPayload::SonicLatent(vec![0.5; 64]),
        }),
        action_context: Some(hd_core::ActionContext {
            version: 1,
            generation: 3,
            request_seq: 7,
            observation_stamp_ns: stamp,
            task: Some(hd_core::TaskContext {
                version: 1,
                id: "pick".into(),
                revision: 2,
                instruction: "pick object".into(),
            }),
            sample_index: 0,
            chunk_len: 1,
        }),
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("rust.npz");
    let output = dir.path().join("python.npz");
    write_npz(&input, &frame_to_arrays(&f, true)).unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let script = r#"
import sys,numpy as np
from holodeploy.core.codec import arrays_to_frame,frame_to_arrays,packb,unpackb
with np.load(sys.argv[1]) as z: f=arrays_to_frame(dict(z))
assert f.action_context.observation_stamp_ns==9007199254740993
assert f.action_context.task.instruction=="pick object"
assert f.action.stamp_ns==9007199254740993
assert f.action.valid_until_ns==9007199354740993
assert np.array_equal(f.action.payload,np.full(64,.5,np.float32))
np.savez(sys.argv[2],**unpackb(packb(frame_to_arrays(f))))
"#;
    let result = Command::new(py)
        .env("PYTHONPATH", root.join("python"))
        .current_dir(root)
        .arg("-c")
        .arg(script)
        .arg(input)
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let roundtrip = arrays_to_frame_checked(&read_npz(&output).unwrap(), "python").unwrap();
    assert_eq!(roundtrip.action, f.action);
    assert_eq!(roundtrip.action_context, f.action_context);
}
