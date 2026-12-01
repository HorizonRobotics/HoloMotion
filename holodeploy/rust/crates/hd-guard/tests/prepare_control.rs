//! CLI gates are checked without reaching a real DDS interface.
use std::process::Command;

fn guard(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_holodeploy-guard"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn real_preparation_requires_confirmation_before_sdk_access() {
    let r = guard(&[
        "prepare-control",
        "profiles/real_g1_backpack_holomotion_operator.yaml",
        "--set",
        "hal.network_interface=nonexistent-test-nic",
    ]);
    assert_eq!(r.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r.stderr).contains("--confirm-real is required"));
}
