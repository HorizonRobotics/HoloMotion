//! Scan `/proc` for other processes that would also command the robot.

/// Controllers that must not run while we own the robot (matched against /proc/*/cmdline).
/// Mirrored by `ops/runtime/holodeploy_runtime.sh` (`CONFLICT_PATTERNS`; a pytest keeps
/// them in sync).
pub const CONFLICTING_PROCESSES: &[(&str, &str)] = &[
    ("g1_deploy_onnx_ref", "SONIC C++ deploy"),
    ("main_node", "HoloMotion humanoid_control main_node"),
    ("policy_node_29dof", "HoloMotion policy node"),
    ("holomotion_29dof_launch", "HoloMotion ROS2 launch"),
    ("launch_holomotion_29dof_docker", "HoloMotion docker launcher"),
    ("holomotion-v141-teleop", "HoloMotion v1.4.1 teleop"),
    ("holodeploy-guard run", "another holodeploy-guard"),
    ("holodeploy run", "Python holodeploy"),
];

/// Parent pid from `/proc/<pid>/stat` (field 4, after the parenthesised comm).
fn parent_of(pid: u32) -> Option<u32> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let rest = &s[s.rfind(')')? + 2..];
    rest.split_whitespace().nth(1)?.parse().ok()
}

/// This process and its ancestors (a launcher shell / ssh / gdb whose command line
/// contains ours must not count as a conflict).
pub fn self_and_ancestors() -> Vec<u32> {
    let mut out = vec![std::process::id()];
    let mut pid = std::process::id();
    while let Some(pp) = parent_of(pid) {
        if pp <= 1 || out.contains(&pp) {
            break;
        }
        out.push(pp);
        pid = pp;
    }
    out
}

/// Local processes whose command line contains one of `patterns` (excluding this
/// process, its ancestors and `preflight` invocations). Returns human-readable
/// descriptions.
pub fn find_processes(patterns: &[(&str, &str)]) -> Vec<String> {
    let skip = self_and_ancestors();
    let mut found = vec![];
    let Ok(dir) = std::fs::read_dir("/proc") else { return found };
    for e in dir.flatten() {
        let Ok(pid) = e.file_name().to_string_lossy().parse::<u32>() else { continue };
        if skip.contains(&pid) {
            continue;
        }
        let Ok(raw) = std::fs::read(e.path().join("cmdline")) else { continue };
        let cmd = String::from_utf8_lossy(&raw).replace('\0', " ");
        for (pat, what) in patterns {
            if cmd.contains(pat) && !cmd.contains("preflight") {
                found.push(format!("{what} (pid {pid}: {})", cmd.trim().chars().take(80).collect::<String>()));
            }
        }
    }
    found
}

/// [`find_processes`] with [`CONFLICTING_PROCESSES`].
pub fn conflicting_processes() -> Vec<String> {
    find_processes(CONFLICTING_PROCESSES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ancestors_are_not_conflicts() {
        let a = self_and_ancestors();
        assert_eq!(a[0], std::process::id());
        assert!(a.len() >= 2, "cargo test runs under a parent process: {a:?}");
        // our own test binary name never matches as a conflict with itself
        let me = std::fs::read_to_string("/proc/self/comm").unwrap();
        assert!(find_processes(&[(me.trim(), "self")]).iter().all(|f| !f.contains(&format!("pid {}:", std::process::id()))));
    }
}
