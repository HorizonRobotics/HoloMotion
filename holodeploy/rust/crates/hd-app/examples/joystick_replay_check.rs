//! Compatibility entrypoint for the offline `holodeploy-rs walk-check` command.
fn main() -> anyhow::Result<()> {
    let profile = std::env::args()
        .nth(1)
        .expect("profile YAML argument required");
    hd_app::walk_check::run(&hd_app::load_profile(&profile, &[])?)
}
