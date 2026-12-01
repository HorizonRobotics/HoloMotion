//! Embed an rpath to the CycloneDDS shared libraries the Unitree HAL was linked
//! against, so `holodeploy-rs` and the hd-app tests run without `LD_LIBRARY_PATH`.
//! The directory is published by hd-hal-unitree's build script (`links = "unitree_sdk2"`).

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_UNITREE_SDK2_DDS_LIB_DIR");
    if std::env::var_os("CARGO_FEATURE_UNITREE").is_none() {
        return;
    }
    if let Ok(dir) = std::env::var("DEP_UNITREE_SDK2_DDS_LIB_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
