fn main() {
    println!("cargo:rerun-if-env-changed=HOLODEPLOY_JP5_HEADERS");
    if std::env::var_os("CARGO_FEATURE_NATIVE_TRT").is_none() {
        return;
    }
    let root = std::env::var("HOLODEPLOY_JP5_HEADERS").expect("native-trt needs HOLODEPLOY_JP5_HEADERS");
    cxx_build::bridge("src/trt_bridge.rs")
        .file("src/trt_shim.cc")
        .std("c++17")
        .include(".")
        .include(format!("{root}/usr/include/aarch64-linux-gnu"))
        .include(format!("{root}/usr/local/cuda/include"))
        .flag_if_supported("-Wno-deprecated-declarations")
        .compile("hd_trt");
    println!("cargo:rustc-link-lib=dl");
    for f in ["src/trt_bridge.rs", "src/trt_shim.cc", "src/trt_shim.h"] {
        println!("cargo:rerun-if-changed={f}");
    }
}
