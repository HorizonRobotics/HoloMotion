//! Builds the C++ shim against the Unitree SDK2 (static `libunitree_sdk2.a`) and the
//! bundled CycloneDDS (`libddsc.so`, `libddscxx.so`).
//!
//! SDK location: `$UNITREE_SDK2_ROOT`, else `rust/third_party/unitree_sdk2`.
//! Two layouts are accepted:
//!   * source checkout: `include/`, `lib/<arch>/libunitree_sdk2.a`,
//!     `thirdparty/include/{,ddscxx}`, `thirdparty/lib/<arch>/libddsc*.so`;
//!   * installed prefix (`cmake --install`, e.g. /opt/unitree_robotics):
//!     `include/{,ddscxx}`, `lib/libunitree_sdk2.a`, `lib/libddsc*.so`.
//!
//! `<arch>` is taken from the *target* (`x86_64` or `aarch64`), so cross builds for
//! Jetson work as long as an aarch64 C++ toolchain is configured for `cc`.
//!
//! Runtime: the DDS shared libraries are found through an rpath added to this
//! crate's own test/bench/example binaries. Downstream binaries get the directory as
//! `DEP_UNITREE_SDK2_DDS_LIB_DIR` (for their own build.rs rpath) or must set
//! `LD_LIBRARY_PATH=<dir>`; the directory is printed as a build warning when
//! `HD_UNITREE_VERBOSE=1`.

use std::env;
use std::path::{Path, PathBuf};

fn first_existing(cands: &[PathBuf]) -> Option<PathBuf> {
    cands.iter().find(|p| p.exists()).cloned()
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = env::var_os("UNITREE_SDK2_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("../../third_party/unitree_sdk2"));
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let arch_dir = match arch.as_str() {
        "x86_64" => "x86_64",
        "aarch64" => "aarch64",
        other => panic!("hd-hal-unitree: unsupported target arch '{other}' (x86_64 | aarch64)"),
    };

    let sdk_lib = first_existing(&[root.join("lib").join(arch_dir), root.join("lib")])
        .filter(|d| d.join("libunitree_sdk2.a").exists())
        .unwrap_or_else(|| {
            panic!(
                "hd-hal-unitree: libunitree_sdk2.a for {arch_dir} not found under {} \
                 (set UNITREE_SDK2_ROOT)",
                root.display()
            )
        });
    let dds_lib = first_existing(&[
        root.join("thirdparty/lib").join(arch_dir),
        root.join("lib").join(arch_dir),
        root.join("lib"),
    ])
    .filter(|d| d.join("libddsc.so").exists() && d.join("libddscxx.so").exists())
    .unwrap_or_else(|| panic!("hd-hal-unitree: libddsc.so/libddscxx.so not found under {}", root.display()));
    let dds_inc = first_existing(&[root.join("thirdparty/include"), root.join("include")]).unwrap();
    let sdk_inc = root.join("include");
    for p in [&sdk_inc, &dds_inc] {
        assert!(p.exists(), "hd-hal-unitree: missing include dir {}", p.display());
    }

    cxx_build::bridge("src/ffi.rs")
        .file("src/shim.cc")
        .std("c++17")
        .include(&sdk_inc)
        .include(&dds_inc)
        .include(dds_inc.join("ddscxx"))
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-deprecated-declarations")
        .opt_level(2)
        .compile("hd_unitree_shim");

    // Order matters for static libs: shim (emitted by compile()) -> unitree_sdk2 -> dds.
    println!("cargo:rustc-link-search=native={}", sdk_lib.display());
    println!("cargo:rustc-link-lib=static=unitree_sdk2");
    println!("cargo:rustc-link-search=native={}", dds_lib.display());
    println!("cargo:rustc-link-lib=dylib=ddscxx");
    println!("cargo:rustc-link-lib=dylib=ddsc");
    println!("cargo:rustc-link-lib=dylib=pthread");
    // rpath for this crate's own tests/examples/benches.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dds_lib.display());
    // Exposed to dependents' build scripts as DEP_UNITREE_SDK2_DDS_LIB_DIR.
    println!("cargo:dds_lib_dir={}", dds_lib.display());
    println!("cargo:sdk_root={}", root.display());
    println!("cargo:rustc-env=HD_UNITREE_DDS_LIB_DIR={}", dds_lib.display());
    if env::var("HD_UNITREE_VERBOSE").is_ok() {
        println!("cargo:warning=hd-hal-unitree: DDS libs in {}", dds_lib.display());
    }

    for f in ["src/ffi.rs", "src/shim.cc", "src/shim.h"] {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=UNITREE_SDK2_ROOT");
    println!("cargo:rerun-if-changed={}", Path::new(&sdk_lib).join("libunitree_sdk2.a").display());
}
