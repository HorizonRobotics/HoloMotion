//! Thin ONNX Runtime wrapper with explicit provider selection and shape checks.
//!
//! Rust port of `python/holodeploy/inference/onnx_session.py` on top of the `ort`
//! crate (2.0.0-rc.13, `load-dynamic`).
//!
//! # Locating the ONNX Runtime shared library
//!
//! Nothing is linked at build time. The library is `dlopen`ed on first use from
//!
//! 1. `$ORT_DYLIB_PATH` if set (on Jetson Orin / Thor point this at the
//!    TensorRT-enabled `libonnxruntime.so` of the JetPack build), else
//! 2. the `onnxruntime` wheel of the repository virtualenv
//!    (`<repo>/.venv/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so*`,
//!    repo found via `hd_core::config::repo_root`), so Python and Rust run the very
//!    same kernels (bit-identical outputs in the parity tests), else
//! 3. [`DEFAULT_ORT_DYLIB`] (`libonnxruntime.so`), resolved by the system loader.
//!
//! The minimum supported ONNX Runtime is 1.17 (C API version 17).
//!
//! JetPack 5 can instead use the optional `native-trt` feature with
//! `HOLODEPLOY_TRT_BACKEND=native` and `providers=tensorrt`. This loads TensorRT
//! 8.5.2 directly, with no ORT initialization or fallback. See docs/controller/orin_jp5.md.
//!
//! # Providers
//!
//! `cpu`, `cuda` (CUDA -> CPU) and `tensorrt` (TensorRT -> CUDA -> CPU), exactly as
//! the Python aliases. Providers that the loaded runtime does not offer are skipped
//! (CPU is always the final fallback) unless [`InferOptions::require_gpu`] is set
//! and no GPU provider could be registered. TensorRT engines are cached in
//! `$HOLODEPLOY_TRT_CACHE` (default `~/.cache/holodeploy/trt`); engines are
//! device specific and must be built on the target (never copied between devices).

#[cfg(feature = "native-trt")]
mod trt_bridge;
#[cfg(feature = "native-trt")]
mod native_trt;

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use ort::ep::{self, ExecutionProvider};
use ort::logging::LogLevel;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{TensorElementType, TensorRef, ValueType};

/// Last-resort library name, resolved by the dynamic loader (`LD_LIBRARY_PATH`, ldconfig).
pub const DEFAULT_ORT_DYLIB: &str = "libonnxruntime.so";

/// `libonnxruntime.so*` of the repository venv's `onnxruntime` wheel, if present.
pub fn venv_ort_dylib() -> Option<PathBuf> {
    let lib = hd_core::config::repo_root().join(".venv/lib");
    let mut cands: Vec<PathBuf> = std::fs::read_dir(&lib)
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("python3"))
        .filter_map(|e| std::fs::read_dir(e.path().join("site-packages/onnxruntime/capi")).ok())
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("libonnxruntime.so")))
        .collect();
    cands.sort(); // "libonnxruntime.so" < "libonnxruntime.so.1.23.2": prefer the versioned file
    cands.pop()
}

/// Path of the ONNX Runtime shared library: `$ORT_DYLIB_PATH`, the repo venv wheel,
/// then [`DEFAULT_ORT_DYLIB`].
pub fn ort_dylib_path() -> PathBuf {
    match std::env::var_os("ORT_DYLIB_PATH") {
        Some(p) if !p.is_empty() => PathBuf::from(p),
        _ => venv_ort_dylib().unwrap_or_else(|| PathBuf::from(DEFAULT_ORT_DYLIB)),
    }
}

/// TensorRT engine cache directory (`$HOLODEPLOY_TRT_CACHE`, default `~/.cache/holodeploy/trt`).
pub fn trt_cache_dir() -> PathBuf {
    resolve_trt_cache(std::env::var_os("HOLODEPLOY_TRT_CACHE"), std::env::var_os("HOME"))
}

fn resolve_trt_cache(cache: Option<std::ffi::OsString>, home: Option<std::ffi::OsString>) -> PathBuf {
    if let Some(p) = cache.filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    let home = home.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache/holodeploy/trt")
}

/// Shared library implementing an execution provider, next to the ORT library.
fn provider_library(name: &str) -> Option<&'static str> {
    match name {
        "TensorrtExecutionProvider" => Some("libonnxruntime_providers_tensorrt.so"),
        "CUDAExecutionProvider" => Some("libonnxruntime_providers_cuda.so"),
        _ => None,
    }
}

/// Check that an execution provider's shared library (and all of its dependencies,
/// e.g. cuDNN) can really be loaded. ONNX Runtime otherwise logs the failure and
/// silently continues on the next provider.
pub fn provider_loadable(name: &str) -> std::result::Result<(), String> {
    if name == "TensorrtExecutionProvider"
        && std::env::var("HOLODEPLOY_TRT_BACKEND").as_deref() == Ok("native")
    {
        #[cfg(feature = "native-trt")]
        return trt_bridge::ffi::fingerprint().map(|_| ()).map_err(|e| e.to_string());
        #[cfg(not(feature = "native-trt"))]
        return Err("binary lacks feature native-trt".into());
    }
    let Some(lib) = provider_library(name) else { return Ok(()) };
    let ort = ort_dylib_path();
    let path = ort.parent().map(|d| d.join(lib)).unwrap_or_else(|| PathBuf::from(lib));
    if !path.is_file() {
        return Err(format!("{} not found (this onnxruntime build has no {name})", path.display()));
    }
    // Never dlopen ORT provider libraries ourselves: their static initialisers need
    // symbols that only ONNX Runtime provides (`Provider_GetHost`), and loading them
    // out of order either aborts the process or crashes a later TensorRT session.
    // `ldd` (dynamic-loader trace mode) resolves the dependency closure without
    // running any code from the library -- exactly the failure we are after
    // (e.g. `libcudnn.so.9 => not found`).
    let out = match std::process::Command::new("ldd").arg(&path).output() {
        Ok(o) => o,
        Err(e) => {
            log::warn!("cannot run ldd to verify {}: {e}", path.display());
            return Ok(());
        }
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let missing: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("not found"))
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    if !missing.is_empty() {
        return Err(format!("{} cannot be loaded, missing: {}", path.display(), missing.join(", ")));
    }
    Ok(())
}

static RUNTIME: OnceLock<std::result::Result<PathBuf, String>> = OnceLock::new();

/// Load the ONNX Runtime library and create the global environment (idempotent).
///
/// Returns the path of the loaded library. Called implicitly by [`OnnxModel::load`].
pub fn init_runtime() -> Result<&'static Path> {
    let r = RUNTIME.get_or_init(|| {
        let path = ort_dylib_path();
        // a bare file name (no directory) is resolved by the dynamic loader
        let bare = path.parent().map_or(true, |d| d.as_os_str().is_empty());
        if !bare && !path.is_file() {
            return Err(format!(
                "ONNX Runtime library not found at {} (set ORT_DYLIB_PATH)",
                path.display()
            ));
        }
        let builder = ort::init_from(&path).map_err(|e| format!("loading {}: {e}", path.display()))?;
        builder.with_name("holodeploy").commit();
        Ok(path)
    });
    match r {
        Ok(p) => Ok(p.as_path()),
        Err(e) => Err(anyhow!("{e}")),
    }
}

/// `true` if the ONNX Runtime library can be loaded (used by tests to skip gracefully).
pub fn runtime_available() -> bool {
    init_runtime().is_ok()
}

// ---------------------------------------------------------------------- options
/// Execution provider alias (same strings as the Python configs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Providers {
    /// `CPUExecutionProvider`
    #[default]
    Cpu,
    /// `CUDAExecutionProvider`, then CPU
    Cuda,
    /// `TensorrtExecutionProvider`, then CUDA, then CPU
    TensorRt,
}

impl Providers {
    /// Parse `cpu` / `cuda` / `tensorrt` (case-insensitive, surrounding blanks ignored).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "tensorrt" | "trt" => Ok(Self::TensorRt),
            other => bail!("unknown provider alias '{other}' (expected cpu | cuda | tensorrt)"),
        }
    }

    /// Config spelling of the alias.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::TensorRt => "tensorrt",
        }
    }

    /// ONNX Runtime provider names in priority order.
    pub fn ort_names(self) -> &'static [&'static str] {
        match self {
            Self::Cpu => &["CPUExecutionProvider"],
            Self::Cuda => &["CUDAExecutionProvider", "CPUExecutionProvider"],
            Self::TensorRt => {
                &["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            }
        }
    }
}

impl FromStr for Providers {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

impl fmt::Display for Providers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Session options (Python `OnnxModel(...)` keyword arguments).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferOptions {
    pub providers: Providers,
    /// intra-op threads (clamped to >= 1); inter-op threads are always 1
    pub intra_threads: usize,
    /// TensorRT fp16 engines
    pub fp16: bool,
    /// pinned sha256 of the model file (checked before loading)
    pub expected_sha256: Option<String>,
    /// fail unless a CUDA / TensorRT provider is active
    pub require_gpu: bool,
    /// When `providers` is `cuda`/`tensorrt` and that provider cannot actually be
    /// loaded (e.g. `libcudnn.so.9` missing), fall back to the next provider / CPU
    /// instead of failing. Default **false**: a GPU request that silently runs on the
    /// CPU is a real-time hazard (SONIC planner: 7.5 ms TensorRT vs 204 ms Thor CPU).
    pub allow_cpu_fallback: bool,
}

impl Default for InferOptions {
    fn default() -> Self {
        Self {
            providers: Providers::Cpu,
            intra_threads: 1,
            fp16: false,
            expected_sha256: None,
            require_gpu: false,
            allow_cpu_fallback: false,
        }
    }
}

impl InferOptions {
    pub fn with_providers(mut self, p: Providers) -> Self {
        self.providers = p;
        self
    }
    pub fn with_threads(mut self, n: usize) -> Self {
        self.intra_threads = n;
        self
    }
    pub fn with_sha256(mut self, sha: Option<String>) -> Self {
        self.expected_sha256 = sha.filter(|s| !s.is_empty());
        self
    }
}

// ---------------------------------------------------------------------- tensors
/// Static description of a model input / output. `-1` marks a dynamic dimension.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<i64>,
    /// `float32`, `int64`, `int32`, ... (`other` for non-tensor values)
    pub dtype: String,
}

impl TensorSpec {
    /// Last dimension (Python `input_dim()` / `output_dim()`); 0 for scalars / dynamic.
    pub fn last_dim(&self) -> usize {
        self.shape.last().copied().filter(|d| *d > 0).unwrap_or(0) as usize
    }
}

/// Borrowed input tensor (row-major data + shape).
#[derive(Clone, Copy, Debug)]
pub enum TensorIn<'a> {
    F32 { shape: &'a [usize], data: &'a [f32] },
    I64 { shape: &'a [usize], data: &'a [i64] },
    I32 { shape: &'a [usize], data: &'a [i32] },
}

impl<'a> TensorIn<'a> {
    pub fn f32(shape: &'a [usize], data: &'a [f32]) -> Self {
        Self::F32 { shape, data }
    }
    pub fn i64(shape: &'a [usize], data: &'a [i64]) -> Self {
        Self::I64 { shape, data }
    }
    pub fn i32(shape: &'a [usize], data: &'a [i32]) -> Self {
        Self::I32 { shape, data }
    }
    pub fn shape(&self) -> &'a [usize] {
        match self {
            Self::F32 { shape, .. } | Self::I64 { shape, .. } | Self::I32 { shape, .. } => shape,
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len(),
            Self::I64 { data, .. } => data.len(),
            Self::I32 { data, .. } => data.len(),
        }
    }
}

/// Owned output tensor.
#[derive(Clone, Debug, PartialEq)]
pub enum TensorOut {
    F32 { shape: Vec<usize>, data: Vec<f32> },
    I64 { shape: Vec<usize>, data: Vec<i64> },
    I32 { shape: Vec<usize>, data: Vec<i32> },
}

impl TensorOut {
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32 { shape, .. } | Self::I64 { shape, .. } | Self::I32 { shape, .. } => shape,
        }
    }
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32 { data, .. } => Some(data),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<&[i64]> {
        match self {
            Self::I64 { data, .. } => Some(data),
            _ => None,
        }
    }
    pub fn as_i32(&self) -> Option<&[i32]> {
        match self {
            Self::I32 { data, .. } => Some(data),
            _ => None,
        }
    }
    /// Any integer tensor widened to i64 (float tensors are rejected).
    pub fn to_i64_vec(&self) -> Option<Vec<i64>> {
        match self {
            Self::I64 { data, .. } => Some(data.clone()),
            Self::I32 { data, .. } => Some(data.iter().map(|&x| x as i64).collect()),
            Self::F32 { .. } => None,
        }
    }
}

fn dtype_name(t: TensorElementType) -> &'static str {
    match t {
        TensorElementType::Float32 => "float32",
        TensorElementType::Float64 => "float64",
        TensorElementType::Float16 => "float16",
        TensorElementType::Bfloat16 => "bfloat16",
        TensorElementType::Int64 => "int64",
        TensorElementType::Int32 => "int32",
        TensorElementType::Int16 => "int16",
        TensorElementType::Int8 => "int8",
        TensorElementType::Uint8 => "uint8",
        TensorElementType::Bool => "bool",
        TensorElementType::String => "string",
        _ => "other",
    }
}

fn spec_of(name: &str, t: &ValueType) -> TensorSpec {
    match t {
        ValueType::Tensor { ty, shape, .. } => {
            TensorSpec { name: name.to_string(), shape: shape.to_vec(), dtype: dtype_name(*ty).into() }
        }
        _ => TensorSpec { name: name.to_string(), shape: vec![], dtype: "other".into() },
    }
}

fn ort_err<E: fmt::Display>(what: &str) -> impl FnOnce(E) -> anyhow::Error + '_ {
    move |e| anyhow!("{what}: {e}")
}

// ---------------------------------------------------------------------- model
/// One ONNX Runtime session plus its I/O description.
pub struct OnnxModel {
    path: PathBuf,
    session: Option<Session>,
    #[cfg(feature = "native-trt")]
    native: Option<native_trt::Native>,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    input_dims: Vec<Vec<i64>>,
    output_dims: Vec<Vec<i64>>,
    metadata: BTreeMap<String, String>,
    providers: Vec<String>,
    run1_shape: [usize; 2],
}

impl fmt::Debug for OnnxModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OnnxModel")
            .field("path", &self.path)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("providers", &self.providers)
            .finish()
    }
}

impl OnnxModel {
    /// Load `path` (sha256-verified if `opts.expected_sha256` is set).
    pub fn load(path: impl AsRef<Path>, opts: &InferOptions) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if !path.is_file() {
            bail!("ONNX model not found: {}", path.display());
        }
        if let Some(expected) = opts.expected_sha256.as_deref().filter(|s| !s.is_empty()) {
            let actual = hd_core::sha256_file(&path)
                .with_context(|| format!("hashing {}", path.display()))?;
            if actual != expected {
                bail!("{}: sha256 mismatch (expected {expected}, got {actual})", path.display());
            }
        }
        if opts.providers == Providers::TensorRt
            && std::env::var("HOLODEPLOY_TRT_BACKEND").as_deref() == Ok("native")
        {
            #[cfg(not(feature = "native-trt"))]
            bail!("native TensorRT requested but binary lacks feature native-trt");
            #[cfg(feature = "native-trt")]
            {
                let native = native_trt::Native::load(&path, opts)?;
                let inputs = native.inputs.clone();
                let outputs = native.outputs.clone();
                let d = inputs.first().map(TensorSpec::last_dim).unwrap_or(0);
                return Ok(Self {
                    path, session: None,
                    metadata: native.metadata.clone(),
                    input_dims: inputs.iter().map(|s| s.shape.clone()).collect(),
                    output_dims: outputs.iter().map(|s| s.shape.clone()).collect(),
                    inputs, outputs, providers: vec!["NativeTensorRTExecutionProvider".into()],
                    run1_shape: [1, d], native: Some(native),
                });
            }
        }
        init_runtime()?;

        let mut builder = Session::builder()
            .map_err(ort_err("creating session builder"))?
            .with_log_level(LogLevel::Error)
            .map_err(ort_err("log level"))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(ort_err("optimization level"))?
            .with_parallel_execution(false)
            .map_err(ort_err("execution mode"))?
            .with_intra_threads(opts.intra_threads.max(1))
            .map_err(ort_err("intra threads"))?
            .with_inter_threads(1)
            .map_err(ort_err("inter threads"))?;

        // Register the GPU providers one by one so a failing one does not take the
        // others down (Python semantics: unavailable providers are skipped).
        let mut active: Vec<String> = Vec::new();
        let requested = opts.providers.ort_names()[0];
        if requested != "CPUExecutionProvider" {
            if let Err(why) = provider_loadable(requested) {
                let msg = format!(
                    "{}: {requested} requested but cannot be loaded: {why}",
                    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
                );
                if !opts.allow_cpu_fallback {
                    bail!("{msg}. Install the missing library (or add it to LD_LIBRARY_PATH), \
                           or set allow_cpu_fallback: true to run on the next provider");
                }
                log::warn!("{msg}; falling back (allow_cpu_fallback)");
                eprintln!("[hd-infer] WARNING {msg}; falling back (allow_cpu_fallback)");
            }
        }
        for name in opts.providers.ort_names() {
            let dispatch = match *name {
                "TensorrtExecutionProvider" => {
                    let trt = ep::TensorRT::default();
                    if !trt.is_available().unwrap_or(false) || provider_loadable(name).is_err() {
                        continue;
                    }
                    let cache = trt_cache_dir();
                    std::fs::create_dir_all(&cache)
                        .with_context(|| format!("creating TensorRT cache {}", cache.display()))?;
                    trt.with_engine_cache(true)
                        .with_engine_cache_path(cache.display())
                        .with_fp16(opts.fp16)
                        .build()
                }
                "CUDAExecutionProvider" => {
                    // Policy exports are FP32; avoid an implicit TF32 precision change.
                    let cuda = ep::CUDA::default().with_tf32(false);
                    if !cuda.is_available().unwrap_or(false) || provider_loadable(name).is_err() {
                        continue;
                    }
                    cuda.build()
                }
                _ => continue, // CPU is always appended by ONNX Runtime
            };
            builder = match builder.with_execution_providers([dispatch.error_on_failure()]) {
                Ok(b) => {
                    active.push((*name).to_string());
                    b
                }
                Err(e) => {
                    log::warn!("{}: could not register {name}: {e}", path.display());
                    e.recover()
                }
            };
        }
        active.push("CPUExecutionProvider".into());
        // The library check above passed but the runtime still did not register a GPU
        // provider (EP not compiled into this build, registration error): that is a
        // CPU fallback too.
        if requested != "CPUExecutionProvider" && active.len() == 1 && !opts.allow_cpu_fallback {
            bail!(
                "{}: {requested} requested but could not be registered (runtime {}); \
                 set allow_cpu_fallback: true to run on the CPU",
                path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                ort_dylib_path().display()
            );
        }
        if opts.require_gpu && active.len() == 1 {
            bail!(
                "{}: GPU provider required, active={active:?} (runtime {})",
                path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                ort_dylib_path().display()
            );
        }

        let session = builder
            .commit_from_file(&path)
            .map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        let inputs: Vec<TensorSpec> =
            session.inputs().iter().map(|o| spec_of(o.name(), o.dtype())).collect();
        let outputs: Vec<TensorSpec> =
            session.outputs().iter().map(|o| spec_of(o.name(), o.dtype())).collect();
        let mut metadata = BTreeMap::new();
        if let Ok(meta) = session.metadata() {
            for key in meta.custom_keys().unwrap_or_default() {
                if let Some(v) = meta.custom(&key) {
                    metadata.insert(key, v);
                }
            }
        }
        let d = inputs.first().map(|s| s.last_dim()).unwrap_or(0);
        Ok(Self {
            path,
            session: Some(session),
            #[cfg(feature = "native-trt")]
            native: None,
            input_dims: inputs.iter().map(|s| s.shape.clone()).collect(),
            output_dims: outputs.iter().map(|s| s.shape.clone()).collect(),
            inputs,
            outputs,
            metadata,
            providers: active,
            run1_shape: [1, d],
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Full input shapes in model order (`-1` = dynamic).
    pub fn input_dims(&self) -> &[Vec<i64>] {
        &self.input_dims
    }

    /// Full output shapes in model order (`-1` = dynamic).
    pub fn output_dims(&self) -> &[Vec<i64>] {
        &self.output_dims
    }

    /// Last dimension of input `index` (Python `input_dim(index)`).
    pub fn input_dim(&self, index: usize) -> usize {
        self.inputs.get(index).map(TensorSpec::last_dim).unwrap_or(0)
    }

    /// Last dimension of output `index` (Python `output_dim(index)`).
    pub fn output_dim(&self, index: usize) -> usize {
        self.outputs.get(index).map(TensorSpec::last_dim).unwrap_or(0)
    }

    pub fn input_names(&self) -> Vec<&str> {
        self.inputs.iter().map(|s| s.name.as_str()).collect()
    }

    pub fn output_names(&self) -> Vec<&str> {
        self.outputs.iter().map(|s| s.name.as_str()).collect()
    }

    pub fn inputs(&self) -> &[TensorSpec] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[TensorSpec] {
        &self.outputs
    }

    /// Custom metadata properties (`metadata_props` of the ONNX file).
    pub fn metadata(&self) -> BTreeMap<String, String> {
        self.metadata.clone()
    }

    /// Providers requested and registered successfully (CPU always last).
    pub fn providers(&self) -> &[String] {
        &self.providers
    }

    /// Single float input `[1, D]` -> first output flattened (Python `run1`).
    pub fn run1(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let mut out = vec![0.0; self.output_len(0)];
        let n = self.run1_into(x, &mut out)?;
        out.truncate(n);
        Ok(out)
    }

    /// Allocation-free variant of [`run1`](Self::run1): writes the first output into
    /// `out` and returns the number of values written.
    pub fn run1_into(&mut self, x: &[f32], out: &mut [f32]) -> Result<usize> {
        let shape = [1usize, x.len()];
        if self.run1_shape[1] != 0 && self.run1_shape[1] != x.len() {
            bail!(
                "{}: input '{}' expects {} values, got {}",
                self.path.display(),
                self.inputs[0].name,
                self.run1_shape[1],
                x.len()
            );
        }
        #[cfg(feature = "native-trt")]
        if let Some(native) = &mut self.native {
            let n = native.outputs[0].shape.iter().product::<i64>() as usize;
            if out.len() < n { bail!("output buffer too small"); }
            native.run_into(&[TensorIn::f32(&shape, x)], &mut [(0, &mut out[..n])])?;
            return Ok(n);
        }
        let t = TensorRef::from_array_view((shape, x)).map_err(ort_err("input tensor"))?;
        let outputs = self.session.as_mut().expect("ORT session").run([SessionInputValue::from(t)]).map_err(ort_err("run"))?;
        let (_, y) = outputs[0].try_extract_tensor::<f32>().map_err(ort_err("output 0"))?;
        if y.len() > out.len() {
            bail!("output buffer too small ({} < {})", out.len(), y.len());
        }
        out[..y.len()].copy_from_slice(y);
        Ok(y.len())
    }

    /// Number of elements of output `index` if its shape is static (0 otherwise).
    pub fn output_len(&self, index: usize) -> usize {
        self.outputs
            .get(index)
            .map(|s| if s.shape.iter().all(|d| *d > 0) { s.shape.iter().product::<i64>() as usize } else { 0 })
            .unwrap_or(0)
    }

    /// Allocation-free multi-input run for recurrent models (e.g. HoloMotion's KV cache).
    ///
    /// `inputs` are given in **model input order** (checked: `N` must equal the number
    /// of model inputs, and every tensor's element count must match its shape). The
    /// float outputs listed in `outputs` as `(output index, destination)` are copied
    /// into the caller's buffers (lengths must match exactly); other outputs are
    /// ignored. Apart from ONNX Runtime's own output tensors nothing is allocated.
    pub fn run_into<const N: usize>(
        &mut self,
        inputs: [TensorIn<'_>; N],
        outputs: &mut [(usize, &mut [f32])],
    ) -> Result<()> {
        if N != self.inputs.len() {
            bail!("{}: model has {} inputs, got {N}", self.path.display(), self.inputs.len());
        }
        for (i, t) in inputs.iter().enumerate() {
            let n: usize = t.shape().iter().product();
            if n != t.len() {
                bail!("input {i}: shape {:?} does not match {} values", t.shape(), t.len());
            }
        }
        #[cfg(feature = "native-trt")]
        if let Some(native) = &mut self.native {
            return native.run_into(&inputs, outputs);
        }
        let conv = inputs.map(|t| -> Result<SessionInputValue<'_>> {
            Ok(match t {
                TensorIn::F32 { shape, data } => {
                    TensorRef::from_array_view((shape, data)).map_err(ort_err("input"))?.into()
                }
                TensorIn::I64 { shape, data } => {
                    TensorRef::from_array_view((shape, data)).map_err(ort_err("input"))?.into()
                }
                TensorIn::I32 { shape, data } => {
                    TensorRef::from_array_view((shape, data)).map_err(ort_err("input"))?.into()
                }
            })
        });
        for r in &conv {
            if let Err(e) = r {
                bail!("{}: {e}", self.path.display());
            }
        }
        let vals = conv.map(|r| r.expect("checked above"));
        let res = self.session.as_mut().expect("ORT session").run(vals).map_err(ort_err("run"))?;
        for (idx, dst) in outputs.iter_mut() {
            if *idx >= res.len() {
                bail!("output index {idx} out of range ({} outputs)", res.len());
            }
            let (_, y) = res[*idx].try_extract_tensor::<f32>().map_err(ort_err("output"))?;
            if y.len() != dst.len() {
                bail!("output {idx}: {} values, buffer holds {}", y.len(), dst.len());
            }
            dst.copy_from_slice(y);
        }
        Ok(())
    }

    /// General run: named inputs (f32 / i64 / i32) -> all outputs in model order.
    pub fn run(&mut self, inputs: &[(&str, TensorIn)]) -> Result<Vec<TensorOut>> {
        #[cfg(feature = "native-trt")]
        if let Some(native) = &mut self.native {
            return native.run(inputs);
        }
        let mut feeds: Vec<(&str, SessionInputValue)> = Vec::with_capacity(inputs.len());
        for (name, t) in inputs {
            let n: usize = t.shape().iter().product();
            if n != t.len() {
                bail!("input '{name}': shape {:?} does not match {} values", t.shape(), t.len());
            }
            let v: SessionInputValue = match *t {
                TensorIn::F32 { shape, data } => TensorRef::from_array_view((shape, data))
                    .map_err(ort_err(name))?
                    .into(),
                TensorIn::I64 { shape, data } => TensorRef::from_array_view((shape, data))
                    .map_err(ort_err(name))?
                    .into(),
                TensorIn::I32 { shape, data } => TensorRef::from_array_view((shape, data))
                    .map_err(ort_err(name))?
                    .into(),
            };
            feeds.push((name, v));
        }
        let outputs = self.session.as_mut().expect("ORT session").run(feeds).map_err(ort_err("run"))?;
        let mut res = Vec::with_capacity(outputs.len());
        for (i, (name, v)) in outputs.iter().enumerate() {
            let ty = v.dtype().tensor_type();
            let out = match ty {
                Some(TensorElementType::Float32) => {
                    let (s, d) = v.try_extract_tensor::<f32>().map_err(ort_err(name))?;
                    TensorOut::F32 { shape: s.iter().map(|&x| x as usize).collect(), data: d.to_vec() }
                }
                Some(TensorElementType::Int64) => {
                    let (s, d) = v.try_extract_tensor::<i64>().map_err(ort_err(name))?;
                    TensorOut::I64 { shape: s.iter().map(|&x| x as usize).collect(), data: d.to_vec() }
                }
                Some(TensorElementType::Int32) => {
                    let (s, d) = v.try_extract_tensor::<i32>().map_err(ort_err(name))?;
                    TensorOut::I32 { shape: s.iter().map(|&x| x as usize).collect(), data: d.to_vec() }
                }
                other => bail!("output {i} '{name}': unsupported dtype {other:?}"),
            };
            res.push(out);
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_aliases() {
        assert_eq!(Providers::parse("cpu").unwrap(), Providers::Cpu);
        assert_eq!("CUDA".parse::<Providers>().unwrap(), Providers::Cuda);
        assert_eq!(Providers::parse(" tensorrt ").unwrap(), Providers::TensorRt);
        assert!(Providers::parse("rocm").is_err());
        assert_eq!(Providers::TensorRt.ort_names().len(), 3);
        assert_eq!(Providers::Cuda.to_string(), "cuda");
    }

    #[test]
    fn missing_model_is_an_error() {
        let e = OnnxModel::load("/nonexistent/model.onnx", &InferOptions::default()).unwrap_err();
        assert!(e.to_string().contains("not found"));
    }

    #[test]
    fn trt_cache_env() {
        let custom = std::env::temp_dir().join("trt-cache-test");
        assert_eq!(resolve_trt_cache(Some(custom.clone().into_os_string()), None), custom);
        let default = resolve_trt_cache(Some("".into()), Some("user".into()));
        assert_eq!(default, PathBuf::from("user/.cache/holodeploy/trt"));
        assert_eq!(resolve_trt_cache(None, None), PathBuf::from("./.cache/holodeploy/trt"));
    }
}
