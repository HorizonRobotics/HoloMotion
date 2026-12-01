#[cxx::bridge(namespace = "hd_trt")]
pub mod ffi {
    struct Binding {
        name: String,
        shape: Vec<i64>,
        dtype: String,
        input: bool,
    }
    unsafe extern "C++" {
        include!("hd-infer/src/trt_shim.h");
        type Engine;
        fn fingerprint() -> Result<String>;
        fn open_engine(
            model: &str,
            cache: &str,
            build: bool,
            fp16: bool,
        ) -> Result<UniquePtr<Engine>>;
        fn bindings(self: &Engine) -> Result<Vec<Binding>>;
        fn upload(self: Pin<&mut Engine>, index: usize, data: &[u8]) -> Result<()>;
        fn execute(self: Pin<&mut Engine>) -> Result<()>;
        fn download(self: Pin<&mut Engine>, index: usize, data: &mut [u8]) -> Result<()>;
    }
}
// One owned context, used through &mut self; the bridge selects CUDA device 0 on every call.
unsafe impl Send for ffi::Engine {}
