//! holodeploy core crate.
//!
//! Transport-independent control contracts and primitives: data types
//! ([`types`]), rotation math ([`math`]), profile/config composition ([`config`]),
//! robot descriptions ([`robot`]) and the plugin traits ([`traits`]). Wire codecs
//! live in hd-protocol; model-specific windows live in hd-adapters.

pub mod assets;
pub use assets::*;
pub mod brain;
pub use brain::*;
pub mod trajectory;
pub use trajectory::*;
pub mod routing;
pub use routing::*;
pub mod observation;
pub use observation::*;
pub mod actions;
pub use actions::*;
pub mod config;
pub mod math;
pub mod heft_reference;
pub mod robot;
pub mod stream_export;
pub mod traits;
pub mod types;

pub use robot::RobotSpec;
pub use stream_export::{TickExport, TickExporter};
pub use traits::*;
pub use types::*;

/// sha256 hex digest of a file.
pub fn sha256_file(path: &std::path::Path) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

#[cfg(test)]
mod sha_tests {
    use super::sha256_file;

    #[test]
    fn sha256_file_matches_vectors_across_read_and_padding_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hash-input");
        // Known SHA-256 vectors; include more than the 1 MiB read buffer.
        let cases: &[(usize, &str)] = &[
            (0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (3, "9834876dcfb05cb167a5c24953eba58c4ac89b1adf57f28f2f9d09af107ee8f0"),
            (55, "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"),
            (56, "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"),
            (64, "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"),
            (1000000, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"),
            (1048633, "7dc6016b7c616209ab30db1b665cb0b1f93742eddac31910bce6338a7184740b"),
        ];
        for &(size, expected) in cases {
            std::fs::write(&path, vec![b'a'; size]).unwrap();
            assert_eq!(sha256_file(&path).unwrap(), expected, "size={size}");
        }
        std::fs::write(&path, b"different bytes").unwrap();
        assert_ne!(sha256_file(&path).unwrap(), cases.last().unwrap().1);
        assert!(sha256_file(&dir.path().join("missing")).is_err());
    }
}
