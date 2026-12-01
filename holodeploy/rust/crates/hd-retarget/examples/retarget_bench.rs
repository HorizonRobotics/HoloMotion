//! Per-call latency of `Retargeter::retarget` on the golden `stand_wave_squat` input.
//!
//!     cargo run --release -p hd-retarget --example retarget_bench [-- REPEATS]
//!
//! `HD_RETARGET_GOLDEN=<path>` reads the golden file from elsewhere (e.g. on a robot).

use std::time::Instant;

use base64::Engine as _;

use hd_retarget::{BodyPoses, RetargetConfig, Retargeter};

fn main() {
    let repeats: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse().expect("REPEATS"))
        .unwrap_or(50);
    let path = std::env::var("HD_RETARGET_GOLDEN").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/golden/data/holoretarget_v141.json"
        )
        .into()
    });
    let golden: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let frames: Vec<BodyPoses> = golden["scenarios"][0]["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| {
            let b = base64::engine::general_purpose::STANDARD
                .decode(f["body"].as_str().unwrap())
                .unwrap();
            let v: Vec<f32> = b
                .chunks(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut body = [[0f32; 7]; 24];
            for (j, row) in body.iter_mut().enumerate() {
                row.copy_from_slice(&v[j * 7..j * 7 + 7]);
            }
            body
        })
        .collect();
    let mut r = Retargeter::new(&RetargetConfig::default()).unwrap();
    let mut us = Vec::with_capacity(frames.len() * repeats);
    let mut sink = 0f32;
    for _ in 0..repeats {
        r.reset();
        for f in &frames {
            let t = Instant::now();
            let q = r.retarget(f);
            us.push(t.elapsed().as_secs_f64() * 1e6);
            sink += q[10];
        }
    }
    us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |x: f64| us[((us.len() - 1) as f64 * x).round() as usize];
    println!(
        "retarget: {} calls, p50 {:.1} us, p99 {:.1} us, max {:.1} us (checksum {sink:.3})",
        us.len(),
        p(0.5),
        p(0.99),
        us[us.len() - 1]
    );
}
