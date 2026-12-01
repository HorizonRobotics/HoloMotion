//! Smoke tests against the repository SONIC weights (skipped when absent).

use std::path::PathBuf;

use hd_infer::{InferOptions, OnnxModel, TensorIn, TensorOut};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn model(rel: &str) -> Option<PathBuf> {
    let p = repo().join(rel);
    if !p.is_file() {
        eprintln!("skipping: {} missing", p.display());
        return None;
    }
    if !hd_infer::runtime_available() {
        eprintln!("skipping: ONNX Runtime not loadable ({})", hd_infer::ort_dylib_path().display());
        return None;
    }
    Some(p)
}

#[test]
fn encoder_run1_and_metadata() {
    let Some(p) = model("models/sonic_v1_1/model_encoder.onnx") else { return };
    let mut m = OnnxModel::load(&p, &InferOptions::default().with_threads(2)).unwrap();
    assert_eq!(m.input_names(), vec!["obs_dict"]);
    assert_eq!(m.input_dims()[0], vec![1, 1751]);
    assert_eq!(m.output_dims()[0], vec![1, 64]);
    assert_eq!(m.input_dim(0), 1751);
    assert!(m.metadata().is_empty());
    let y = m.run1(&vec![0.0; 1751]).unwrap();
    assert_eq!(y.len(), 64);
    assert!(y.iter().all(|v| v.is_finite()));
    assert!(m.run1(&[0.0; 3]).is_err());
    let bad = InferOptions::default().with_sha256(Some("00".into()));
    assert!(OnnxModel::load(&p, &bad).unwrap_err().to_string().contains("sha256 mismatch"));
}

#[test]
fn planner_general_run() {
    let Some(p) = model("models/sonic_planner_v2/planner_sonic.onnx") else { return };
    let mut m = OnnxModel::load(&p, &InferOptions::default().with_threads(2)).unwrap();
    let mut ctx = vec![0.0f32; 4 * 36];
    for r in 0..4 {
        ctx[r * 36 + 2] = 0.78874;
        ctx[r * 36 + 3] = 1.0;
    }
    let mut tokens = [0i64; 11];
    tokens[3..6].fill(1);
    let out = m
        .run(&[
            ("context_mujoco_qpos", TensorIn::f32(&[1, 4, 36], &ctx)),
            ("target_vel", TensorIn::f32(&[1], &[-1.0])),
            ("mode", TensorIn::i64(&[1], &[0])),
            ("movement_direction", TensorIn::f32(&[1, 3], &[0.0; 3])),
            ("facing_direction", TensorIn::f32(&[1, 3], &[1.0, 0.0, 0.0])),
            ("random_seed", TensorIn::i64(&[1], &[1234])),
            ("height", TensorIn::f32(&[1], &[-1.0])),
            ("has_specific_target", TensorIn::i64(&[1, 1], &[0])),
            ("specific_target_positions", TensorIn::f32(&[1, 4, 3], &[0.0; 12])),
            ("specific_target_headings", TensorIn::f32(&[1, 4], &[0.0; 4])),
            ("allowed_pred_num_tokens", TensorIn::i64(&[1, 11], &tokens)),
        ])
        .unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].shape(), &[1, 64, 36]);
    assert!(matches!(out[1], TensorOut::I32 { .. }));
    let n = out[1].to_i64_vec().unwrap()[0];
    assert!((2..=64).contains(&n), "num_pred_frames {n}");
}

/// A GPU request whose provider library cannot be loaded must fail loudly unless
/// `allow_cpu_fallback` is set (ONNX Runtime alone would silently run on the CPU).
#[test]
fn gpu_request_without_loadable_provider_fails_unless_fallback_allowed() {
    let Some(p) = model("models/sonic_v1_1/model_encoder.onnx") else { return };
    let trt_ok = hd_infer::provider_loadable("TensorrtExecutionProvider").is_ok();
    let opts = InferOptions { providers: hd_infer::Providers::TensorRt, ..Default::default() };
    let strict = OnnxModel::load(&p, &opts);
    if trt_ok {
        assert!(strict.is_ok(), "TensorRT is loadable here, load must succeed");
        return;
    }
    let err = format!("{:#}", strict.expect_err("must refuse silent CPU fallback"));
    assert!(err.contains("TensorrtExecutionProvider requested but cannot be loaded"), "{err}");
    let lenient = OnnxModel::load(&p, &InferOptions { allow_cpu_fallback: true, ..opts });
    assert!(lenient.is_ok(), "allow_cpu_fallback must permit running on the next provider");
}
