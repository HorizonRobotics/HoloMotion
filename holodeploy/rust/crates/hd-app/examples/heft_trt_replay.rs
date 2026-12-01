//! Non-actuating HEFT TensorRT replay against CPU FP32 golden fixtures.
//! Args: model.onnx expected_sha256 fixture.npz [absolute_tolerance].
//! Fixtures contain proprio[N,65], reference[N,177], previous_action[N,29],
//! actions[N,29], observation[N,383], resets[N], final_memory[model shape].
//! Recurrent memory comes from TensorRT throughout each segment.

use anyhow::{bail, ensure, Context, Result};
use hd_infer::{InferOptions, OnnxModel, Providers, TensorIn};
use std::path::Path;

fn max_error(actual: &[f32], expected: &[f32]) -> Result<f32> {
    ensure!(actual.len() == expected.len(), "comparison shape mismatch");
    ensure!(
        actual.iter().chain(expected).all(|v| v.is_finite()),
        "nonfinite comparison value"
    );
    Ok(actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() >= 4, "expected model, SHA-256, fixture, [atol]");
    let tolerance: f32 = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(1e-4);
    ensure!(
        tolerance.is_finite() && tolerance > 0.0,
        "invalid tolerance"
    );
    let options = InferOptions {
        providers: Providers::TensorRt,
        expected_sha256: Some(args[2].clone()),
        allow_cpu_fallback: false,
        fp16: false,
        ..Default::default()
    };
    let mut model = OnnxModel::load(&args[1], &options)?;
    ensure!(
        model.inputs().len() == 5 && model.outputs().len() == 3,
        "HEFT I/O required"
    );
    ensure!(
        model.providers() == ["NativeTensorRTExecutionProvider"],
        "native TensorRT required"
    );
    let arrays = hd_io::npz::read_npz(Path::new(&args[3]))?;
    let read = |key: &str, width: usize| -> Result<Vec<f32>> {
        let a = arrays.get(key).with_context(|| format!("missing {key}"))?;
        ensure!(
            a.shape.len() == 2 && a.shape[1] == width,
            "invalid {key} shape"
        );
        Ok(a.to_f64_vec().into_iter().map(|v| v as f32).collect())
    };
    let proprio = read("proprio", 65)?;
    let count = proprio.len() / 65;
    ensure!(count > 0, "empty replay");
    let reference = read("reference", 177)?;
    let previous = read("previous_action", 29)?;
    let actions = read("actions", 29)?;
    let observations = read("observation", 383)?;
    ensure!(
        reference.len() == count * 177
            && previous.len() == count * 29
            && actions.len() == count * 29
            && observations.len() == count * 383,
        "fixture lengths differ"
    );
    let resets = arrays.get("resets").context("missing resets")?.to_f64_vec();
    ensure!(
        resets.len() == count && resets[0] == 1.0,
        "reset at first frame required"
    );
    let memory_shape: Vec<usize> = model.inputs()[3]
        .shape
        .iter()
        .map(|&d| usize::try_from(d).context("fixed positive memory shape required"))
        .collect::<Result<_>>()?;
    ensure!(memory_shape.iter().all(|&d| d > 0), "empty memory shape");
    let mut memory = vec![0.0; memory_shape.iter().product()];
    let mut present = memory.clone();
    let mut action = vec![0.0; 29];
    let mut observation = vec![0.0; 383];
    let mut step = 0_i64;
    let mut action_error = 0_f32;
    let mut observation_error = 0_f32;
    let mut reset_count = 0;
    for i in 0..count {
        ensure!(resets[i] == 0.0 || resets[i] == 1.0, "invalid reset flag");
        if resets[i] == 1.0 {
            memory.fill(0.0);
            step = 0;
            reset_count += 1;
        }
        model.run_into(
            [
                TensorIn::f32(&[1, 65], &proprio[i * 65..(i + 1) * 65]),
                TensorIn::f32(&[1, 177], &reference[i * 177..(i + 1) * 177]),
                TensorIn::f32(&[1, 29], &previous[i * 29..(i + 1) * 29]),
                TensorIn::f32(&memory_shape, &memory),
                TensorIn::i64(&[1], &[step]),
            ],
            &mut [(0, &mut action), (1, &mut present), (2, &mut observation)],
        )?;
        let error = max_error(&action, &actions[i * 29..(i + 1) * 29])?;
        if error > tolerance && action_error <= tolerance {
            eprintln!("first mismatch: frame={i} step={step} max_action_error={error} actual={action:?} expected={:?}", &actions[i * 29..(i + 1) * 29]);
        }
        action_error = action_error.max(error);
        observation_error = observation_error.max(max_error(
            &observation,
            &observations[i * 383..(i + 1) * 383],
        )?);
        std::mem::swap(&mut memory, &mut present);
        step += 1;
    }
    let expected_memory: Vec<f32> = arrays
        .get("final_memory")
        .context("missing final_memory")?
        .to_f64_vec()
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let memory_error = max_error(&memory, &expected_memory)?;
    let passed =
        action_error <= tolerance && observation_error <= tolerance && memory_error <= tolerance;
    println!(
        "{}",
        serde_json::json!({
            "passed": passed, "steps": count, "reset_count": reset_count,
            "model_sha256": args[2], "fixture_sha256": hd_core::sha256_file(Path::new(&args[3]))?,
            "backend": model.providers(), "fp16": false, "atol": tolerance,
            "max_absolute_error": {"action": action_error, "observation": observation_error, "final_memory": memory_error},
            "scope": "fixed-input numerical replay; no robot devices or command publisher"
        })
    );
    if !passed {
        bail!("TensorRT replay exceeded CPU FP32 tolerance");
    }
    Ok(())
}
