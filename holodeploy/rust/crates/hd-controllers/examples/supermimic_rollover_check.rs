//! Non-actuating SuperMimic Transformer parity, including the old table ceiling.
use anyhow::{ensure, Result};
use hd_controllers::rope_rollover::RopeRollover;
use hd_controllers::supermimic::{static_frame, static_heft_frame, REFERENCE_KEY};
use hd_infer::{InferOptions, OnnxModel, Providers, TensorIn};

fn run(model: &mut OnnxModel, shape: &[usize], proprio: &[f32], reference: &[f32], previous: &[f32], memory: &[f32], step: i64) -> Result<Vec<f32>> {
    let mut outputs = vec![0f32; 29 + memory.len()];
    let (action, present) = outputs.split_at_mut(29);
    model.run_into([
        TensorIn::f32(&[1,65], proprio),
        TensorIn::f32(&[1,reference.len()], reference),
        TensorIn::f32(&[1,29], previous),
        TensorIn::f32(shape, memory),
        TensorIn::i64(&[1], &[step]),
    ], &mut [(0,action),(1,present)])?;
    ensure!(outputs.iter().all(|v| v.is_finite()), "nonfinite output");
    Ok(outputs)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() >= 3, "usage: supermimic_rollover_check MODEL MANIFEST [cpu|cuda]");
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&args[2])?)?;
    let kind = manifest["kind"].as_str().unwrap();
    ensure!(matches!(kind, "supermimic_transformer"|"supermimic_heft"), "Transformer required");
    let provider = Providers::parse(args.get(3).map(String::as_str).unwrap_or("cpu"))?;
    let options = InferOptions {providers:provider,expected_sha256:Some(manifest["model_sha256"].as_str().unwrap().into()),..Default::default()};
    let mut model = OnnxModel::load(&args[1], &options)?;
    let mut cpu = if provider != Providers::Cpu {
        Some(OnnxModel::load(&args[1], &InferOptions {providers:Providers::Cpu,..options.clone()})?)
    } else { None };
    let shape: Vec<usize> = model.inputs()[3].shape.iter().map(|v| *v as usize).collect();
    let length = shape[3];
    let q: Vec<f64> = manifest["default_q"].as_array().unwrap().iter().map(|v|v.as_f64().unwrap()).collect();
    let frame = if kind=="supermimic_heft" {static_heft_frame(&q,0)} else {static_frame(&q,0)};
    let key = if kind == "supermimic_heft" {
        manifest["reference_key"].as_str().unwrap_or(hd_core::heft_reference::KEY)
    } else {
        REFERENCE_KEY
    };
    let reference: Vec<f32> = frame.extras[key].iter().map(|v|*v as f32).collect();
    let mut proprio = vec![0f32;65];
    for (out,v) in proprio.iter_mut().zip(q) { *out=v as f32; }
    proprio[61]=1.;
    let mut reports=Vec::new();
    for at in [8128,65472] {
        let mut past=vec![0f32;shape.iter().product()];
        let mut previous=vec![0f32;29];
        for step in at-length as i64..at {
            let output=run(&mut model,&shape,&proprio,&reference,&previous,&past,step)?;
            previous.copy_from_slice(&output[..29]);past.copy_from_slice(&output[29..]);
        }
        let mut rebased=past.clone();let mut rebased_step=at;
        let mut rollover=RopeRollover::new(shape.as_slice().try_into().unwrap(),at,10000.)?;
        rollover.before_cache_step(&mut rebased,&mut rebased_step)?;
        let start_position=rebased_step;
        let span=shape[2..].iter().product::<usize>();
        let v_exact=(0..shape[0]).all(|layer| {
            let offset=(layer*2+1)*span;past[offset..offset+span]==rebased[offset..offset+span]
        });
        ensure!(v_exact && at%length as i64==rebased_step%length as i64,"V/ring mismatch");
        let mut worst=0f32;let mut cpu_error=0f32;
        for i in 0..64 {
            proprio[58]=0.02*(i as f32*0.1).sin();
            let cpu_output=cpu.as_mut().map(|m|run(m,&shape,&proprio,&reference,&previous,&past,at+i)).transpose()?;
            let original=run(&mut model,&shape,&proprio,&reference,&previous,&past,at+i)?;
            let shifted=run(&mut model,&shape,&proprio,&reference,&previous,&rebased,rebased_step+i)?;
            for j in 0..29 {
                worst=worst.max((original[j]-shifted[j]).abs());
                if let Some(c)=&cpu_output { cpu_error=cpu_error.max((original[j]-c[j]).abs()); }
            }
            previous.copy_from_slice(&original[..29]);past.copy_from_slice(&original[29..]);rebased.copy_from_slice(&shifted[29..]);
        }
        ensure!(worst<1e-4 && cpu_error<1e-4,"FP32 parity failed: rebase={worst}, CPU/GPU={cpu_error}");
        reports.push(serde_json::json!({"absolute_start":at,"rebased_start":start_position,"compared_steps":64,"action_max_abs_error":worst,"cpu_gpu_max_abs_error":cpu_error,"tolerance":1e-4,"v_bit_exact":v_exact,"ring_slot_preserved":true}));
    }
    println!("{}",serde_json::json!({"passed":true,"kind":kind,"history_length":length,"providers":model.providers(),"cases":reports}));
    Ok(())
}
