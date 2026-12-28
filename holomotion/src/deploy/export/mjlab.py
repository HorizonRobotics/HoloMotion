# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Export the existing Holo actor graph with native mjlab action metadata."""

import inspect
import math
from pathlib import Path
import re

from holomotion.src.deploy.export.ppo import _list_to_csv_str


def native_joint_gains(runtime, names):
    """Export nominal compiled-model gains in policy joint order."""
    from mjlab.actuator.builtin_actuator import BuiltinPositionActuator
    default_gain = runtime.sim.get_default_field("actuator_gainprm")
    default_bias = runtime.sim.get_default_field("actuator_biasprm")
    kp, kd = {}, {}
    for motor in runtime.robot.actuators:
        if type(motor) is not BuiltinPositionActuator:
            raise ValueError("Native export requires BuiltinPositionActuator")
        for joint, ctrl in zip(motor.target_names, motor.ctrl_ids.tolist(), strict=True):
            if joint in kp:
                raise ValueError("Multiple actuators for export joint: " + joint)
            p = float(default_gain[ctrl, 0])
            proportional_bias = float(default_bias[ctrl, 1])
            d = -float(default_bias[ctrl, 2])
            if not all(math.isfinite(v) for v in (p, proportional_bias, d)) or abs(p + proportional_bias) > 1e-5 or not (p > 0 and d >= 0):
                raise ValueError("Invalid native position gain metadata: " + joint)
            kp[joint], kd[joint] = p, d
    if set(kp) != set(names):
        raise ValueError("Native metadata joint coverage differs from policy")
    return [kp[n] for n in names], [kd[n] for n in names]


def export_mjlab_policy(algo, checkpoint_path):
    import onnx

    checkpoint = Path(checkpoint_path)
    directory = checkpoint.parent / "exported"
    directory.mkdir(exist_ok=True)
    suffix = algo.config.get("onnx_name_suffix")
    name = checkpoint.stem + ("_" + re.sub(r"[\s+]", "_", str(suffix)) if suffix else "") + ".onnx"
    actor = algo.accelerator.unwrap_model(algo.actor, keep_torch_compile=False)
    actor = getattr(actor, "_orig_mod", actor)
    was_training = actor.training
    actor.eval()
    try:
        kwargs = {"onnx_path": directory / name, "opset_version": 17}
        if "use_kv_cache" in inspect.signature(actor.export_onnx).parameters:
            kwargs["use_kv_cache"] = bool(algo.config.get("use_kv_cache", True))
        path = actor.export_onnx(**kwargs)
        names = list(algo.env.composed.robot.dof_names)
        rt = algo.env.runtime
        # Preserve policy joint order, but export the nominal deployment pose.
        # Startup zero-position DR changes rt.default per environment.
        kp, kd = native_joint_gains(rt, names)
        metadata = {"joint_names": names, "joint_stiffness": kp,
                    "joint_damping": kd,
                    "default_joint_pos": rt.nominal_default[0].cpu().tolist(),
                    "action_scale": rt.action_scale.cpu().tolist(),
                    "rope_max_seq_len": int(actor.actor_module.rope_max_seq_len)}
        model = onnx.load(path)
        for key, value in metadata.items():
            entry = model.metadata_props.add()
            entry.key = key
            entry.value = _list_to_csv_str(value) if isinstance(value, list) else str(value)
        onnx.checker.check_model(model)
        onnx.save(model, path)
        return path
    finally:
        actor.train(was_training)


def verify_mjlab_onnx_parity(actor, onnx_path, observation, *, steps=8, atol=2.e-5, rtol=2.e-5):
    """FP32 CPU actor/KV parity across steps, including an explicit cache reset.

    This validates an exported graph, not the frozen formal evaluator or GPU
    rollout precision. Reuses the actor's existing export wrapper unchanged.
    """
    import numpy as np
    import onnxruntime as ort
    import torch
    from unittest.mock import patch
    from holomotion.src.models.layers.assembly import _clone_module_for_cpu_export
    from holomotion.src.models.policies.ppo.conditional import PPOCondTFActor
    from holomotion.src.models.policies.ppo.onnx import (
        PPOCondTFActorOnnxModule,
        PPOTFActorOnnxModule,
    )

    if hasattr(actor.actor_module, "clear_router_distribution_cache"):
        actor.actor_module.clear_router_distribution_cache()
    policy = _clone_module_for_cpu_export(actor.actor_module)
    if isinstance(actor, PPOCondTFActor):
        state_normalizer = (_clone_module_for_cpu_export(actor.state_obs_normalizer)
                            if actor.obs_norm_enabled else torch.nn.Identity())
        future_normalizer = (_clone_module_for_cpu_export(actor.future_obs_normalizer)
                             if actor.obs_norm_enabled else torch.nn.Identity())
        wrapper = PPOCondTFActorOnnxModule(
            actor_module=policy, state_obs_normalizer=state_normalizer,
            future_obs_normalizer=future_normalizer,
            obs_norm_enabled=actor.obs_norm_enabled,
            obs_norm_clip=actor.obs_norm_clip if actor.obs_norm_enabled else 0.,
            state_dim=actor.state_dim, future_seq_len=actor.future_seq_len,
            future_token_dim=actor.future_token_dim,
            future_term_dims=actor.future_term_dims,
            future_mask_slice=actor.future_mask_slice,
        ).eval()
    else:
        normalizer = (_clone_module_for_cpu_export(actor.obs_normalizer)
                      if actor.obs_norm_enabled else torch.nn.Identity())
        wrapper = PPOTFActorOnnxModule(
            policy, normalizer, actor.obs_norm_enabled,
            actor.obs_norm_clip if actor.obs_norm_enabled else 0.,
        ).eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    input_names = [i.name for i in session.get_inputs()]
    if input_names != ["obs", "past_key_values", "step_idx"]:
        raise ValueError(f"Unexpected Holo actor input contract: {input_names}")
    cache_shape = actor.onnx_past_key_values_shape(batch_size=1)
    cache_pt = torch.zeros(cache_shape)
    cache_ort = np.zeros(cache_shape, dtype=np.float32)
    observation = observation[:1].detach().float().cpu()
    max_errors = {}
    with torch.no_grad():
        for index in range(steps):
            position = index
            if index >= steps // 2:
                position -= steps // 2
            if index == steps // 2:
                cache_pt.zero_()
                cache_ort.fill(0)
            step_idx = torch.tensor([position], dtype=torch.long)
            obs = observation + .001 * index
            if isinstance(actor, PPOCondTFActor) and actor.future_mask_slice is not None:
                start, end = actor.future_mask_slice
                flat_start = actor.state_dim + start * actor.future_seq_len
                flat_end = actor.state_dim + end * actor.future_seq_len
                mask = obs[:, flat_start:flat_end].reshape(
                    1, actor.future_seq_len, end - start
                )
                mask.fill_(1.)
                if index % 3 == 1:
                    mask.zero_()
                elif index % 3 == 2:
                    mask[:, -2:] = 0.
            # The committed policy adds routing diagnostics only in its export
            # branch. Exercise that exact branch on this isolated CPU clone.
            with patch("torch.onnx.is_in_onnx_export", return_value=True):
                expected = wrapper(obs, cache_pt, step_idx)
            actual = session.run(None, {"obs": obs.numpy(), "past_key_values": cache_ort, "step_idx": step_idx.numpy()})
            if len(expected) != len(actual):
                raise AssertionError("ONNX output count changed")
            for output, target, value in zip(session.get_outputs(), expected, actual):
                target = target.detach().cpu().numpy()
                if np.issubdtype(target.dtype, np.integer):
                    np.testing.assert_array_equal(value, target, err_msg=output.name)
                else:
                    np.testing.assert_allclose(value, target, atol=atol, rtol=rtol, err_msg=output.name)
                max_errors[output.name] = max(max_errors.get(output.name, 0.), float(np.max(np.abs(value - target))))
            cache_pt = expected[1].clone()
            cache_ort = actual[1].copy()
    return {"steps": steps, "precision": "fp32", "provider": "CPUExecutionProvider",
            "cache_reset_step": steps // 2, "max_abs_errors": max_errors,
            "atol": atol, "rtol": rtol}


def export_mjlab_checkpoint(learner, path):
    """Export and run the saved task's existing parity check."""
    import json
    import torch
    exported = export_mjlab_policy(learner, path)
    if learner.env.composed.get("mjlab", {}).get("verify_export_parity", True):
        actor = learner.accelerator.unwrap_model(learner.actor, keep_torch_compile=False)
        actor = getattr(actor, "_orig_mod", actor)
        parity = verify_mjlab_onnx_parity(actor, exported, torch.zeros(1, actor.flat_obs_dim))
        Path(exported).with_suffix(".parity.json").write_text(json.dumps(parity, indent=2) + "\n")
