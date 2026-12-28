"""Fixed-shape G1 Prior6 + Flow5 export for ONNX Runtime and TensorRT 8.5."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

from holomotion.src.core.representation.trajectory_contract import (
    TrajectoryContract,
)
from holomotion.src.models.policies.flow.dit import JointStateActionDiT
from holomotion.src.models.policies.flow.factory import build_student

# Fixed G1 deployment contract, in controller joint order.
G1_METADATA = {
    "joint_names": (
        "left_hip_pitch_joint,left_hip_roll_joint,left_hip_yaw_joint,"
        "left_knee_joint,left_ankle_pitch_joint,left_ankle_roll_joint,"
        "right_hip_pitch_joint,right_hip_roll_joint,right_hip_yaw_joint,"
        "right_knee_joint,right_ankle_pitch_joint,right_ankle_roll_joint,"
        "waist_yaw_joint,waist_roll_joint,waist_pitch_joint,"
        "left_shoulder_pitch_joint,left_shoulder_roll_joint,"
        "left_shoulder_yaw_joint,left_elbow_joint,left_wrist_roll_joint,"
        "left_wrist_pitch_joint,left_wrist_yaw_joint,"
        "right_shoulder_pitch_joint,right_shoulder_roll_joint,"
        "right_shoulder_yaw_joint,right_elbow_joint,"
        "right_wrist_roll_joint,right_wrist_pitch_joint,"
        "right_wrist_yaw_joint"
    ),
    "default_joint_pos": (
        "-0.312,0.0,0.0,0.669,-0.363,0.0,-0.312,0.0,0.0,0.669,-0.363,0.0,"
        "0.0,0.0,0.1,0.2,0.2,0.0,0.6,0.0,0.0,0.0,0.2,-0.2,0.0,0.6,0.0,0.0,"
        "0.0"
    ),
    "action_scale": (
        "0.548,0.351,0.548,0.351,0.439,0.439,0.548,0.351,0.548,0.351,"
        "0.439,0.439,0.548,0.439,0.439,0.439,0.439,0.439,0.439,0.439,"
        "0.075,0.075,0.439,0.439,0.439,0.439,0.439,0.075,0.075"
    ),
    "joint_stiffness": (
        "40.17923847,99.09842778,40.17923847,99.09842778,28.5012462,"
        "28.5012462,40.17923847,99.09842778,40.17923847,99.09842778,"
        "28.5012462,28.5012462,40.17923847,28.5012462,28.5012462,"
        "14.2506231,14.2506231,14.2506231,14.2506231,14.25062309787429,"
        "16.77832748089279,16.77832748089279,14.2506231,14.2506231,"
        "14.2506231,14.2506231,14.25062309787429,16.77832748089279,"
        "16.77832748089279"
    ),
    "joint_damping": (
        "2.55788977,6.30880185,2.55788977,6.30880185,1.81444569,"
        "1.81444569,2.55788977,6.30880185,2.55788977,6.30880185,"
        "1.81444569,1.81444569,2.55788977,1.81444569,1.81444569,"
        "0.90722284,0.90722284,0.90722284,0.90722284,0.907222843292423,"
        "1.06814150219,1.06814150219,0.90722284,0.90722284,0.90722284,"
        "0.90722284,0.907222843292423,1.06814150219,1.06814150219"
    ),
}
COMMAND_LINKS = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


def validate_checkpoint(p):
    contract = TrajectoryContract(**p["contract"]).validate()
    expected = TrajectoryContract(
        horizon=5,
        joint_names=G1_METADATA["joint_names"].split(","),
        link_names=COMMAND_LINKS,
    )
    if contract != expected:
        raise ValueError(
            "Expected v2.1 G1 contract with canonical joint/link order"
        )
    spec = p["model"]
    prior = spec.get("prior_encoder", {})
    if (
        spec.get("architecture"),
        prior.get("encoder_token_dim"),
        prior.get("encoder_num_heads"),
        prior.get("encoder_num_layers"),
        spec.get("latent_dim"),
        spec.get("top_k"),
        spec.get("n_layers"),
    ) != ("sparse_moe_flow", 512, 4, 6, 64, 2, 1):
        raise ValueError("Expected the v2.1 Prior6 sparse MoE architecture")
    config = p.get("inference", p.get("training_config", {}))
    if config.get("flow_steps") != 5 or config.get("cfg_scale", 1.0) != 1.0:
        raise ValueError("Expected five flow steps and cfg_scale=1")
    for name, value in G1_METADATA.items():
        if name != "joint_names" and name in config:
            np.testing.assert_allclose(
                config[name],
                np.fromstring(value, sep=","),
                rtol=1e-6,
                atol=1e-7,
                equal_nan=False,
                err_msg=name,
            )
    return contract, config


def inference_weights(checkpoint):
    """Follow the inference weight selection recorded by RL training."""
    key = checkpoint.get("inference_weight_source", "state_dict")
    if key not in ("state_dict", "ema_state_dict") or key not in checkpoint:
        raise ValueError(f"Invalid or missing inference weights: {key}")
    return key


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Prior(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.encoder = actor.prior
        self.actor = actor

    def forward(self, history, commands):
        goals = self.actor.encoder_goals(commands)
        encoder = self.encoder
        historical = torch.cat(
            (history, encoder.history_ages.reshape(1, 10, 1)), -1
        )
        goal_values = torch.cat(
            (encoder.goal_norm(goals[..., :126]), goals[..., 126:]), -1
        )
        values = torch.cat(
            (
                encoder.current(encoder.current_norm(history[:, -1]))[:, None],
                encoder.history(encoder.history_norm(historical)),
                encoder.goals(goal_values),
            ),
            1,
        )
        visible = (goals[..., 126:140] > 0).any(-1) & (goals[..., 141] > 0)
        penalty = torch.cat(
            (values.new_zeros(1, 11), torch.where(visible, 0.0, -10000.0)), -1
        )
        for layer in encoder.transformer.layers:
            attention = layer.self_attn
            query, key, value = F.linear(
                values, attention.in_proj_weight, attention.in_proj_bias
            ).split(512, -1)
            query = query.reshape(1, 16, 4, 128).transpose(1, 2)
            key = key.reshape(1, 16, 4, 128).permute(0, 2, 3, 1)
            value = value.reshape(1, 16, 4, 128).transpose(1, 2)
            weights = (
                (query * (128**-0.5)) @ key + penalty.reshape(1, 1, 1, 16)
            ).softmax(-1)
            attended = attention.out_proj(
                (weights @ value).transpose(1, 2).reshape(1, 16, 512)
            )
            values = layer.norm1(values + attended)
            values = layer.norm2(
                values + layer.linear2(layer.activation(layer.linear1(values)))
            )
        mean = encoder.heads.mu(F.silu(values[:, 0]))
        fallback = mean.new_tensor([[1.0] + [0.0] * 63])
        return torch.where(
            mean.norm(dim=-1, keepdim=True) <= 1e-8,
            fallback,
            F.normalize(mean, dim=-1),
        )


class Decoder(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, history, latent, noise):
        full = JointStateActionDiT.sample_differentiable(
            self.actor, history, latent, steps=5, noise=noise
        )
        return full[:, 0, self.actor.contract.state_dim :]


class FullPolicy(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.prior = Prior(actor)
        self.decoder = Decoder(actor)

    def forward(self, history, commands, noise):
        return self.decoder(
            history, self.prior(history, commands[..., :142]), noise
        )


def trt85_ffn(self, x, router_x=None, *, return_routing_debug=False):
    if router_x is None or return_routing_debug:
        raise ValueError("Expected precomputed router input without debugging")
    shared = self.shared_experts(x)
    logits = self.router(router_x).float()
    ids = torch.topk(logits, self.top_k, dim=-1).indices
    probs = logits.softmax(-1).gather(-1, ids)
    probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-20)
    sparse = self._compute_with_topk_selection(x, ids, probs.to(shared.dtype))
    return self.mlp_dropout(shared + sparse)


def make_cases():
    gen = torch.Generator().manual_seed(50000)
    for i in range(16):
        h = torch.randn((1, 10, 93), generator=gen) * (0.1 if i < 8 else 0.25)
        h[..., 2] -= 1.0
        cmd = torch.zeros(1, 5, 143)
        pose = torch.randn((1, 5, 14, 9), generator=gen) * 0.06
        pose[..., 3:] += torch.tensor([1, 0, 0, 0, 0, 1])
        mask = torch.zeros(14)
        mode = (1, 3, 5, 14)[i % 4]
        mask[
            {
                1: [0],
                3: [0, 10, 13],
                5: [0, 3, 6, 10, 13],
                14: list(range(14)),
            }[mode]
        ] = 1
        valid = torch.tensor([1, 1, 1, 1, int(i < 12)])
        cmd[..., :126] = (
            pose * mask[None, None, :, None] * valid[None, :, None, None]
        ).flatten(2)
        cmd[..., 126:140] = mask * valid[:, None]
        cmd[..., 140] = torch.arange(1, 6) * valid
        cmd[..., 141] = valid
        n = torch.randn((1, 5, 228), generator=gen)
        yield mode, h, cmd, n


def varint(n):
    data = bytearray()
    while n > 127:
        data.append((n & 127) | 128)
        n >>= 7
    return bytes(data) + bytes((n,))


def add_metadata(path, metadata):
    # Append ModelProto field 14 to avoid copying the entire graph.
    with path.open("ab") as stream:
        for key, value in metadata.items():
            entry = onnx.StringStringEntryProto(
                key=key, value=value
            ).SerializeToString()
            stream.write(b"\x72" + varint(len(entry)) + entry)


def export_flow5(checkpoint: Path, output_dir: Path):
    """Publish only after native, tracing wrapper and ONNX outputs agree."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    threads = torch.get_num_threads()
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.set_num_threads(2)
        torch.backends.mha.set_fastpath_enabled(False)
        with TemporaryDirectory(dir=output_dir.parent) as tmp:
            staging = Path(tmp) / "export"
            staging.mkdir()
            _export(checkpoint, staging)
            staging.rename(output_dir)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
        torch.set_num_threads(threads)


def _export(checkpoint, root):
    source_hash = sha(checkpoint)
    p = torch.load(
        checkpoint, weights_only=True, map_location="cpu", mmap=True
    )
    contract, config = validate_checkpoint(p)
    actor = build_student(contract, p["model"])
    weights = inference_weights(p)
    actor.load_state_dict(p[weights], strict=True, assign=True)
    actor.reuse_flow_router_encoding = bool(
        config.get("reuse_flow_router_encoding", False)
    )
    step = int(p["step"])
    policy_meta = {
        "source_checkpoint_sha256": p.get(
            "parent_checkpoint_sha256", source_hash
        )
        if "inference" in p
        else source_hash,
        "source_step": str(step),
        "weight_source": weights,
        "trajectory_contract_sha256": contract.fingerprint,
        **G1_METADATA,
    }
    layers = list(actor.backbone.layers)
    for layer in layers:
        if (
            layer.routing_score_fn != "softmax"
            or layer.top_k != 2
            or layer.use_dynamic_bias
            or getattr(layer, "residual_gate", None) is not None
            or getattr(layer, "routed_expert_output_scale", 1.0) != 1.0
            or getattr(layer, "stage2_entmax_progress", 0.0)
        ):
            raise ValueError("Expected static top-2 softmax routing")
        layer.sparse_expert_backend = "loop"
    actor.eval()
    del p
    cases = list(make_cases())
    torch_ref = []
    with torch.no_grad():
        for i, (_mode, h, c, n) in enumerate(cases):
            y = actor.sample(
                h,
                c[..., :142],
                steps=5,
                cfg_scale=1.0,
                noise=n,
                posterior=False,
            )[:, 0, 199:]
            if not torch.isfinite(y).all():
                raise ValueError(f"Nonfinite reference in case {i}")
            torch_ref.append(y.numpy().copy())
    print("reference OK on 16 cases", flush=True)
    # Use explicit attention and TopK only on the private export actor.
    actor.reuse_flow_router_encoding = False
    for layer in layers:
        layer.compute_moe_ffn = MethodType(trt85_ffn, layer)
    module = FullPolicy(actor).eval()
    with torch.no_grad():
        export_err = 0.0
        for (_, h, c, n), y in zip(cases, torch_ref, strict=True):
            q = module(h, c, n).numpy()
            np.testing.assert_allclose(q, y, rtol=1e-4, atol=1e-4)
            export_err = max(export_err, float(np.max(np.abs(q - y))))
        print("export wrapper recheck OK", export_err, flush=True)
        raw = root / "flow5.onnx"

        _, h, c, n = cases[0]
        print("exporting opset16", flush=True)
        torch.onnx.export(
            module,
            (h, c, n),
            str(raw),
            input_names=["history", "commands", "noise"],
            output_names=["actions"],
            opset_version=16,
            dynamo=False,
            do_constant_folding=True,
            external_data=False,
        )
    print("torch export complete", raw.stat().st_size, flush=True)
    add_metadata(raw, policy_meta)
    onnx.checker.check_model(str(raw))
    g = onnx.load(str(raw), load_external_data=False)
    ops = Counter(node.op_type for node in g.graph.node)
    if not (
        len(g.opset_import) == 1
        and g.opset_import[0].version == 16
        and g.opset_import[0].domain == ""
    ):
        raise ValueError("Unsupported ONNX graph for Flow5")
    if any(
        init.data_location == onnx.TensorProto.EXTERNAL
        for init in g.graph.initializer
    ):
        raise ValueError("Flow5 requires embedded ONNX weights")
    if not (
        ops.get("TopK") == 5
        and not ops.keys()
        & {"LayerNormalization", "ScatterND", "ScatterElements", "ATen"}
    ):
        raise ValueError("Unsupported ONNX graph for Flow5")
    nodes = len(g.graph.node)
    del g
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(
        str(raw), sess_options=opt, providers=["CPUExecutionProvider"]
    )
    sig = [(v.name, v.shape, v.type) for v in s.get_inputs() + s.get_outputs()]
    if sig != [
        ("history", [1, 10, 93], "tensor(float)"),
        ("commands", [1, 5, 143], "tensor(float)"),
        ("noise", [1, 5, 228], "tensor(float)"),
        ("actions", [1, 29], "tensor(float)"),
    ]:
        raise ValueError(f"Unexpected signature {sig}")
    errors = []
    for i, ((mode, h, c, n), ref) in enumerate(
        zip(cases, torch_ref, strict=True)
    ):
        actual = s.run(
            ["actions"],
            {"history": h.numpy(), "commands": c.numpy(), "noise": n.numpy()},
        )[0]
        np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=1e-4)
        errors.append(float(np.max(np.abs(actual - ref))))
        print("parity", i, mode, errors[-1], flush=True)

    parity = {
        "provider": "CPUExecutionProvider",
        "cases": len(cases),
        "modes": [1, 3, 5, 14],
        "max_abs_pytorch_vs_onnx": max(errors),
        "max_abs_pytorch_vs_export_wrapper": export_err,
        "atol": 1e-4,
        "rtol": 1e-4,
    }
    manifest = {
        "input_sha256": source_hash,
        "checkpoint_sha256": policy_meta["source_checkpoint_sha256"],
        "source_step": step,
        "weight_source": weights,
        "contract": asdict(contract),
        "onnx_sha256": sha(raw),
        "opset": 16,
        "nodes": nodes,
        "signature": sig,
        "numeric_validation": parity,
    }
    if source_hash != manifest["checkpoint_sha256"]:
        manifest["policy_sha256"] = source_hash
    for filename, data in [
        ("manifest.json", manifest),
        ("parity.json", parity),
    ]:
        (root / filename).write_text(json.dumps(data, indent=2) + chr(10))
    print(
        "Verified flow5.onnx", manifest["onnx_sha256"], "max_abs", max(errors)
    )
