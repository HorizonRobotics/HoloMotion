#!/usr/bin/env python3
"""Pinned offline session catalog and local, non-actuating selection client."""

import argparse
import hashlib
import json
import os
import socket
import sys
import tempfile
from pathlib import Path

MODELS = {
    "transformer": ("transformer", "supermimic_transformer"),
    "mlp": ("mlp", "supermimic_mlp"),
    "dr_mlp": ("paper_dr_mlp", "supermimic_mlp"),
    "dr_trans": ("paper_dr_transformer", "supermimic_transformer"),
    "amp_mlp": ("amp_mlp", "supermimic_mlp"),
    "amp_trans": ("amp_transformer", "supermimic_transformer"),
}
DEFAULT_CLIP = "arm_wave.npz"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def catalog(models, policies, clip, container_models="/models"):
    if (
        not policies
        or len(policies) > 6
        or len(set(policies)) != len(policies)
    ):
        raise ValueError("choose 1..6 distinct policies")
    if Path(clip).name != clip or not clip.endswith(".npz"):
        raise ValueError("clip must be an .npz filename, not a path")
    entries = []
    for policy in policies:
        if policy not in MODELS:
            raise ValueError(f"unknown policy: {policy}")
        directory, kind = MODELS[policy]
        relative = Path("supermimic_final") / directory
        local = Path(models) / relative
        target = Path(container_models) / relative
        manifest = json.loads((local / "manifest.json").read_text())
        if (
            manifest.get("schema") != "holodeploy.supermimic/1"
            or manifest.get("kind") != kind
        ):
            raise ValueError(f"{policy}: incompatible manifest")
        if sha256(local / "policy.onnx") != manifest.get("model_sha256"):
            raise ValueError(
                f"{policy}: model SHA-256 does not match manifest"
            )
        entries.append(
            {
                "id": policy,
                "controller": {
                    "kind": kind,
                    "model": str(target / "policy.onnx"),
                    "manifest": str(target / "manifest.json"),
                    "compatible_robots": ["unitree_g1_29dof"],
                    "control_hz": 50,
                    "intra_op_threads": 2,
                    "require_pinned_sha256": True,
                    "allow_cpu_fallback": False,
                },
                "clip": {
                    "clip": str(target / "clips" / clip),
                    "sha256": sha256(local / "clips" / clip),
                },
            }
        )
    return {"version": 1, "policies": entries}


def request(path, operation, policy=None):
    message = {"version": 1, "op": operation}
    if policy is not None:
        message["policy"] = policy
    with tempfile.TemporaryDirectory(prefix="sm-menu-") as directory:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
            client.settimeout(2.0)
            address = str(Path(directory) / "client.sock")
            client.bind(address)
            os.chmod(address, 0o600)
            client.connect(str(path))
            client.send(json.dumps(message).encode())
            reply = json.loads(client.recv(8192))
    if reply.get("version") != 1:
        raise ValueError("unsupported menu reply version")
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply


def show_status(path):
    status = request(path, "status")
    print(f"模式={status['mode']}  当前模型={status['selected_policy']}")
    print("可选模型: " + ", ".join(status["policies"]))
    print(status.get("notice", ""))
    return status


def menu(path):
    print("本菜单只选模型，不启动动作。切换成功后必须单独按遥控器 A。")
    while True:
        status = show_status(path)
        choice = input(
            "停稳松杆后输入模型名；回车刷新，q 退出菜单（不停止机器人）: "
        ).strip()
        if choice == "q":
            return
        if not choice:
            continue
        if choice not in status["policies"]:
            print("模型不在本次预加载列表中。")
            continue
        reply = request(path, "select", choice)
        print(
            f"已排队: {reply['queued']}，尚不代表切换成功。"
            "回车刷新查看结果；拒绝时需重新选择。"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("catalog")
    generate.add_argument("--models", type=Path, required=True)
    generate.add_argument("--container-models", default="/models")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--clip", default=DEFAULT_CLIP)
    generate.add_argument("policies", nargs="+", choices=MODELS)
    for name in ("menu", "status", "select"):
        client = commands.add_parser(name)
        client.add_argument("--socket", type=Path, required=True)
        if name == "select":
            client.add_argument("policy")
    args = parser.parse_args()
    try:
        if args.command == "catalog":
            value = catalog(
                args.models, args.policies, args.clip, args.container_models
            )
            args.output.write_text(json.dumps(value, indent=2) + "\n")
            os.chmod(args.output, 0o600)
        elif args.command == "menu":
            menu(args.socket)
        elif args.command == "status":
            show_status(args.socket)
        else:
            print(
                json.dumps(
                    request(args.socket, "select", args.policy),
                    ensure_ascii=False,
                )
            )
        return 0
    except (OSError, ValueError, EOFError) as error:
        print(f"session: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
