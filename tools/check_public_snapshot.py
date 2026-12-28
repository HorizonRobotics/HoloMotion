#!/usr/bin/env python3
"""Flag host-specific paths, internal endpoints and credential patterns."""

import argparse
import os
import posixpath
import re
import subprocess
import sys
from pathlib import Path, PureWindowsPath

RULES = {
    "host-specific path": (
        r"(?<![\w./-])/(?:home|Users|root|mnt|nfs|nas|scratch|workspace[s]?|"
        r"job_log)(?:/|\b(?![-.]))"
        r"|(?<![\w./-])/(?:data\d*|opt|usr/local)/(?:[^\s'\"]+)"
    ),
    "fixed temporary path": r"(?<![\w./-])/[t]mp/[^\s'\"]+",
    "personal model directory": (
        r"(?:\$HOME|\$\{HOME\}|~)/(?:Desktop/model_\d+\.onnx|ws/loco-manip/)"
    ),
    "Windows drive path": (
        r"(?<![\w:])[A-Za-z]:[\\/]"
        r"(?:Users|Documents and Settings|workspace[s]?)[\\/]"
    ),
    "private IPv4 address": (
        r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))"
        r"\.\d{1,3}\.\d{1,3}\b"
    ),
    "internal hostname or organizational email": (
        r"\b(?:(?:[\w.-]+\.)?(?:hobot\.cc|horizon\.auto)"
        r"|[\w.-]+\.(?:internal|corp|lan))\b"
    ),
    "URL with embedded credentials": r"(?:https?|socks5h?)://[^\s/:@]+:[^\s/@]+@",
    "possible credential": (
        r"\b(?:gh[pousr]_[A-Za-z0-9]{28,}|glpat-[\w-]{18,}|"
        r"(?:AKIA|ASIA)[A-Z0-9]{16}|hf_[A-Za-z0-9]{28,})\b"
        r"|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"
    ),
}
COMPILED_RULES = {label: re.compile(rule) for label, rule in RULES.items()}
CONTAINER_RECIPE = "holoboxing/evaluation/docker/Dockerfile"
CONTAINER_PATHS = re.compile(
    r"/(?:root/\.npm|tmp/(?:holoboxing-cache|(?:build-)?requirements\.lock)"
    r"|opt/holoboxing)(?=[/\s'\"]|$)"
)
COMPETITION_DOCS = {
    "README.md",
    "README.zh-CN.md",
    "holoboxing/README.md",
    "holoboxing/README.zh-CN.md",
}
COMPETITION_LINK = "https://hbot-competition.horizon" + ".auto/"
HYDRA_DATA_GROUP_FILES = (
    "holomotion/config/",
    "holomotion/tests/",
    "docs/",
)
HYDRA_DATA_GROUPS = re.compile(
    r"(?<![\w./-])/[d]ata/(?:augmentation|retargeting|sampling)"
    r"(?:/[\w.-]+)*(?=[\s:\x27\"`]|$)"
)


# Only mask recognized path tokens for path checks. No file is exempt
# from scanning for private addresses, credentials or unrelated paths.
IMAGE_PATHS = re.compile(
    r"/(?:workspace(?:/(?:python|assets|configs|ops))?|opt/(?:venv|TensorRT|unitree_sdk2_python|host-gpu|"
    r"holodeploy|warp-cuda/compat|holomotion/holoretarget|holoretarget)|"
    r"root/miniconda3/envs/holomotion_deploy/lib/python3\.10/site-packages/warp"
    r"(?:_lang-1\.12\.0\.dist-info)?|usr/local/cuda-12\.2/compat|"
    r"tmp/requirements\.txt)(?=[/:\s;'\"]|$)"
)
SESSION_FILES = {
    "ops/orin/holodeploy-teleop",
    "ops/runtime/holodeploy_runtime.sh",
    "ops/runtime/orin_jp5_checks.sh",
    "ops/runtime/orin_jp5_clip_models.sh",
    "ops/runtime/orin_jp5_container.sh",
    "ops/runtime/orin_jp5_container_identity.py",
    "ops/runtime/orin_jp5_retarget.env",
    "ops/runtime/orin_jp5_retarget.sh",
    "ops/runtime/orin_jp5_session.sh",
    "ops/orin_jp5_session.py",
    "ops/runtime/run_supermimic_session.sh",
    "configs/profiles/orin_jp5_holomotion_operator.yaml",
    "python/tests/test_clip_launcher.py",
    "python/tests/test_holomotion_v21_flow.py",
    "python/tests/test_perf.py",
}
SESSION_PATHS = re.compile(
    r"/(?:workspace(?:/(?:ops/runtime/[\w.-]+|bin/[\w$-]+|lib/aarch64|python|"
    r"scripts/preview_video\.py))?|opt/(?:venv/(?:bin/python)?|host-gpu|"
    r"warp-cuda/compat)|usr/local/cuda-11\.4:/host-cuda:ro)(?=[}\s:'\",]|$)"
)
USER_PATHS = re.compile(
    r"/[t]mp/holodeploy-(?:(?:<uid>|\{uid\}|\{os\.getuid\(\)\})"
    r"|guard-(?:\$USER|\{user\})\.sock)(?=[/\x60'\"\s]|$)"
)
CONDA_LOCK = (
    "holomotion/scripts/evaluation/motionchallenge_fast/native-conda.lock"
)
CURAND_VERSION = re.compile(
    r"(?<=nvidia_curand-)\d+\.\d+\.\d+\.\d+(?=-py3-none-)"
)
CURAND_CONDA = re.compile(
    r"(?<=libcurand-)\d+\.\d+\.\d+\.\d+(?=-[\w.]+\.conda#)"
)


def path_context(name: str, line: str) -> str:
    if name == CONTAINER_RECIPE:
        return CONTAINER_PATHS.sub("<image>", line)
    if name.startswith(HYDRA_DATA_GROUP_FILES):
        return HYDRA_DATA_GROUPS.sub("<group>", line)
    if not name.startswith("holodeploy/"):
        return line
    rel = name.removeprefix("holodeploy/")
    if rel == "images/Dockerfile":
        return IMAGE_PATHS.sub("<image>", line)
    if rel == "images/manifest.json":
        return line.replace("mounted at /" + 'opt/TensorRT"', '<mount>"')
    if rel in SESSION_FILES:
        line = SESSION_PATHS.sub("<container>", line)
    if rel == "ops/runtime/orin_jp5_fix_time_source.sh":
        line = line.replace("{base}/" + "tmp/chrony-relay-probe.pid", "<pid>")
    if rel in {
        "rust/crates/hd-guard/src/ipc.rs",
        "rust/crates/hd-retarget-sidecar/src/status.rs",
        "rust/crates/hd-retarget-sidecar/src/bin/holodeploy-retarget-rs.rs",
        "python/holodeploy/retarget/cli.py",
        "python/holodeploy/retarget/status.py",
        "docs/teleop/holoretarget_sidecar.md",
        "docs/teleop/holoretarget_sidecar.zh-CN.md",
    }:
        line = USER_PATHS.sub("<per-user>", line)
    if rel == "ops/runtime/sync_payload.sh":
        line = line.replace(
            "mktemp -d /" + "tmp/holodeploy-payload.XXXXXX)", "<stage>"
        )
    if rel == "ops/deploy.py":
        line = line.replace("pathlib.Path.home()/" + "root", "<relative>")
    if rel == "rust/crates/hd-infer/build.rs":
        line = line.replace("{root}/" + "usr/local/cuda/include", "<sysroot>")
    if rel == "rust/crates/hd-hal-unitree/build.rs":
        line = line.replace("e.g. /" + "opt/unitree_robotics)", "<sdk>)")
    if rel in {
        "python/tests/test_clip_launcher.py",
        "python/tests/test_jp5_session.py",
        "python/tests/test_holomotion_v21_flow.py",
    }:
        line = re.sub(
            r"root:x:0:0:(?:root)?:/roo[t]:/bin/(?:ba)?sh", "<passwd>", line
        )
    return line


def version_context(name: str, line: str) -> str:
    if name == "benchmarks/motionchallenge/uv.lock":
        if re.fullmatch(r'version = "\d+\.\d+\.\d+\.\d+"', line):
            return ""
        if line.lstrip().startswith(
            '{ url = "https://files.pythonhosted.org/packages/'
        ):
            return CURAND_VERSION.sub("<version>", line)
    if name == CONDA_LOCK:
        if line.startswith(
            "https://prefix.dev/conda-forge/linux-64/libcurand-"
        ):
            return CURAND_CONDA.sub("<version>", line)
    return re.sub(r"^(\s*[\w-]+==)\d+\.\d+\.\d+\.\d+\b", r"\1<version>", line)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def worktree_files(root: Path):
    for encoded in git(
        "ls-files", "--cached", "--others", "--exclude-standard", "-z"
    ).split(b"\0"):
        if not encoded:
            continue
        name = os.fsdecode(encoded)
        path = root / name
        if path.is_symlink():
            yield name, "120000", os.fsencode(os.readlink(path))
        elif path.is_file():
            yield name, "100644", path.read_bytes()


def git_snapshot_files(ref: str | None):
    if ref is None:
        entries = git("ls-files", "--stage", "-z")
    else:
        ref = (
            git("rev-parse", "--verify", "--end-of-options", ref + "^{tree}")
            .decode()
            .strip()
        )
        entries = git("ls-tree", "-r", "-z", ref)
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, second, third = metadata.decode().split()
        if mode not in {"100644", "100755", "120000"}:
            continue  # Submodule contents require a separate audit.
        oid = second if ref is None else third
        yield os.fsdecode(name), mode, git("cat-file", "blob", oid)


def violations(name: str, mode: str, payload: bytes):
    if mode == "120000":
        target = os.fsdecode(payload)
        resolved = posixpath.normpath(
            posixpath.join(posixpath.dirname(name), target)
        )
        if (
            target.startswith("/")
            or PureWindowsPath(target).drive
            or resolved == ".."
            or resolved.startswith("../")
        ):
            yield 1, "symlink points outside the repository"
        return
    if b"\x00" in payload:
        return
    for number, line in enumerate(
        payload.decode("utf-8", errors="replace").splitlines(), 1
    ):
        if name in COMPETITION_DOCS:
            # The contest URL is a documentation link, not a runtime default.
            line = line.replace(COMPETITION_LINK, "")
        # Scan shell defaults even when the slash follows a hyphen.
        path_line = line.replace(":-/", ":- /")
        for label, pattern in COMPILED_RULES.items():
            is_path = label in {"host-specific path", "fixed temporary path"}
            if not pattern.search(path_line if is_path else line):
                continue
            if is_path:
                if not pattern.search(path_context(name, path_line)):
                    continue
            if label == "private IPv4 address":
                if not pattern.search(version_context(name, line)):
                    continue
            yield number, label


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--staged", action="store_true", help="Scan the Git index."
    )
    source.add_argument("--ref", help="Scan one commit or tree, e.g. HEAD.")
    args = parser.parse_args()
    root = Path(os.fsdecode(git("rev-parse", "--show-toplevel").rstrip(b"\n")))
    os.chdir(root)
    files = (
        git_snapshot_files(args.ref)
        if args.ref or args.staged
        else worktree_files(root)
    )
    count = 0
    for name, mode, payload in files:
        for line, label in violations(name, mode, payload):
            # Report locations without echoing matched values.
            print(f"{name}:{line}: {label}", file=sys.stderr)
            count += 1
    if count:
        print(f"Public snapshot check: {count} finding(s).", file=sys.stderr)
    else:
        print("Public snapshot check: no text or symlink findings.")
    return int(bool(count))


if __name__ == "__main__":
    sys.exit(main())
