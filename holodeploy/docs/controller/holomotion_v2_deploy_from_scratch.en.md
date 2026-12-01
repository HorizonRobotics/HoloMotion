English | [简体中文](holomotion_v2_deploy_from_scratch.md)

# HoloMotion-2 real-robot deployment: from ONNX to robot (From Scratch)


An end-to-end guide for anyone who already has a `model_10500.onnx` model (HoloMotion-2
link-policy) and wants to deploy it on a Unitree G1 from scratch. Scope is G1 29-DoF
body control only (VR teleop / offline clips).

Architecture: **workstation (x86_64) cross-compiles → `sync_payload.sh` syncs → the Orin
(JetPack 5) runs everything inside a container**. Real actuation always requires an
on-site gantry, e-stop, and interactive START authorization.

---

## 1. Prerequisites

| Side | Requirement |
|---|---|
| Workstation | Ubuntu 22.04, `rustup` (stable + `aarch64-unknown-linux-gnu` target), `docker`, `ssh` |
| Robot | Unitree G1 + Orin NX, JetPack 5.1.1 (L4T R35.3.1, CUDA 11.4, TensorRT 8.5.2), `docker` |
| Model | `model_10500.onnx` (~1.6 GB) |

Verify the robot (read-only):

```bash
ssh unitree@<ORIN_IP> 'cat /etc/nv_tegra_release; uname -r; dpkg -l libnvinfer8 | tail -1; docker --version'
# Expect: R35.3.1 / 5.10.104-tegra / TensorRT 8.5.2
```

Set up passwordless SSH between the workstation and the robot (the cross-build and sync
scripts use `ssh -o BatchMode=yes`, so interactive passwords are not possible).

---

## 2. Prepare the model

```bash
cd holodeploy
mkdir -p models
cp /path/to/model_10500.onnx models/model_10500.onnx
sha256sum models/model_10500.onnx   # keep this hash
```

Put the model path and sha256 into `configs/controllers/holomotion_v2.yaml`:

```yaml
model: ${HOLOMOTION_V2_MODEL:-models/model_10500.onnx}
sha256: ${HOLOMOTION_V2_SHA256:-<your sha256>}
require_pinned_sha256: true
```

> `require_pinned_sha256: true` makes the runtime verify the model hash; if you swap the
> model you must update the pin here as well.

---

## 3. Workstation environment

```bash
cd holodeploy

# 3.1 Rust toolchain + aarch64 target
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
rustup target add aarch64-unknown-linux-gnu

# 3.2 unitree_sdk2 submodule (hd-hal-unitree cross-build needs its aarch64 prebuilt libs)
git submodule update --init --recursive thirdparties/unitree_sdk2
ln -sfn ../../../../thirdparties/unitree_sdk2 rust/third_party/unitree_sdk2
# Verify lib/aarch64/libunitree_sdk2.a and thirdparty/lib/aarch64/libddsc*.so exist

# 3.3 Cross toolchain + JP5 headers (no sudo: apt-get download + read-only header fetch)
bash ops/build/orin_jp5_prepare.sh unitree@<ORIN_IP>
# Produces .tools/cross-root (aarch64 gcc-11) and .tools/jp5-headers (NvInfer / CUDA headers)

# 3.4 (China network) route cargo through a mirror to avoid crates.io throttling
mkdir -p ~/.cargo && cat > ~/.cargo/config.toml <<'EOF'
[source.crates-io]
replace-with = "rsproxy-sparse"
[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"
EOF
```

---

## 4. Cross-compile

```bash
cd holodeploy
# Body only (no hands / cameras / collector):
HOLODEPLOY_JP5_COLLECTION=off bash ops/build/orin_jp5_cross.sh
```

Output in `.tools/orin-jp5-bin/`:

```
holodeploy-rs           # policy process (HoloMotion-2 model)
holodeploy-guard        # guard process (owns lowcmd, stand gains, e-stop)
holodeploy-retarget-rs  # Rust IK retarget sidecar (skeleton -> reference_qpos)
holodeploy-voice        # voice announcements
binaries.sha256         # binary checksum manifest
```

---

## 5. Build the Orin image

The image `holodeploy:orin-jp5-release` is the runtime container (Python 3.10 + holodeploy
+ numpy/pyyaml/pyzmq/msgpack). Pick one:

**Option A (workstation has sudo + qemu, recommended)**

```bash
sudo apt-get install -y qemu-user-static binfmt-support
bash images/build.sh orin-jp5 release        # produces holodeploy:orin-jp5-release (arm64)
docker save holodeploy:orin-jp5-release | gzip > /tmp/holodeploy.tar.gz
scp /tmp/holodeploy.tar.gz unitree@<ORIN_IP>:/tmp/
ssh unitree@<ORIN_IP> 'docker load < /tmp/holodeploy.tar.gz'
```

**Option B (no sudo, build offline on the robot)**

1. Pull the arm64 base image on the workstation: `docker pull --platform linux/arm64 ubuntu:22.04`,
   `docker save ubuntu:22.04 | gzip > /tmp/ubuntu-arm64.tar.gz`, transfer it, then `docker load` on the robot.
2. Transfer `images/Dockerfile`, `images/jp5-requirements.txt`, and `python/` to the robot.
3. On the robot, build natively: `docker build --target orin-jp5 -t holodeploy:orin-jp5-release .`
   (apt/pip need internet; if the robot has none, run a temporary HTTP forward proxy on the workstation).

---

## 6. Sync payload + model to the robot

```bash
cd holodeploy
HOLODEPLOY_PAYLOAD_BASE='~/ws/holodeploy' \
HOLODEPLOY_BIN_DIR="$PWD/.tools/orin-jp5-bin" \
HOLODEPLOY_MODELS=models/model_10500.onnx \
bash ops/runtime/sync_payload.sh unitree@<ORIN_IP>
```

- Content-addressed: the payload is uploaded by sha256; the model is uploaded only when missing or changed.
- Robot layout: `~/ws/holodeploy/{current,payloads/<sha>,models/<model>}`.

---

## 7. Robot configuration

```bash
ssh unitree@<ORIN_IP> 'bash -s' <<'REMOTE'
set -e
cd ~/ws/holodeploy
# Deployment entry Makefile (once)
cp current/ops/makefiles/Makefile.operator-holomotion-g1 Makefile
# Machine-local configuration
mkdir -p site
cat > site/robot.env <<'EOF'
export HOLODEPLOY_RETARGET_IMPL=rust
export HOLODEPLOY_OPERATOR_BLUEPRINT=on
export HOLODEPLOY_JP5_TELEOP_IMAGE=holodeploy:orin-jp5-release
export HOLODEPLOY_JP5_IMAGE=holodeploy:orin-jp5-release
export HOLOMOTION_V2_MODEL=/models/model_10500.onnx
EOF
cat site/robot.env
REMOTE
```

> `HOLOMOTION_V2_MODEL=/models/model_10500.onnx` must use the container path `/models/...`.
> Without it, the relative path `models/...` resolves through the payload's `models` symlink to
> the host path `/home/unitree/ws/holodeploy/models/...`, and preflight reports
> `missing model_10500.onnx`.

---

## 8. Non-actuating acceptance (no motors)

```bash
ssh unitree@<ORIN_IP>
cd ~/ws/holodeploy

make prepare MODE=run          # expect: prepared: true
make policy-check              # shadow classification + PASSIVE checks
HOLODEPLOY_JP5_IMAGE=holodeploy:orin-jp5-release \
  bash current/ops/runtime/orin_jp5_container.sh model-check   # builds the TensorRT engine on first run
```

> `[FAIL] no lowcmd messages ...` is **expected**: the Unitree built-in controller is still
> sending lowcmd. It is released after the START handover; never kill the process manually,
> and never weaken this gate.

`model-check` expectations: engine builds, `step p99` far below 20 ms, model sha256 matches the pin.

---

## 9. Real deployment (on-site)

**Required**: robot suspended on the gantry, feet off the ground, remote in debug mode,
e-stop ready, operator present.

### VR teleop

```bash
cd ~/ws/holodeploy
make run        # type START in the terminal to authorize; --confirm-real gate
# Remote: start = stand up, A = stand, B = hold, L1 = damp, select/L2+R2 = e-stop
# Headset: click/release left stick to enter STAND, then the left stick toggles teleop/STAND
```

### Offline clip (no headset)

Put the clip npz under `~/ws/holodeploy/data/holomotion_clips/`, then follow the clip profile:

```bash
# Terminal A: holodeploy-guard run configs/profiles/real_g1_holomotion_v2_clip.yaml --confirm-real
# Terminal B: HOLOMOTION_CLIP=/holodeploy/data/holomotion_clips/<clip>.npz \
#               holodeploy-rs run configs/profiles/real_g1_holomotion_v2_clip.yaml --confirm-real
```

---

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `terminate called ... getpwuid error uid:1000` | The container lacks an NSS identity overlay; run `python3 ops/runtime/orin_jp5_container_identity.py --base ~/ws/holodeploy --image <image>` before starting, and mount `site/container-identity/{passwd,group}` onto `/etc/{passwd,group}` |
| `[FAIL] model policy: missing /home/unitree/ws/holodeploy/models/model_10500.onnx` | `HOLOMOTION_V2_MODEL` is not the container path `/models/...`; see step 7 |
| `make record` fails with `missing holodeploy-collect` | Legacy logic maps `HOLODEPLOY_UNIFIED_MODE=record` to "collector required"; the body deployment sets that mode to `run` (see `ops/orin_jp5_session.py`) and keeps `recording.enabled` for runtime episodes |
| `cargo: transfer too slow` / stuck on crates.io | Configure the cargo mirror (step 3.4) or use a proxy |
| Workstation arm64 image build fails with `exec format error` | Missing qemu; install `qemu-user-static` (Option A) or build offline on the robot (Option B) |

Safety red lines (repo AGENTS.md): any actuating command (`make run`, clip profile with
`--confirm-real`) requires on-site operator confirmation plus interactive START; never weaken
the guard/watchdog/e-stop/`--confirm-real`/sha256-pin gates.
