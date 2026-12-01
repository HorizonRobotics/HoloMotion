[English](holomotion_v2_deploy_from_scratch.en.md) | 简体中文

# HoloMotion-2 实机部署：从 ONNX 到机器人（From Scratch）

本文面向已取得 `model_10500.onnx`（HoloMotion-2 link-policy）、希望在 Unitree G1 上从零完成实机部署的用户。范围仅为 G1 29-DoF 本体控制（VR 遥操 / 离线 clip）。

整体架构：**工作站(x86_64) 交叉编译 → `sync_payload.sh` 同步 → Orin(JetPack 5) 容器内运行**。
真机动作必须现场吊架 + 急停 + 交互 START 授权。

---

## 1. 前置条件

| 端 | 要求 |
|---|---|
| 工作站 | Ubuntu 22.04，`rustup`（stable + `aarch64-unknown-linux-gnu` target），`docker`，`ssh` |
| 机器人 | Unitree G1 + Orin NX，JetPack 5.1.1（L4T R35.3.1，CUDA 11.4，TensorRT 8.5.2），`docker` |
| 模型 | `model_10500.onnx`（约 1.6 GB） |

确认机器人版本（只读）：

```bash
ssh unitree@<ORIN_IP> 'cat /etc/nv_tegra_release; uname -r; dpkg -l libnvinfer8 | tail -1; docker --version'
# 期望：R35.3.1 / 5.10.104-tegra / TensorRT 8.5.2
```

工作台与机器人之间建议配好 SSH 免密（交叉编译脚本和同步脚本都使用 `ssh -o BatchMode=yes`，
不能交互输密码）。

---

## 2. 准备模型

```bash
cd holodeploy
mkdir -p models
cp /path/to/model_10500.onnx models/model_10500.onnx
sha256sum models/model_10500.onnx   # 记录这个哈希
```

把模型路径和 sha256 写进控制器配置 `configs/controllers/holomotion_v2.yaml`：

```yaml
model: ${HOLOMOTION_V2_MODEL:-models/model_10500.onnx}
sha256: ${HOLOMOTION_V2_SHA256:-<your sha256>}
require_pinned_sha256: true
```

> `require_pinned_sha256: true` 会让运行时强制校验模型哈希，模型换过就必须同步改这里的 pin。

---

## 3. 工作站环境

```bash
cd holodeploy

# 3.1 Rust 工具链 + aarch64 目标
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
rustup target add aarch64-unknown-linux-gnu

# 3.2 unitree_sdk2 子模块（hd-hal-unitree 交叉编译依赖它的 aarch64 预编译库）
git submodule update --init --recursive thirdparties/unitree_sdk2
ln -sfn ../../../../thirdparties/unitree_sdk2 rust/third_party/unitree_sdk2
# 确认 lib/aarch64/libunitree_sdk2.a 和 thirdparty/lib/aarch64/libddsc*.so 存在

# 3.3 交叉工具链 + JP5 头文件（无 sudo：apt-get download + 从机器人只读拉取头文件）
bash ops/build/orin_jp5_prepare.sh unitree@<ORIN_IP>
# 产出 .tools/cross-root（aarch64 gcc-11）和 .tools/jp5-headers（NvInfer / CUDA 头文件）

# 3.4 （国内网络）cargo 走镜像，避免 crates.io 被限速
mkdir -p ~/.cargo && cat > ~/.cargo/config.toml <<'EOF'
[source.crates-io]
replace-with = "rsproxy-sparse"
[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"
EOF
```

---

## 4. 交叉编译

```bash
cd holodeploy
# 只编本体（不加手/相机/采集器）：
HOLODEPLOY_JP5_COLLECTION=off bash ops/build/orin_jp5_cross.sh
```

产出 `.tools/orin-jp5-bin/`：

```
holodeploy-rs           # 策略进程（HoloMotion-2 模型）
holodeploy-guard        # 守护进程（持有 lowcmd、站立增益、急停）
holodeploy-retarget-rs  # Rust IK 重定向侧车（骨架 -> reference_qpos）
holodeploy-voice        # 语音播报
binaries.sha256         # 二进制校验清单
```

---

## 5. 构建 Orin 镜像

镜像 `holodeploy:orin-jp5-release` 是运行容器（Python 3.10 + holodeploy + numpy/pyyaml/pyzmq/msgpack）。

二选一：

**方案 A（工作站有 sudo + qemu，推荐）**

```bash
sudo apt-get install -y qemu-user-static binfmt-support
bash images/build.sh orin-jp5 release        # 产出 holodeploy:orin-jp5-release (arm64)
docker save holodeploy:orin-jp5-release | gzip > /tmp/holodeploy.tar.gz
scp /tmp/holodeploy.tar.gz unitree@<ORIN_IP>:/tmp/
ssh unitree@<ORIN_IP> 'docker load < /tmp/holodeploy.tar.gz'
```

**方案 B（无 sudo，在机器人上离线构建）**

1. 工作台拉 arm64 基础镜像：`docker pull --platform linux/arm64 ubuntu:22.04`，
   `docker save ubuntu:22.04 | gzip > /tmp/ubuntu-arm64.tar.gz`，传到机器人 `docker load`。
2. 把 `images/Dockerfile`、`images/jp5-requirements.txt`、`python/` 传到机器人。
3. 在机器人上原生 `docker build --target orin-jp5 -t holodeploy:orin-jp5-release .`
   （apt/pip 需要外网；机器人没外网时可让工作台临时做 HTTP 转发代理）。

---

## 6. 同步 payload + 模型到机器人

```bash
cd holodeploy
HOLODEPLOY_PAYLOAD_BASE='~/ws/holodeploy' \
HOLODEPLOY_BIN_DIR="$PWD/.tools/orin-jp5-bin" \
HOLODEPLOY_MODELS=models/model_10500.onnx \
bash ops/runtime/sync_payload.sh unitree@<ORIN_IP>
```

- 内容寻址：payload 按 sha256 上传，模型只在缺失或变化时上传。
- 机器人布局：`~/ws/holodeploy/{current,payloads/<sha>,models/<model>}`。

---

## 7. 机器人配置

```bash
ssh unitree@<ORIN_IP> 'bash -s' <<'REMOTE'
set -e
cd ~/ws/holodeploy
# 部署入口 Makefile（一次性）
cp current/ops/makefiles/Makefile.operator-holomotion-g1 Makefile
# 这台机器的专属配置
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

> `HOLOMOTION_V2_MODEL=/models/model_10500.onnx` 必须显式写容器路径 `/models/...`。
> 不写的话，容器内相对路径 `models/...` 会经 payload 里的 `models` 软链解析成宿主机路径
> `/home/unitree/ws/holodeploy/models/...`，预检会报 `missing model_10500.onnx`。

---

## 8. 无动作验收（不驱动电机）

```bash
ssh unitree@<ORIN_IP>
cd ~/ws/holodeploy

make prepare MODE=run          # 期望 prepared: true
make policy-check              # shadow 分类 + PASSIVE 检查
HOLODEPLOY_JP5_IMAGE=holodeploy:orin-jp5-release \
  bash current/ops/runtime/orin_jp5_container.sh model-check   # 首次构建 TensorRT engine
```

> `[FAIL] no lowcmd messages ...` 是**预期失败**：宇树自带运控还在发 lowcmd。
> START 交接后才会释放；不要手动 kill 任何进程，也不要放宽这个门。

`model-check` 期望：engine 构建完成，`step p99` 远低于 20 ms，模型 sha256 与 pin 一致。

---

## 9. 真机部署（现场）

**必须**：机器人吊架吊起、脚离地、遥控器 debug 模式、急停就绪、现场操作者。

### VR 遥操

```bash
cd ~/ws/holodeploy
make run        # 终端输入 START 授权；--confirm-real 门控
# 遥控器：start 站起，A 站立，B 回 HOLD，L1 阻尼，select/L2+R2 急停
# 头显：HOLD 下按/放左摇杆进 STAND，之后左摇杆在 遥操/STAND 间切换
```

### 离线 clip（无头显）

把 clip npz 放到 `~/ws/holodeploy/data/holomotion_clips/`，然后按 clip profile 流程跑：

```bash
# 终端 A：holodeploy-guard run configs/profiles/real_g1_holomotion_v2_clip.yaml --confirm-real
# 终端 B：HOLOMOTION_CLIP=/holodeploy/data/holomotion_clips/<clip>.npz \
#           holodeploy-rs run configs/profiles/real_g1_holomotion_v2_clip.yaml --confirm-real
```

---

## 10. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `terminate called ... getpwuid error uid:1000` | 容器缺少 NSS 身份 overlay；启动容器前跑 `python3 ops/runtime/orin_jp5_container_identity.py --base ~/ws/holodeploy --image <镜像>` 并挂载 `site/container-identity/{passwd,group}` 到 `/etc/{passwd,group}` |
| `[FAIL] model policy: missing /home/unitree/ws/holodeploy/models/model_10500.onnx` | `HOLOMOTION_V2_MODEL` 没写容器路径 `/models/...`；见第 7 步 |
| `make record` 报 `missing holodeploy-collect` | 旧逻辑 `HOLODEPLOY_UNIFIED_MODE=record` 会强制"采集器必需"；本体部署把该模式统一设为 `run`（见 `ops/orin_jp5_session.py`），只保留 `recording.enabled` 录运行时 episode |
| `cargo: transfer too slow` / 卡 crates.io | 配 cargo 镜像（第 3.4 步）或走代理 |
| 工作台构建 arm64 镜像报 `exec format error` | 缺 qemu；装 `qemu-user-static`（方案 A）或改机器人离线构建（方案 B） |

安全红线（仓库 AGENTS.md）：任何致动命令（`make run`、clip profile 的 `--confirm-real`）
都必须现场操作者确认 + 交互 START；不得放宽 guard/watchdog/急停/`--confirm-real`/sha256 pin 门控。
