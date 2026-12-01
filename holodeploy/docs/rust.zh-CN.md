[English](rust.md) | 简体中文

# Rust 运行时

Rust workspace 是 HoloMotion 本体控制的部署运行时。当前机器人入口选择 v2 `holomotion_link`；v1.4.1 `holomotion_motion` 实现保留供参考与仿真。Python 控制循环是冻结的参考实现，不能作为 v2 部署后端。MuJoCo 通过 `hd-py` 使用 Rust 控制和 Python 仿真器 HAL。

以下路径均相对于 `holodeploy`。

## 保留的 workspace

权威成员列表见 [rust/Cargo.toml](../rust/Cargo.toml)。

| Crate | 职责 |
| --- | --- |
| `hd-core` | 机器人/配置类型、动作契约与通用数学 |
| `hd-adapters` | 显式表示适配器及模型专用参考处理 |
| `hd-infer` | ONNX Runtime 加载与推理 provider 管理 |
| `hd-controllers` | Hold、通用 ONNX tracker、HoloMotion v1.4.1 与 v2 控制器 |
| `hd-guard` | 机器人 FSM、安全、激活门控及 guard/policy IPC；不执行模型推理 |
| `hd-runtime` | 源仲裁、控制循环与 policy/guard 协调 |
| `hd-io` | Operator XR、遥控器/键盘输入、参考传输、状态录制与 HTTP 状态 |
| `hd-protocol` | 共享 wire schema 与编解码器 |
| `hd-hal-unitree` | Unitree SDK2 DDS HAL、writer watchdog 与远程急停 |
| `hd-app` | 配置组合及 `holodeploy-rs` CLI |
| `hd-py` | 仿真使用的 `holodeploy_rs` Python 扩展 |
| `hd-retarget` | Rust HoloRetarget 求解器 |
| `hd-retarget-sidecar` | `holodeploy-retarget-rs` 参考生成器 |

## 构建

按[工作站准备](quickstart.md)选择本地 Makefile 与 `.venv`。默认构建需要 Rust/Cargo、C/C++ 工具链、Unitree SDK2 checkout 或安装前缀，以及仓库中的 Operator XR 源码依赖。

```bash
make rust-build
make rust-py
```

`rust-build` 以 release 模式和 `--locked` 构建 `hd-app`、`hd-guard`、`hd-retarget-sidecar` 与 `hd-hal-unitree` 的二进制。`rust-py` 重建扩展并检查源码新鲜度；MuJoCo 需要它，运行原生 policy 二进制不需要。验证源码变更时必须使用新构建的二进制。

`hd-app` 默认启用 `unitree,xr,onnx,holomotion`。有意裁剪构建时，在 `rust/` 下执行：

```bash
cargo build -p hd-app --no-default-features
cargo build -p hd-app --no-default-features --features holomotion
```

第一种不含 ONNX、XR、Unitree 支持；第二种增加 HoloMotion 推理，但不含 XR 或 Unitree。它们都不是完整的机器人 payload。

| 变量 | 含义 |
| --- | --- |
| `UNITREE_SDK2_ROOT` | `hd-hal-unitree` 的 SDK checkout/安装前缀；未设置时使用 `rust/third_party/unitree_sdk2` |
| `ORT_DYLIB_PATH` | ONNX Runtime 动态库；未设置时先找本地 `.venv` wheel，再交给系统加载器 |
| `HOLODEPLOY_TRT_CACHE` | TensorRT 缓存目录；默认 `~/.cache/holodeploy/trt` |
| `HOLODEPLOY_RS_BIN` | Python wrapper 选择的原生 CLI |
| `HOLODEPLOY_ROOT` | 解析部署资产/配置时使用的根目录 |

目标推理库和缓存必须与模型、架构、运行时匹配。CPU 可用于工作站仿真；当前真机 profile 要求配置中的 GPU provider，禁止 CPU fallback。

## CLI 与无动作检查

CLI 定义位于 `rust/crates/hd-app/src/main.rs`。

| 命令 | 用途 |
| --- | --- |
| `config PROFILE` | 解析并打印配置 |
| `profile-info PROFILE` | 检查 HAL/动作输出与 profile 标识 |
| `plan PROFILE --format json` | 解析部署声明，不启动服务 |
| `validate PROFILE` | 验证 profile 组合 |
| `model-check CONFIG --robot ROBOT --print-sha` | 加载/检查模型，报告身份及推理结果 |
| `preflight PROFILE` | 检查 profile 就绪条件，不驱动机器人 |
| `episodes ROOT` | 列出运行时状态 episode |
| `run PROFILE` | 运行所选运行时；真机 profile 要求明确授权 |

例如，在准备好 v2 模型与 clip 后：

```bash
rust/target/release/holodeploy-rs validate configs/profiles/sim_holomotion_v2.yaml
rust/target/release/holodeploy-rs model-check configs/controllers/holomotion_v2.yaml --robot robots/unitree_g1.yaml --print-sha
rust/target/release/holodeploy-rs preflight configs/profiles/sim_holomotion_v2.yaml
```

向 `model-check` 显式传入无负载机器人配置，不依赖历史 CLI 默认值。`plan`/`validate` 不证明模型文件、GPU 库、参考输入或硬件已就绪。原生 `run` 不是直接的 MuJoCo 入口：使用 `holodeploy run --backend rust`、MuJoCo profile 和重建后的 `hd-py`，见[快速开始](quickstart.md)。

## Guard 与 policy

真机 profile 使用 `guard.mode: process`。Guard 拥有 LowCmd 和面向硬件的 watchdog；policy 进程负责 HoloMotion 推理、参考源与状态录制。Policy 命令通过 guard 的 IPC、activation epoch 和安全检查后才到达 HAL。仿真以 embedded 模式使用同一 guard 抽象。

启动必须保留交互 START、`--confirm-real`、固定模型哈希、授权释放控制权前的静态 preflight、其后的完整 DDS preflight、参考就绪检查，以及先 guard 后 policy 的顺序。按 [Orin 本体运行时](controller/holomotion_orchestration.zh-CN.md)操作，不要将单独的二进制示例拼接成真机启动流程。

不得放宽心跳/命令超时、HAL watchdog、急停或激活门控。常规 v2 HOLD 先执行配置中的有界 STAND 准备；故障、急停、damping 保留即时保护路径。见[架构](../claw/architecture/details.md)和 [v2 部署](controller/holomotion_v2_deploy.md)。

## 状态、录制与验证

运行时 episode 使用 `meta.json`、`ticks_*.npz`、`events.jsonl`（`holodeploy.episode/2`）。实现位于 `hd-io/src/recorder.rs` 与 `python/holodeploy/collection/recorder.py`。HTTP 状态和源/控制器遥测是诊断接口，不能替代现场观察。Orin 上的 `make record` 录制本体状态。

代码变更应选择对应层的测试。`make rust-test` 运行 workspace 测试与 clippy（clippy 排除 `hd-py`）；`make test` 运行 Python 测试。部分测试要求模型、已构建扩展或平台依赖。验证 Markdown 变更无需构建或启动机器人软件。

Orin JP5 交叉构建、镜像与 payload 流程见[从零部署](controller/holomotion_v2_deploy_from_scratch.md)。历史平台耗时不代表当前版本性能。配置检查、软件测试、仿真与用户确认的真机结果必须分别报告。
