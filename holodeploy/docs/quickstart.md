[English](quickstart.en.md) | 简体中文

# 工作站仿真与 HoloMotion-2 部署入口

本页对应 `holodeploy` 的 HoloMotion-2 本体部署迁移版，默认机器人为无背包 G1 29-DoF。
工作站用于配置检查和 MuJoCo 仿真；Orin JP5 使用单独的构建、同步和会话流程。

## 1. 工作站准备

以下命令在 HoloMotion 仓库中的 `holodeploy` 执行。
需要可用的 Rust/Cargo、C/C++ 构建工具、`uv` 和 Python 3.10。
默认原生构建还依赖 Unitree SDK2 和仓库内 Operator XR 源码，具体边界见
[Rust 运行时](rust.md)。不要直接复用另一机器的二进制或 Python 扩展。

```bash
cd <HoloMotion>/holodeploy
cp ops/makefiles/Makefile.workspace Makefile
make setup
make rust-build
make rust-py
export HOLODEPLOY_RS_BIN="$PWD/rust/target/release/holodeploy-rs"
```

`Makefile` 是本地入口；若已有自定义内容，先核对再替换。
`make setup` 创建部署开发用 `.venv`，不是训练环境安装步骤。
`make rust-build` 构建保留的原生程序；`make rust-py` 构建 MuJoCo 所需的 Rust 扩展。
Rust 源码变更后必须重建扩展，不能用旧扩展验证新代码。
显式设置 `HOLODEPLOY_RS_BIN` 可避免检查命令优先选中其他已安装的旧原生程序。

## 2. 模型与离线参考

模型不随 Git 提交。准备与当前配置 SHA256 一致的 HoloMotion-2 ONNX，然后链接到部署目录：

```bash
HOLOMOTION_V2_MODEL=/absolute/path/model_10500.onnx make models
```

`make models` 对缺失来源只输出 `skip`，命令成功不代表模型已经到位。
必须继续执行模型检查。脚本使用固定 pin；重新导出的其他模型不能仅靠改名代替。
更多路径说明见 [models/README.md](../models/README.md)。

仿真 profile 使用 50 Hz motion NPZ，默认读取
`~/holodeploy_data/holomotion_clips/arm_wave.npz`。可用现有工具生成软件检查用参考：

```bash
.venv/bin/python scripts/holomotion_make_clip.py
```

这些是合成站立/挥手参考，不是任意模型或真机的安全动作保证。
自定义动作通过 `HOLOMOTION_CLIP` 指定；先核对关节顺序、坐标系、FPS、幅度与连续性。

## 3. 无动作检查

```bash
.venv/bin/holodeploy validate configs/profiles/sim_holomotion_v2.yaml
.venv/bin/holodeploy model-check configs/controllers/holomotion_v2.yaml --robot robots/unitree_g1.yaml --print-sha
.venv/bin/holodeploy preflight configs/profiles/sim_holomotion_v2.yaml
```

HoloMotion-2 检查转发原生 Rust CLI，不使用冻结的 Python controller registry。
`validate` 检查配置组成；`model-check` 检查模型与推理；`preflight` 检查所选 profile 的
运行前提和 clip。三者不能互相替代，也不等于真机验收。

## 4. MuJoCo 仿真

```bash
make sim-smoke
HOLODEPLOY_VIEWER=true HOLODEPLOY_REALTIME=true make sim
```

两条命令均默认使用 `sim_holomotion_v2.yaml`。该 profile 在仿真中自动执行 standup、activate；
不要把它换成真实 HAL 来复用。`make sim-smoke` 为 11 秒无窗口检查，观察更长时间和停止
过渡时应使用明确的时长及对应场景。日志没有 fault 不等于机器人没有倒地。

HoloMotion-1（1.4.1 版） 的无负载参考 profile 仍保留，见 [控制器说明](controller/holomotion_v141.md)；
其模型、观测和实验结果不能作为 HoloMotion-2 验收证据。

## 5. Orin JP5 真机部署

- [从零部署（中文）](controller/holomotion_v2_deploy_from_scratch.md) /
  [English](controller/holomotion_v2_deploy_from_scratch.en.md)：设备准备、构建、同步、安装。
- [HoloMotion-2 本体部署](controller/holomotion_v2_deploy.md)：预检、模型/FK、状态切换与验收边界。
- [Orin 本体运行时](controller/holomotion_orchestration.md)：会话、进程和停止顺序。

工作站 `Makefile.workspace` 与机器人部署目录的 `Makefile.operator-holomotion-g1` 不同。
`make prepare` 是无动作准备；`make run` / `make record` 是需要现场确认及 START 的真机入口。
`record` 增加运行时状态 episode；`start` 是 `run` 的别名。

控制权释放本身可能撤掉原厂支撑。只有现场确认吊架/支撑、急停、控制权和匹配的模型与参考，
并通过相应检查后才能启动。本文更新没有执行任何仿真或真机动作，也不新增验收结论。
