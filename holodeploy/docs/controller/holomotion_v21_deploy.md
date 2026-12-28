[English](holomotion_v21_deploy.en.md) | 简体中文

# HoloMotion v2.1 部署操作指南

适用于 Unitree G1 29 自由度、Prior6 + Flow5 和 Rust 控制器 `holomotion_v21_flow`。

- [在工作站启动 MuJoCo](#sim) · [接入 Operator XR](#xr)
- [切换 14 点、5 点、3 点、单点或自定义 link](#links)
- [替换 ONNX 模型](#model) · [在 Orin JP5 上启动](#orin)

**同一个支持稀疏输入的模型可以切换四种模式。** 换点位只需改变参考输入的掩码，无需重新导出模型。换权重或点位后，都要结束旧会话，重新预检并启动。当前控制器在初始化时读取配置，运行中修改环境变量不会生效。

<a id="sim"></a>
## 1. 工作站启动离线仿真

从 HoloMotion 仓库根目录开始。请在同一个 Bash 终端中执行以下命令。

```bash
cd holodeploy
# 首次安装需要 uv、Python 3.10、Rust、C/C++ 工具链及原生依赖
make -f ops/makefiles/Makefile.workspace setup
make -f ops/makefiles/Makefile.workspace rust-build
make -f ops/makefiles/Makefile.workspace rust-py
```

环境已就绪可跳过安装。更新 Rust 后重建原生程序和 Python 扩展。依赖说明见 [Rust 运行时](../rust.zh-CN.md)。

请先查看[模型下载与文件说明](../../../docs/v2.1/models.md)。默认位置为 `models/holomotion_v21/flow5.onnx`。使用其他权重时先按[第 4 节](#model)设置模型变量。

```bash
export HOLODEPLOY_RS_BIN="$PWD/rust/target/release/holodeploy-rs"
HD=.venv/bin/holodeploy
SIM=configs/profiles/sim_holomotion_v21.yaml
export HOLOMOTION_PROVIDERS=cpu
export HOLOMOTION_V21_COMMAND_MODE=WholeBody-14

# 在新目录生成站立和挥手样例，保留已有动作
CLIPS=$(mktemp -d)
.venv/bin/python scripts/holomotion_make_clip.py --out "$CLIPS"
export HOLOMOTION_CLIP="$CLIPS/stand.npz"
```

先跑一段无窗口站立仿真。以下命令依次检查最终配置、配置组合、模型和运行环境。任何一步失败都应先排查。

```bash
"$HD" config "$SIM" | grep -E 'kind: holomotion_v21_flow|model:|sha256:|command_mode:|providers:|clip:'
"$HD" validate "$SIM" &&
"$HD" model-check "$SIM" --print-sha &&
"$HD" preflight "$SIM" &&
"$HD" run "$SIM" --duration 10
```

`validate` 不加载权重。检查 `model-check` 的文件哈希、推理后端和延迟。控制频率为 50 Hz，每帧预算 20 ms。CPU 仿真用于检查流程，真机还需在目标硬件上复测。

有桌面显示时，换成挥手动作观察跟踪。无显示环境去掉 `HOLODEPLOY_VIEWER=true`。

```bash
export HOLOMOTION_CLIP="$CLIPS/arm_wave.npz"
"$HD" preflight "$SIM" &&
HOLODEPLOY_VIEWER=true HOLODEPLOY_REALTIME=true "$HD" run "$SIM" --duration 15
```

<a id="links"></a>
## 2. 选择模型可见的 link

**点数表示策略能看到多少个参考刚体。** 输出始终是 29 个关节动作。比如单点模式只给骨盆目标，四肢仍由策略生成。只给骨盆时，参考动作中的挥手不会直接约束手腕。

| 模式 | `HOLOMOTION_V21_COMMAND_MODE` | 参考点 | 掩码索引（从 0 开始） |
| --- | --- | --- | --- |
| 14 点，默认 | `WholeBody-14` | 下表全部刚体 | 0–13 |
| 5 点 | `VR-5` | 骨盆、左右踝、左右腕 | 0、3、6、10、13 |
| 3 点 | `VR-3` | 骨盆、左右腕 | 0、10、13 |
| 单点 | `Pelvis-1` | 骨盆 | 0 |

### 切换预设

在第 1 节的终端里选一行执行，再重新启动。下面选中 5 点。名称区分大小写。

```bash
# export HOLOMOTION_V21_COMMAND_MODE=WholeBody-14
export HOLOMOTION_V21_COMMAND_MODE=VR-5
# export HOLOMOTION_V21_COMMAND_MODE=VR-3
# export HOLOMOTION_V21_COMMAND_MODE=Pelvis-1

"$HD" config "$SIM" | grep 'command_mode:'
"$HD" preflight "$SIM" && "$HD" run "$SIM" --duration 15
```

执行 `unset HOLOMOTION_V21_COMMAND_MODE` 恢复默认 14 点。遥控器的站立、行走、遥操切换不改变 link 掩码。离线 clip 和 XR 仍需提供原有格式的参考数据，不能把输入文件直接裁成 3 行或 5 行。

### 自定义点位

例如只让模型看到骨盆和右腕。下面的覆盖参数只作用于本次命令，预检和启动必须使用同一组参数。

```bash
LINKS=(--set controller.command_mode=custom
       --set 'controller.active_links=[pelvis,right_wrist_yaw_link]')
"$HD" config "$SIM" "${LINKS[@]}" | grep -A3 -E 'command_mode:|active_links:'
"$HD" preflight "$SIM" "${LINKS[@]}" &&
"$HD" run "$SIM" "${LINKS[@]}" --duration 15
```

要长期保留组合，可在独立的 profile 中继承原配置。例如保存为 `configs/profiles/sim_v21_pelvis_right_wrist.yaml`，再将 `SIM` 改为这个路径。

```yaml
defaults:
  - profiles/sim_holomotion_v21.yaml
controller:
  command_mode: custom
  active_links: [pelvis, right_wrist_yaw_link]
```

`active_links` 只能和 `custom` 配对，列表不能为空、重复或含未知名称。恢复预设时改回原 profile，去掉两条 `--set`。自定义组合能通过配置检查，不代表模型在该组合上已有评测结果。

| 索引 | 躯干 | 左侧索引 | 左侧 link | 右侧索引 | 右侧 link |
| --- | --- | --- | --- | --- | --- |
| 0 | `pelvis` | 1 | `left_hip_roll_link` | 4 | `right_hip_roll_link` |
| 7 | `torso_link` | 2 | `left_knee_link` | 5 | `right_knee_link` |
| | | 3 | `left_ankle_roll_link` | 6 | `right_ankle_roll_link` |
| | | 8 | `left_shoulder_roll_link` | 11 | `right_shoulder_roll_link` |
| | | 9 | `left_elbow_link` | 12 | `right_elbow_link` |
| | | 10 | `left_wrist_yaw_link` | 13 | `right_wrist_yaw_link` |

控制器始终构造 `commands [1,5,143]`。每个未来帧中，未选 link 的位置、旋转特征和掩码都清零。顺序由 [Rust 控制器](../../rust/crates/hd-controllers/src/holomotion_v21_flow.rs) 的 `COMMAND_LINK_NAMES` 和 `resolve_command_mask` 决定。

<a id="xr"></a>
## 3. 工作站启动 Operator XR 遥操作仿真

头显发送人体姿态，HoloRetarget 生成机器人参考动作，控制器再按第 2 节选择 link。先按 [XR 接入说明](../teleop/holomotion_vr_teleop.zh-CN.md) 完成设备连接与校准。

**终端 A** 在 `holodeploy/` 启动重定向服务。

```bash
cargo run --release --manifest-path rust/Cargo.toml -p hd-retarget-sidecar -- \
  --config configs/retarget/holoretarget_v21.yaml
```

**终端 B** 沿用第 1 节的环境和模型设置。下面采用 3 点，头显连接默认会话 `holodeploy-v21-sim`。

```bash
XR=configs/profiles/sim_holomotion_v21_operator.yaml
export HOLOMOTION_V21_COMMAND_MODE=VR-3
"$HD" config "$XR" | grep -E 'command_mode:|holomotion_v21_flow|holoretarget_v21'
"$HD" validate "$XR" && "$HD" model-check "$XR" --print-sha &&
"$HD" preflight "$XR" && HOLODEPLOY_VIEWER=true "$HD" run "$XR"
```

确认参考流稳定后，依次点击并松开头显左摇杆，进入策略站立、遥操，再次点击回到策略站立。策略站立仍执行推理，与 Guard 的 HOLD 状态不同。

<a id="model"></a>
## 4. 替换模型

官方模型只需下载 [HoloMotion v2.1.0](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v2.1.0) 中的 `exported/flow5.onnx`。该文件已内嵌权重。请按[模型配置指南](../../../docs/v2.1/models.md)设置本地路径，并核对 `exported/manifest.json` 中的 `onnx_sha256`。

自训练模型请按[导出与数值校验指南](../../../docs/v2.1/models.md#export-flow5)生成单文件 `flow5.onnx`，并从同目录的 `manifest.json` 读取 `onnx_sha256`。控制器不能直接加载 `.pt`。请使用与该次导出匹配的校验值。

每个模型用独立目录，例如 `models/holomotion_v21/split/`。保留导出时的文件名和相对路径。以下两种方式选一种执行。先将 `sha256sum` 输出与发布记录或导出清单逐项比对，匹配后再设置环境变量。

### 单文件 ONNX

```bash
MODEL="$PWD/models/holomotion_v21/flow5.onnx"
sha256sum "$MODEL"
```

确认哈希后清除上一个分体模型的配置。

```bash
unset HOLOMOTION_V21_EXTERNAL_DATA HOLOMOTION_V21_EXTERNAL_DATA_SHA256
export HOLOMOTION_V21_MODEL="$MODEL"
export HOLOMOTION_V21_SHA256="$(sha256sum "$MODEL" | cut -d ' ' -f1)"
```

### 其他导出格式（分离权重）

```bash
DIR="$PWD/models/holomotion_v21/split"
MODEL="$DIR/original_flow5.onnx"
sha256sum "$MODEL" "$MODEL.data"
```

确认两项哈希后一起切换。不能将不同轮次的图和权重混用。

```bash
export HOLOMOTION_V21_MODEL="$MODEL"
export HOLOMOTION_V21_SHA256="$(sha256sum "$MODEL" | cut -d ' ' -f1)"
export HOLOMOTION_V21_EXTERNAL_DATA="$MODEL.data"
export HOLOMOTION_V21_EXTERNAL_DATA_SHA256="$(sha256sum "$MODEL.data" | cut -d ' ' -f1)"
```

### 验证替换结果

先保留原来的动作和点位，只换模型。检查输出的文件路径、SHA256 和 `command_mode`，确认读取了目标版本。再重复第 1 节的仿真。

```bash
"$HD" config "$SIM" | grep -E 'model:|sha256:|external_data:|command_mode:'
"$HD" model-check configs/controllers/holomotion_v21.yaml \
  --robot robots/unitree_g1.yaml --print-sha &&
"$HD" preflight "$SIM" && "$HD" run "$SIM" --duration 10
```

若哈希不匹配，检查路径、导出清单和旧环境变量。若输入维度不匹配，核对 `history [1,10,93]`、`commands [1,5,143]`、`noise [1,5,228]` 及输出 `actions [1,29]`。更改点数不会改变这些维度。详见[控制器配置](../../configs/controllers/holomotion_v21.yaml)和[模型接口](../../../docs/v2.1/deployment.md)。

<a id="orin"></a>
## 5. Orin JP5 上启动 v2.1

以下步骤适用于已部署 v2.1 程序、镜像和配置的 Orin。工作站与 Orin 的环境变量相互独立。先确认 `~/ws/holodeploy/current` 指向目标版本，核对 `site/robot.env` 中的网卡和同名变量。会话脚本会加载该文件，里面的赋值可能覆盖当前终端。

### 5.1 选模型和点位

将官方单文件模型复制到宿主机挂载到 `/models` 的目录中。指向挂载目录外的软链接在容器内不可用。校验失败时请停止操作。分离权重模型见第 4 节。

```bash
cd ~/ws/holodeploy &&
REL=holomotion_v21/flow5.onnx &&
SHA256=ada7c569abf8705d85e0fd02d550ba1ab4be36cfac7154cae5215a07739b0cc1 &&
printf '%s  %s\n' "$SHA256" "models/$REL" | sha256sum -c - &&
unset HOLOMOTION_V21_EXTERNAL_DATA HOLOMOTION_V21_EXTERNAL_DATA_SHA256 &&
export HOLOMOTION_V21_MODEL="/models/$REL" &&
export HOLOMOTION_V21_SHA256="$SHA256" &&
export HOLOMOTION_V21_COMMAND_MODE=VR-5
```

切换预设时，替换最后一行即可。自定义点位要在构建部署包前准备匹配的正式和 shadow profile，分别继承下一节对应的 v2.1 配置，按第 2 节增加同一组 `controller.command_mode` 和 `controller.active_links`。不要直接修改已校验的部署包。

### 5.2 Operator XR 会话

显式指定以下两个 profile，否则会话脚本默认选择 v2.0。使用自定义点位时，将两个路径改成部署包内对应的自定义文件。

```bash
export HOLODEPLOY_OPERATOR_PROFILE=configs/profiles/orin_jp5_holomotion_v21_operator.yaml
export HOLODEPLOY_OPERATOR_SHADOW_PROFILE=configs/profiles/real_g1_holomotion_v21_operator_shadow.yaml
SESSION=./current/ops/runtime/orin_jp5_session.sh
bash "$SESSION" status
bash "$SESSION" prepare && bash "$SESSION" policy-check
```

**以下操作会让真机具备运动能力。** 先完成仿真、真机预检与无写入 shadow 检查。核对目标机器人、网卡、模型、点位和推理时延。确认机器人有安全吊架支撑、急停可用、现场人员已就位，且没有其他控制程序占用机器人。任何检查失败都应停止。每次启动前由现场操作员确认，并在交互终端按提示授权。

```bash
bash "$SESSION" run
```

切换模型或点位前，先按现场流程让机器人安全停稳并支撑，退出当前会话。在 Orin 的另一个终端可执行以下命令，再从 5.1 重新开始。

```bash
cd ~/ws/holodeploy
bash ./current/ops/runtime/orin_jp5_session.sh stop
bash ./current/ops/runtime/orin_jp5_session.sh status
```

### 5.3 离线 clip 会话

与 XR 会话二选一。先按 5.1 配置同一套模型和点位。默认动作路径是宿主机的 `~/ws/holodeploy/data/clip_tests/clip.npz`。将已在仿真验证过的 50 Hz 动作放到该目录。以下示例选择 `stand.npz`。

```bash
cd ~/ws/holodeploy
CLIP=./current/ops/runtime/orin_jp5_clip_models.sh
export HOLODEPLOY_RAW_CLIP_NAME=stand.npz
bash "$CLIP" v21 model-check &&
bash "$CLIP" v21 walk-check &&
bash "$CLIP" v21 preflight
```

离线脚本固定使用 [v2.1 clip profile](../../configs/profiles/real_g1_holomotion_v21_clip.yaml)。它转发四种预设的模式变量，不接收工作站的 `--set`。自定义 link 需在发布前把组合写入对应的 clip 和 [shadow profile](../../configs/profiles/real_g1_holomotion_v21_shadow.yaml)，并重新验证。

**真机启动前同样须满足 5.2 的现场条件。** 用离线 shadow 配置完成无写入检查。两个终端分别执行 5.1 和本节的变量设置，保持模型、点位、动作、网卡一致。先启动 Guard，确认就绪后再启动 Policy。

```bash
# 终端 A
bash "$CLIP" v21 guard
```

```bash
# 终端 B
bash "$CLIP" v21 run
```

离线 profile 的遥控器按键为 `Start` 起立、`A` 播放、`R1` 站立/行走、`B` 回到 HOLD、`L1` 阻尼。急停为 `Select` 或 `L2 + R2`。软件退出命令不能替代现场急停。
