[English](supermimic_hour1.en.md) | 简体中文

# SuperMimic 首小时 MLP / Transformer 独立适配

本适配对应 2026-10-29 交接的两个原始基线，不是后续 AMP 模型。
训练代码提交为 `271c8995e5c6fabfe2ac81e0515065ec868b84c4`。
训练 `.pt` 不可直接交给原来的 `holomotion_link` / v2.0 控制器。

新增 `supermimic_mlp`、`supermimic_transformer` 控制器与
`supermimic_clip` 离线源。保留原 v2.0 实现、配置、权重、安全门控和已安装二进制。
现有工厂、能力声明、组合检查、CLI 只增加新类型注册。
Python/native 桥接仅增加一个进程内参考特征字段，不修改 Frame/5 网络协议。

**当前交付用于离线检查与 MuJoCo 仿真，不是通过实机验收的部署包。**
运行结果与失败详见 仿真记录。

## 模型与输入契约

| 项目 | MLP | Transformer |
| --- | --- | --- |
| 本体观测 | 93 维，32 帧原始历史 | 604 维 `original_moe` |
| 参考 | 10 × 73 = 730 维 | 原始 MoE 观测内的未来参考 |
| 流式状态 | `[1,32,93]` 历史 | `[1,2,1,32,4,64]` KV 与位置索引 |
| 输出 | 29 维原始动作 | 29 维原始动作 |

两个模型都是 G1、Unitree SDK 的 29 关节顺序、50 Hz。
未来目标必须从完整 50 Hz 时间线上采样偏移 `1,3,...,19`，不是 v2 的 13 帧窗口。
导出严格加载 checkpoint 的 `pi`，包含 actor 及其归一化状态。
Transformer 使用真实流式推理，不使用重复当前目标的 `forward(obs_hist, goal)` 兼容路径。

ONNX 的输入为：

- `proprio`：float32 `[1,65]`，依次为 q29、dq29、机体系 gyro3、wxyz4。
- `reference`：float32 `[1,1334]`，730 维 goal 与 604 维规范模板。
- `previous_action`：float32 `[1,29]`，上一步原始策略动作，不是 Guard 限幅后的目标。
- `memory`：对应模型的历史或 KV；`step`：int64 `[1]`。
- 输出为 `actions`、`present_memory`、`observation`。

图内完成观测组装、坐标系转换、归一化、策略推理和历史更新。
MLP reset 后以第一帧填充整个历史；Transformer 清空 KV、位置索引归零。
每个 episode 必须保留流式状态。Transformer 在 8128 步执行 K 相位平移。它保留 KV 历史，无需周期 reset。详见连续 RoPE 验证。

Transformer 在每次激活后的首个有效策略步捕获一次
`yaw_alignment = robot_yaw - reference_yaw`，在控制器的推理副本中同步旋转当前参考
yaw 和未来世界系旋转，再由 ONNX 转入机器人机体系。源数据、局部速度、相对目标和
站立过渡使用的规范参考不变；不会每帧重置误差，后续动作中的真实转向仍然保留。
首次策略 STAND 同样对齐当前机器人朝向，ACTIVE 转 STAND 保留原对齐以避免目标跳变；
STAND 转跟踪重新捕获对齐。MLP 的输入和推理行为不变。
`native` 验证为 Transformer 独立构建对齐参考并与 ONNX 逐帧比较；原始训练到 ONNX
的 `export` 验证不变。不要以旧的 native 报告替代更新控制器后的回归检查。

目标关节角为 `default_q + action_scale * action`。
采用原代码的**无噪声评测契约：零关节校准偏移，不额外裁剪 actor 输出**。
训练采集存在 ±20 动作裁剪与随机校准，但不能把它们误当成无噪声 evaluator 的行为。
不接受运行时校准覆盖；原有 Guard 的关节限位、时效与急停等逻辑保持不变。

## 本机产物

默认产物根目录：`$HOME/holodeploy_data/supermimic_hour1`。

| 文件 | SHA-256 |
| --- | --- |
| 输入 `mlp_checkpoint_hour_1.pt` | `56e433ade3a34eb7b87c13b29537922091f88c15470b1ae7af47f23425df33cc` |
| 输入 `Transformer_checkpoint_hour_1.pt` | `efa0e06585c4116f02a744ba9e884e83d3d7b352e12348dc4ebb5c3999addca0` |
| `mlp/policy.onnx` | `cda4add8b3f2efae96b9e67ccd35859788a147497e7748ef034530685308ec76` |
| `transformer/policy.onnx` | `2158a369c6f930792c66d0c6d923e597248cc84129f3fd05a3737b1d7e67b4d2` |

每个模型目录包含 `manifest.json`、`clips/`、`verification/`。
manifest 记录训练来源、关节顺序、默认姿态、PD 参数、缩放、状态形状与模型哈希；
其契约同时嵌入 ONNX，运行时核对两者，拒绝不一致或未固定哈希的产物。
更换 checkpoint、ONNX 或参考动作后必须重新导出并重新验证，不复用旧报告。
大模型、训练快照、内部存储地址和视频不进入 Git。

## 导出与逐帧检查

从 HoloMotion 仓库根目录，使用 `train.env` 指定的解释器。
`training_dir` 应为对应训练任务的本地只读目录，内含 `specification.json`
与 `source_snapshot`，不能仅提供一份 `.pt`。
导出前会校验 checkpoint、完整快照清单及两个补充规范源文件的哈希。
MLP 和 Transformer 分别选择自己的训练目录。

```bash
source train.env
kind=mlp
checkpoint="$HOME/holodeploy_data/mlp_checkpoint_hour_1.pt"
expected=56e433ade3a34eb7b87c13b29537922091f88c15470b1ae7af47f23425df33cc
training_dir=/path/to/matching/training
artifact="$HOME/holodeploy_data/supermimic_hour1/$kind"
clips="$HOME/holodeploy_data/test_supermimic_holomotion"
"$Train_CONDA_PREFIX/bin/python" holodeploy/scripts/export_supermimic.py \
  --kind "$kind" --checkpoint "$checkpoint" --expected-sha256 "$expected" \
  --training-dir "$training_dir" --output "$artifact" --clips-dir "$clips"
"$Train_CONDA_PREFIX/bin/python" holodeploy/scripts/verify_supermimic.py export \
  --artifact "$artifact" --clips-dir "$clips" --output "$artifact/verification"
```

Transformer 替换 `kind=transformer`、checkpoint、期望哈希和训练目录后单独执行。
重新导出使用新产物目录，避免覆盖已验证版本。
不使用通用、不受限制的 pickle 反序列化。

参考 NPZ 要求显式 `fps=50`、`ref_dof_pos=[T,29]`、
`ref_global_translation=[T,1,3]`、`ref_global_rotation_quat=[T,1,4]`（xyzw）。
拒绝非有限值、未归一化四元数、已声明但不匹配的关节顺序。
本次七段动作没有关节名字段，因此显式假定既有 Unitree SDK 顺序并记录在 sidecar；
不将该假定泛化到其他数据。
导数与端点处理遵循训练源实现，预处理不修改原始 NPZ。

## 隔离构建与运行时检查

在 `holodeploy` 下执行：

```bash
export SUPERMIMIC_ARTIFACTS="$HOME/holodeploy_data/supermimic_hour1"
export LD_LIBRARY_PATH="$HOME/miniconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$HOME/miniconda3/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
bash scripts/build_supermimic.sh
export PYTHONPATH="$SUPERMIMIC_ARTIFACTS/bindings${PYTHONPATH:+:$PYTHONPATH}"
export HOLODEPLOY_RS_BIN="$SUPERMIMIC_ARTIFACTS/build-target/release/holodeploy-rs"
for kind in mlp transformer; do
  artifact="$SUPERMIMIC_ARTIFACTS/$kind"
  .venv/bin/python scripts/verify_supermimic.py native \
    --artifact "$artifact" --output "$artifact/verification" \
    --bindings "$SUPERMIMIC_ARTIFACTS/bindings"
  "$HOLODEPLOY_RS_BIN" model-check "configs/controllers/supermimic_$kind.yaml" \
    --robot configs/robots/unitree_g1.yaml --print-sha
done
```

构建使用独立 `CARGO_TARGET_DIR`，不覆盖 `bin/`、原 `rust/target/` 或 `.venv` 内的扩展。
上述 `miniconda3/lib` 是本机 C++ 库依赖；其他机器须使用自身匹配的运行库。
原安装扩展在源码新增注册后可能触发 source fingerprint 过期检查；
因此新功能必须显式选择新 bindings，而不是把旧扩展误当成本次构建。
上面的环境变量只在当前 shell 生效。

无动作 preflight 必须固定预处理动作哈希：

```bash
export SUPERMIMIC_CLIP="$SUPERMIMIC_ARTIFACTS/mlp/clips/arm_wave.npz"
export SUPERMIMIC_CLIP_SHA256=$(sha256sum "$SUPERMIMIC_CLIP" | cut -d' ' -f1)
"$HOLODEPLOY_RS_BIN" preflight configs/profiles/sim_supermimic_mlp.yaml --skip-dds
```

Transformer 使用自己的 `clips/` 和 `sim_supermimic_transformer.yaml`。
这些检查与本次运行使用 CPU ONNX Runtime；没有验证 Orin JP5、CUDA、TensorRT 或量化。
`model-check` 的静态输入计时仅为本机结构检查，不代表目标设备完整控制周期。

## 闭环仿真与可视化

仍在 `holodeploy` 下：

```bash
.venv/bin/python scripts/simulate_supermimic.py --kind mlp --clip arm_wave
.venv/bin/python scripts/simulate_supermimic.py --resume
```

第二条跑两个模型的全部七段动作，复用哈希匹配的已完成结果。
若默认目录已经有本次结果，第一条也要加 `--resume`，或指定新的 `--output`。
runner 自动选择产物目录中的 bindings，要求 export/native 两级 parity 报告通过且覆盖当前片段。
仅允许 `hal.kind=mujoco`，不会开启实机 DDS。

默认可视化入口：
`$HOME/holodeploy_data/test_supermimic_holomotion/supermimic_hour1/index.html`。
每个 `mlp|transformer/<clip>/` 包含：

- `simulation.mp4`：25 fps，960×544，显示模型、时间、FSM、高度、倾角和结果。
- `states.npz`：50 Hz 状态轨迹与关节误差；`profile.json`：解析后的本次配置。
- `summary.json`：原始/模型/预处理哈希、ACTIVE 覆盖、关节 RMSE、倒地阶段、异常、状态切换。
- `episodes/`：原生 recorder 输出；完整复现还需要固定哈希的 prepared NPZ 与 profile。

未覆盖用户原有根目录 `index.html`、`previews/` 或旧 v2 视频。
新参考特征是进程内扩展，并未加入 Frame/5 录制 wire 格式，不能只凭 episode 文件复现参考源。

## 验证边界与退出风险

仿真沿用 HoloDeploy 的 G1 43DOF MuJoCo 资产和 PD HAL，
不是训练的 MuJoCo-Warp / Unitree 执行器模型，也不是训练 evaluator 的参考状态 reset。
本入口 0.2 秒请求 standup，3.5 秒 activate；结束时请求原有 HOLD 并继续观察 4 秒。
SuperMimic 没有额外 standing policy，HOLD 请求沿用原 FSM 的 `STANDUP -> HOLD` 回站过程。

报告分别标记跟踪阶段与退出阶段倒地。判据是根高度低于 0.45 m 或基座倾角超过 45°，
仅为离线诊断指标，不改变运行时安全阈值。
`tracking_completed_without_fall` 只表示 ACTIVE 覆盖至少 99%、跟踪阶段没有触发倒地判据且没有运行异常；
`sequence_completed_without_fall` 还要求退出观察期不倒地。
两者都不是跟踪精度合格，也不证明动力学一致性或真机安全。

后续应独立核对训练动力学、起始状态、校准、站立策略和安全退出行为，
在固定配置下重新仿真，再单独验收目标设备时延。
任何实机动作仍需在执行前取得明确授权；本交付不启动实机。

## 真机部署（离线 clip，对齐 v2.0 的 real_g1 流程）

本节参考 `holomotion_v2_deploy.md` 的 real_g1 部署链路，为 SuperMimic 补上
真机（gantry 吊架）与 shadow（无输出）两条离线 clip 部署路径。
本节只覆盖离线动作回放。它的观测需要 1334 维预处理参考特征
（730 维 goal + 604 维规范模板），由 `export_supermimic.py` 离线生成。
实时源见文末「遥操（实时参考）部署」；不能把 v2 的 13 帧窗口直接送给 SuperMimic。

### 前置：最终模型（3 小时 checkpoint）导出

真机部署使用最终训练的 `checkpoint_final.pt`（不是首小时 `checkpoint_hour_1.pt`）。
两个训练目录分别下载到仓库根目录：

- `mlp_training/`（`checkpoint_final.pt` + `specification.json` + `source_snapshot`）
- `transformer_training/`（同上）

导出与逐帧验证流程与首小时完全一致，只是 checkpoint 路径和 SHA-256 不同：

```bash
# MLP
checkpoint="$HOME/holomotion/mlp_training/checkpoint_final.pt"
expected=f60252f60c8a8c415553d036a4ed3d6b89414ebd50a066ff9e0677e8fe0d9a2a
# Transformer
checkpoint="$HOME/holomotion/transformer_training/checkpoint_final.pt"
expected=5d8c9976bff80cf78915abb175f82a4271b301a12307e68879e92068583ba187
```

产物根目录：`$HOME/holodeploy_data/supermimic_final`，按 `mlp` / `transformer` 分子目录。
控制器配置 `configs/controllers/supermimic_{mlp,transformer}.yaml` 的默认 `model` /
`manifest` 已指向 `supermimic_final`；也可用 `SUPERMIMIC_{MLP,TRANSFORMER}_MODEL` /
`_MANIFEST` 环境变量覆盖。

最终模型 ONNX 与 SHA-256：

| 模型 | `policy.onnx` SHA-256 |
| --- | --- |
| MLP | `8b97edccf9aae4e20fdc8d65b8d85542d0cc2801bc048352648675057d6d806d` |
| Transformer | `bc866f1cd963b265867eaad14fbeea567307ac97084bcfd3eefb9ee91cf2d997` |

### 真机 profile

新增四个 profile，均对齐 v2 的 real_g1 结构（guard process 模式、remote e-stop
`select` / `L2+R2`、stand hold gains、pinned model、robot_stream、episode server 18081）：

| Profile | 用途 |
| --- | --- |
| `real_g1_supermimic_mlp_clip.yaml` | MLP，吊架离线 clip，`unitree_hg` 真机 HAL |
| `real_g1_supermimic_transformer_clip.yaml` | Transformer，吊架离线 clip |
| `real_g1_supermimic_mlp_shadow.yaml` | MLP，shadow 无输出，`shadow: true` |
| `real_g1_supermimic_transformer_shadow.yaml` | Transformer，shadow 无输出 |

关键差异（相对 v2）：`sources.clip` 使用 `supermimic_clip` 源，
`clip` 字段指向 `supermimic_final/{mlp,transformer}/clips/arm_wave.npz`，
且必须显式提供 `SUPERMIMIC_CLIP_SHA256`（prepared clip 的 SHA-256，fail-closed）。
无背包 clip/operator profile 默认配置公共 `controller.joystick`，摇杆行走见下节。

### 工作站无动作检查

```bash
cd <HoloMotion>/holodeploy
.venv/bin/holodeploy validate configs/profiles/real_g1_supermimic_mlp_clip.yaml
HOLODEPLOY_RS_BIN=.../build-target/release/holodeploy-rs \
  .venv/bin/holodeploy model-check configs/controllers/supermimic_mlp.yaml \
    --robot configs/robots/unitree_g1.yaml --print-sha
```

`model-check` 已对两个最终模型通过（CPU ONNX Runtime；MLP step 0.60 ms、
Transformer step 0.33 ms，预算 20 ms）。目标设备（Orin JP5 / TensorRT）时延
仍需单独验收，本机 CPU 结果不代表目标设备控制周期。

### 吊架真机（clip）启动顺序

```bash
# 1) 机器人挂吊架，双脚离地，遥控器 debug 模式（L2+R2）
# 2) 预检（只读，不发送动作）
holodeploy-rs preflight configs/profiles/real_g1_supermimic_mlp_clip.yaml

# 3) 终端 A：guard 拥有 lowcmd
holodeploy-guard run configs/profiles/real_g1_supermimic_mlp_clip.yaml --confirm-real

# 4) 终端 B：SuperMimic 运行，播放离线 clip
SUPERMIMIC_CLIP=~/holodeploy_data/supermimic_final/mlp/clips/arm_wave.npz \
SUPERMIMIC_CLIP_SHA256=$(sha256sum ~/holodeploy_data/supermimic_final/mlp/clips/arm_wave.npz | cut -d' ' -f1) \
holodeploy-rs run configs/profiles/real_g1_supermimic_mlp_clip.yaml --confirm-real
```

遥控器：`start` = 站起，`A` = SuperMimic 激活（clip 从第 0 帧播放），
`B` = hold，`L1` = damp，`select` 或 `L2+R2` = 急停。
clip 播放到末帧后保持最后一帧；退出 ACTIVE 会倒带。

### 公共摇杆行走（真机待验收）

无背包 v2、SuperMimic MLP/Transformer 的 clip/operator profile 共用独立的
基准 SuperMimic Transformer 行走策略。动作模式仍使用原来选定的模型，STAND
才使用行走模型；不是声称 MLP 本身已学会行走，也不是交还 Unitree 原生运控。
Guard 仍是唯一 LowCmd 写入者。原 `*_walk_clip.yaml` 继续兼容，无需额外开关。

必须同时部署新的 Rust policy、配置和启动器，只修改脚本不会产生行走能力。
机器人容器使用独立的 `HOLODEPLOY_JOYSTICK_MODEL` / `HOLODEPLOY_JOYSTICK_MANIFEST`，
默认 `/models/supermimic_final/transformer/{policy.onnx,manifest.json}`。
它们与 MLP/DR/AMP 主模型选择独立；两套模型都须通过 SHA pin 和 GPU provider 预检，
缺少行走模型时直接失败，不静默退回静态站立。

下面是会启动真实控制的命令，不能作为只读检查执行。须先完成真实网络预检、
吊架保护与现场停止准备，并在执行前明确确认；首次实机动作仍待现场验收。

```bash
./run_supermimic.sh mlp
```

- `start`：起立到 HOLD；`R1`：进入摇杆行走，先完成回站渐变再响应摇杆。
- 左摇杆前后/侧移，右摇杆转向；最大前进 0.25 m/s、后退/侧移 0.15 m/s、
  转向 0.3 rad/s，并保留加速度和参考朝向领先角限制。
- `A`：返回 clip（从头播放）；必须先松杆并等待步态指令速度归零，否则拒绝切换。
  这不是对真实机身速度的自动验收，现场仍需确认稳定。
- `B`：真正的 HOLD；准备阶段强制零速度，包括收到按键的同一 tick。
  播报“正在回站”，不再把 HOLD 准备误称为摇杆模式。
- `L1`、`select`、`L2+R2` 原有阻尼/急停不变；R1 在上述 profile 中统一进入摇杆模式，
  替代本 teleop profile 不使用的 DAgger takeover。
- VR 入口也走同一切换层：头显左摇杆点击在 STAND 和动作跟踪之间切换；跟踪有效时
  可用头显摇杆行走。头显数据失效不继续转发旧速度，实体遥控器仍可控制 STAND 行走。
- 切换默认渐变 1 s，并重置目标模型历史；进入渐变期间速度为零。返回动作模式还须
  原参考新鲜、松杆且步态指令速度收敛，不绕过原激活门禁。
- Transformer 保留原位置表，并周期平移 K 相位。连续 ACTIVE 不再受位置表总步数限制。有效历史窗口长度保持不变。

工作站 `scripts/simulate_supermimic_walk.py` 只接受 MuJoCo；参考窗口从 episode
录制数据读取，不依赖会过滤向量的状态接口。`verify_supermimic.py walk` 对照
固定 SHA-256 的训练源码编码器；原始训练路径不可用时可显式指定
`--training-dir`，仍验证源码哈希，不跳过检查。

实现与验证边界见 [RFC 0008](../../claw/rfc/0008-shared-joystick-controller.md) 和
公共摇杆验证记录。背包模型不自动启用此配置。

### shadow 无输出验证

```bash
UNITREE_NIC=enP2p1s0 holodeploy-rs preflight configs/profiles/real_g1_supermimic_mlp_shadow.yaml
holodeploy-guard run configs/profiles/real_g1_supermimic_mlp_shadow.yaml          # 终端 A
UNITREE_NIC=enP2p1s0 holodeploy-rs run configs/profiles/real_g1_supermimic_mlp_shadow.yaml --duration 60
curl -XPOST localhost:18081/events -d '{"event":"standup"}'   # 然后 "activate"
```

shadow HAL 不创建 lowcmd publisher，命令记录在 `joint_cmd/*`。

### 真机安全边界

- 用户已确认 SuperMimic 离线 NPZ 和 v2 遥操实机可用；本次修复未复跑这些实机流程，
  也不将既有成功结果作为下文新增 SuperMimic 遥操链路的验收。
- 吊架与 shadow 都必须先通过，且需现场确认吊架、控制权和急停后才可运行动作入口。
- `--confirm-real`、guard、watchdog、远程急停保留；静态 preflight 不能替代
  完整 DDS preflight，`--skip-dds` 不是真实动作启动的跳过选项。
- 回站（HOLD 退出）风险见上文「验证边界与退出风险」：SuperMimic 没有独立站立策略，
  回站沿用 FSM 的 `STANDUP -> HOLD`，已通过力矩连续交接 + 3 s 准备缓解，
  但首小时仿真中仍有个别长动作在回站阶段倒地，最终模型需重新仿真验证后再上机。
- 任何实机动作仍需在执行前取得明确授权。

## 遥操（实时参考）部署

本节为新增链路，不继承离线 NPZ 或 v2 实机成功的验收结论。
必须使用包含本次修复的新 Rust 二进制和 bindings；不要继续使用旧安装扩展。

### 实现与关键差异

```text
Operator XR → body_poses :6003 → HoloRetarget → reference_qpos :6002
  └─追踪状态/按钮/急停监督                    ↓
                              SuperMimic 22 帧窗口 → 1334 维规范参考 → ONNX
```

`sources.live.operator` 内嵌既有 `operator_xr` 的 `holomotion` 模式，负责头显会话、
骨架发布、追踪有效性、按钮和急停。它的 13 帧参考仅用于监督，**不会进入 SuperMimic 策略**。
独立的 `supermimic_live` 接收器订阅同一参考端点，重新构造 22 帧窗口。

- **604 维 template** 与离线 `reference_features()` 一致：单位机器人姿态、零速度/动作、
  默认关节的规范模板。参考 yaw 和未来旋转保持世界系；机器人姿态只在 ONNX 内应用一次。
- **730 维 goal** 使用偏移 1,3,...,19 的十个未来帧；线速度、关节速度采用中心差分，
  角速度采用相对四元数的最短旋转，跨 ±180° 不产生整圈尖峰。
- 仅接受 50 Hz。`blend_in_s` 必须为 0：只混合关节/root 而不重算 1334 维特征是错误的，
  不能用旧窗口 blend-in 掩盖激活失败。原有激活误差门控仍然保留。

### 遥操延迟

窗口包含过去一帧、当前帧、19 个未来帧及中心差分所需的尾帧，共 **22 帧**。
当前帧比最新接收帧落后 **20 帧 = 400 ms**，不是旧说明中的 380 ms。
这还不包含头显、重定向和网络耗时；启动或追踪恢复后，需先通过 XR 的窗口门控，
再填满 SuperMimic 窗口，不能把 400 ms 当作启动准备时间。

### 真机 profile

| Profile | 用途 |
| --- | --- |
| `real_g1_supermimic_mlp_operator.yaml` | MLP，吊架实时遥操 |
| `real_g1_supermimic_transformer_operator.yaml` | Transformer，吊架实时遥操 |
| `real_g1_supermimic_mlp_operator_shadow.yaml` | MLP，实机状态输入但无 lowcmd 输出 |
| `real_g1_supermimic_transformer_operator_shadow.yaml` | Transformer，实机状态输入但无 lowcmd 输出 |

`SUPERMIMIC_LIVE_ENDPOINT` 同时配置监督器与参考源，默认 `tcp://127.0.0.1:6002`。
若修改端点，必须同步修改 sidecar 的配置。部署 plan 会识别内嵌 XR，并声明
`operator-xr` / `holoretarget` 依赖；直接运行 `holodeploy-rs run` 不会自动启动 sidecar。

### 无动作验证与仿真

```bash
holodeploy-rs validate configs/profiles/real_g1_supermimic_mlp_operator.yaml
holodeploy-rs plan configs/profiles/real_g1_supermimic_mlp_operator.yaml

# 先按上文隔离构建并设置 PYTHONPATH，使用新的 bindings。
.venv/bin/python scripts/simulate_supermimic_live.py \
  --kind mlp \
  --clip "$HOME/holodeploy_data/test_supermimic_holomotion/arm_wave.npz" \
  --artifacts "$HOME/holodeploy_data/supermimic_final" \
  --output "$HOME/holodeploy_data/supermimic_live_validation"
```

Transformer 单独更换 `--kind`。仿真脚本仅允许 MuJoCo；PUB 使用随机 loopback 端口，
不占用真实 sidecar 的 :6002。手动 tick 按墙钟 50 Hz 节拍，考虑 400 ms 参考延迟，
结束后停止参考发布并检查回到 HOLD。输出目录不得已经存在，避免覆盖旧证据。
`summary.json` 要求 ACTIVE 覆盖、无异常、无倒地并最终到 HOLD；只停在 HOLD 从未激活不会通过。

目标设备先运行完整 preflight，再在独立 shadow 会话验证头显、推理、追踪丢失和恢复。
shadow 不放宽原有激活误差门控，需要使用与当前机器人姿态接近的参考。
任何有动作的会话仍须先确认控制权释放、吊架、急停，并在启动前单独授权；本说明不是启动授权。

### 遥操安全边界

- 追踪失效、参考超时或窗口被重置时，不再向策略提供旧特征；ACTIVE 中请求现有 HOLD 路径，
  锁定自动恢复。HOLD 准备可能先在 STAND 中运行策略，再交接 guard；不等于立即零力矩。
- SuperMimic 控制器额外拒绝 `reference_stale`，即使时间戳是当前时间。保护性急停/damp 不被过滤。
- 恢复后必须重新填窗并由操作者重新激活。头显左摇杆点击按既有逻辑在 HOLD→STAND→遥操之间切换；
  双摇杆按住急停、遥控器 B/HOLD、L1/damp 等原有保护保留。
- 不复用 v2 的短时冻结和 KEEP 保持路径；此次实现选择更保守的掉线退出遥操。
- 本次修复的测试与未验收项见 验证记录。
  软件测试和仿真不代表真实头显、目标设备时序或真机安全已验收。
- 任何实机遥操仍需执行前取得明确授权。

行走后播放离线动作见[简明操作说明](joystick_replay.zh-CN.md)，包含 HEFT 8/64 帧与 v2。
