[English](holomotion_v2_deploy.en.md) | 简体中文

# HoloMotion-2：本体部署

本迁移保留 G1 29-DoF 本体控制、离线 clip、Operator XR → HoloRetarget →
`reference_qpos` 的 VR 链路，以及运行时状态 episode。

> **尚未完成真机地面部署验收。** 2026-10-27 增加有界 STAND 准备与力矩连续交接，
> 无背包 MuJoCo 的六个 HOLD 切换时刻均稳定到 30 s；见验证记录。
> 这不是任意动作、负载或真机的稳定性保证。STAND 仍运行策略，Guard HOLD 才停止策略；
> `last_fault=None` 仍不代表没有倒地。真机必须先在吊架支撑下逐阶段验收。

如果要使用实时遥操，先[在 Pico 上安装 Operator](../teleop/operator_xr.zh-CN.md#在-pico-上安装-operator)。

## 公共摇杆模式

无背包 real clip/operator profile 已接入公共 `controller.joystick`：动作跟踪仍用
HoloMotion-2 link policy；STAND 改用独立的基准 SuperMimic Transformer 行走策略。
遥控器 `R1` 进入摇杆模式，左杆平移、右杆转向；operator profile 原有 `A=stand` 保留。
头显左杆点击可从 STAND 返回跟踪，须先松杆、等待过渡结束并通过参考新鲜度门禁。
离线 clip 用 `A` 返回动作；`B` 回 HOLD，`L1` 阻尼和原急停按键不变。

这不是 Unitree 原生运控交接；需要同时加载并预检两套模型，不能只替换启动脚本。
机器人容器通过 `HOLODEPLOY_JOYSTICK_MODEL` 和 `HOLODEPLOY_JOYSTICK_MANIFEST` 单独配置行走模型和清单。两套模型都须通过 SHA-256 与 GPU 后端预检。首次真机测试按本页吊架与现场停止流程执行。
目前有短时 MuJoCo 验证，未完成真机行走验收；背包 profile 不自动启用。

## FK 与坐标系

- Controller：`configs/controllers/holomotion_v2.yaml`，`kind: holomotion_link`。
- 输入：13 × 36 reference window；当前行 1，观测读取未来行 2–6；1378 维 actor observation。
- 观测 FK 来源：HoloMotion 根目录的
  `assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0.urdf`，与标准 HoloMotion-2 training FK 来源一致。
- `scripts/export_holomotion_link_fk.py` 使用官方 `URDFParser` 导出静态链，使用
  `SharedLinkFK` 和 `build_link_observation` 生成独立数值基准；JSON 记录资产路径与 SHA256。
- MuJoCo 物理模型不变。观测 FK 和物理碰撞/惯性资产有不同职责，不应把仿真 MJCF 当作训练 FK。
- motion-entry 捕获 `yaw(robot) - yaw(reference_current)`，本次激活期间锁定；reset、进入/退出
  STAND 时重新捕获，不逐 tick 追随。STAND→live 且 reference stale 时冻结在最后使用的参考姿态，
  包括尚未完成的站姿过渡，不跳到默认站姿。
- 对齐以当前 reference root 为中心：
  `target_pos = inv(robot_quat) * yaw_alignment * (future_world_link - current_ref_root)`；
  `target_quat = inv(robot_quat) * yaw_alignment * future_world_link_quat`。
- 这里确定的是标准 HoloMotion-2 FK；尚未取得该 ONNX 对应训练运行的原始配置，不能据此证明其完整训练血缘。

## STAND 过渡

以下描述 HoloMotion-2 适配器自身的 STAND（未配置公共 joystick 时，例如原 sim profile）。
上述 real profile 使用独立行走模型，切换会重置目标模型历史，并对关节命令渐变 1 s。

`stand_blend_s: 1.0` 控制 ACTIVE→STAND 的参考过渡时间，必须有限且大于零。
保存切换前的完整 13 帧窗口，而不是只保存当前帧：根位置、倾斜和关节参考用 smoothstep 平滑，
四元数使用最短弧归一化插值；未来帧按 `reference_fps` 提前进入过渡，时长按 `control_hz` 推进。
去除当前参考的 yaw 时同步旋转未来根位移和朝向，保留窗口内的相对运动。
从 HOLD 首次进入 STAND 没有已执行参考，直接使用默认站姿；重复 STAND 不重启过渡。
切换保留 KV cache，不靠裁剪策略输出或放宽安全限值来消除跳变。

## 连续 RoPE 历史

HoloMotion-2 在 `rope_max_seq_len - rope_reset_margin` 触发坐标平移。
当前模型边界为 8128，缓存长 32。
新位置为 `32 + step % 32`；仅旋转缓存 K，V 保留。
环形写槽、参考、上一动作与运行模式保持连续。
`rope_theta: 10000.0` 对应当前固定 SHA 的导出模型。
真实激活/reset 仍按原规则初始化策略状态。

录制包含 `rope_rollovers`、`rope_position_shift`、`rope_rollover_s`。
`rope_resets` 保留为原有计数，HoloMotion-2 周期边界不再增加它。
模型权重或 RoPE 布局更换时须重新验证。
本机数值与长时仿真见验证记录。

## 普通 HOLD 的地面退出

HoloMotion-2 仿真及真实部署 profile 显式设置 `runtime.hold_prepare_s: 3.0` 和
`guard.hold_torque_continuity: true`。两项通用默认值是 0 / false，HoloMotion-1（1.4.1 版） 保留原版切换。

1. 收到普通 `hold` 后，先使用策略的 STAND 参考收敛站姿；日志明确显示准备阶段仍在运行策略。
2. 固定 3 s 后向独立 Guard 发送 HOLD，进入原有 STANDUP 插值，并停止策略推理。
3. 原有站立过渡默认再持续 3 s，随后进入真正的静态 HOLD；因此通常在请求后约 6 s 完成。

重复 HOLD 不延长期限。成功恢复 teleop 或显式请求 STAND 可以取消准备；被拒绝的 activate 不会取消停止请求。
急停、damp、zero_torque、模型异常、IPC 断连和 watchdog 保持原有立即保护路径，不等待准备。
控制器不支持 STAND 时直接使用原 Guard HOLD，并记录原因。

高刚度站立 PD 不能直接复用低刚度策略的位置目标，也不能在换增益时直接把目标重置为实测值：
两种方法分别可能放大或撤掉原来的支撑力矩。Guard 以当前状态计算上一有效命令的 PD 力矩，
先限制到电机 effort，再换算新站立增益下的插值起点：

```text
tau_previous = clamp(kp_previous * (q_previous - q)
                     + kd_previous * (dq_previous - dq) + tau_ff, -effort, effort)
q_start = q + (tau_previous + kd_stand * dq) / kp_stand
```

仅对正 `kp_stand` 使用上述换算；其他关节保留实测位置。后续关节限位、增益限幅、
站立力矩限幅和安全状态检查不变，安全限制优先于力矩连续。此修复没有更改 ONNX 权重或最终 HOLD 姿态。

`sim_holomotion_v2.yaml` 与官方 `sim_holomotion_v141.yaml` 均使用无背包机器人。
明确带 `_backpack` 的历史 profile 不属于本次无负载验收。

## 工作站：无动作检查

```bash
cd <HoloMotion>/holodeploy
make rust-build
.venv/bin/holodeploy validate configs/profiles/sim_holomotion_v2.yaml
.venv/bin/holodeploy preflight configs/profiles/sim_holomotion_v2.yaml
.venv/bin/holodeploy model-check configs/controllers/holomotion_v2.yaml --robot robots/unitree_g1.yaml --print-sha
```

`validate`、HoloMotion-2 `model-check`、HoloMotion-2 `preflight` 转发原生 Rust CLI，不走冻结的 Python controller registry。
可以用 `HOLODEPLOY_RS_BIN` 指定新编译的二进制；找不到原生程序就失败，不回退到不支持 HoloMotion-2 的实现。
`validate` 不代替 `preflight`。预检使用正式 clip loader 检查每个离线动作文件的可读性、
数组格式、有限值、FPS 和关节数量；仍需另行检查动作幅度、顺序语义和物理可执行性。
仿真允许 CPU；真实硬件 profile 仍拒绝 CPU-only、GPU 库不可用和 CPU fallback。
HoloMotion-2 的 `providers` 使用 `cpu` / `cuda` / `tensorrt` 字符串别名；列表、映射、数字等非法类型
会明确失败，不会默默改用 CPU。

模型默认 `models/model_10500.onnx`，配置保留 SHA256 pin 和 `require_pinned_sha256`。
Linux 主机若缺少 `CXXABI_1.3.15` 或链接器找不到 `libstdc++`，可在本次 shell 中指定已安装的
较新 C++ 库目录到 `LD_LIBRARY_PATH` / `LIBRARY_PATH`，不要修改系统库。

## MuJoCo

Rust 源码变化后必须重编 Python 扩展，旧扩展不能验证新代码：

```bash
make rust-py
HOLODEPLOY_DATA=/tmp/holodeploy-v2-sim .venv/bin/holodeploy run configs/profiles/sim_holomotion_v2.yaml --duration 6
```

`make sim`、`make sim-smoke` 默认选择 HoloMotion-2；`make session` 只接受 MuJoCo/null HAL，不会自动附加
`--confirm-real`。仿真可视效果不等于观测数值一致或真机验收。

### 实时遥操仿真

`configs/profiles/sim_holomotion_v2_operator.yaml` 复用无背包 HoloMotion-2 模型及 HOLD 修复，
将离线 clip 替换为 Operator XR → HoloRetarget → reference window。HAL 固定为 MuJoCo，
不连接真机 DDS；仿真按墙钟推进，脚本只站起，不自动进入遥操。此入口不需要 `--confirm-real`。

先启动 Rust retarget sidecar（只收发参考，不驱动机器人）：

```bash
cargo run --release --manifest-path rust/Cargo.toml -p hd-retarget-sidecar -- \
  --config configs/retarget/holoretarget.yaml
```

另一个终端完成预检并启动仿真，再把头显连接到工作站的 `holodeploy-v2-sim` 会话：

```bash
.venv/bin/holodeploy preflight configs/profiles/sim_holomotion_v2_operator.yaml
HOLODEPLOY_VIEWER=true .venv/bin/holodeploy run configs/profiles/sim_holomotion_v2_operator.yaml
```

头显左摇杆点击并释放依次进入策略 STAND、遥操，再次点击返回 STAND；STAND 仍运行策略，
不是 Guard HOLD。当前默认参考丢失处理是 freeze 后 KEEP，也不是 Guard HOLD。
没有头显时可使用[开发用 loopback 头显](../teleop/holomotion_vr_teleop.zh-CN.md#开发用-loopback-头显)，
应使用本节 HoloMotion-2 profile，不能把合成输入当成真实设备验收。

为单独验证遥操退出到真正的 HOLD，可把上面的仿真启动命令改为：

```bash
HOLODEPLOY_VIEWER=true .venv/bin/holodeploy run configs/profiles/sim_holomotion_v2_operator.yaml \
  --set 'sources.script.steps=[{t: 0.2, events: [standup]}, {t: 20.0, events: [hold]}]' \
  --duration 35
```

应在 20 s 前实际进入遥操；普通 HOLD 请求后约 6 s 才完成策略停止及 Guard 插值。
观察到 35 s，检查实际状态、骨盆高度和倾斜，不只看 `last_fault` 或 ACTIVE episode 的结束时间。
另测参考中断、恢复及急停，仿真通过后仍需 shadow 和吊架验证，不能直接当作地面部署许可。
本次合成头显链路和 HOLD 结果见2026-10-28 仿真记录，不代表真实设备已验收。

## Orin JP5

```bash
bash ops/build/orin_jp5_cross.sh
HOLODEPLOY_BIN_DIR=.tools/orin-jp5-bin \
HOLODEPLOY_MODELS=models/model_10500.onnx \
bash ops/runtime/sync_payload.sh unitree@<ORIN_IP>
```

只编译/同步保留的 runtime、guard、retarget、voice；不再选择已经删除的 hand/collect/video crates。
容器模型路径默认 `/models/model_10500.onnx`，可显式设置 `HOLOMOTION_V2_MODEL`。

`ops/runtime/orin_jp5_container.sh` 的 model-check/preflight/shadow 也选择 HoloMotion-2；DDS 检查前
按控制 IP 解析网卡，不再固定 eth0。当前辅助脚本的 `compare` 明确拒绝运行：
尚未实现 HoloMotion-2 的 TensorRT golden 比对，旧 HoloMotion-1（1.4.1 版） checker 的成功不能作为 HoloMotion-2 验收。
交叉构建和同步不再附带这个旧 checker。辅助脚本默认使用与 session 相同的 teleop 镜像；
已有机器需要重新构建/同步，不能复用旧 payload 和镜像标签当作新代码。

在 Orin 部署目录复制一次新的 Makefile；已有旧副本需要更新：

```bash
cd ~/ws/holodeploy
cp current/ops/makefiles/Makefile.operator-holomotion-g1 Makefile
make prepare
```

`prepare` 检查 binary checksum、容器身份、TensorRT、retarget 与原生只读 preflight。NTP 状态和已有 UTC 审核结果只作诊断元数据。当前单机本体控制与状态记录不要求 UTC 对齐；动作播放、参考新鲜度、guard IPC 和 watchdog 使用单调时间。
`make policy-check` 保留 shadow/no-writer 分类和 PASSIVE 检查，使用 HoloMotion-2 profile。

**以下是真机动作入口，不属于无动作检查；仅在操作者现场确认吊架、控制权和急停后运行：**
`make run` 为本体 VR；`make record` 增加运行时状态 episode。
`make start` 是 `make run` 的别名。所有动作入口保留交互 START、控制权交接、guard、watchdog、
远程急停和 `--confirm-real`；未通过准备或授权不会启动本体。`make stop` 只停止 owned session。
本次代码处理不代表真机已验证，未运行任何真机动作命令。

授权后的本体启动先执行 `preflight --skip-dds` 静态检查，通过后才允许 prepare-control，
随后仍须执行完整只读 DDS preflight，确认没有其他 LowCmd 消息才能启动 guard/policy。
静态预检不能替代完整预检，也不能把 `--skip-dds` 作为真实动作启动的跳过选项。
即使静态检查通过，模式释放仍可能撤掉原厂支撑，现场吊架和急停必须先准备好。

本轮工作站修复及证据见部署可靠性修复记录。
尚未完成 Orin/TensorRT、无输出 shadow、吊架急停/watchdog 和承重测试前，不应直接地面动作部署。

离线动作使用 `real_g1_holomotion_v2_clip.yaml`，对应无输出版本为
`real_g1_holomotion_v2_shadow.yaml`；VR 对应
`real_g1_holomotion_v2_operator.yaml` / `real_g1_holomotion_v2_operator_shadow.yaml`。

## 重新生成数值基准

从 HoloMotion 根目录，使用训练解释器：

```bash
source train.env
"$Train_CONDA_PREFIX/bin/python" holodeploy/scripts/export_holomotion_link_fk.py
"$Train_CONDA_PREFIX/bin/python" holodeploy/scripts/export_holomotion_link_fk.py --check
cd holodeploy/rust
cargo test --offline -p hd-adapters -p hd-controllers --lib
```

基准覆盖随机关节、非零 reference/robot yaw、移动的未来 root、ONNX joint-order permutation。
若更换训练 FK 资产，需要显式 `--asset`、重新生成基准并重编 runtime/扩展，不能仅换 MuJoCo MJCF。

行走后播放离线动作见[简明操作说明](joystick_replay.zh-CN.md)，包含 HEFT 8/64 帧与 HoloMotion-2。
