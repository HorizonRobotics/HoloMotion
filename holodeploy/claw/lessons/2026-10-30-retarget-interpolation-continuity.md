# 2026-10-30 Rust 遥操参考重采样连续性

本页主体记录初次本地修复。后续已完成 Orin 无动作验证并部署新包，见
部署记录；真实头显及实机动作仍未验收。

- 状态：代码已修复，离线单元与本地 IPC 验证通过；真机效果未验收。
- 适用范围：`holodeploy-retarget-rs`，`interp_delay_ms > 0`（默认 30 ms）。
  Python sidecar 不使用这里的插值时钟，本次没有修改 Python 后端。
- 源码：`rust/crates/hd-retarget-sidecar/src/core.rs`。
- 回归：`rust/crates/hd-retarget-sidecar/tests/core_logic.rs`。

## 症状与已确认根因

用户反馈真机遥操效果差，但尚未提供具体启动命令、运行日志或症状分类。
以下是源码和合成输入确认的缺陷，不能据此认定它们就是该现场问题的全部根因。

1. 插值时钟收集满 16 帧前使用最新帧，满 16 帧后立即切换到延迟 30 ms 的
   参考，没有记录上一次实际选择的采样位置。50 Hz 匀速输入 `pelvis_x = 0.01 * seq`
   下，第 15 号样本到达时参考从 0.140 m 倒退到约 0.135 m。输入本身没有倒退。
   时钟重新拟合或从最新帧回退路径恢复时，也缺少防止重放旧采样位置的约束。
2. 坐标系变化只重置 IK，没有清除 `FrameClock` 的旧坐标骨架。在已有 40 帧的
   测试中，新坐标系第 40 号样本到达后仍输出旧坐标系第 38 号附近的插值结果。
3. 无效追踪包原先不进入插值时钟；如果无效包和恢复包都在两次 tick 之间到达，
   tick 只看到最终有效状态，旧插值历史未清理，同样继续使用中断前的第 38 号数据。

修复前新增的前三项回归均失败；修复后全部通过。这里的合成骨盆位移是用于
暴露采样次序的测试信号，不是发给机器人的动作。

## 修复

- 在插值时钟内记录已选采样位置，包括尚未拟合或缺少右侧样本时使用的最新帧。
  同一连续流只允许采样位置向前推进；延迟时钟未追上时暂时重复，不外推动作。
- 约束的是采样时间次序，不是关节值或移动方向；真实人体反向运动仍原样跟踪。
- 追踪无效、序号回退、坐标系变化时清除旧历史及游标。即使 IK 配置为不因
  坐标变化而 reset，也不能把不同坐标系的骨架一起插值。
- 保留真实 `source_frame_seq`，不改协议字段、帧率、插值延迟、stale 超时、Guard、
  watchdog、模型权重或任何真机激活门控。

## 离线验证

在 `deployment/holodeploy` 下执行，使用已安装的 Rust 工具链；本机链接环境：

```bash
export LIBRARY_PATH="$HOME/miniconda3/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$HOME/miniconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo test --offline --locked --manifest-path rust/Cargo.toml \
  -p hd-retarget-sidecar --test core_logic --test wire_format --test e2e
```

- `core_logic`：14 项通过，包含新增 6 项回归：启动回跳、坐标隔离、tick 间追踪
  中断、24/48/50/72/90 Hz 的抖动与丢样、真实运动反向、会话重启。
- `wire_format`：4 项通过，线格式及现有 Python golden bytes 不变。
- `e2e`：5 项通过，使用临时目录 IPC / 随机 loopback 端口，覆盖真实 Rust IK、
  50 Hz 发布、过期停止、初始化错误及子进程退出，不连接机器人。
- 全 crate 测试的既有 `synth::tests::matches_python_standing_pose` 因缺少
  `rust/crates/hd-retarget/tests/golden/data/holoretarget_v141.json` 失败；没有生成
  替代基准或修改该测试。显式跳过该项后，其余 28 项通过（5 库测试、14 核心逻辑、
  5 IPC/进程测试、4 线格式测试），不能将全量结果描述为全绿。
- `git diff --check` 通过。

跳过已确认缺少 fixture 的单项后复查命令：

```bash
cargo test --offline --locked --manifest-path rust/Cargo.toml \
  -p hd-retarget-sidecar -- --skip synth::tests::matches_python_standing_pose
```

首次 `--offline` 因本机缺少已锁定的 `base64 0.22.1` 缓存失败；用 `--locked`
下载后继续，未修改 Cargo.lock 或依赖版本。

## 验证边界与后续

未运行 MuJoCo、真实头显、Orin shadow 或真机动作，未替换现场可执行文件。
不能把这些离线测试当作平衡、延迟或真实动作质量的验收。
须先确认现场使用 Rust 还是 Python sidecar、实际 profile、模型、启动命令，
并取得相应时段日志；再验证源端新样本率、重定向时延、参考窗口延迟及推理预算。
后续真机动作仍须先通过无动作检查，并取得紧邻执行前的明确授权。
