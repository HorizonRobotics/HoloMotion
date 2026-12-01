[English](joystick_replay.md) | 简体中文

# 先行走，再播放离线动作

先确认现场入口已部署，运行时、模型 pin 和参考动作均通过预检。混合模型测试包使用 `~/ws/holodeploy/mixed-models.sh`，四条命令统一选择 `hist8`、`hist64` 或 `v2`。

保护设施、安全员和急停就绪后，在机器人上执行：

```bash
~/ws/holodeploy/mixed-models.sh hist8 prepare-control
~/ws/holodeploy/mixed-models.sh hist8 preflight
# 终端 A
~/ws/holodeploy/mixed-models.sh hist8 guard
# 终端 B
~/ws/holodeploy/mixed-models.sh hist8 run
```

`prepare-control` 会释放原生运控，可能失去原生支撑：先确认吊架可靠承重，再输入 `START`。它不会启动 guard。随后完整 preflight 必须通过；两个终端启动也需输入 `START`。

1. 按 `start` 起身，等待进入 HOLD。
2. 按 `R1` 进入摇杆模式，等待过渡完成。左摇杆前后/侧移，右摇杆转向。
3. 松开两个摇杆，确认机身站稳，再按 `A` 从头播放所选动作。行走未停止或过渡未完成时会拒绝切换。
4. 按 `R1` 返回行走。`B` 请求 HOLD，`L1` 进入阻尼，`select` 或 `L2+R2` 急停。

行走使用独立的公共 Transformer；replay 使用选定的 8 帧、64 帧或 v2 tracker。预检同时检查两套模型；缺少行走模型会报错。当前本机离线链路不需要 UTC 校时。

停止时先用遥控器停止动作，再停终端 B，最后停终端 A。换 replay 模型时，先停两个进程，再统一替换 `hist8`。

实验入口 `sim_supermimic_heft_walk.yaml` 和 `sim_holomotion_v2_walk.yaml` 用所选 tracker 本身跟踪步态，与上述公共行走入口分开。前进和转向仿真不代表全方向行走通过：本次检查点的后退/侧移仍偏弱。见仿真记录。
