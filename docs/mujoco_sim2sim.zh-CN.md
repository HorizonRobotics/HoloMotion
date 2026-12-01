# Sim2Sim 验证

[English](mujoco_sim2sim.md) | 简体中文

HoloMotion-1.5 的三阶段训练及评测、部署入口见[复现指南](holomotion_1_5_training.zh-CN.md)。

考虑真机部署前，先用 MuJoCo 和自己重定向的参考动作检查导出的策略。此流程不要求固定的基准数据集。

安装训练环境后，从 HoloMotion 仓库根目录下载完整的 [HoloMotion-2 动作跟踪模型包](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v2.0.0)，保存到 `checkpoints/HoloMotion_motion_tracking_model_v2.0.0/`：

```bash
ONNX_PATH=checkpoints/HoloMotion_motion_tracking_model_v2.0.0/exported/model_10500.onnx \
MOTION_NPZ_PATH=/path/to/retargeted_motion.npz \
  bash holomotion/scripts/evaluation/eval_mujoco_sim2sim.sh
```

在模型运行目录中保留配套训练配置 `config.yaml`。`ROBOT_XML_PATH` 可覆盖默认 G1 29 自由度场景。`HEADLESS=true` 选择无界面录制；`RECORD_VIDEO=false` 关闭录制。命令末尾的 Hydra 参数可选择 `link_eval` 控制点。

例如，在命令末尾添加 `link_eval.mask_mode=custom` 和 `'link_eval.active_link_names=[pelvis]'`，检查仅骨盆控制。控制点选择、HDF5 定量评测和输出定义见[评测指南](evaluate_motion_tracking.zh-CN.md)。

观看单条动作不能得到完整数据集分数；仿真成功也不代表已通过真机安全验证。
