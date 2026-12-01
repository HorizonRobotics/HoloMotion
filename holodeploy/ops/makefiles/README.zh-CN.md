# 部署 Makefile

[English](README.md) | 简体中文

此部署支持 HoloMotion v2 身体控制和 VR。历史文档可能描述当前 HoloMotion
范围之外的组合。当前指南：[v2 部署](../../docs/controller/holomotion_v2_deploy.md)。

| 位置 | 模板 | 入口 |
| --- | --- | --- |
| 工作站检出目录 | `Makefile.workspace` | `rust-build`、`rust-py`、`sim`、`preflight`、`orin-jp5-cross`、`orin-sync` |
| Orin 上 `current` 旁的基础目录 | `Makefile.operator-holomotion-g1` | `prepare`、`policy-check`、`retarget-check`、`run`、`record`、`status`、`stop` |

```bash
cp ops/makefiles/Makefile.workspace Makefile
# On the Orin deployment host:
cd ~/ws/holodeploy
cp current/ops/makefiles/Makefile.operator-holomotion-g1 Makefile
```

请更新之前复制的 Makefile：修改模板不会自动改变用户已有的副本。
`common.mk` 解析不可变的当前部署包；`orin-jp5.mk` 提供受支持的身体控制动作。
`run`／`record` 需要交互式 START，以及常规 guard、预检和所有权检查。
`record` 表示运行时状态片段，不是外部相机采集。
`start` 是 `run` 的别名；准备阶段默认使用 `MODE=run`。
旧版 `Makefile.replay-holomotion-g1` 会明确拒绝执行，请改用离线 v2 片段配置。
