# Operator 遥操作流 — holodeploy.operator_teleop/1

[English](operator_teleop.md) | 简体中文

供 HoloMotion 参考路径使用的原始 XR 输入。
实现位于 `rust/crates/hd-io/src/operator/teleop.rs`，用于重定向。
抓握和模拟量字段保留在传输布局中；字段存在不代表当前身体会话会启动
手部驱动或外部记录服务。数据包在字节层面与 holomotion_vr/5 的骨架部分兼容。

ZMQ PUB 默认地址为 `tcp://127.0.0.1:6003`，主题为 `body_poses`，
使用 numpy-over-ZMQ v1。字段顺序：body_poses f32[24,7]（位置 xyz、四元数 xyzw），
frame_seq、sample_t_ns、mono_ns 均为 i64[1]，coordinate_space、tracking_valid
均为 u8[1]，grip_left/right、trigger_left/right 均为 f32[1]，
controller_analog 为 f32[2,4]（每行：trigger、grip、primary_x、primary_y）。
保留 SDK 原始坐标空间。

每个有效身体采样按其输入速率发布，不人为指定固定速率。
无效／过期身体跟踪默认以 10 Hz 发布 tracking_valid=0 心跳。
控制器模拟量需要新鲜、已连接的输入，否则置零；身体跟踪有效性不限制新鲜的
手部抓握输入。既有手部使能、新鲜度、电流限制及命令检查保持生效。

配置为 source.teleop_stream.{enabled,endpoint,mode,topic,heartbeat_hz}。
HoloMotion 必须使用该流，且额外使用 holomotion.reference_*。
仅为兼容：HoloMotion 缺少 teleop_stream 时，回退到原来的 holomotion.skeleton_* 配置。
Info 公布 teleop_contract_version；通过 operator::holo 的旧 Rust 导入仍保留为别名。
operator/holo_tests.rs 中的编解码／黄金测试继续验证准确的数据包。
