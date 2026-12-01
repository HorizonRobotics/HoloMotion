# Operator teleop stream — holodeploy.operator_teleop/1

English | [简体中文](operator_teleop.zh-CN.md)

Raw XR input used by the HoloMotion reference path. Implemented in
`rust/crates/hd-io/src/operator/teleop.rs` and consumed for retargeting.
Grasp and analog fields remain in the wire layout; their presence does not mean
the current body session starts hand drivers or external recording services.
The wire packet is byte-compatible with the skeleton part of holomotion_vr/5.

ZMQ PUB defaults to `tcp://127.0.0.1:6003`, topic `body_poses`, numpy-over-ZMQ v1.
Fields in order: body_poses f32[24,7] (position xyz, quaternion xyzw), frame_seq
and sample_t_ns and mono_ns i64[1], coordinate_space and tracking_valid u8[1],
grip_left/right and trigger_left/right f32[1], controller_analog f32[2,4] (each
row: trigger, grip, primary_x, primary_y). SDK raw coordinate space is preserved.

Publish each new valid body sample at its input rate, not an invented fixed rate.
Invalid/stale body tracking produces tracking_valid=0 heartbeats at 10 Hz by
default. Controller analogs require fresh connected input and are otherwise zero;
body tracking validity does not gate fresh hand grasp. Existing hand arming,
freshness, current limits and command gates remain in force.

Configuration is source.teleop_stream.{enabled,endpoint,mode,topic,heartbeat_hz}.
HoloMotion requires the stream and additionally uses holomotion.reference_*;
For compatibility only, absent teleop_stream in HoloMotion falls back to its
former holomotion.skeleton_* configuration.
Info advertises teleop_contract_version; legacy Rust imports through operator::holo
remain aliases. Codec/golden tests in operator/holo_tests.rs still verify the exact
packet.
