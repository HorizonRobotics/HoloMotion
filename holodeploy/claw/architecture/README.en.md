# HoloMotion body deployment architecture

English | [简体中文](README.md)

This directory describes the HoloMotion v2 body extraction. Supported scope and on-site operation follow the [v2 deployment guide](../../docs/controller/holomotion_v2_deploy.en.md); implementation details are in the [detailed architecture](details.md). A historical review is neither the current feature list nor an acceptance result.

## Main path

```text
Offline clip -------------------------+
Operator XR -> HoloRetarget -> qpos ---+
                                      v
Reference window -> HoloMotion controller -> Guard -> Unitree HAL -> G1 body
                           |
                           v
                    State episode / diagnostics
```

- The default controller is `holomotion_link`, using the no-payload G1 v2 profile.
- Reference windows use robot joint order; runtime root quaternions use wxyz.
- Native Rust policy handles references, inference and recording. The independent guard owns the real HAL and LowCmd writer.
- MuJoCo uses `hd-py` and the Python HAL, sharing the Rust controller and guard abstraction.
- The v1.4.1 controller is retained for reference; its models and observations cannot be mixed with v2.
- The SuperMimic live entry uses a separate 22-frame canonical reference and embedded XR supervision, without reusing the v2 policy window. Reference loss requests bounded HOLD and requires reactivation; see [RFC 0006](../rfc/0006-supermimic-live-reference.en.md).

## Current boundaries

The body entry starts only the current HoloMotion control and reference path. Retained protocol fields and historical configurations describe source compatibility; they do not prove removed modules are operational. `make record` records body runtime state; the historical MCAP replay command is explicitly disabled.

Control release, real-robot startup and stopping have independent safety boundaries. Normal v2 HOLD first performs bounded STAND preparation. STAND still runs the policy; Guard HOLD stops it. Emergency stop, damping, faults and watchdogs do not wait for preparation.

## Further reading

- [Rust build and CLI](../../docs/rust.md)
- [Orin session and process management](../../docs/controller/holomotion_orchestration.md)
- [HoloRetarget implementation](hd_retarget.md)
- [Retained contracts](../../contracts/README.md)
- [Guard/policy ownership](../rfc/0001-rust-guard-policy.en.md)
- [v2 bounded HOLD preparation](../rfc/0005-bounded-hold-preparation.en.md)
- Validation and change records

A documentation update is not simulation or robot validation. Preserve the configuration, model, hardware and date scope of existing evidence separately.
