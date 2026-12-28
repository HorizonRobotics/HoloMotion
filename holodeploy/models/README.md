# Model files

English | [简体中文](README.zh-CN.md)

Model weights and generated inference caches are local artifacts, not Git content.
Commands below run from `holodeploy` with the workspace Makefile.

## v2.1 · Prior6 + Flow5

See [model downloads and file layouts](../../docs/v2.1/models.md). The default path is `models/holomotion_v21/flow5.onnx`. For other exports, follow [model setup](../docs/controller/holomotion_v21_deploy.en.md#model) to set paths and hashes.

## v2.0 · PPO

- Controller: `configs/controllers/holomotion_v2.yaml`, `kind: holomotion_link`.
- Default model: `models/model_10500.onnx`.
- Runtime overrides: `HOLOMOTION_V2_MODEL` and `HOLOMOTION_V2_SHA256`.
- The model must match the v2 observation, joint order and recurrent-state contract.

To link the checked-in configuration's matching checkpoint:

```bash
HOLOMOTION_V2_MODEL=/absolute/path/model_10500.onnx make models
```

The linker defaults to `<HoloMotion>/models/model_10500.onnx` when the variable is
unset. It pins the supplied checkpoint's SHA256. Missing source files print
`skip` without failing, so always follow with:

```bash
.venv/bin/holodeploy model-check configs/controllers/holomotion_v2.yaml --robot robots/unitree_g1.yaml --print-sha
```

A newly exported model is not accepted just by renaming it. Review its contract,
update the explicit model/hash configuration and validate it independently.
The linker's fixed pin is not changed by a runtime SHA environment override.
Do not disable model verification for robot deployment.

## Retained v1.4.1 reference

The no-payload controller uses `models/holomotion_v141/model_16200.onnx`.
`HOLOMOTION_V141_DIR` selects a directory containing `exported/model_16200.onnx`
for the same linker. Runtime overrides are `HOLOMOTION_V141_MODEL` and
`HOLOMOTION_V141_SHA256`. See the controller contract.
Historical linking branches do not change the current v2 deployment default.

Real-robot TensorRT engines must match the deployed model, hardware and runtime.
Do not substitute a v1.4.1 model or another platform's cache into v2.
