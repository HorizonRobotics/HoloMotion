# Model assets (`holodeploy.model_assets/1`)

English | [简体中文](model_assets.zh-CN.md)

`controller.assets` and `sources.<name>.assets` describe a complete deployable
model bundle, separate from its action space. `AssetManifest` uses:

```yaml
version: 1
location: local
backend: fixture_backend
requirements: {abi: "1", embodiment: arm3}
files:
  - id: statistics
    role: statistics
    path: model/statistics.json
    sha256: <64 hexadecimal characters>
```

Every file has a unique ID, explicit role/path and pinned SHA-256. Weights,
processor configuration, tokenizer, normalization statistics, body/link metadata
and robot description are separate entries when the component uses them. This
manifest supplements existing pinned-model gates; declaring one cannot disable
those gates. No framework, model loader or GPU dependency enters hd-core.

Plan/validate checks manifest structure without reading files or inspecting a
backend installation. Application assembly verifies every `local` manifest's
files before controller loading and HAL construction when `load_models=true`.
Relative paths resolve from the application's working directory. Controllers'
assets must be local. Configuration-only testing with `load_models=false` makes
no file-verification claim. The generic schema also retains `external` ownership;
the runtime does not open remote paths. The current body-only deployment has no
external model service to establish readiness for such assets. Do not treat
manifest validation as evidence that a removed service can run.

Bundle compatibility ignores paths and ownership, compares files by ID/role/hash,
and compares backend plus exact requirement maps. Owners use
`AssetManifest.check_backend()` against actual engine/environment metadata before
loading. A manifest is not a new inference implementation: custom controllers
still inject their backend through their constructor/factory and own recurrent
state, engine lifecycle and model I/O layout validation. ONNX and other framework
dependencies remain implementation choices, outside runtime/guard/HAL.
