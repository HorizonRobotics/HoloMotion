# HoloMotion v2.1 · Prior6 + Flow5

**[Hugging Face · HoloMotion v2.1.0](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v2.1.0)**

[English](#english) · [简体中文](#chinese)

```text
HoloMotion_motion_tracking_model_v2.1.0/
├── flow5.pt
├── exported/
│   ├── flow5.onnx
│   └── manifest.json
├── teacher/
│   ├── composed_mjlab.yaml
│   └── model_6500/
│       └── actor/
│           └── model.safetensors
├── SHA256SUMS
└── parity.json
```

<a id="english"></a>
## English

**For deployment, download `exported/flow5.onnx` only.** The file contains the
weights. No external `.onnx.data`, PyTorch checkpoint or teacher files are required.
Keep the release directory structure. Run the shared commands below from the
HoloMotion repository root, adjusting `RELEASE` to your download location.
The commands verify the pinned SHA-256 and create a link only if the destination is unused.
Keep the downloaded file in place while using that link.

- `flow5.pt` contains compact policy weights. The original training checkpoint and
  the compact policy have different hashes. Compare the downloaded policy against
  `policy_sha256` in `exported/manifest.json`.
- `teacher/` contains the teacher actor and MJLab configuration. See the
  [training guide](training.md) for stage-specific requirements.
- `parity.json` records comparisons between the original policy, compact policy
  and ONNX export. The full download command below checks all six files.

[Evaluation](evaluation.md) · [Model overrides](../../holodeploy/docs/controller/holomotion_v21_deploy.en.md#model) · [Deployment checks](deployment.md)

<a id="chinese"></a>
## 简体中文

**部署只需下载 `exported/flow5.onnx`。** 文件已内嵌权重，无需额外下载
`.onnx.data`、PyTorch 权重或教师模型。请保留发布目录结构。
从 HoloMotion 仓库根目录执行下方命令，根据实际下载位置调整 `RELEASE`。
以下命令先校验 SHA-256，目标路径已存在时不会覆盖。创建软链接后，请保留下载的源文件。

- `flow5.pt` 是精简后的策略权重。校验此文件时，请使用
  `exported/manifest.json` 中的 `policy_sha256`。原始训练检查点的哈希与它不同。
- `teacher/` 提供教师策略和 MJLab 配置。各阶段的依赖见[训练指南](training.md)。
- `parity.json` 记录原始策略、精简策略和 ONNX 的数值对比。
  下方完整下载命令会校验全部六个文件。

[评测](evaluation.md) · [其他模型配置](../../holodeploy/docs/controller/holomotion_v21_deploy.md#model) · [部署检查](deployment.md)

## Download / 下载

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and choose one option.
安装 Hugging Face CLI 后，按需选择一种下载方式。

### ONNX only / 仅下载部署模型

```bash
hf download HorizonRobotics/HoloMotion_models \
  HoloMotion_motion_tracking_model_v2.1.0/exported/flow5.onnx \
  --local-dir "$HOME/Downloads"
```

### Full release / 完整模型包

```bash
(
  set -e
  DIR=HoloMotion_motion_tracking_model_v2.1.0
  hf download HorizonRobotics/HoloMotion_models \
    --include "$DIR/*" --local-dir "$HOME/Downloads"
  cd "$HOME/Downloads/$DIR"
  sha256sum -c SHA256SUMS
)
```

## Local setup / 本地配置

```bash
RELEASE="$HOME/Downloads/HoloMotion_motion_tracking_model_v2.1.0"
(
  set -e
  MODEL="$RELEASE/exported/flow5.onnx"
  SHA256=ada7c569abf8705d85e0fd02d550ba1ab4be36cfac7154cae5215a07739b0cc1
  printf '%s  %s\n' "$SHA256" "$MODEL" | sha256sum -c -
  mkdir -p holodeploy/models/holomotion_v21
  LINK=holodeploy/models/holomotion_v21/flow5.onnx
  if [[ -L "$LINK" && "$LINK" -ef "$MODEL" ]]; then
    echo "Already linked: $LINK"
  elif [[ -e "$LINK" || -L "$LINK" ]]; then
    echo "Refusing to overwrite $LINK" >&2
    exit 1
  else
    ln -sT "$MODEL" "$LINK"
  fi
)
```

Default local path / 默认本地路径 · `holodeploy/models/holomotion_v21/flow5.onnx`

| File / 文件 | SHA-256 |
| --- | --- |
| `exported/flow5.onnx` | `ada7c569abf8705d85e0fd02d550ba1ab4be36cfac7154cae5215a07739b0cc1` |
| `flow5.pt` | `9ee41f5725d7753aa7e829c743cf1997448a437bfbdb9e6dccc9ae095f5f44d2` |

<a id="export-flow5"></a>
## Export Flow5 from PyTorch / 从 PT 导出 Flow5

Skip this step if you downloaded the official ONNX. For a new export, activate
the [v2.1 environment](environment.md) and run **one** example from the
repository root. Use a fresh output directory for each run. Export runs on CPU
and requires enough RAM for the actor, tracer and serialized graph.

已经下载官方 ONNX 的用户可跳过。需要重新导出时，请激活 [v2.1 环境](environment.md)，
在仓库根目录按输入类型选择下方一条导出命令。每次指定一个尚不存在的目录。
导出和校验均在 CPU 上执行，无需教师模型、训练数据或 GPU。

### Hugging Face

```bash
DIR=HoloMotion_motion_tracking_model_v2.1.0
hf download HorizonRobotics/HoloMotion_models "$DIR/flow5.pt" --local-dir "$HOME/Downloads"
python -m holomotion.scripts.export.export_flow5_onnx \
  --checkpoint "$HOME/Downloads/$DIR/flow5.pt" \
  --output-dir "$PWD/outputs/flow5-release"
```

### Custom RL checkpoint / 自训练 RL 检查点

Use the run directory from the [training guide](training.md). Replace the
filename with the desired step. The same command works for the base phase.
将 `RUN_ROOT` 设为训练时的输出根目录，并根据实际阶段和步数调整路径。

```bash
python -m holomotion.scripts.export.export_flow5_onnx \
  --checkpoint "$RUN_ROOT/rl-finetune/optimization/model_050000.pt" \
  --output-dir "$RUN_ROOT/flow5-export"
```

The exporter targets the standard G1 Prior6 + Flow5 actor with the original
joint/link order, PD gains and action scales. It uses `state_dict` by default
and honors `inference_weight_source=ema_state_dict` when set by training.
It checks 16 deterministic inputs across 1, 3, 5 and 14 visible links,
including masked final frames. Each case uses the same noise for native
PyTorch, the export wrapper and ONNX Runtime CPU (`atol=rtol=1e-4`).

仅适用于标准 G1 Prior6 + Flow5 策略，需保持关节顺序、连杆顺序、PD 增益和动作缩放一致。
默认使用 `state_dict`，训练明确指定 EMA 推理时使用 `ema_state_dict`。
脚本用相同噪声对比原生 PyTorch、导出封装和 ONNX Runtime CPU，覆盖 1、3、5、14 点模式
和末帧无效的情况。全部 16 组校验通过后，输出目录中包含以下文件。

| File / 文件 | Contents / 内容 |
| --- | --- |
| `flow5.onnx` | Single-file opset 16 graph with five steps and embedded weights / 五步展开、权重内嵌 |
| `manifest.json` | `input_sha256` for the PT you supplied, weight source, I/O signature and `onnx_sha256` / 输入文件哈希、权重来源、输入输出规格和部署校验码 |
| `parity.json` | Tolerances and maximum absolute errors / 校验阈值和最大绝对误差 |

Use this export’s `onnx_sha256` for [deployment](deployment.md). Run the
target provider and latency checks separately before hardware use.
部署时使用本次导出的 `onnx_sha256`。上机前仍需在目标设备上检查推理后端与延迟。
