# Git 钩子

[English](README.md) | 简体中文

Pre-commit 对暂存的 Python 文件运行 [ruff](https://docs.astral.sh/ruff/) 格式化，
并通过 `train.env` 选择正确环境。

如果 HoloMotion 训练环境中尚未安装 ruff，请**安装 ruff**：

```bash
conda activate holomotion_train
pip install ruff
```

如果从 `environments/requirements_base.txt` 安装依赖，该文件也已列出 Ruff。

**启用钩子**（在仓库根目录执行一次）：

```bash
git config core.hooksPath .githooks
```

确保钩子可执行：`chmod +x .githooks/pre-commit`

**要求：**请在可使用 conda 的 shell 中运行 `git commit`，以便 `train.env`
设置 `Train_CONDA_PREFIX`。

**单次提交跳过钩子：**`git commit --no-verify`
