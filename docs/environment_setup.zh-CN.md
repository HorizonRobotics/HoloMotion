# 环境安装

[English](environment_setup.md) | 简体中文

以下命令均从 HoloMotion 仓库根目录运行。此环境用于动作转换、训练和 MuJoCo 评测。使用预训练策略进行仿真不需要先训练。机器人部署使用独立的 [Docker 流程](realworld_deployment.zh-CN.md)。

## 第 1 步：安装 Conda

本项目使用 conda 管理 Python 环境，推荐 [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install#linux-installer)。

**中国用户：**可按 [TUNA](https://mirrors.tuna.tsinghua.edu.cn/help/anaconda/) 配置 conda 镜像，加速下载。

## 第 2 步：安装第三方依赖

### 2.1 下载 SMPL/SMPLX 模型

人体动作转换和重定向需要此步骤。如果已有机器人动作数据，只做训练或评测，可直接准备下方机器人资源。

我们用 SMPL/SMPLX 模型将动捕数据重定向为机器人动作。请注册账号并下载：

- [SMPL](https://download.is.tue.mpg.de/download.php?domain=smpl&sfile=SMPL_python_v.1.1.0.zip)
- [SMPLX](https://download.is.tue.mpg.de/download.php?domain=smplx&sfile=models_smplx_v1_1.zip)

将两个 zip 文件（`SMPL_python_v.1.1.0.zip` 和 `models_smplx_v1_1.zip`）放到 `thirdparties/` 后解压：

```shell
mkdir thirdparties/smpl_models
unzip thirdparties/SMPL_python_v.1.1.0.zip -d thirdparties/smpl_models/
unzip thirdparties/models_smplx_v1_1.zip -d thirdparties/smpl_models/
```

SMPL 模型目录应为：

```shell
thirdparties/
├── smpl_models
   ├── models
   └── SMPL_python_v.1.1.0
```

### 2.2 拉取子模块

克隆仓库后，运行以下命令获取所有子模块依赖：

```shell
git lfs install
git submodule update --init --recursive
```

`thirdparties/HoloMotion_assets` 是 Hugging Face 数据集子模块，提供共享机器人 mesh、模块化 G1 组件包和拳击资源。如果初始化时禁用了 LFS 下载，请显式下载实体资源：

```shell
git -C thirdparties/HoloMotion_assets lfs pull
```

只使用拳击功能时，按[选择性资源下载说明](../holoboxing/README.zh-CN.md)操作，仅填充 `holoboxing/assets`，无需下载无关大文件。

### 2.3 创建资源软链接

本项目通过软链接将子模块中的机器人和 SMPL 资源连接到主 `assets` 目录。克隆仓库时会自动创建这些软链接。

### 2.4 检查第三方目录结构

完成上述步骤后，目录应如下：

```shell
thirdparties/
├── GVHMR
├── HoloMotion_assets
├── SMPLSim
├── cyclonedds
├── joints2smpl
├── omomo_release
├── smpl_models
├── smplx
├── unitree_ros
├── unitree_ros2
├── unitree_sdk2
└── unitree_sdk2_python
```

## 第 3 步：创建 Conda 环境

使用当前 checkout 的 `environments/` 依赖文件创建 `holomotion_train` Conda 环境。HoloMotion-2 训练和评测入口也使用这些文件。`pyproject.toml` 中的 editable package 安装只注册源码，不安装运行时依赖。

机器人侧部署采用[真机部署](realworld_deployment.zh-CN.md)中的 Docker 流程。

```shell
# Choose one environment recipe; both create holomotion_train.
conda env create -f environments/environment_train_isaaclab_cu118.yaml

# Alternatively, for the cu128 stack, create the environment first, then
# apply its Torch override as a separate pip operation.
conda env create -f environments/environment_train_isaaclab_cu128.yaml
conda run -n holomotion_train \
  python -m pip install -r environments/requirements_torch_cu128.txt
```

cu128 必须单独执行 Torch 覆盖安装，因为 Isaac Sim 与仓库内 cu128 环境要求不同的精确 Torch 版本；放在同一次 pip 安装中会导致依赖解析失败。cu128 requirements 固定 Torch 2.9.1、torchvision 0.24.1 和 torchaudio 2.9.1；Isaac Sim 5.0 声明的精确依赖是 Torch 2.7.0、torchvision 0.22.0 和 torchaudio 2.7.0。因此 `pip check` 会报告这三个已知版本冲突。其他依赖冲突不能视为预期情况。

在 conda 环境中安装 `smplx`：

```shell
conda run -n holomotion_train python -m pip install -e thirdparties/smplx
```

## 第 4 步：配置训练环境变量

HoloMotion 使用 `train.env` 导出 shell 入口所需的训练环境变量。加载后检查 `Train_CONDA_PREFIX` 指向上方创建的 Conda 环境：

```shell
source train.env
"$Train_CONDA_PREFIX/bin/python" -c 'import sys; print(sys.executable)'
```

`holomotion/scripts` 下的脚本会加载此文件以定位训练环境。无需创建或配置宿主机部署 Conda 环境。机器人部署仅使用 Docker；部署镜像提供自己的环境，见[真机部署](realworld_deployment.zh-CN.md)。
