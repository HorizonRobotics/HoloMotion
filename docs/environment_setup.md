# Environment Setup (v2.0 IsaacLab & Retargeting)

English | [简体中文](environment_setup.zh-CN.md)

Run the commands below from the HoloMotion repository root. This environment
supports motion conversion, **v2.0 PPO (IsaacLab)** training, and v2.0 MuJoCo
evaluation. For **HoloMotion v2.1 (Prior6 + Flow, native MJLab)**, use the
dedicated [v2.1 Environment Setup](v2.1/environment.md) instead (no IsaacLab
required). Robot deployment uses the separate [Docker workflow](realworld_deployment.md).

## Step 1: Setup Conda

This project uses conda to manage Python environments. We recommend using [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install#linux-installer).

**For users in China:** Configure the conda mirror following [TUNA](https://mirrors.tuna.tsinghua.edu.cn/help/anaconda/) for faster downloads.

## Step 2: Setup Third-party Dependencies

### 2.1 Download SMPL/SMPLX Models

This step is needed for human-motion conversion and retargeting. If you already
have robot motion data and only need training or evaluation, continue with the
robot assets below.

We use SMPL/SMPLX models to retarget mocap data into robot motion data. Register your account and download the models from:

- [SMPL](https://download.is.tue.mpg.de/download.php?domain=smpl&sfile=SMPL_python_v.1.1.0.zip)
- [SMPLX](https://download.is.tue.mpg.de/download.php?domain=smplx&sfile=models_smplx_v1_1.zip)

Place both zip files (`SMPL_python_v.1.1.0.zip` and `models_smplx_v1_1.zip`) in the `thirdparties/` folder, then extract:

```shell
mkdir thirdparties/smpl_models
unzip thirdparties/SMPL_python_v.1.1.0.zip -d thirdparties/smpl_models/
unzip thirdparties/models_smplx_v1_1.zip -d thirdparties/smpl_models/
```

The resulting file structure for smpl models would be:

```shell
thirdparties/
├── smpl_models
   ├── models
   └── SMPL_python_v.1.1.0
```

### 2.2 Pull Submodules

After cloning this repository, run the following command to get all submodule dependencies:

```shell
git lfs install
git submodule update --init --recursive
```

`thirdparties/HoloMotion_assets` is the Hugging Face dataset submodule that
provides the shared robot meshes, modular G1 component package, and boxing resources. If the
submodule was initialized with LFS downloads disabled, hydrate it explicitly:

```shell
git -C thirdparties/HoloMotion_assets lfs pull
```

For boxing-only use, follow the [selective resource download instructions](../holoboxing/README.md#install-the-training-environment-optional).
They populate `holoboxing/assets` without downloading unrelated large files.

### 2.3 Create Asset Symlinks

This project uses symbolic links to connect robot and SMPL assets from submodules to the main `assets` directory. Symlinks are created automatically when you clone the repository.

### 2.4 Verify Third-party File Structure

After completing the above steps, your file structure should look like this:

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

## Step 3: Create the Conda Environment

### 3.1 IsaacLab training and v2.0 evaluation

Create the `holomotion_train` Conda environment using the dependency files in
this checkout's `environments/` directory. These files are also used by the
HoloMotion-2 training and evaluation entry points. The editable package install in
`pyproject.toml` registers the source but does not install runtime dependencies.

Robot-side deployment uses the Docker workflow documented in [Real-World Deployment](./realworld_deployment.md).

```shell
# Choose one environment recipe; both create holomotion_train.
conda env create -f environments/environment_train_isaaclab_cu118.yaml

# Alternatively, for the cu128 stack, create the environment first, then
# apply its Torch override as a separate pip operation.
conda env create -f environments/environment_train_isaaclab_cu128.yaml
conda run -n holomotion_train \
  python -m pip install -r environments/requirements_torch_cu128.txt
```

The separate override is required because Isaac Sim and the checked-in cu128 stack specify different exact Torch versions; requesting both in one pip operation would fail dependency resolution. The cu128 requirements pin Torch 2.9.1, torchvision 0.24.1, and torchaudio 2.9.1. Isaac Sim 5.0 declares exact dependencies on Torch 2.7.0, torchvision 0.22.0, and torchaudio 2.7.0, so `pip check` reports those three known version conflicts. Do not treat additional dependency conflicts as expected.


Install `smplx` into the conda environment:

```shell
conda run -n holomotion_train python -m pip install -e thirdparties/smplx
```

### 3.2 Native MJLab training (v2.1 Flow or native PPO Teacher)

Native MJLab uses an isolated Python 3.11 environment pinned by
`environments/requirements_mjlab.lock` and must not be installed over IsaacLab.
Follow [v2.1 Environment Setup](v2.1/environment.md).

## Step 4: Configure the Training Environment Variables

HoloMotion uses `train.env` to export the training environment variables used by shell entry scripts. Source it to verify that `Train_CONDA_PREFIX` points to the Conda environment created above:

```shell
source train.env
"$Train_CONDA_PREFIX/bin/python" -c 'import sys; print(sys.executable)'
```

An explicit `CUDA_HOME` is preserved. Otherwise `train.env` uses an installed
`nvcc` from PATH or the selected Conda environment. With no compiler, it leaves
toolkit discovery to the consuming library instead of assigning a guessed path.

The scripts under `holomotion/scripts` source this file to locate the training environment. Do not create or configure a host-side deployment Conda environment. Robot deployment is Docker-only; the deployment image provides its own environment as described in [Real-World Deployment](./realworld_deployment.md).

Maintainers preparing a public archive should follow the
[open-source release checks](open_source_release_check.md).
