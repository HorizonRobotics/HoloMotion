# HoloMotion v2.1 Environment Setup (MJLab)

This guide sets up the native **MJLab** Python 3.11 environment required for
**HoloMotion v2.1 (Prior6 + Flow)** training and evaluation. It does **not**
require Isaac Sim or IsaacLab. For v2.0 IsaacLab training or retargeting, use
[v2.0 Environment Setup](../environment_setup.md).

## 1. Clone and Hydrate G1 Assets

Run from the HoloMotion repository root:

```bash
git lfs install
git submodule update --init --recursive
git -C thirdparties/HoloMotion_assets lfs pull
```

`thirdparties/HoloMotion_assets` provides the Unitree G1 meshes and collision
models linked under `assets/`. If you also convert raw human mocap to G1 HDF5
data, download the licensed SMPL/SMPLX models as described in
[Motion Retargeting](../motion_retargeting.md).

## 2. Create the Native MJLab Conda Environment

Use a dedicated Python 3.11 environment and do not install it on top of an
IsaacLab environment:

```bash
conda create -n holomotion_v21 python=3.11
conda activate holomotion_v21
python -m pip install --require-hashes -r environments/requirements_mjlab.lock
python -m pip install -e . --no-deps
```

`environments/requirements_mjlab.lock` pins MJLab, MuJoCo, MuJoCo Warp, PyTorch,
and ONNX export dependencies as a verified set. Keep these pinned versions
together and ensure a working CUDA driver is available on GPU nodes.

## 3. Verify Installation

```bash
python -c "import sys, torch, mujoco; print(sys.executable); print(torch.__version__, torch.cuda.is_available(), mujoco.__version__)"
python -m holomotion.src.training.train_pipeline --help
```

The `--help` check verifies CLI discovery only (not GPU simulation). Run the
CPU public tests to sanity-check the checkout:

```bash
python -m pytest -q holomotion/tests/test_entrypoints_and_config.py holomotion/tests/test_evaluation_humantracker.py
```

## Next Steps

- Prepare motion manifests: [v2.1 Data Preparation](data.md)
- Train BC / DAgger / World-Model RL: [v2.1 Training Guide](training.md)
- Evaluate and run Flow5 ONNX inference: [v2.1 Evaluation & Inference](evaluation.md)

## Python ONNX inference

For the [Flow5 NumPy wrapper](evaluation.md#python-runtime-wrapper), use one
ONNX Runtime distribution per environment. The CPU package supports the
explicit CPU smoke test. For CUDA, create a separate environment from the
repository root so that the training environment stays unchanged.

```bash
python3.11 -m venv "$HOME/.venvs/flow5-cuda"
source "$HOME/.venvs/flow5-cuda/bin/activate"
python -m pip install numpy onnxruntime-gpu==1.23.2
export NVIDIA_TF32_OVERRIDE=0
python -c 'import onnxruntime as ort; assert "CUDAExecutionProvider" in ort.get_available_providers()'
```

Make CUDA 12.x and cuDNN 9.x libraries visible to the process before loading
the model. See the [CUDA provider requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).
The wrapper also checks the selected provider after session creation.
