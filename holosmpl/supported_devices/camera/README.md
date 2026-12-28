# Camera / Video Reconstruction

English | [简体中文](README.zh-CN.md)

- Source type: camera/video reconstruction
- Supported method: `gvhmr`
- Expected input to HoloSMPL: GVHMR-generated SMPL `.npz` files (`poses`, `trans`, `betas`, `gender`, `mocap_frame_rate`)

The complete production flow is video -> GVHMR SMPL NPZ -> HoloSMPL. The
GVHMR inference step runs in a separate upstream environment; HoloSMPL consumes
the generated SMPL `.npz` files and writes the project-standard 50Hz human-side
representation.

```text
RGB video -> GVHMR SMPL NPZ -> HoloSMPL -> HoloRetarget robot HDF5
```

Dataset conversion for AMASS, MotionMillion, and other supported motion sources
does not require GVHMR.

## 1. Run Upstream GVHMR

Follow the [GVHMR installation and inference guide](https://github.com/zju3dv/GVHMR)
to reconstruct SMPL `.npz` sequences from 30 FPS input videos and collect them
under a directory such as `data/gvhmr_converted/collected_smpl`.

## 2. Convert with HoloSMPL

Feed the collected SMPL `.npz` files into HoloSMPL:

```bash
python -m holosmpl convert \
  --source gvhmr \
  --input-root data/gvhmr_converted/collected_smpl \
  --output-root /path/to/holosmpl_output \
  --overwrite
```

You can inspect the converted sequences with `python -m holosmpl visualize-canonical`,
then run [HoloRetarget](../../../docs/motion_retargeting.md) to produce robot
HDF5 training data.
