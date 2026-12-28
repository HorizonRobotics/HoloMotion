# HoloMotion v2.1 data preparation

The [v2.1 training workflow](training.md) reads G1 motion data in compact
HDF5 format. A source dataset and a prepared training dataset are different
artifacts: downloading the source motions does not produce the retargeted
shards or the train/validation split. This repository provides preparation
code and the data format, not a bundled training dataset.

## Prepare training data

1. Select motion sources and check their access, use, and redistribution terms.
2. Follow the [motion retargeting workflow](../motion_retargeting.md#build-robot-training-h5)
   to convert supported inputs and retarget them to G1. Validate the output
   against the [motion file specification](../holomotion_motion_file_spec.md#compact-rootdof-hdf5).
3. Keep `manifest.json` and the referenced HDF5 shards together. Prefer shard
   paths relative to the manifest. Preserve each clip's `metadata.source_id`
   and put related clips in the same split to prevent train/validation leakage.
4. Provide manifest paths and source sampling weights in the run configuration.
   Record the data revision, split, and weights for each stage. If you rebuild
   a dataset or remap shard paths, record the resulting manifest fingerprint.

### Upstream motions and adapters

| Source | Dataset or conversion entry |
| --- | --- |
| AMASS | [AMASS downloads](https://amass.is.tue.mpg.de/download.php) · [AMASS adapter](../../holosmpl/supported_datasets/amass/README.md) |
| MotionMillion | [MotionMillion downloads](https://huggingface.co/datasets/InternRobotics/MotionMillion) · [MotionMillion adapter](../../holosmpl/supported_datasets/motionmillion/README.md) |
| BONES-SEED | [BONES-SEED access and terms](https://huggingface.co/datasets/bones-studio/seed) · [BONES-SEED adapter](../../holosmpl/supported_datasets/bones_seed_smpl/README.md) |
| LaFAN1 | [Ubisoft LaFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) · [LaFAN1 adapter](../../holosmpl/supported_datasets/lafan1/README.md) |
| Humanoid Everyday | [Humanoid Everyday G1](https://huggingface.co/datasets/USC-PSI-Lab/Humanoid-Everyday-G1) |
| OMOMO | [OMOMO downloads and instructions](https://github.com/lijiaman/omomo_release) · [OMOMO adapter](../../holosmpl/supported_datasets/omomo/README.md) |
| SnapMoGen | [SnapMoGen dataset](https://huggingface.co/datasets/Ericguo5513/SnapMoGen) |
| Noitom, PICO 4 Enterprise, and ChingMu/MotionDecode | Select a supported capture export and check the terms for that recording. The device or source name does not identify a downloadable dataset. |

## Prepare evaluation data

Use held-out motions and keep evaluation clips separate from training and
validation data. The [HumanTracker benchmark](https://huggingface.co/datasets/GalaxyGeneralRobotics/HumanTracker)
provides evaluation motions. The reported v2.1 result uses 2,500 clips in
WholeBody-14 mode. For comparisons, record the clip inventory, control mode,
preprocessing, and scoring protocol; scores from a different setup are not
directly comparable. See the [v2.1 evaluation guide](evaluation.md)
for HumanTracker adapters and v2.1 inference.
