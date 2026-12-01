# HoloMotion-1.5 on MotionChallenge

Evaluate the released HoloMotion-1.5 policy on the Unitree G1 29-DoF
MuJoCo Warp LAFAN1 and BONES-SEED suites. Use Linux x86-64, Python 3.12,
an NVIDIA GPU, and [uv](https://docs.astral.sh/uv/).

From the HoloMotion repository root, initialize the pinned evaluator:

```sh
git submodule update --init benchmarks/motionchallenge/MotionChallenge-Core
cd benchmarks/motionchallenge
```

Prepare the original motion sources listed in the
[MotionChallenge Core guide](https://github.com/MotionChallenge-Project/MotionChallenge-Core/tree/e4b5c723dcc96be7ede18eb1277ef6ec447e2df0#readme).
Run each suite with a fresh output directory:

```sh
uv run --locked python evaluate.py --dataset lafan --data /path/to/lafan --output /path/to/results/lafan
uv run --locked python evaluate.py --dataset seed --data /path/to/seed/g1.tar.gz --output /path/to/results/bones-seed
```

Core downloads and verifies the pinned policy export, evaluates the complete
suite, and recomputes the metrics independently from the recorded poses.
Use `--weights /path/to/checkpoint_final.policy.pt` to reuse a local copy,
and `--cache /path/to/cache` to select the artifact and prepared-data cache.
`--slots` and `--verify-jobs` control GPU and CPU concurrency, respectively.
For the complete BONES-SEED suite, use a high-memory GPU such as the
NVIDIA H20. Core keeps the pose and scoring caches on the GPU even at
low slot counts. LAFAN1 runs on a 24 GB RTX 4090.

Training data overlaps with both benchmark datasets. The previously verified
rollouts and CPU verification receipts are available in the
[MotionChallenge results directory](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/90ac7beed2977b37ad1068b2bb7174da89bbff58/HoloMotion_motion_tracking_model_v1.5.0/motionchallenge).

The CUDA inference check exercises 4,096 environments, including a partial
reset, and compares observations and commands with the released policy:

```sh
uv run --locked python validate_inference.py --weights /path/to/checkpoint_final.policy.pt
```

The corresponding receipt is in [validation/](validation/).
