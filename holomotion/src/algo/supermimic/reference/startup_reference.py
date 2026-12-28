"""CPU reference staging across independent foreground physics compilation."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def precompile_physics(cpu_model, device, num_envs):
    """Use CPU model metadata to load the same CUDA CCD specializations.

    No physical rollout, randomization, reference tensor or learner is created.
    Actual environment construction retains its original model/data ownership.
    """
    import mujoco_warp as mjw
    import warp as wp

    from holomotion.src.env.reference_tracking.mixed_actuation import (
        is_mixed_model,
    )
    from holomotion.src.env.reference_tracking.warp_backend import (
        _preload_convex_kernels,
    )
    from holomotion.src.utils.spare_resources import resource_sample

    started = time.monotonic()
    cpu_started = time.process_time()
    resources_started = resource_sample()
    batches = dict(geom_friction=num_envs, body_ipos=num_envs)
    if is_mixed_model(cpu_model):
        batches.update(
            actuator_gainprm=2, actuator_biasprm=2, actuator_forcerange=2
        )
    with wp.ScopedDevice("cpu"):
        model = mjw.put_model(cpu_model, batch_sizes=batches)
    model.opt.warn_overflow = 0
    _preload_convex_kernels(model, device)
    return dict(
        start_monotonic_s=started,
        end_monotonic_s=time.monotonic(),
        foreground_process_cpu_s=time.process_time() - cpu_started,
        resource_start=resources_started,
        resource_end=resource_sample(),
        scope="Existing CCD specializations only; no rollout or model update",
    )


class ReferenceStartup:
    """An owned exec-only CPU child; an omitted mode preserves the old path."""

    def __init__(self, args, gate):
        self.args, self.gate = args, gate
        self.directory = Path(
            tempfile.mkdtemp(
                prefix="reference-startup-",
                dir="/dev/shm",
            )
        )
        self.process = None
        self.log = None
        self.timeline = dict(
            mode=args.reference_startup_overlap,
            background_resource_control=args.reference_startup_overlap == "on",
        )
        self.source = self.bootstrap = None

    def start(self):
        if self.process is not None:
            return
        self.timeline["load_launch_monotonic_s"] = time.monotonic()
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONPATH=os.pathsep.join(str(p) for p in sys.path if p),
        )
        self.log = (self.directory / "loader.log").open("w")
        command = [
            "nice",
            "-n",
            "19",
            "ionice",
            "-c",
            "3",
            sys.executable,
            "-m",
            __name__,
            "--manifest",
            str(self.args.manifest),
            "--robot-urdf",
            str(self.args.robot_urdf),
            "--goal-stride",
            str(self.args.goal_stride),
            "--lookahead",
            str(
                self.args.horizon
                + (self.args.goal_frames - 1) * self.args.goal_stride
                + 2
            ),
            "--output",
            str(self.directory),
        ]
        # Exec creates a fresh CPU interpreter with CUDA hidden. There is no
        # forked Python loader inheriting an initialized CUDA runtime.
        self.process = subprocess.Popen(
            command, env=env, stdout=self.log, stderr=subprocess.STDOUT
        )
        self.gate.watch_process(self.process)

    def result(self):
        import torch

        from holomotion.src.utils.artifacts import fingerprint

        if self.source is not None:
            return self.source.dataset, self.source, self.bootstrap
        wait_started = time.monotonic()
        self.timeline["required_join_start_monotonic_s"] = wait_started
        with self.gate.foreground("reference_required"):
            if self.process.wait() != 0:
                raise RuntimeError(
                    "CPU reference staging failed: "
                    + (self.directory / "loader.log").read_text()[-2000:]
                )
        joined = time.monotonic()
        self.timeline["required_join_observed_monotonic_s"] = joined
        self.timeline["required_join_wait_s"] = joined - wait_started
        report = json.loads((self.directory / "ready.json").read_text())
        if report["cuda_initialized"] or report["visible_cuda_devices"] != "":
            raise RuntimeError("Reference startup child must remain CPU-only")
        if report["manifest_sha256"] != fingerprint(self.args.manifest):
            raise ValueError("Source manifest changed during startup")
        data_file = self.directory / "reference.pt"
        if data_file.stat().st_size != report["serialized_bytes"]:
            raise ValueError("CPU reference stage is incomplete")
        started = time.monotonic()
        with torch.device("cpu"):
            self.source, self.bootstrap = torch.load(
                data_file,
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
        if self.source.summary() != report["source"]:
            raise ValueError("Staged source index changed during adoption")
        self.timeline.update(
            loader=report, adoption_wall_s=time.monotonic() - started
        )
        self.timeline["adoption_end_monotonic_s"] = time.monotonic()
        return self.source.dataset, self.source, self.bootstrap

    def before_reference(self, model, device):
        if self.args.reference_startup_overlap == "off":
            with self.gate.foreground("reference_required"):
                self.start()
                self.result()
        else:
            self.start()
        with self.gate.foreground("compile"):
            self.timeline["physics_precompile"] = precompile_physics(
                model,
                device,
                self.args.num_envs,
            )

    def close(self):
        self.gate.close()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.log is not None:
            self.log.close()
        shutil.rmtree(self.directory)

    def report(self):
        result = dict(self.timeline)
        loader = result.get("loader")
        compiler = result.get("physics_precompile")
        if loader is not None and compiler is not None:
            load_start = loader["load_start_monotonic_s"]
            load_end = loader["load_end_monotonic_s"]
            start, end = (
                compiler["start_monotonic_s"],
                compiler["end_monotonic_s"],
            )
            launch = result["load_launch_monotonic_s"]
            adopted = result["adoption_end_monotonic_s"]
            result.update(
                observed_load_compile_overlap_s=max(
                    0, min(load_end, end) - max(load_start, start)
                ),
                load_wall_s=load_end - load_start,
                physics_precompile_wall_s=end - start,
                staging_until_ready_compile_overlap_s=max(
                    0, min(load_end, end) - max(launch, start)
                ),
                launch_to_load_body_s=load_start - launch,
                post_load_ready_to_adoption_s=adopted - load_end,
                staging_compile_adoption_span_s=(
                    max(adopted, end) - min(launch, start)
                ),
                learner_dependency=(
                    "Real reference layout, Replay and original "
                    "normalization calibration remain required"
                ),
                child_execution="Fresh CPU-only exec; CUDA hidden",
            )
        return result


def prepare_cpu_reference(args):
    # Imports occur only inside the CUDA-hidden exec child.
    import numpy as np
    import torch

    from holomotion.src.algo.supermimic.reference.reference_pages import PageBatchTransform
    from holomotion.src.algo.supermimic.reference.reference_source import SourceReferenceBins
    from holomotion.src.env.reference_tracking.compact_motion import (
        _RootOnlyFK,
    )
    from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES
    from holomotion.src.utils.background_io import (
        lower_background_io_priority,
    )
    from holomotion.src.data.reference.dataset import Hdf5RootDofDataset
    from holomotion.src.data.reference.types import ClipBatch
    from holomotion.src.data.reference.window_sampling import (
        InfiniteRandomSampler,
    )
    from holomotion.src.utils.artifacts import atomic_json, fingerprint

    started = time.monotonic()
    torch.set_num_threads(1)
    if (
        torch.cuda.is_initialized()
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise RuntimeError("CPU startup child must not initialize CUDA")
    priority = lower_background_io_priority(allow_process_main=True)
    if priority.get("nice_after") != 19 or not priority["idle_io_applied"]:
        raise RuntimeError("CPU staging priority could not be verified")
    manifest_sha = fingerprint(args.manifest)
    with torch.device("cpu"):
        data = Hdf5RootDofDataset(
            str(args.manifest),
            max_frame_length=2**31 - 1,
            min_window_length=44,
            fk_robot_file_path=str(args.robot_urdf),
            expected_dof_names=G1_JOINT_NAMES,
        )
        source = SourceReferenceBins(data)
        data._background_io_state = priority
        data._fk_transform = _RootOnlyFK()
        index = next(iter(InfiniteRandomSampler(data)))
        transform = PageBatchTransform(
            data, source, args.goal_stride, args.lookahead
        )
        try:
            bootstrap = transform(ClipBatch.collate_packed([data[index]]))
        finally:
            transform.close()
            data.close()
        torch.save((source, bootstrap), args.output / "reference.pt")
    if (
        torch.cuda.is_initialized()
        or fingerprint(args.manifest) != manifest_sha
    ):
        raise RuntimeError("CPU stage changed its device or source contract")
    atomic_json(
        args.output / "ready.json",
        dict(
            load_start_monotonic_s=started,
            load_end_monotonic_s=time.monotonic(),
            source=source.summary(),
            manifest_sha256=manifest_sha,
            serialized_bytes=(args.output / "reference.pt").stat().st_size,
            cuda_initialized=torch.cuda.is_initialized(),
            visible_cuda_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            process_nice=os.getpriority(os.PRIO_PROCESS, os.getpid()),
            scheduling=priority,
            numpy_version=np.__version__,
            torch_version=str(torch.__version__),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--robot-urdf", type=Path, required=True)
    parser.add_argument("--goal-stride", type=int, required=True)
    parser.add_argument("--lookahead", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    prepare_cpu_reference(parser.parse_args())
