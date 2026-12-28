# ruff: noqa: E501
"""Fixed-domain compact reference storage with batched GPU body reconstruction.

Only root pose/twist and joint state are resident. Host residency uses immutable
mapped pinned memory; device gathers remain captureable and never change the
sampling domain. Reference body states exist only for requested frames.
"""

from __future__ import annotations
import json
from itertools import accumulate

import torch

from holomotion.src.env.reference_tracking.motion import (
    BIN_FRAMES,
    CONTROL_DT,
    MotionLib,
    _gradient,
)
from holomotion.src.env.reference_tracking.rotations import (
    quat_to_mat,
    so3_log,
)


class _Derived:
    def __init__(self, motion, name):
        self.motion, self.name = motion, name

    def __getitem__(self, frames):
        if isinstance(frames, tuple):
            if not frames:
                return self[slice(None)]
            if frames[0] is None:
                return self[frames[1:] or (slice(None),)].unsqueeze(0)
            value = self[frames[0]]
            field_dims = {
                "root_R": 2,
                "root_v_local": 1,
                "root_w_local": 1,
                "root_gz": 0,
                "body_p": 2,
                "body_R": 3,
                "body_v": 2,
                "body_w": 2,
            }[self.name]
            leading = (slice(None),) * (value.ndim - field_dims)
            return value[leading + frames[1:]]
        m = self.motion
        if self.name == "root_R":
            return quat_to_mat(m._quaternion[frames])
        if self.name in ("root_v_local", "root_w_local", "root_gz"):
            r = quat_to_mat(m._quaternion[frames])
            if self.name == "root_gz":
                return r[..., 2, 2]
            v = (
                m.root_v[frames]
                if self.name == "root_v_local"
                else m.root_w[frames]
            )
            return (r.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)
        if self.name == "body_p":
            return m.body_positions(frames)
        return m.body_targets(frames)[
            ("body_p", "body_R", "body_v", "body_w").index(self.name)
        ]


class _RootOnlyFK:
    """Same reader quaternion round trip as MotionLib's root-only path."""

    def __call__(self, arrays, fps, prefix="ref_"):
        from holomotion.src.core.math import tensor_math as torch_utils

        q = torch_utils.xyzw_to_wxyz(arrays[prefix + "root_rot"])
        q = torch_utils.wxyz_to_xyzw(
            torch_utils.quat_from_matrix(torch_utils.matrix_from_quat(q))
        )
        p = arrays[prefix + "root_pos"]
        arrays[prefix + "rg_pos"] = p[:, None, :].clone()
        arrays[prefix + "rb_rot"] = q[:, None, :].clone()
        arrays[prefix + "body_vel"] = torch.zeros_like(
            arrays[prefix + "rg_pos"]
        )
        arrays[prefix + "body_ang_vel"] = torch.zeros_like(
            arrays[prefix + "rg_pos"]
        )


class CompactMotionLib(MotionLib):
    compact_reference = True

    @classmethod
    def from_cache_batch(cls, batch, dataset, kin, device, *, goal_stride=1):
        """Build one immutable compact bank from ready full-clip cache data.

        Dataset metadata validates that no artificial window boundary was
        introduced. This is a preparation operation, not a readiness poll;
        callers prepare replacement banks off the collection critical path.
        The returned bank owns its packed storage independently of the cache.
        """
        if type(goal_stride) is not int or goal_stride < 1:
            raise ValueError("Goal stride must be a positive integer")
        indices = batch.window_indices.tolist()
        lengths = batch.lengths.tolist()
        names = list(batch.raw_motion_keys)
        if (
            not names
            or len(indices) != len(names)
            or len(lengths) != len(names)
        ):
            raise ValueError(
                "Cache bank metadata has inconsistent clip counts"
            )
        packs = []
        offsets = (
            batch.frame_offsets.tolist()
            if getattr(batch, "frame_offsets", None) is not None
            else None
        )
        if offsets is not None and offsets != [0, *accumulate(lengths)]:
            raise ValueError(
                "Packed frame boundaries differ from clip lengths"
            )
        for i, (index, name, length) in enumerate(
            zip(indices, names, lengths, strict=True)
        ):
            window = dataset.windows[index]
            clip = dataset.clips[name]
            if (
                window.raw_motion_key != name
                or window.start != clip["start"]
                or window.length != length
                or length != int(clip["length"])
                or length < 44
            ):
                raise ValueError(
                    "Compact cache bank requires complete eligible clips"
                )
            t = batch.tensors
            selection = (
                slice(offsets[i], offsets[i + 1])
                if offsets is not None
                else (i, slice(0, length))
            )
            if not torch.all(t["motion_fps"][selection] == 50):
                raise ValueError(
                    "Compact cache bank requires 50-Hz references"
                )
            p = t["ref_root_pos"][selection].to(device)
            j = t["ref_dof_pos"][selection].to(device)
            xyzw = t["ref_root_rot"][selection].to(device)
            q = torch.cat((xyzw[:, 3:4], xyzw[:, :3]), -1)
            r = quat_to_mat(q)
            v, qd = _gradient(p, CONTROL_DT), _gradient(j, CONTROL_DT)
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(r[2:] @ r[:-2].transpose(-1, -2)) / (
                2 * CONTROL_DT
            )
            w[0] = so3_log(r[1] @ r[0].T) / CONTROL_DT
            w[-1] = so3_log(r[-1] @ r[-2].T) / CONTROL_DT
            packs.append(torch.cat((p, q, v, w, j, qd), -1))
        result = cls.__new__(cls)
        result.device, result.names, result._kin = device, names, kin
        result._official_fk = None
        result.residency = (
            "gpu" if torch.device(device).type == "cuda" else "host"
        )
        result.goal_stride = goal_stride
        result.num_frames = sum(lengths)
        result._owners = []
        result.source_window_indices = tuple(indices)
        result._pack = torch.cat(packs)
        a = result._pack
        (
            result.root_p,
            result._quaternion,
            result.root_v,
            result.root_w,
            result.q,
            result.qd,
        ) = (
            a[:, :3],
            a[:, 3:7],
            a[:, 7:10],
            a[:, 10:13],
            a[:, 13:42],
            a[:, 42:71],
        )
        for name in (
            "root_R",
            "root_v_local",
            "root_w_local",
            "root_gz",
            "body_p",
            "body_R",
            "body_v",
            "body_w",
        ):
            setattr(result, name, _Derived(result, name))
        result._initialize_indices(lengths)
        result.frame_seen = torch.zeros(
            result.num_frames, dtype=torch.bool, device=device
        )
        return result

    @classmethod
    def from_hdf5(
        cls,
        manifest,
        kin,
        urdf,
        device,
        *,
        residency="gpu",
        model=None,
        target_contract="native",
    ):
        # Target arithmetic is part of the qualified learner contract.
        # Quaternion reconstruction changes gradients under batch-dependent TF32.
        if target_contract not in ("native", "official"):
            raise ValueError("Unknown reference target contract")
        if target_contract == "native":
            if residency != "gpu":
                raise ValueError(
                    "Native target compatibility currently requires GPU residency; "
                    "mapped compact reconstruction is not numerically qualified"
                )
            if torch.device(device).type == "cuda":
                from holomotion.src.env.reference_tracking.fixed_reference import (
                    available_memory,
                    frame_budget,
                )

                meta = json.loads(manifest.read_text())
                frames = sum(int(c["length"]) for c in meta["clips"].values())
                with torch.cuda.device(device):
                    memory = available_memory()
                capacity = frame_budget(
                    memory["gpu_free_bytes"],
                    memory["cpu_available_bytes"],
                    gpu_reserve_bytes=memory["gpu_reserve_bytes"],
                    cpu_reserve_bytes=memory["cpu_reserve_bytes"],
                )
                if frames > capacity:
                    raise ValueError(
                        "Native target cache exceeds the safe reference budget; "
                        "do not silently switch to unqualified FK arithmetic"
                    )
            result = super().from_hdf5(manifest, kin, urdf, device)
            result.compact_reference = False
            result.residency = (
                "gpu" if torch.device(device).type == "cuda" else "cpu"
            )
            result.target_contract = "native"
            result._official_fk = None
            result.frame_seen = torch.zeros(
                result.num_frames, dtype=torch.bool, device=device
            )
            groups = json.loads(manifest.read_text()).get("dataset_groups")
            if groups:
                from holomotion.src.env.reference_tracking.reference_groups import (
                    configure_reference_groups,
                )

                configure_reference_groups(result, groups)
            return result

        from torch.utils.data import DataLoader

        from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES
        from holomotion.src.data.reference.dataset import Hdf5RootDofDataset

        if residency not in ("gpu", "host"):
            raise ValueError("Compact residency must be gpu or host")
        meta = json.loads(manifest.read_text())
        if (
            meta.get("dof_names") != G1_JOINT_NAMES
            or meta.get("root_quaternion_order") != "xyzw"
        ):
            raise ValueError(
                "Compact motion requires the canonical G1/XYZW contract"
            )
        names = list(meta["clips"])
        lens = [int(c["length"]) for c in meta["clips"].values()]
        if not lens or min(lens) < 44 or meta.get("motion_fps") != 50:
            raise ValueError(
                "Compact references must be full eligible 50-Hz clips"
            )
        result = cls.__new__(cls)
        result.device, result.names, result._kin = device, names, kin
        result._official_fk = None
        result.target_contract = "official"
        if model is not None:
            from holomotion.src.env.reference_tracking.official_fk import (
                ForwardKinematics,
            )
            from holomotion.src.env.reference_tracking.robot import (
                TRACKED_BODIES,
            )

            body_ids = torch.arange(1, model.nbody)
            adrs = torch.tensor(
                [model.jnt_qposadr[model.joint(n).id] for n in G1_JOINT_NAMES]
            )
            rows = torch.tensor([model.body(n).id - 1 for n in TRACKED_BODIES])
            official = ForwardKinematics(
                model, body_ids, adrs, rows, device=device
            )
            result._official_fk = torch.compile(
                official,
                dynamic=True,
                fullgraph=True,
                options={"max_fusion_size": 512},
            )
        result.goal_stride = 1
        result.residency = residency
        result.num_frames = sum(lens)
        result._owners = []
        shape = (result.num_frames, 71)
        if residency == "host":
            import warp as wp

            host = torch.empty(shape, dtype=torch.float32, pin_memory=True)
            # Pinned CUDA host allocations are mapped into the device's UVA.
            # Retain both the allocation and the alias through all GPU/JAX work.
            alias = wp.array(
                ptr=host.data_ptr(),
                dtype=wp.float32,
                shape=shape,
                device=device,
                copy=False,
            )
            result._pack = wp.to_torch(alias)
            result._owners.extend([host, alias])
            destination = host
        else:
            result._pack = torch.empty(
                shape, dtype=torch.float32, device=device
            )
            destination = result._pack
        dataset = Hdf5RootDofDataset(
            str(manifest),
            max_frame_length=max(lens),
            min_window_length=44,
            fk_robot_file_path=str(urdf),
            expected_dof_names=G1_JOINT_NAMES,
        )
        dataset._fk_transform = _RootOnlyFK()
        if len(dataset) != len(lens):
            raise ValueError("Compact loader changed full-clip boundaries")
        loader = DataLoader(
            dataset, batch_size=None, num_workers=0, collate_fn=lambda s: s
        )
        offset = 0
        for i, sample in enumerate(loader):
            if sample.raw_motion_key != names[i] or sample.length != lens[i]:
                raise ValueError(
                    "Compact loader changed clip identity or order"
                )
            t = sample.tensors
            if not torch.all(t["motion_fps"] == 50):
                raise ValueError("Compact reader changed reference time")
            p, j = t["ref_root_pos"], t["ref_dof_pos"]
            xyzw = t["ref_root_rot"]
            q = torch.cat((xyzw[:, 3:4], xyzw[:, :3]), -1)
            r = quat_to_mat(q)
            v, qd = _gradient(p, CONTROL_DT), _gradient(j, CONTROL_DT)
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(r[2:] @ r[:-2].transpose(-1, -2)) / (
                2 * CONTROL_DT
            )
            w[0] = so3_log(r[1] @ r[0].T) / CONTROL_DT
            w[-1] = so3_log(r[-1] @ r[-2].T) / CONTROL_DT
            compact = torch.cat((p, q, v, w, j, qd), -1)
            destination[offset : offset + len(p)].copy_(compact)
            offset += len(p)
            if i % 1000 == 0:
                print(
                    json.dumps(
                        dict(
                            phase="compact_reference_load",
                            clips=i + 1,
                            total_clips=len(lens),
                            frames=offset,
                            residency=residency,
                        )
                    ),
                    flush=True,
                )
        dataset.close()
        if offset != result.num_frames:
            raise ValueError("Compact loader omitted reference frames")
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        a = result._pack
        (
            result.root_p,
            result._quaternion,
            result.root_v,
            result.root_w,
            result.q,
            result.qd,
        ) = (
            a[:, :3],
            a[:, 3:7],
            a[:, 7:10],
            a[:, 10:13],
            a[:, 13:42],
            a[:, 42:71],
        )
        for name in (
            "root_R",
            "root_v_local",
            "root_w_local",
            "root_gz",
            "body_p",
            "body_R",
            "body_v",
            "body_w",
        ):
            setattr(result, name, _Derived(result, name))
        result._initialize_indices(lens)
        groups = meta.get("dataset_groups")
        if groups:
            from holomotion.src.env.reference_tracking.reference_groups import (
                configure_reference_groups,
            )

            configure_reference_groups(result, groups)
        result.frame_seen = torch.zeros(
            result.num_frames, dtype=torch.bool, device=device
        )
        return result

    def _initialize_indices(self, lens):
        dev = self.device
        lengths = torch.tensor(lens, dtype=torch.long, device=dev)
        self.clip_len = lengths
        self.clip_start = lengths.cumsum(0) - lengths
        self.clip_end = self.clip_start + lengths - 1
        # The one-argument overload directly emits the repeated clip indices.
        # Avoid a second full-length index-select output at construction.
        self.clip_id = torch.repeat_interleave(
            lengths, output_size=self.num_frames
        )
        bins = (lengths - 2) // BIN_FRAMES + 1
        self.num_bins = sum((n - 2) // BIN_FRAMES + 1 for n in lens)
        prefix = bins.cumsum(0) - bins
        self.bin_clip = torch.repeat_interleave(
            bins, output_size=self.num_bins
        )
        local = torch.arange(self.num_bins, device=dev) - prefix[self.bin_clip]
        self.bin_start = self.clip_start[self.bin_clip] + local * BIN_FRAMES
        self.frame_bin = torch.empty(
            self.num_frames, dtype=torch.long, device=dev
        )
        for start in range(0, self.num_frames, 1_000_000):
            end = min(start + 1_000_000, self.num_frames)
            clips = self.clip_id[start:end]
            local_frame = (
                torch.arange(start, end, device=dev) - self.clip_start[clips]
            )
            self.frame_bin[start:end] = prefix[clips] + torch.minimum(
                local_frame // BIN_FRAMES, bins[clips] - 1
            )


    def bind_official_fk(self, model):
        """Use the original compiled model FK for either compact storage path."""
        from holomotion.src.env.reference_tracking.official_fk import (
            ForwardKinematics,
        )
        from holomotion.src.env.reference_tracking.robot import (
            G1_JOINT_NAMES,
            TRACKED_BODIES,
        )

        body_ids = torch.arange(1, model.nbody)
        adrs = torch.tensor(
            [model.jnt_qposadr[model.joint(n).id] for n in G1_JOINT_NAMES]
        )
        rows = torch.tensor([model.body(n).id - 1 for n in TRACKED_BODIES])
        official = ForwardKinematics(
            model, body_ids, adrs, rows, device=self.device
        )
        self._official_fk = torch.compile(
            official,
            dynamic=True,
            fullgraph=True,
            options={"max_fusion_size": 512},
        )

    def body_targets(self, frames):
        if getattr(self, "target_contract", None) == "native":
            return tuple(getattr(self, name)[frames] for name in ("body_p", "body_R", "body_v", "body_w"))
        if self._official_fk is not None:
            shape = frames.shape
            flat = frames.reshape(-1)
            p, q, v, w = self._official_fk(
                self.root_p[flat],
                self._quaternion[flat],
                self.q[flat],
                self.root_v[flat],
                self.root_w[flat],
                self.qd[flat],
            )
            return (
                p.reshape(shape + p.shape[1:]),
                quat_to_mat(q).reshape(shape + q.shape[1:-1] + (3, 3)),
                v.reshape(shape + v.shape[1:]),
                w.reshape(shape + w.shape[1:]),
            )
        forward = getattr(self._kin, "reference_forward", self._kin.forward)
        return forward(
            self.root_p[frames],
            self.root_R[frames],
            self.root_v[frames],
            self.root_w[frames],
            self.q[frames],
            self.qd[frames],
        )

    def body_positions(self, frames):
        """Avoid reconstructing unused twists for position-only consumers."""
        if self._official_fk is not None or not hasattr(
            self._kin, "reference_forward"
        ):
            return self.body_targets(frames)[0]
        return self._kin.reference_forward(
            self.root_p[frames],
            self.root_R[frames],
            self.root_v[frames],
            self.root_w[frames],
            self.q[frames],
            self.qd[frames],
            positions_only=True,
        )

    def local_actor_reference(self, start, horizon, future_frames):
        """Gather the same frames into a small GPU domain before the JAX scan."""
        frame = start["f"]
        length = horizon + 1 + (future_frames - 1) * self.goal_stride + 2
        clip_clamp = getattr(self, "actor_clip_clamp", False)
        if clip_clamp:
            # Historical compact actor convention, selectable for reproduction.
            ends = self.clip_end[self.clip_id[frame]]
            indices = torch.minimum(
                frame[:, None] + torch.arange(length, device=self.device),
                ends[:, None],
            )
        else:
            indices = (
                frame[:, None] + torch.arange(length, device=self.device)
            ).clamp(max=self.num_frames - 1)
        state = self.ref_state(indices)
        body = self.body_targets(indices)

        def flat(t):
            return t.reshape((-1,) + t.shape[2:]).contiguous()

        r = state[1]
        data = dict(
            root_p=flat(state[0]),
            root_R=flat(r),
            q=flat(state[4]),
            qd=flat(state[5]),
            root_v_local=flat(
                (r.transpose(-1, -2) @ state[2].unsqueeze(-1)).squeeze(-1)
            ),
            root_w_local=flat(
                (r.transpose(-1, -2) @ state[3].unsqueeze(-1)).squeeze(-1)
            ),
            **{
                name: flat(value)
                for name, value in zip(
                    ("body_p", "body_R", "body_v", "body_w"), body, strict=True
                )
            },
        )
        b = len(frame)
        base = torch.arange(b, device=self.device) * length
        if clip_clamp:
            data["clip_id"] = torch.arange(
                b, device=self.device
            ).repeat_interleave(length)
            data["clip_end"] = base + (ends - frame).clamp(max=length - 1)
        else:
            # A local row may span several original clips.
            data["clip_id"] = torch.arange(b * length, device=self.device)
            ends = self.clip_end[self.clip_id[indices]]
            data["clip_end"] = (
                base[:, None] + (ends - frame[:, None]).clamp(max=length - 1)
            ).reshape(-1)
        data["goal_stride"] = self.goal_stride
        local = dict(start, f=base)
        return data, local

    def record_visits(self, frames):
        self.frame_seen[frames] = True

    def coverage(self):
        visited = int(self.frame_seen.sum().item())
        if getattr(self, "target_contract", "official") == "native":
            return dict(
                residency=self.residency,
                loaded_clips=len(self.names),
                loaded_frames=self.num_frames,
                target_contract="native",
                body_state_storage="qualified_native_full_cache",
                compact_reference=False,
                unique_physical_training_frames_visited=visited,
                visited_fraction_of_loaded_frames=visited / self.num_frames,
                cache_turnover=False,
            )
        return dict(
            residency=self.residency,
            loaded_clips=len(self.names),
            loaded_frames=self.num_frames,
            compact_float_values_per_frame=71,
            compact_dtype="float32",
            compact_bytes=self.num_frames * 71 * 4,
            body_state_storage="on_demand_gpu_only",
            unique_physical_training_frames_visited=visited,
            visited_fraction_of_loaded_frames=visited / self.num_frames,
            cache_turnover=False,
        )
