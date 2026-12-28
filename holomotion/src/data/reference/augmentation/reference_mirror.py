"""Train-only sagittal reference augmentation before reference FK.

A draw belongs to a complete sampled window, including all future frames.
It changes raw reference root/DOF values, never robot state or environment
origins. FK subsequently regenerates all body poses and velocities.
"""

from __future__ import annotations
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ReferenceMirrorConfig:
    enabled: bool = False
    probability: float = 0.5

    @classmethod
    def parse(cls, config: Mapping | None) -> "ReferenceMirrorConfig":
        values = dict(config or {})
        unknown = set(values) - {"enabled", "probability"}
        if unknown:
            raise ValueError(
                f"Unknown reference_mirror options: {sorted(unknown)}"
            )
        enabled = values.get("enabled", False)
        probability = values.get("probability", 0.5)
        if not isinstance(enabled, bool):
            raise ValueError("reference_mirror.enabled must be boolean")
        if isinstance(probability, bool):
            raise ValueError("reference_mirror.probability must be numeric")
        probability = float(probability)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("reference_mirror.probability must be in [0,1]")
        return cls(enabled, probability)


class ReferenceWindowMirror:
    def __init__(
        self,
        config,
        *,
        joint_names: Sequence[str],
        dof_sign_by_name: Mapping[str, float] | None,
        seed: int,
    ):
        self.config = ReferenceMirrorConfig.parse(config)
        self.seed = int(seed)
        self._generator = None
        self._worker_key = None
        self.permutation = None
        self.signs = None
        if not self.config.enabled or self.config.probability == 0:
            return
        names = list(joint_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("Mirror joint order must be nonempty and unique")
        signs = dict(dof_sign_by_name or {})
        missing = set(names) - set(signs)
        if missing:
            raise ValueError(f"Missing mirror DOF signs: {sorted(missing)}")
        ids = {name: i for i, name in enumerate(names)}
        partners = []
        for name in names:
            partner = (
                "right_" + name[5:]
                if name.startswith("left_")
                else "left_" + name[6:]
                if name.startswith("right_")
                else name
            )
            if partner not in ids:
                raise ValueError(
                    f"Missing mirrored joint counterpart: {partner}"
                )
            partners.append(ids[partner])
        self.permutation = torch.tensor(partners, dtype=torch.long)
        self.signs = torch.tensor([float(signs[name]) for name in names])
        if not bool(((self.signs == 1) | (self.signs == -1)).all()):
            raise ValueError("Mirror signs must be exactly +1 or -1")
        if not torch.equal(
            self.permutation[self.permutation], torch.arange(len(names))
        ) or not torch.equal(
            self.signs * self.signs[self.permutation], torch.ones(len(names))
        ):
            raise ValueError(
                "Mirror joint permutation/signs must be an involution"
            )

    def _draw(self) -> bool:
        probability = self.config.probability
        if probability in (0.0, 1.0):
            return probability == 1.0
        worker = torch.utils.data.get_worker_info()
        worker_key = (
            os.getpid(),
            worker.id if worker else -1,
            worker.seed if worker else 0,
        )
        if self._worker_key != worker_key:
            # Dedicated CPU RNG; do not consume policy/source-sampler randomness.
            self._generator = torch.Generator(device="cpu")
            worker_seed = worker.seed if worker else 0
            self._generator.manual_seed(
                (self.seed + worker_seed + 0x5DEECE66D) % (2**63 - 1)
            )
            self._worker_key = worker_key
        return bool(
            torch.rand((), generator=self._generator).item() < probability
        )

    def transform(self, root_pos, root_quat_xyzw, dof_pos):
        if self.permutation is None:
            raise RuntimeError("No active mirror joint contract")
        if (
            root_pos.ndim != 2
            or root_pos.shape[-1] != 3
            or root_quat_xyzw.shape != (root_pos.shape[0], 4)
            or dof_pos.shape != (root_pos.shape[0], self.permutation.numel())
        ):
            raise ValueError("Mirror expects [T,3], [T,4 XYZW], [T,num_dofs]")
        if root_pos.device.type != "cpu" or dof_pos.device.type != "cpu":
            raise ValueError(
                "Reference augmentation must run on CPU before FK/cache staging"
            )
        # For S=diag(1,-1,1), orientation R becomes S R S.
        return (
            root_pos * root_pos.new_tensor([1, -1, 1]),
            root_quat_xyzw * root_quat_xyzw.new_tensor([-1, 1, -1, 1]),
            dof_pos.index_select(-1, self.permutation)
            * self.signs.to(dtype=dof_pos.dtype),
        )

    def apply(self, arrays) -> bool | None:
        if not self.config.enabled:
            return None
        mirrored = self._draw()
        if mirrored:
            values = self.transform(
                arrays["ref_root_pos"],
                arrays["ref_root_rot"],
                arrays["ref_dof_pos"],
            )
            for key, value in zip(
                ("ref_root_pos", "ref_root_rot", "ref_dof_pos"), values
            ):
                arrays[key] = value
        return mirrored
