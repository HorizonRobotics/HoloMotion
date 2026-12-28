"""Collect alternating benchmark worlds into one C4 learner batch."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw

from .benchmark_plant import BenchmarkPlant
from .deterministic_gpu import DeterministicTrackingBackend
from .plant_allocation import PlantAllocation
from .kinematics import G1Kinematics
from .warp_backend import WarpTrackingBackend


class BenchmarkWorlds(WarpTrackingBackend):
    benchmark_reset_graphs = True
    paired_sampler_owner = True
    _capture_advance = DeterministicTrackingBackend._capture_advance
    _replay_advance = DeterministicTrackingBackend._replay_advance
    enable_transition_graph = DeterministicTrackingBackend.enable_transition_graph

    def __init__(self, plant, motion, mdp, num_envs, *, device, **options):
        self.floor_name = plant.floor_name
        self.plant = plant
        self.domain = plant.name
        # Both compiled benchmark assets expose the same policy and state order.
        if not (np.array_equal(plant.qadr, np.arange(7, 36))
                and np.array_equal(plant.vadr, np.arange(6, 35))
                and np.array_equal(plant.actuator, np.arange(29))):
            raise ValueError("Benchmark state/action layout differs from policy")
        self.limit = torch.tensor(plant.effort, device=device, dtype=torch.float32)
        self.kp = torch.as_tensor(plant.kp, device=device, dtype=torch.float32)
        self.kd = torch.as_tensor(plant.kd, device=device, dtype=torch.float32)
        self.plant_kin = G1Kinematics(device, plant.model)
        self.canonical = None
        super().__init__(plant.model, motion, mdp, num_envs, device=device, **options)
        self.default_q.copy_(torch.as_tensor(plant.offset, device=device))
        self.alpha.copy_(torch.as_tensor(plant.scale, device=device))

    def reset(self, ids, frames=None):
        super().reset(ids, frames)
        if not len(ids):
            return
        # Use published material, nominal COM and the adapter's PD setpoint.
        self._friction[ids] = torch.as_tensor(self.cpu_model.geom_friction, dtype=self._friction.dtype, device=self.device)
        self._com[ids, self._torso_id] = self._nominal_com[ids]
        self.xi[ids] = 0
        self.xi[ids, 0] = self._friction[ids, self._ground_id, 0]
        self.ctrl[ids] = 0

    def _advance(self):
        for i in range(self.plant.substeps):
            guard = self.physics_protection
            if guard is not None:
                guard.before_substep(i)
            torque = self.kp * (self.position_target - self.qpos[:, 7:]) - self.kd * self.qvel[:, 6:]
            self.ctrl.copy_(torch.clamp(torque, -self.limit, self.limit))
            if guard is not None:
                guard.after_actuator(i)
            mjw.step(self.model, self.data)
            if self.heft and i == self.plant.substeps - 2:
                self.heft_penultimate_qd.copy_(self.qvel[:, 6:])
            self._overflow_seen.bitwise_or_(wp.to_torch(self.data.overflow))
            if guard is not None:
                guard.after_substep(i)


from holomotion.src.env.reference_tracking.reset_options import _reset_options


class BenchmarkBatch:
    def __init__(self, reference_model, motion, mdp, num_envs, *, args, **options):
        manifest = Path(args.benchmark_plants)
        layout = PlantAllocation.read(manifest, num_envs)
        plants = [BenchmarkPlant.from_config(path) for path in layout.profiles]
        if len(set(p.name for p in plants)) != len(plants):
            raise ValueError("Domain names must be unique")
        self.groups = []
        self.layout = layout
        domains = torch.tensor(layout.environment_domains, device=options["device"])
        self.manifest_digest = sha256(manifest.read_bytes()).hexdigest()
        self.N, self.motion, self.reset_sampler = num_envs, motion, None
        self.worlds = []
        for i, (plant, count) in enumerate(zip(plants, layout.counts, strict=True)):
            if not count:
                continue
            self.groups.append(torch.where(domains == i)[0])
            self.worlds.append(BenchmarkWorlds(
                plant, motion, mdp, count,
                **options, **_reset_options(args), physics_sanity_v1=args.physics_sanity_v1,
                protection_output=args.output / "physics_quarantine" / plant.name,
            ))
        # The C4 learner checkpoints these legacy bin tensors even when the
        # official sampler owns the active distribution. Share their storage.
        self.bin_G = self.worlds[0].bin_G
        self.bin_w_avg = self.worlds[0].bin_w_avg
        for w in self.worlds:
            w.bin_G, w.bin_w_avg = self.bin_G, self.bin_w_avg
        self.physics_protection = self.worlds[0].physics_protection
        self.max_episode_steps = self.worlds[0].max_episode_steps
        packed_ids = torch.cat(self.groups)
        self.inverse = torch.argsort(packed_ids)
        self.domain_samples = [0] * len(self.worlds)
        self.medium_graphs_ready = False
        self._sync()

    def metadata(self):
        return dict(engine="mujoco_warp.step", reference_features="C4", control_substeps=4,
                    control_period_s=0.02, manifest_sha256=self.manifest_digest,
                    domains={w.domain: dict(worlds=w.N, geometries=w.cpu_model.ngeom,
                                           config_sha256=w.plant.profile_sha256,
                                           model_sha256=sha256(w.cpu_model.__getstate__()).hexdigest(),
                                           environment_count=w.N)
                             for i, w in enumerate(self.worlds)})

    def _sync(self):
        for key in ("f", "ep_step", "a_prev", "xi"):
            setattr(self, key, self.combine([getattr(w, key) for w in self.worlds]))

    def combine(self, values):
        return torch.cat(values).index_select(0, self.inverse)

    def state(self):
        return tuple(self.combine(v) for v in zip(*(w.state() for w in self.worlds), strict=True))

    def reset(self, ids):
        selected = torch.zeros(self.N, dtype=torch.bool, device=ids.device)
        selected[ids] = True
        for w, group in zip(self.worlds, self.groups, strict=True):
            w.reset(torch.where(selected[group])[0])
        self._sync()

    def enable_transition_graph(self):
        for w in self.worlds:
            w.enable_transition_graph()

    def step(self, action):
        from holomotion.src.data.reference.sampling.official_return_sampler import record_native_transition

        if self.domain_samples[0] >= 350 * self.worlds[0].N and not self.medium_graphs_ready:
            self.medium_graphs_ready = True
            for world in self.worlds:
                guard = getattr(world, "reset_guard", None)
                if guard is not None:
                    guard._graph_limit = 32
        rows = []
        for i, w in enumerate(self.worlds):
            w.reset_sampler = self.reset_sampler
            rows.append(w.step(action.index_select(0, self.groups[i])))
            self.domain_samples[i] += w.N
        result = {k: self.combine([r[k] for r in rows]) for k in rows[0]
                  if k not in ("terms", "ep_len", "ep_ret_norm")}
        result["terms"] = {k: self.combine([r["terms"][k] for r in rows]) for k in rows[0]["terms"]}
        for key in ("ep_len", "ep_ret_norm"):
            values = [row[key] for row in rows if key in row]
            if values:
                result[key] = torch.cat(values)
        if self.reset_sampler is not None:
            record_native_transition(self.reset_sampler, result, self.motion, self.max_episode_steps)
        self._sync()
        return result

    def status_summary(self, **kwargs):
        return {w.domain: dict(physical_samples=self.domain_samples[i], **w.status_summary(**kwargs))
                for i, w in enumerate(self.worlds)}
