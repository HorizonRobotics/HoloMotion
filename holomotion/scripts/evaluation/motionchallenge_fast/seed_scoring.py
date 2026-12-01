"""Evaluate pinned SEED scoring targets at the active slots' metric clocks."""

import mujoco_warp as mjw
import torch
import warp as wp


class SeedScoringReference:
    def __init__(self, world, bank, protocol, slots, device):
        self.bank = bank
        self.period = protocol["metric_period_s"]
        self.body_names = tuple(protocol["metric_bodies"])
        anchor = protocol["failure"]["anchor_body"]
        if anchor not in self.body_names:
            self.body_names = (anchor, *self.body_names)
        self.root_row = self.body_names.index(anchor)
        self.body_rows = [
            self.body_names.index(name) for name in protocol["metric_bodies"]
        ]
        self.metadata = {
            "reference_convention": "native-pose-slerp-f32-kinematics-v1",
            "storage": "active_slots",
        }
        self.device = device
        self.wxyz = torch.tensor([3, 0, 1, 2], device=device)
        self.qids = torch.as_tensor(
            world.qadr, device=device, dtype=torch.long
        )
        self.bodies = torch.tensor(
            [world.model.body(n).id for n in self.body_names], device=device
        )
        with wp.ScopedDevice(str(device)), self.stream():
            self.model = mjw.put_model(world.model)
            self.data = mjw.make_data(
                world.model, nworld=slots, nconmax=1, njmax=1
            )
            self.qpos = wp.to_torch(self.data.qpos)
            self.qpos[:] = torch.as_tensor(
                world.model.qpos0, device=device, dtype=self.qpos.dtype
            )

    def stream(self):
        return wp.ScopedStream(
            wp.stream_from_torch(torch.cuda.current_stream(self.device)),
            sync_enter=False,
            sync_exit=False,
        )

    def get(self, clips, steps):
        times = torch.minimum(
            steps.double() * self.period, self.bank.duration[clips]
        )
        _, pos, quat, joints = self.bank.sample(clips, times)
        self.qpos[:, :3] = pos
        self.qpos[:, 3:7] = quat[:, self.wxyz]
        self.qpos[:, self.qids] = joints.float()
        with wp.ScopedDevice(str(self.device)), self.stream():
            mjw.kinematics(self.model, self.data)
        bodies = wp.to_torch(self.data.xpos)[:, self.bodies]
        return pos.float(), quat.float(), joints.float(), bodies
