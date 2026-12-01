"""CPU-only stationary wiring; no native CUDA arithmetic qualification."""
from pathlib import Path
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest
import torch
from holomotion.src.env.reference_tracking.stationary_compact_reference import (
    StationaryCompactReference, _CanonicalBodyBuilder, BODY_FIELDS,
)
from holomotion.src.algo.supermimic.config import SuperMimicConfig, CRITIC_K2_FMA_CONTRACT
from holomotion.scripts.training.holomotion_1_5_runner import build_parser

class StationaryContract(unittest.TestCase):
    def test_public_opt_in_and_config(self):
        p = build_parser()
        cli = ["--manifest", "m", "--robot-urdf", "r", "--output", "o"]
        self.assertFalse(p.parse_args(cli).reference_stationary_compact)
        self.assertTrue(p.parse_args(cli + ["--reference-stationary-compact"]).reference_stationary_compact)
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "m").write_text("{}")
            (d / "r").write_text("<robot/>")
            cfg = SuperMimicConfig.from_mapping(dict(manifest=d/"m", robot_urdf=d/"r", output=d/"o", critic_k2_fma=True, reference_stationary_compact=True, **CRITIC_K2_FMA_CONTRACT))
            cfg.validate()
            for delta in ({"critic_k2_fma": False}, {"reference_compact": True}, {"reference_residency": "host"}):
                with self.assertRaises(ValueError):
                    replace(cfg, **delta).validate()

    def test_canonical_builder_preserves_source_rows_and_tail(self):
        class Kin:
            def forward(self, p, *unused):
                return tuple(p[:, None, :].expand(-1, 14, -1).unsqueeze(-1).expand(-1, -1, -1, 3) if name == "body_R" else p[:, None, :].expand(-1, 14, -1) for name in BODY_FIELDS)
        b = _CanonicalBodyBuilder(Kin(), 65536+17, "cpu")
        x = torch.arange((65536+17)*3, dtype=torch.float32).view(-1,3)
        for chunk in (x[:65536], x[65536:]):
            result = b.forward(chunk)
            self.assertTrue(all(v.shape[1] == 0 for v in result))
        self.assertEqual(b.blocks, [(0,65536),(65536,17)])
        torch.testing.assert_close(b.body_p[:,0], x, rtol=0,atol=0)
        torch.testing.assert_close(b.special_targets[0][0,0], x[65535],rtol=0,atol=0)
        self.assertEqual(sum(v.numel()*v.element_size() for v in b.special_targets),1008)

    def test_full_local_window_and_native_goal_boundaries(self):
        m = StationaryCompactReference.__new__(StationaryCompactReference)
        n = m.num_frames = 128
        m.device = "cpu"
        m.goal_stride = 5
        for field, width in (("root_p",3),("root_v",3),("root_w",3),("root_v_local",3),("root_w_local",3),("q",29),("qd",29)):
            setattr(m, field, torch.arange(n*width,dtype=torch.float32).view(n,width)/10)
        m.root_R = torch.eye(3).expand(n,3,3).clone()
        m.clip_end = torch.tensor([69,127])
        m.clip_id = torch.cat((torch.zeros(70,dtype=torch.long),torch.ones(58,dtype=torch.long)))
        fields = tuple(torch.arange(n*14*(9 if name == "body_R" else 3),dtype=torch.float32).view((n,14)+( (3,3) if name == "body_R" else (3,))) for name in BODY_FIELDS)
        class State:
            def body_targets(self,ids): return tuple(value[ids] for value in fields)
        m._native_mma = State()
        start = {"f":torch.tensor([60,100]),"payload":torch.tensor([3,4])}
        data, local = m.local_actor_reference(start,24,4)
        idx = (start["f"][:,None]+torch.arange(42)).clamp(max=n-1)
        for name, native in zip(BODY_FIELDS,fields,strict=True):
            self.assertEqual(data[name].shape[0],84)
            torch.testing.assert_close(data[name].reshape((2,42)+native.shape[1:]),native[idx],rtol=0,atol=0)
        self.assertEqual(local["f"].tolist(),[0,42])
        self.assertIs(local["payload"],start["payload"])
        from holomotion.src.env.reference_tracking.motion import MotionLib
        torch.testing.assert_close(m.goal(start["f"],4),MotionLib.goal(m,start["f"],4),rtol=0,atol=0)
        self.assertEqual(m.future_frames(torch.tensor([68,69,127]),4).tolist(),[[69,69,69,69],[69,69,69,69],[127,127,127,127]])

    def test_tensor_negative_indices_normalized_and_invalid_rejected(self):
        m = StationaryCompactReference.__new__(StationaryCompactReference)
        m.num_frames = 17
        m.root_p = torch.zeros(17,3)
        x = torch.tensor([-17,-1,0,16],dtype=torch.int32)
        self.assertEqual(m.frame_indices(x).tolist(),[0,16,0,16])
        for bad in (torch.tensor([-18]),torch.tensor([17])):
            with self.assertRaises(IndexError):m.frame_indices(bad)
        self.assertEqual(m.frame_indices(slice(16,10,-2)).tolist(),[16,14,12])

if __name__ == "__main__":unittest.main()
