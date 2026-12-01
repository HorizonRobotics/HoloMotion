"""CPU buffer ownership checks; not CUDA math qualification."""
import json
from pathlib import Path
import unittest
import torch
from holomotion.src.env.reference_tracking.workspace_liveness import plan_workspace_slots, verify_workspace_slots

TREE = json.loads((Path(__file__).resolve().parent / "fixtures/g1_workspace_tree.json").read_text())

class WorkspaceLiveness(unittest.TestCase):
    def test_real_tree_uses_three_slots_without_overlap(self):
        plan = plan_workspace_slots(TREE["parent"])
        self.assertEqual(plan.slot_count,3)
        self.assertEqual(len(plan.node_slots),30)
        self.assertEqual(plan.last_use[0],13)
        self.assertNotEqual(plan.node_slots[0],plan.node_slots[13])
        self.assertEqual((30-plan.slot_count)*72*172032,334430208)

    def test_same_launch_and_future_consumer_alias_rejected(self):
        parent = TREE["parent"]
        plan = plan_workspace_slots(parent)
        bad = list(plan.node_slots)
        bad[1] = bad[0]
        with self.assertRaises(ValueError):verify_workspace_slots(parent,bad)
        bad = list(plan.node_slots)
        # Root is still needed by future waist_yaw launch13.
        bad[6] = bad[0]
        with self.assertRaises(ValueError):verify_workspace_slots(parent,bad)
        with self.assertRaises(ValueError):plan_workspace_slots([-1,-1])

    def test_four_components_replay_and_tracked_outputs_match_full_buffers(self):
        parent = TREE["parent"]
        tracked = TREE["tracked_idx"]
        plan = plan_workspace_slots(parent)
        for shape in ((3,),(3,3),(3,),(3,)):
            slots = [torch.empty((17,)+shape) for _ in range(plan.slot_count)]
            nodes = [slots[slot] for slot in plan.node_slots]
            for replay in range(2):
                native = []
                actual_targets = {}
                for node,par in enumerate(parent):
                    if par < 0:
                        value = torch.arange(nodes[0].numel(),dtype=torch.float32).view_as(nodes[0])+replay*1000
                    else:
                        self.assertNotEqual(nodes[node].data_ptr(),nodes[par].data_ptr())
                        value = nodes[par]+node+1
                    nodes[node].copy_(value)
                    native.append(value.clone() if par<0 else native[par]+node+1)
                    if node in tracked:actual_targets[node] = nodes[node].clone()
                for node in tracked:
                    torch.testing.assert_close(actual_targets[node],native[node],rtol=0,atol=0)
        self.assertFalse(torch.cuda.is_initialized())

if __name__ == "__main__":unittest.main()
