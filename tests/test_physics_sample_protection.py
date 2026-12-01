import copy
import unittest
import torch
from holomotion.src.env.reference_tracking.physics_sanity import PhysicalSanity
from holomotion.src.algo.supermimic.buffer import ReplayBuffer, FIELDS
from holomotion.src.algo.supermimic.networks import RunningNorm
from holomotion.src.algo.supermimic.sample_protection import (
    update_valid_norm,
    snapshot_norm,
    restore_norm,
)


def policy():
    return PhysicalSanity([40.0] * 29, [[-3.0, 3.0]] * 29)


def transition(step, N=2):
    tr = {
        key: torch.zeros(
            (N,) + ((shape,) if isinstance(shape, int) else shape), dtype=dtype
        )
        for key, (shape, dtype) in FIELDS.items()
    }
    tr["s"][:, 2] = tr["s1"][:, 2] = 1.0
    tr["s"][:, 3] = tr["s1"][:, 3] = 1.0
    tr["s"][:, 0] = step * 0.01
    tr["s1"][:, 0] = (step + 1) * 0.01
    tr["ep_step"].fill_(step)
    tr["f"].fill_(step)
    tr["valid"] = torch.ones(N, dtype=torch.bool)
    return tr


class ProtectionTests(unittest.TestCase):
    def test_limits_reject_observed_failure_keep_generous_finite_inputs(self):
        p = policy()
        state = transition(0)["s"]
        state[:, 42] = 300
        self.assertTrue(p.flat_valid(state).all())
        state[1, 42] = 15588
        self.assertEqual(p.flat_valid(state).tolist(), [True, False])
        state[1, 42] = float("nan")
        self.assertFalse(p.flat_valid(state)[1])

    def test_all_healthy_sampling_and_norm_are_bitwise_equivalent(self):
        baseline = ReplayBuffer(16, 2, "cpu", mixed_actuators=True)
        guarded = ReplayBuffer(
            16, 2, "cpu", mixed_actuators=True, protection=policy()
        )
        for i in range(16):
            tr = transition(i % 5)
            tr["done"].fill_(i % 5 == 4)
            baseline.add(tr)
            guarded.add(tr)
        for method, args in [
            ("sample_windows", (128, 4)),
            ("sample_complete_windows", (128, 4)),
            ("sample_starts", (128, 8)),
        ]:
            torch.manual_seed(18)
            left = getattr(baseline, method)(*args)
            torch.manual_seed(18)
            right = getattr(guarded, method)(*args)
            pairs = (
                zip(left, right)
                if isinstance(left, tuple)
                else [(left, right)]
            )
            for l, r in pairs:
                for key in l:
                    self.assertTrue(torch.equal(l[key], r[key]), (method, key))
        one = RunningNorm(3)
        two = copy.deepcopy(one)
        values = torch.arange(15.0).reshape(5, 3)
        one.update(values)
        update_valid_norm(two, values, torch.ones(5, dtype=torch.bool))
        for name in ("mean", "var", "count"):
            self.assertTrue(
                torch.equal(getattr(one, name), getattr(two, name))
            )

    def test_invalid_terminal_never_enters_either_wm_sampler_or_actor_history(
        self,
    ):
        buffer = ReplayBuffer(
            16, 2, "cpu", mixed_actuators=True, protection=policy()
        )
        for i in range(16):
            tr = transition(i)
            if i == 7:
                tr["s1"][1, 42] = 15588.0
                tr["done"][1] = True
            buffer.add(tr)
        self.assertFalse(buffer.sample_valid[7, 1])
        self.assertTrue(buffer.data["done"][7, 1])
        for sampler in (buffer.sample_windows, buffer.sample_complete_windows):
            out = sampler(4096, 4)
            self.assertTrue(torch.isfinite(out["s1"]).all())
            self.assertFalse(
                ((out["s1"][..., 42] > 1000) & (out["mask"] != 0)).any()
            )
        start, history = buffer.sample_starts(4096, 8)
        self.assertTrue(torch.isfinite(start["s"]).all())
        self.assertTrue(torch.isfinite(history["s"]).all())
        self.assertFalse((history["s"][..., 42] > 1000).any())

    def test_valid_terminal_stays_valid_and_disjoint_episodes_are_cut(self):
        buffer = ReplayBuffer(16, 2, "cpu", protection=policy())
        for i in range(16):
            tr = transition(i if i < 7 else i + 10)
            tr["done"][0] = i == 5
            buffer.add(tr)
        self.assertTrue(buffer.sample_valid[5, 0])
        self.assertTrue(buffer.break_after[6].all())
        torch.manual_seed(3)
        start, hist = buffer.sample_starts(4096, 12)
        differences = hist["ep_step"][:, 1:] - hist["ep_step"][:, :-1]
        self.assertTrue(((differences == 0) | (differences == 1)).all())

    def test_old_nan_replay_is_quarantined_without_deleting_raw_evidence(self):
        old = ReplayBuffer(8, 2, "cpu")
        for i in range(8):
            tr = transition(i)
            if i == 3:
                tr["s1"][0, 42] = float("nan")
            old.add(tr)
        raw = old.state_dict()
        protected = ReplayBuffer(8, 2, "cpu", protection=policy())
        protected.load_state_dict(raw)
        self.assertEqual(protected.protection_audit["newly_quarantined"], 1)
        self.assertTrue(torch.isnan(protected.data["s1"][3, 0, 42]))
        out = protected.sample_windows(4096, 4)
        for key in ("s", "s1", "a", "xi"):
            self.assertTrue(torch.isfinite(out[key]).all(), key)
        restored = ReplayBuffer(8, 2, "cpu", protection=policy())
        restored.load_state_dict(protected.state_dict())
        self.assertFalse(restored.sample_valid[3, 0])

    def test_every_norm_skips_invalid_rows_and_before_action_can_rollback(
        self,
    ):
        values = torch.tensor(
            [[1.0, 2.0], [float("nan"), 15588.0], [3.0, 4.0]]
        )
        valid = torch.tensor([True, False, True])
        a = RunningNorm(2)
        b = RunningNorm(2)
        b.update(values[valid])
        saved = snapshot_norm(a)
        a.update(torch.nan_to_num(values))
        restore_norm(a, saved)
        update_valid_norm(a, values, valid)
        for name in ("mean", "var", "count"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)))
        before = snapshot_norm(a)
        update_valid_norm(a, values, torch.zeros(3, dtype=torch.bool))
        for name in before:
            self.assertTrue(torch.equal(before[name], getattr(a, name)))


if __name__ == "__main__":
    unittest.main()
