import unittest
import copy
import torch
from holomotion.src.env.reference_tracking.representation_observation import DIMS, observation, prepare_representation
from holomotion.src.env.reference_tracking.rotations import axis_angle_to_mat

class Motion:
    def __init__(self):
        self.goal_stride = 2
        self.root_p = torch.zeros(25,3); self.root_p[:,0] = torch.arange(25)*.02; self.root_p[:,2] = 1
        z = torch.tensor([0.,0.,1.]); self.root_R=axis_angle_to_mat(z, torch.arange(25)*.01)
        self.root_v=torch.zeros(25,3); self.root_v[:,0]=1
        self.root_v_local = (self.root_R.transpose(-1,-2) @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = torch.zeros(25,3);self.root_w_local[:,2]=.5
        self.root_w = (self.root_R @ self.root_w_local.unsqueeze(-1)).squeeze(-1)
        self.q=torch.zeros(25,29); self.qd=torch.zeros(25,29)
        self.body_p=self.root_p[:,None,:].expand(-1,14,-1).clone()
        self.body_R=self.root_R[:,None,:,:].expand(-1,14,-1,-1).clone()
        prepare_representation(self, "scalebfm_style")
        self.clip_start=torch.tensor([0]);self.clip_end=torch.tensor([24]);self.clip_id=torch.zeros(25,dtype=torch.long)
    def future_frames(self,f,k):
        return (f.unsqueeze(-1)+1+torch.arange(k)*self.goal_stride).clamp_max(24)

class Check(unittest.TestCase):
    def test_all_shapes_finite_and_input_grad(self):
        m=Motion(); frame=torch.tensor([0,10]);
        r=m.root_R[frame].detach().requires_grad_(); q=torch.zeros(2,29,requires_grad=True)
        s=(torch.zeros(2,3),r,torch.zeros(2,3),torch.zeros(2,3),q,torch.zeros(2,29))
        for name,dim in DIMS.items():
            obs=observation(s,torch.zeros(2,29),frame,m,torch.zeros(29),name,10,torch.zeros(2,33))
            self.assertEqual(tuple(obs.shape),(2,(93 if name == "sm823_style" else 99)+dim*10));self.assertTrue(torch.isfinite(obs).all())
            g=torch.autograd.grad(obs.sum(),(r,q),retain_graph=True,allow_unused=True)
            self.assertIsNotNone(g[0]);self.assertTrue(torch.isfinite(g[0]).all());self.assertTrue(torch.isfinite(g[1]).all())
    def test_heft_ablation_preserves_base_and_extra_semantics(self):
        m = Motion()
        frame = torch.tensor([0, 23])
        state = (torch.zeros(2, 3), m.root_R[frame], torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(2, 29), torch.zeros(2, 29))
        base = observation(state, torch.zeros(2, 29), frame, m, torch.zeros(29), 'heft_style', 4)
        base = base[:, 99:].reshape(2, 4, 71)
        future = m.future_frames(frame, 4)
        for name in ('heft_endpos', 'heft_heading', 'heft_refvel'):
            obs = observation(state, torch.zeros(2, 29), frame, m, torch.zeros(29), name, 4)
            target = obs[:, 99:].reshape(2, 4, DIMS[name])
            self.assertTrue(torch.equal(target[..., :71], base))
            if name == 'heft_endpos':
                pos = m.body_p[future][..., [10, 13, 3, 6], :] - m.root_p[future].unsqueeze(-2)
                expected = (m.root_R[future].transpose(-1, -2).unsqueeze(-3) @ pos.unsqueeze(-1)).squeeze(-1).flatten(-2)
                self.assertTrue(torch.allclose(target[..., 71:], expected))
            elif name == 'heft_heading':
                delta = torch.atan2(m.root_R[future][..., 1, 0], m.root_R[future][..., 0, 0]) - torch.atan2(state[1][..., 1, 0], state[1][..., 0, 0]).unsqueeze(-1)
                self.assertTrue(torch.allclose(target[..., 71:], torch.stack((delta.sin(), delta.cos()), -1)))
            else:
                valid = (frame[:, None] + 1 + torch.arange(4) * m.goal_stride <= 24).unsqueeze(-1)
                expected = torch.cat((m.root_v_local[future] * valid, m.root_w_local[future] * valid), -1)
                self.assertTrue(torch.allclose(target[..., 71:], expected))

    def test_supermimic_padding_masks_velocities(self):
        m=Motion(); f=torch.tensor([23]); state=(torch.zeros(1,3),m.root_R[:1],torch.zeros(1,3),torch.zeros(1,3),torch.zeros(1,29),torch.zeros(1,29))
        obs=observation(state,torch.zeros(1,29),f,m,torch.zeros(29),'sm823_style',10,torch.zeros(1,33))
        targets=obs[:,93:].reshape(1,10,73)
        self.assertAlmostEqual(float(targets[0,0,9]),float(m.root_v_local[-1,0]))
        self.assertTrue(torch.equal(targets[0,1:,9:15],torch.zeros(9,6)))
        self.assertTrue(torch.equal(targets[0,1:,44:73],torch.zeros(9,29)))
    def test_fixed_anchor_and_so3_reconstruction(self):
        from holomotion.src.env.reference_tracking.rotations import mat_to_6d, so3_log
        m=Motion(); f=torch.tensor([5]);state=(torch.zeros(1,3),m.root_R[:1],torch.zeros(1,3),torch.zeros(1,3),torch.zeros(1,29),torch.zeros(1,29))
        old=observation(state,torch.zeros(1,29),f,m,torch.zeros(29),'old38',10)
        self.assertAlmostEqual(old[0,99].item(), .12, places=5)
        rot6=mat_to_6d(m.root_R[:2]).reshape(2,3,2)
        c0=torch.nn.functional.normalize(rot6[:,:,0],dim=-1)
        c1=rot6[:,:,1]-(c0*rot6[:,:,1]).sum(-1,keepdim=True)*c0
        c1=torch.nn.functional.normalize(c1,dim=-1)
        restored=torch.stack((c0,c1,torch.linalg.cross(c0,c1,dim=-1)),dim=-1)
        body_w=so3_log(restored[0].T @ restored[1])/.02
        self.assertTrue(torch.allclose(body_w,torch.tensor([0.,0.,.5]),atol=1e-5))
    def test_velocity_yaw_rate_and_end_clamp(self):
        m=Motion();s=(torch.zeros(1,3),m.root_R[0:1],torch.zeros(1,3),torch.zeros(1,3),torch.zeros(1,29),torch.zeros(1,29))
        obs=observation(s,torch.zeros(1,29),torch.tensor([0]),m,torch.zeros(29),'vel35',10)
        self.assertAlmostEqual(obs[0,99+2].item(),.5,places=4)
        self.assertAlmostEqual(obs[0,99+3].item(),1.,places=5)
        old=observation(s,torch.zeros(1,29),torch.tensor([10]),m,torch.zeros(29),'old38',10)
        self.assertTrue(torch.equal(old[0,-38:],old[0,-76:-38]))

    def test_new_methods_cannot_observe_robot_translation_or_linear_velocity(
        self,
    ):
        m = Motion()
        frame = torch.tensor([1, 8])
        rotation = m.root_R[frame]
        q = torch.arange(58, dtype=torch.float32).reshape(2, 29) / 50
        qd = q / 10
        gyro_w = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        state = (torch.zeros(2, 3), rotation, torch.zeros(2, 3), gyro_w, q, qd)
        changed = (
            torch.full((2, 3), 12345.0),
            rotation,
            torch.full((2, 3), -9999.0),
            gyro_w,
            q,
            qd,
        )
        for name in (
            "sonic11_style",
            "grit_style",
            "heft_style",
            "humanoidgpt_style",
            "scalebfm_style",
        ):
            with self.subTest(name=name):
                first = observation(
                    state,
                    torch.zeros(2, 29),
                    frame,
                    m,
                    torch.zeros(29),
                    name,
                    10,
                )
                second = observation(
                    changed,
                    torch.zeros(2, 29),
                    frame,
                    m,
                    torch.zeros(29),
                    name,
                    10,
                )
                self.assertTrue(torch.equal(first, second))

    def test_stride_two_uses_only_requested_reference_slots(self):
        m = Motion()
        m.q = (
            torch.arange(25, dtype=torch.float32)[:, None]
            .expand(25, 29)
            .clone()
        )
        frame = torch.tensor([0])
        state = (
            torch.zeros(1, 3),
            m.root_R[:1],
            torch.zeros(1, 3),
            torch.zeros(1, 3),
            torch.zeros(1, 29),
            torch.zeros(1, 29),
        )
        expected = torch.arange(1, 20, 2, dtype=torch.float32)
        for name, q_index in (
            ("sonic11_style", 0),
            ("grit_style", 0),
            ("heft_style", 9),
            ("humanoidgpt_style", 0),
        ):
            with self.subTest(name=name):
                result = observation(
                    state,
                    torch.zeros(1, 29),
                    frame,
                    m,
                    torch.zeros(29),
                    name,
                    10,
                )
                future = result[:, 99:].reshape(1, 10, DIMS[name])
                self.assertTrue(torch.equal(future[0, :, q_index], expected))

    def test_scalebfm_reference_forcing_does_not_use_robot_world_position(
        self,
    ):
        m = Motion()
        frame = torch.tensor([0])
        state = (
            torch.tensor([[5.0, 9.0, 2.0]]),
            torch.eye(3)[None],
            torch.zeros(1, 3),
            torch.zeros(1, 3),
            torch.zeros(1, 29),
            torch.zeros(1, 29),
        )
        result = observation(
            state,
            torch.zeros(1, 29),
            frame,
            m,
            torch.zeros(29),
            "scalebfm_style",
            10,
        )
        target = result[0, 99:].reshape(10, 98)
        # Every body in the fixture coincides with its reference root. The
        # desired displacement is +0.02, +0.06, ... relative to frame zero.
        expected = torch.arange(1, 20, 2, dtype=torch.float32) * 0.02
        self.assertTrue(torch.allclose(target[:, 0], expected, atol=1e-6))
        self.assertTrue(torch.allclose(target[:, 1:3], torch.zeros(10, 2)))

    def test_new_methods_are_invariant_to_shared_world_yaw_and_xy_origin(self):
        original = Motion()
        aligned = copy.deepcopy(original)
        rot = axis_angle_to_mat(
            torch.tensor([0.0, 0.0, 1.0]), torch.tensor(0.73)
        )
        shift = torch.tensor([2.5, -1.7, 0.0])
        aligned.root_p = (rot @ original.root_p.unsqueeze(-1)).squeeze(
            -1
        ) + shift
        aligned.root_R = rot @ original.root_R
        aligned.root_v = (rot @ original.root_v.unsqueeze(-1)).squeeze(-1)
        aligned.root_w = (rot @ original.root_w.unsqueeze(-1)).squeeze(-1)
        aligned.body_p = (rot @ original.body_p.unsqueeze(-1)).squeeze(
            -1
        ) + shift
        aligned.body_R = rot @ original.body_R
        del aligned.body_quat
        prepare_representation(aligned, "scalebfm_style")
        frame = torch.tensor([3])
        base_rotation = original.root_R[frame]
        body_gyro = torch.tensor([[0.1, 0.2, 0.3]])
        world_gyro = (base_rotation @ body_gyro.unsqueeze(-1)).squeeze(-1)
        state = (
            torch.zeros(1, 3),
            base_rotation,
            torch.zeros(1, 3),
            world_gyro,
            torch.zeros(1, 29),
            torch.zeros(1, 29),
        )
        aligned_state = (
            shift[None],
            rot @ base_rotation,
            torch.zeros(1, 3),
            (rot @ world_gyro.unsqueeze(-1)).squeeze(-1),
            torch.zeros(1, 29),
            torch.zeros(1, 29),
        )
        for name in (
            "sonic11_style",
            "grit_style",
            "heft_style",
            "humanoidgpt_style",
            "scalebfm_style",
        ):
            with self.subTest(name=name):
                a = observation(
                    state,
                    torch.zeros(1, 29),
                    frame,
                    original,
                    torch.zeros(29),
                    name,
                    10,
                )
                b = observation(
                    aligned_state,
                    torch.zeros(1, 29),
                    frame,
                    aligned,
                    torch.zeros(29),
                    name,
                    10,
                )
                self.assertTrue(torch.allclose(a, b, atol=2e-6), name)

    def test_cached_reference_quaternion_matches_rotation_and_gradient(self):
        from holomotion.src.env.reference_tracking.representation_observation import (
            _relative_quat,
        )
        from holomotion.src.env.reference_tracking.rotations import mat_to_quat

        angle = torch.tensor(
            [-0.7, 0.2, 1.4], dtype=torch.float64, requires_grad=True
        )
        axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
        robot = axis_angle_to_mat(axis, angle)
        ref_angle = torch.tensor([0.3, 1.0, -1.2, 2.3], dtype=torch.float64)
        ref = axis_angle_to_mat(axis, ref_angle)[None, :, None].expand(
            3, -1, 2, -1, -1
        )
        expected = mat_to_quat(robot.transpose(-1, -2)[:, None, None] @ ref)
        actual = _relative_quat(robot, mat_to_quat(ref))
        self.assertTrue(torch.allclose(actual, expected, atol=1e-8))
        weights = (
            torch.arange(actual.numel(), dtype=actual.dtype).reshape_as(actual)
            / 100
        )
        ga = torch.autograd.grad(
            (actual * weights).sum(), angle, retain_graph=True
        )[0]
        ge = torch.autograd.grad((expected * weights).sum(), angle)[0]
        self.assertTrue(torch.allclose(ga, ge, atol=1e-7))

    def test_new_methods_accept_history_batches(self):
        m = Motion()
        frame = torch.tensor([[0, 1, 2], [4, 5, 6]])
        shape = (2, 3)
        state = (
            torch.zeros(*shape, 3),
            m.root_R[frame],
            torch.zeros(*shape, 3),
            torch.zeros(*shape, 3),
            torch.zeros(*shape, 29),
            torch.zeros(*shape, 29),
        )
        for name in (
            "sonic11_style",
            "grit_style",
            "heft_style",
            "humanoidgpt_style",
            "scalebfm_style",
        ):
            with self.subTest(name=name):
                x = observation(
                    state,
                    torch.zeros(*shape, 29),
                    frame,
                    m,
                    torch.zeros(29),
                    name,
                    10,
                )
                self.assertEqual(x.shape, (*shape, 99 + 10 * DIMS[name]))
                self.assertTrue(torch.isfinite(x).all())


if __name__ == '__main__': unittest.main()
